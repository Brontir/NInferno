#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "core/transfer_work.h"
#include "ninferno/ops/gdn_replay.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninferno::models::qwen3_5 {

struct DFlashLocalStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
    bool int8              = false; // Int8Group64 ring (core/cyclic_kv_cache.h)
};

// One group of sliding-window rings: per layer a K and a V plane [head_dim, capacity, kv_heads]
// per slot, position p in row p % capacity. A family whose sliding layers keep their recent keys
// here carries them with the rest of a sequence's state image. BF16 planes by default; fp8: E4M3
// code planes, each row (one position of one head) with an FP32 scale in a K and a V scale plane
// [1, capacity, kv_heads] per slot (the row is scale * code; ops/gemma4_attention.h FP8 storage).
// window: the positions below its first that a later call still reads, so a checkpoint's Host
// replica carries only those rows (0: every row).
// table_blocks, not 0: the rings lie in pages of kPagedKVPageSize rows out of one pool for all the
// slots, and are read through a block table as the paged KV pool is: planes [head_dim, 64, pages,
// kv_heads] and a table row a slot of as many blocks. A slot holds as many pages as it was given
// (StateImageDevicePool::resize_rings), up to `capacity` rows of them: block b of its positions is
// on the page b % held, so position p is in row p % capacity of a whole ring, and a slot with fewer
// pages holds the positions below their end only. A Host image keeps position p in row p % capacity
// whatever the pages.
struct KvRingSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
    bool fp8               = false;
    std::uint32_t window   = 0;
    std::uint32_t table_blocks = 0;
    std::uint32_t pool_pages   = 0; // of all the slots together
    std::uint32_t spare_pages  = 0; // beside them, lent to a call past a capture (widen_rings)

    [[nodiscard]] bool paged() const noexcept { return table_blocks != 0; }

    [[nodiscard]] std::uint32_t pages() const noexcept {
        return capacity / static_cast<std::uint32_t>(kPagedKVPageSize);
    }

    friend bool operator==(const KvRingSpec&, const KvRingSpec&) = default;
};

// One FP32 history plane [channels, rows] a slot: the inputs a dilated causal convolution still
// reads (Qwen4's PLE convolution: hc x hidden channels, (taps - 1) x dilation rows, oldest first).
struct HistoryPlaneSpec {
    std::int32_t channels = 0;
    std::int32_t rows     = 0;

    friend bool operator==(const HistoryPlaneSpec&, const HistoryPlaneSpec&) = default;
};

// linear.slot_count is the pool's slot count; linear.layers == 0 means the family keeps no linear
// attention state.
struct StateImageSpec {
    LinearAttentionStatePoolSpec linear;
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
    std::vector<KvRingSpec> rings;
    std::optional<HistoryPlaneSpec> history;
};

struct KvRingHostLayout {
    LayoutRegion k;
    LayoutRegion v;
    std::size_t layer_bytes = 0;
    // FP8 rings only (empty regions otherwise): the scale planes, scale_layer_bytes per layer.
    LayoutRegion k_scale;
    LayoutRegion v_scale;
    std::size_t scale_layer_bytes = 0;
};

// Per layer of the group, a K and a V plane [head_dim, capacity, kv_heads, slots], and for FP8
// rings a K and a V scale plane [1, capacity, kv_heads, slots]; of paged rings [head_dim | 1, 64,
// pages, kv_heads] (pool_pages and spare_pages) and the table [table_blocks, slots].
struct KvRingDeviceLayout {
    KvRingSpec spec;
    std::vector<TensorRegion> k;
    std::vector<TensorRegion> v;
    std::vector<TensorRegion> k_scale;
    std::vector<TensorRegion> v_scale;
    std::optional<TensorRegion> table;
};

struct StateImageHostLayout {
    StateImageSpec spec;
    LayoutRegion linear_conv;
    std::size_t linear_conv_layer_bytes = 0;
    LayoutRegion linear_recurrent;
    std::size_t linear_recurrent_layer_bytes = 0;
    LayoutRegion continuation_hidden;
    std::optional<LayoutRegion> dflash_local_k;
    std::optional<LayoutRegion> dflash_local_v;
    std::size_t dflash_local_layer_bytes = 0;
    std::vector<KvRingHostLayout> rings;
    std::optional<LayoutRegion> history;
    std::size_t image_bytes = 0;
};

struct StateImageDeviceLayout {
    std::optional<LinearAttentionStatePoolLayout> linear;
    TensorRegion continuation_hidden;
    std::optional<CyclicKVCacheLayout> dflash_local;
    std::vector<KvRingDeviceLayout> rings;
    // The history plane [channels, rows, slots] (StateImageSpec::history).
    std::optional<TensorRegion> history;
    StateImageHostLayout host;
};

// `frontier`: the positions the image holds, of which a DFlash local ring moves no more rows;
// omitted, every row.
[[nodiscard]] TransferWork
state_image_transfer_work(const StateImageHostLayout& layout,
                          std::optional<std::uint64_t> frontier = std::nullopt);
[[nodiscard]] TransferWork dflash_local_transfer_work(const StateImageHostLayout& layout);

[[nodiscard]] StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                                  const StateImageSpec& spec);

struct HostStateImageView {
    std::byte* data                    = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct HostStateImageConstView {
    const std::byte* data              = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct HostStateSlotHandle {
    std::uint32_t index      = 0;
    std::uint32_t generation = 0;
};

/** Fixed-capacity pinned storage for complete physical StateImage payloads; owns no cache policy.
 */
class HostStatePool {
public:
    // `backing`: pins made beforehand (HostTierPins::states), exactly capacity * image_bytes (else
    // std::logic_error); none: the pool pins its own.
    // `spares`: room for as many images more, which the pool pins itself and never counts
    // (occupied): for copies that are made before the plan gives them slots. Where the driver
    // refuses the pin the pool does without; what the host can spare is the caller's to know
    // (fits_beside_host_tier).
    HostStatePool(StateImageHostLayout layout, std::uint32_t capacity,
                  std::optional<PinnedHostBuffer> backing = std::nullopt, std::uint32_t spares = 0);

    HostStatePool(const HostStatePool&)            = delete;
    HostStatePool& operator=(const HostStatePool&) = delete;
    HostStatePool(HostStatePool&&)                 = delete;
    HostStatePool& operator=(HostStatePool&&)      = delete;

    [[nodiscard]] std::optional<HostStateSlotHandle> allocate() noexcept;
    [[nodiscard]] bool release(HostStateSlotHandle handle) noexcept;

    // Slots that are not counted, `spares` at a time.
    [[nodiscard]] std::uint32_t spares() const noexcept { return spares_; }

    [[nodiscard]] bool spare_free() const noexcept { return spares_out_ < spares_; }

    [[nodiscard]] std::optional<HostStateSlotHandle> allocate_spare() noexcept;
    // Counts such a slot from now on, as if allocate() had given it: another one is spare for it.
    // False where the pool is full.
    [[nodiscard]] bool count_spare(HostStateSlotHandle handle) noexcept;

    [[nodiscard]] HostStateImageView writable_view(HostStateSlotHandle handle);
    [[nodiscard]] HostStateImageConstView view(HostStateSlotHandle handle) const;

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }

    [[nodiscard]] std::uint32_t occupied() const noexcept { return occupied_; }

    [[nodiscard]] const StateImageHostLayout& layout() const noexcept { return layout_; }

private:
    struct Slot {
        std::uint32_t generation = 1;
        bool occupied            = false;
        bool spare               = false; // occupied, and not counted
    };

    [[nodiscard]] bool valid(HostStateSlotHandle handle) const noexcept;
    [[nodiscard]] std::byte* slot_data(std::uint32_t index) const noexcept;
    [[nodiscard]] HostStateSlotHandle take_slot(bool spare) noexcept;

    StateImageHostLayout layout_;
    std::uint32_t capacity_ = 0;
    std::optional<PinnedHostBuffer> backing_;
    std::optional<PinnedHostBuffer> spare_backing_; // the slots behind the counted ones
    std::vector<Slot> slots_;                       // any of them may be a spare one
    std::vector<std::uint32_t> free_slots_;
    std::uint32_t free_count_ = 0;
    std::uint32_t occupied_   = 0;
    std::uint32_t spares_     = 0;
    std::uint32_t spares_out_ = 0;
};

/**
 * Caller-backed fixed storage for Qwen3.6 continuation state.
 *
 * Every absolute slot contains common GDN/hidden state and, for a DFlash Program, its local cyclic
 * K/V state. The pool owns neither slot roles nor logical checkpoint identity.
 */
class StateImageDevicePool {
public:
    StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout);

    StateImageDevicePool(const StateImageDevicePool&)            = delete;
    StateImageDevicePool& operator=(const StateImageDevicePool&) = delete;
    StateImageDevicePool(StateImageDevicePool&&)                 = delete;
    StateImageDevicePool& operator=(StateImageDevicePool&&)      = delete;

    [[nodiscard]] std::int32_t slot_count() const noexcept { return slot_count_; }

    [[nodiscard]] Tensor continuation_hidden_slot(std::int32_t slot) const;

    [[nodiscard]] bool has_linear() const noexcept { return linear_.has_value(); }

    // The linear attention state; a pool without it throws std::logic_error.
    [[nodiscard]] LinearAttentionStatePool& linear();
    [[nodiscard]] const LinearAttentionStatePool& linear() const;

    // The folds that speculative rounds leave to the next round's calls. Between two rounds of a
    // sequence its slot may hold the linear state of before the last one: who reads it settles it
    // (settle_folds, on the stream of the rounds) first. A checkpoint never owes: freezing such a
    // state throws, and so do copy_slot and copy_to_host, which may run on another stream.
    void leave_folds(DeviceSpan backing, const GdnOwedRecordLayout& layout, cudaStream_t stream);

    [[nodiscard]] ops::GdnOwedFolds* owed_folds() noexcept { return folds_ ? &*folds_ : nullptr; }

    [[nodiscard]] bool owes_fold(std::int32_t slot) const { return folds_ && folds_->owes(slot); }

    void settle_folds(std::int32_t slot, cudaStream_t stream);
    // What the slot held is nobody's any more.
    void forget_folds(std::int32_t slot) noexcept;

    // Ring group `group`, layer `layer`: its K and V planes [head_dim, capacity, kv_heads, slots]
    // (BF16, or E4M3 codes), and for FP8 rings its FP32 scale planes [1, capacity, kv_heads,
    // slots] (empty for BF16 rings). Paged rings: KvRingDeviceLayout's shapes.
    struct RingPlanes {
        Tensor k;
        Tensor v;
        Tensor k_scale;
        Tensor v_scale;
    };

    [[nodiscard]] std::size_t ring_groups() const noexcept { return rings_.size(); }

    [[nodiscard]] const KvRingSpec& ring_spec(std::size_t group) const;
    [[nodiscard]] RingPlanes ring_planes(std::size_t group, std::uint32_t layer) const;
    // Paged rings: the table [table_blocks, slots] (I32), empty for others.
    [[nodiscard]] const Tensor& ring_table(std::size_t group) const;
    // The last positions written that a slot's ring keeps.
    [[nodiscard]] std::uint32_t ring_rows(std::size_t group, std::int32_t slot) const;

    // The pool of pages (0 everywhere without paged rings). StateImageStore gives and takes them
    // with the slots, and nobody else does.
    [[nodiscard]] std::uint32_t ring_pool_pages() const noexcept;

    [[nodiscard]] std::uint32_t ring_pool_held() const noexcept { return held_pages_; }

    // The pages of a slot whose sequence has `kv_pages` pages of positions: as many, up to a whole
    // ring.
    [[nodiscard]] std::uint32_t ring_pages_for(std::uint32_t kv_pages) const noexcept;
    [[nodiscard]] std::uint32_t ring_pages(std::int32_t slot) const;

    // The stream table rows are written on: the one every reader of the table is launched on.
    void write_tables_on(cudaStream_t stream) noexcept { table_stream_ = stream; }

    // Gives the slot pages, or takes its last ones, until it holds `pages`. False, and nothing
    // changed, where the pool has not so many. The blocks on the pages it keeps stay where they
    // are.
    [[nodiscard]] bool resize_rings(std::int32_t slot, std::uint32_t pages);
    // Takes all of a slot's pages, lent ones too.
    void drop_rings(std::int32_t slot) noexcept;
    // `destination` holds as many of its first blocks as it has pages for, and gets the pages of
    // the source's later ones, with their rows: the source keeps the blocks below.
    void hand_over_rings(std::int32_t source, std::int32_t destination);

    // Makes a slot's rings hold positions `first` - (window - 1) to `end` - 1 at once, for a call
    // that ends at `end` and runs past a capture at `first`: the blocks whose place in the ring is
    // still read go on lent pages. One slot at a time. Nothing where the ring holds them.
    void widen_rings(std::int32_t slot, std::uint64_t first, std::uint64_t end);
    // The slot, if wide, stands at `frontier` now. The pages of the blocks behind the window go
    // back, and the lent ones take their places in the ring. At the call's end none is lent.
    void narrow_rings(std::int32_t slot, std::uint64_t frontier);
    // The lent pages of a wide slot pass to `destination`, a copy of its rings: a capture at the
    // stop it stands at took the slot, whose own pages reach past that.
    void pass_wide_rings(std::int32_t source, std::int32_t destination);
    // A wide slot nobody goes on with (its request ended at a capture, whose rows lie on its own
    // pages) gives the lent pages back.
    void release_wide_rings();

    [[nodiscard]] Tensor& continuation_hidden_store() noexcept { return continuation_hidden_; }

    [[nodiscard]] const Tensor& continuation_hidden_store() const noexcept {
        return continuation_hidden_;
    }

    [[nodiscard]] CyclicKVCache* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCache* dflash_local() const noexcept;

    // The history plane [channels, rows, slots] (FP32), empty without one.
    [[nodiscard]] const Tensor& history() const noexcept { return history_; }

    [[nodiscard]] const StateImageHostLayout& host_layout() const noexcept { return host_layout_; }

    void zero_slot(std::int32_t slot, cudaStream_t stream);
    // Sets every byte of one slot (linear state, continuation hidden, DFlash local KV) to value.
    void fill_slot(std::int32_t slot, unsigned char value, cudaStream_t stream);
    void zero_all(cudaStream_t stream);
    // `frontier`, here and below: the positions the source holds (0 .. frontier - 1). Given, the
    // DFlash local KV moves only their rows, and the destination keeps what it held past them;
    // omitted, every row. The rings go whole: after a call that ran past a capture the source holds
    // rows beyond its frontier, and the sequence goes on with them.
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                   std::optional<std::uint64_t> frontier = std::nullopt);
    // copy_slot for a destination that stays at the frontier: a ring moves only the rows of its
    // last `window` positions below it (KvRingSpec::window; no call from there on reads the
    // others), and the destination needs ring pages for those alone.
    void copy_checkpoint(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                         std::optional<std::uint64_t> frontier);
    void copy_dflash_local(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                           std::optional<std::uint64_t> frontier = std::nullopt);
    // Copies one slot's rings, every group and layer: of paged ones the blocks the source holds.
    // Given a frontier, the destination may hold fewer, those of its positions.
    void copy_rings(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                    std::optional<std::uint64_t> frontier = std::nullopt);
    // Given a frontier, a ring of `rings` too moves only the
    // rows of its last `window` positions (KvRingSpec::window); no call from the frontier on reads
    // the others, which keep what the destination held. Omitted, every row.
    void copy_to_host(std::int32_t source, HostStateImageView destination, cudaStream_t stream,
                      std::optional<std::uint64_t> frontier = std::nullopt) const;
    void copy_from_host(HostStateImageConstView source, std::int32_t destination,
                        cudaStream_t stream, std::optional<std::uint64_t> frontier = std::nullopt);

private:
    // `rings`: the frontier their rows are copied by (copy_rings); `frontier` is the DFlash KV's.
    void copy_image(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                    std::optional<std::uint64_t> frontier, std::optional<std::uint64_t> rings);
    void require_settled(std::int32_t slot) const;
    void validate_host_layout(const StateImageHostLayout* layout, const std::byte* data) const;

    struct RingGroup {
        KvRingSpec spec;
        std::vector<Tensor> k;
        std::vector<Tensor> v;
        std::vector<Tensor> k_scale; // FP8 rings only
        std::vector<Tensor> v_scale;
        Tensor table; // paged rings only

        // Every plane of one layer: K, V, then (FP8) the K and V scales.
        [[nodiscard]] std::vector<const Tensor*> planes(std::size_t layer) const;
        // The same over the layers.
        [[nodiscard]] std::vector<const std::vector<Tensor>*> parts() const;
    };

    // The one slot whose rings are wide: block first_block + i lies on the lent page pages[i].
    struct WideRings {
        std::int32_t slot         = -1;
        std::uint32_t first_block = 0;
        std::uint32_t rows        = 0; // what the ring keeps (ring_rows)
        std::vector<std::int32_t> pages;
        // The call's last block, after those, where it ends before the oldest rows still read begin
        // in their page: on that page of the slot's own, the one of this place. -1: none.
        std::int32_t last_place = -1;
    };

    // The paged rings, null without them: they are the only group then.
    [[nodiscard]] const RingGroup* paged_rings() const noexcept;
    // The pages of a slot's own blocks, null where the rings are not paged.
    [[nodiscard]] const std::vector<std::int32_t>* pages_of(std::int32_t slot) const;
    // The rows a slot has.
    [[nodiscard]] std::uint32_t held_rows(const RingGroup& ring, std::int32_t slot) const;
    // `count` free pages, side by side where the pool has them so.
    [[nodiscard]] std::vector<std::int32_t> take_pages(std::uint32_t count);

    void give_page(std::int32_t page) { page_free_.at(static_cast<std::size_t>(page)) = true; }

    // Writes a slot's row of the table.
    void write_table(std::int32_t slot) const;

    std::optional<LinearAttentionStatePool> linear_;
    std::optional<ops::GdnOwedFolds> folds_;
    std::int32_t slot_count_ = 0;
    Tensor continuation_hidden_;
    std::optional<CyclicKVCache> dflash_local_;
    std::vector<RingGroup> rings_;
    std::vector<std::vector<std::int32_t>> slot_pages_; // paged rings: a slot's own, block by block
    std::vector<bool> page_free_;
    std::uint32_t held_pages_  = 0; // by the slots, without the lent ones
    cudaStream_t table_stream_ = nullptr;
    WideRings wide_;
    Tensor history_;
    StateImageHostLayout host_layout_;
};

} // namespace ninferno::models::qwen3_5
