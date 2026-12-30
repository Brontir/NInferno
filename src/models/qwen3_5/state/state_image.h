#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "core/transfer_work.h"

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
// table_blocks, not 0: the rings lie in pages of kPagedKVPageSize rows, `capacity` a multiple of
// it, and are read through a block table as the paged pool is: planes [head_dim, 64, pages,
// kv_heads] with a slot's pages side by side, and a table row a slot of as many blocks, whose entry
// i names the page of entry i - pages. Position p of a slot is in row p % capacity of its pages all
// the same, but for the blocks a call past a capture puts on the spare_pages (widen_rings).
struct KvRingSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
    bool fp8               = false;
    std::uint32_t window   = 0;
    std::uint32_t table_blocks = 0;
    std::uint32_t spare_pages  = 0; // of all the slots together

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
// pages, kv_heads] and the table [table_blocks, slots].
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

[[nodiscard]] TransferWork state_image_transfer_work(const StateImageHostLayout& layout);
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
    // `spare`: room for one image more, which the pool pins itself and never counts (occupied): for
    // a copy that is made before the plan gives it a slot. Where the driver refuses the pin the
    // pool does without; what the host can spare is the caller's to know (fits_beside_host_tier).
    HostStatePool(StateImageHostLayout layout, std::uint32_t capacity,
                  std::optional<PinnedHostBuffer> backing = std::nullopt, bool spare = false);

    HostStatePool(const HostStatePool&)            = delete;
    HostStatePool& operator=(const HostStatePool&) = delete;
    HostStatePool(HostStatePool&&)                 = delete;
    HostStatePool& operator=(HostStatePool&&)      = delete;

    [[nodiscard]] std::optional<HostStateSlotHandle> allocate() noexcept;
    [[nodiscard]] bool release(HostStateSlotHandle handle) noexcept;

    // A slot that is not counted, one at a time; none without `spare`.
    [[nodiscard]] bool has_spare() const noexcept { return spare_backing_.has_value(); }

    [[nodiscard]] std::optional<HostStateSlotHandle> allocate_spare() noexcept;
    // Counts such a slot from now on, as if allocate() had given it: the next spare one is another.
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
    std::optional<PinnedHostBuffer> spare_backing_; // the slot behind the counted ones
    std::vector<Slot> slots_;                       // any of them may be the spare one
    std::vector<std::uint32_t> free_slots_;
    std::uint32_t free_count_ = 0;
    std::uint32_t occupied_   = 0;
    bool spare_out_           = false;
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
    // The last positions written that a slot's ring keeps: its capacity, or what widen_rings made
    // it hold.
    [[nodiscard]] std::uint32_t ring_rows(std::size_t group, std::int32_t slot) const;
    // Makes a slot's paged rings hold positions `first` - (window - 1) to `end` - 1 at once, for a
    // call that ends at `end` and runs past a capture at `first`: the blocks whose place in the
    // ring is still read go on the spare pages, and one block more where the oldest lies, whose
    // first rows nobody reads any more. One slot at a time. Nothing where the rings hold them.
    void widen_rings(std::int32_t slot, std::uint64_t first, std::uint64_t end,
                     cudaStream_t stream);
    // The slot, if wide, stands at `frontier` now: every row below it takes its own place again.
    // At the call's end none is left on the spare pages. `scratch`: ring_page_bytes().
    void narrow_rings(std::int32_t slot, std::uint64_t frontier, DeviceSpan scratch,
                      cudaStream_t stream);
    // The largest of a ring's planes, one page of it (0: no paged rings).
    [[nodiscard]] std::size_t ring_page_bytes() const;
    // A wide slot nobody goes on with (its request ended at a capture, whose rows lie in place)
    // gives the spare pages back.
    void release_wide_rings(cudaStream_t stream);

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
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    void copy_dflash_local(std::int32_t source, std::int32_t destination,
                           cudaStream_t stream);
    // The spare pages of a wide slot pass to `destination`, a copy of its rings: a capture at the
    // stop it stands at took the slot, whose rows in place reach past that.
    void pass_wide_rings(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    // Copies one slot's rings, every group and layer, each row in its place.
    void copy_rings(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    // `frontier`: the positions the image holds (0 .. frontier - 1). Given, a ring moves only the
    // rows of its last `window` positions (KvRingSpec::window); no call from the frontier on reads
    // the others, which keep what the destination held. Omitted, every row.
    void copy_to_host(std::int32_t source, HostStateImageView destination, cudaStream_t stream,
                      std::optional<std::uint64_t> frontier = std::nullopt) const;
    void copy_from_host(HostStateImageConstView source, std::int32_t destination,
                        cudaStream_t stream, std::optional<std::uint64_t> frontier = std::nullopt);

private:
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
        // The page block `block` of a slot has in place.
        [[nodiscard]] std::int32_t page_of(std::int32_t slot, std::uint32_t block) const;
        // Writes the table entries of blocks [first, first + pages.size()) of a slot.
        void bind(std::int32_t slot, std::uint32_t first, const std::vector<std::int32_t>& pages,
                  cudaStream_t stream) const;
    };

    // The one slot whose rings are wide: block first_block + i lies on page at[i], of the slot's
    // own up to KvRingSpec::pages, of the spare ones from there.
    struct WideRings {
        std::int32_t slot         = -1;
        std::uint32_t first_block = 0;
        std::uint32_t rows        = 0; // what the ring keeps (ring_rows)
        std::vector<std::uint32_t> at;
    };

    // The pool's page of a wide slot's.
    [[nodiscard]] std::int32_t wide_page(const RingGroup& ring, std::int32_t slot,
                                         std::uint32_t at) const;
    // Writes a slot's table entries of the wide blocks: where they lie, or in place.
    void bind_wide(std::int32_t slot, bool in_place, cudaStream_t stream) const;

    [[nodiscard]] std::vector<std::int32_t> places_of(const RingGroup& ring, std::int32_t slot,
                                                      std::uint32_t first,
                                                      std::uint32_t count) const;

    std::optional<LinearAttentionStatePool> linear_;
    std::int32_t slot_count_ = 0;
    Tensor continuation_hidden_;
    std::optional<CyclicKVCache> dflash_local_;
    std::vector<RingGroup> rings_;
    WideRings wide_;
    Tensor history_;
    StateImageHostLayout host_layout_;
};

} // namespace ninferno::models::qwen3_5
