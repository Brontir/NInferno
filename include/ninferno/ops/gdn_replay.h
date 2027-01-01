#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "ninferno/ops/gated_delta_net.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::ops {

struct GdnReplayFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    // The column that recorded the row's last transition where that is no column of the chain: an
    // accepted side column (GdnSideColumns). 0: commit_columns - 1.
    std::int32_t last_column = 0;
};

/**
 * Prepared Op: gdn_replay_fold
 *
 * Replays each row's [0,commit_columns) record prefix across every registered GDN layer and
 * updates the caller-selected absolute linear-attention destination state slot. rows[b] always maps
 * to physical record row b; rows are not filtered, compressed, or reordered. The active row count
 * is rows.size() and must be in [1,records.spec.record_capacity].
 *
 * source_state_slot and destination_state_slot are in [0,states.spec.slot_count). A row may be
 * in-place. Destinations are distinct and cannot overwrite another active row's source.
 * source_state_slot is the absolute slot used to produce that row's records. commit_columns is in
 * [0,T]. Zero is a
 * strict no-op for the row: no record or state is read and neither recurrent state nor convolution
 * history is written. For a positive extent, the Op consumes raw key/value/{g,beta} records in
 * order, writes the final FP32 recurrent state, and sets convolution history to
 * tail_3(old_history || conv_record[0:commit_columns]). A row's last transition is read at
 * last_column instead where that is set, in (0,T), which takes a commit of two columns or more.
 * Both state regions must be bit-identical
 * to the corresponding Nth snapshot of the same full physical record-producing block, with the
 * same initial state and represented inputs. Projection is not re-evaluated at the commit width.
 *
 * Construction validates the immutable record/state geometry, layout, address ranges and
 * disjointness once. execute() validates only active rows, state selectors and commit extents.
 * The bound record/state addresses must remain stable for the plan lifetime. CUDA Graph capture
 * copies row descriptors by value; replay consumes record/state contents at the bound addresses,
 * while changing host row descriptors requires a new capture.
 *
 * The Op admits the two registered all-layer geometries only, owns no workspace or device
 * allocation, and does not read query or generate token output. The four record planes are
 * read-only, disjoint, and do not overlap either state region.
 */
class GdnReplayFoldPlan {
public:
    GdnReplayFoldPlan(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states);

    void execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const;

private:
    GdnReplayRecords records_;
    LinearAttentionStateAllLayersView states_;
};

/**
 * Folds left to the next round. A fold reads and writes every state once, and the next round's call
 * (gated_delta_net_mix_record) reads it again: the accepted transitions kept aside, that call folds
 * them where it holds the state anyway.
 *
 * Until then the state in the slot is the one before the round, so whoever else reads it calls
 * settle() first, and whoever replaces it forget(). The object knows what each slot owes; the
 * device's word for it is written in stream order.
 */
class GdnOwedFolds {
public:
    // Clears the slots' words on `stream`, before any call that reads them.
    GdnOwedFolds(DeviceSpan backing, const GdnOwedRecordLayout& layout,
                 LinearAttentionStateAllLayersView states, cudaStream_t stream);

    // The most columns of a row that owe() takes.
    [[nodiscard]] std::int32_t most_columns() const noexcept { return owed_.spec.width; }

    // What the mix of GDN layer `layer` folds.
    [[nodiscard]] GdnOwedLayer layer(std::int32_t layer) const;

    // Commits rows[b] of a round, recorded in row b of `records`: the convolution history at once,
    // the state's transitions to the slot's next call. In place only (source == destination), up to
    // most_columns(). places[b] is where they are kept, one per slot at a time: a slot that still
    // owes from there is settled. Rows of no columns are left out, as in GdnReplayFoldPlan.
    void owe(const GdnReplayRecords& records, std::span<const GdnReplayFoldRow> rows,
             std::span<const std::int32_t> places, cudaStream_t stream);

    [[nodiscard]] bool owes(std::int32_t slot) const {
        return slots_.at(static_cast<std::size_t>(slot)).columns != 0;
    }

    // The slot's state is the whole one after this.
    void settle(std::int32_t slot, cudaStream_t stream);

    // The slot is another state's now.
    void forget(std::int32_t slot) noexcept {
        Slot& owed = slots_[static_cast<std::size_t>(slot)];
        if (owed.columns != 0) { owed = {.word_stale = true}; }
    }

    // Before a call that folds what `slot` owes, and once it is launched.
    void prepare(std::int32_t slot, cudaStream_t stream);

    void folded(std::int32_t slot) noexcept { forget(slot); }

private:
    struct Slot {
        std::int32_t columns = 0;
        std::int32_t place   = 0;
        bool word_stale      = false; // the device's word counts columns the slot does not owe
    };

    GdnReplayRecords owed_; // without convolution rows
    Tensor words_;
    LinearAttentionStateAllLayersView states_;
    std::vector<Slot> slots_;
};

} // namespace ninferno::ops
