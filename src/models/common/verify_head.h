#pragma once

#include "core/arena.h"
#include "core/cuda_stream.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/pruned_head.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninferno::models {

// What a head's bound takes of the device memory; 0 where the head can have none, or is so small
// that its kernels cost what it saves in reading. Whole pages of the driver's.
[[nodiscard]] inline std::size_t verify_head_bound_bytes(QType format, std::int32_t rows,
                                                         std::int32_t k) {
    // Three fifths of the head's bytes less are read, for four kernels more: 15 to 20 us on an RTX
    // 5090, in which it reads 55 MB of a head.
    constexpr std::size_t kSmallestHead = std::size_t{64} << 20;
    constexpr std::size_t kPage         = std::size_t{2} << 20;
    if (!ops::head_bound_supports(format, rows, k) || std::size_t{2} * rows * k < kSmallestHead) {
        return 0;
    }
    return (ops::head_bound_bytes(rows, k).total() + kPage - 1) / kPage * kPage;
}

// The target's output head in a decode step and a round's verify, which read each column's best
// tokens alone: with a bound beside it (ops/pruned_head.h) most of its rows are left out. The bound
// takes device memory that the context could have, so whoever plans the memory decides on it.
class VerifyHead {
public:
    explicit VerifyHead(const Weight& head) : head_(head) {}

    [[nodiscard]] std::size_t bound_bytes() const {
        return head_.layout == QuantLayout::Contiguous
                   ? verify_head_bound_bytes(head_.qtype, head_.n, head_.k)
                   : 0;
    }

    // Takes the bound's memory (bound_bytes, not 0). Every graph captured from here on reads it.
    void reserve_bound();
    // Makes the bound, once the head is on the device; nothing without its memory.
    void fill_bound(cudaStream_t stream) const;

    // The logits of `hidden` for `reading` (ops::pruned_head); false without a bound for the call:
    // the caller then multiplies the whole head.
    [[nodiscard]] bool project(const Tensor& hidden, Tensor& logits,
                               const ops::HeadReading& reading, const WorkspaceArena& workspace,
                               cudaStream_t stream) const;

private:
    Weight head_;
    DeviceBuffer storage_;
    std::optional<ops::HeadBound> bound_;
};

// A head's call whose logits are read for `reading` alone; without one, or without a head, the
// whole head is multiplied.
struct HeadRead {
    const VerifyHead* head          = nullptr;
    const ops::HeadReading* reading = nullptr;

    // VerifyHead::project for a target that caps its logits at `softcap` (0: none) afterwards.
    [[nodiscard]] bool project(const Tensor& hidden, Tensor& logits, float softcap,
                               const WorkspaceArena& workspace, cudaStream_t stream) const;
};

} // namespace ninferno::models
