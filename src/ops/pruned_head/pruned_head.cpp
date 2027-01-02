#include "ninferno/ops/pruned_head.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/weight_walk.h"
#include "core/weight_view.h"
#include "ninferno/ops/head_copy_price.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/tensor_checks.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"
#include "ops/pruned_head/pruned_head_launch.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

double clock_hz(const DeviceClass& board) { return board.facts.reference_clock_khz * 1e3; }

// Bytes the memory gives an SM in a clock; 0 where a fact is missing.
double memory_of_an_sm(const DeviceClass& board) {
    const double clocks = board.sms * clock_hz(board);
    return clocks > 0 ? board.dram_gbps() * 1e9 / clocks : 0.0;
}

void require(bool ok, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string("pruned_head: ") + what); }
}

} // namespace

std::optional<detail::SumOrder> detail::head_order(const Weight& head, std::int32_t columns,
                                                   const WorkspaceArena& workspace) {
    const auto decision = linear_decision(head, LinearPolicy::A16Only, columns);
    if (decision.claim == LinearClaim::Owned) { return std::nullopt; }
    const generic::Problem problem{head.qtype, decision.policy, head.n, head.k,
                                   generic::Epilogue::Store};
    const generic::CallLayout layout{.ldx            = head.k,
                                     .tokens         = columns,
                                     .rows           = head.n,
                                     .workspace_free = workspace.capacity() - workspace.used()};
    const auto route =
        generic::launch_answer(problem, head, prefill_routes_active(), layout).executed;
    if (generic::summation_order(route).kind == generic::SummationOrder::Kind::Register) {
        // The staged tiles give one warp all of K and share its rows between them. The kernel here
        // has no such tile: with one warp a CTA it takes twice their time over all rows, which
        // every round pays whose bound does not hold, and with eight no more than they
        // (DECISIONS 511).
        if (columns > 16 && !invariant_routes_active()) { return SumOrder{8, 1}; }
        return SumOrder{1, 1};
    }
    if (route.family != generic::Family::RegisterMma) { return std::nullopt; }
    const auto schedule = generic::rmma_schedule_info(route.schedule);
    return SumOrder{schedule.warps_k, schedule.cluster};
}

HeadBound head_bound_view(std::int32_t rows, std::int32_t k, DeviceSpan storage) {
    require(head_bound_supports(QType::BF16, rows, k), "this head can have no bound");
    const HeadBoundBytes need = head_bound_bytes(rows, k);
    require(storage.bytes >= need.total() && aligned_to(storage.data, 256),
            "the bound's storage is too small or unaligned");
    auto* bytes = static_cast<std::byte*>(storage.data);
    WeightParent parent;
    parent.geometry = head_copy_geometry(rows, k);
    parent.data     = bytes;
    const auto& g   = parent.geometry;
    HeadBound out;
    out.copy    = native_weight(WeightView{g.shape, {{&parent, 0, g.elements}}});
    out.errors  = Tensor(bytes + need.copy, DType::FP32, {rows});
    out.scratch = {bytes + need.copy + need.errors, need.scratch};
    return out;
}

void fill_head_bound(const Weight& head, const HeadBound& bound, cudaStream_t stream) {
    require(head.qtype == QType::BF16 && head.layout == QuantLayout::Contiguous &&
                head.n == bound.copy.n && head.k == bound.copy.k,
            "the bound is another head's");
    const auto g = head_copy_geometry(head.n, head.k);
    // The copy is the bound's own: its planes are written here alone.
    auto* bytes = static_cast<std::uint8_t*>(const_cast<void*>(bound.copy.payload));
    CUDA_CHECK(cudaMemsetAsync(bound.scratch.data, 0, 9 * sizeof(std::int32_t), stream));
    detail::head_bound_launch(head.qdata, head.n, head.k,
                              {.codes  = bytes,
                               .high   = bytes + g.high_offset,
                               .scales = bytes + g.scale_offset,
                               .errors = static_cast<float*>(bound.errors.data),
                               .groups = bound.copy.padded_shape[1] / 64},
                              stream);
}

bool pruned_head(const Tensor& hidden, const Weight& head, const HeadBound& bound, Tensor& logits,
                 const HeadReading& reading, const WorkspaceArena& workspace, cudaStream_t stream) {
    if (hidden.ne[1] > kPrunedHeadColumns) { return false; }
    const auto order = detail::head_order(head, hidden.ne[1], workspace);
    if (order) {
        detail::pruned_head_in_order(hidden, head, bound, logits, reading, *order, stream);
    }
    return order.has_value();
}

void detail::pruned_head_in_order(const Tensor& hidden, const Weight& head, const HeadBound& bound,
                                  Tensor& logits, const HeadReading& reading, SumOrder order,
                                  cudaStream_t stream, std::optional<HeadCopyTile> copy) {
    const std::int32_t columns = hidden.ne[1];
    require(bound.copy.n == head.n && bound.copy.k == head.k, "the bound is another head's");
    require(hidden.dtype == DType::BF16 && hidden.ne[0] == head.k && hidden.is_contiguous() &&
                aligned_to(hidden.data, 16) && logits.dtype == DType::BF16 &&
                logits.ne[0] == head.n && logits.ne[1] == columns && logits.is_contiguous() &&
                aligned_to(logits.data, 16),
            "expected BF16 [k, T] and [rows, T], 16-byte aligned");
    require(reading.lane_columns > 0 && reading.token_domain > 0 &&
                reading.token_domain <= head.n &&
                (reading.configs == nullptr || reading.ids != nullptr),
            "invalid reading");
    require(columns > 0 && columns <= kPrunedHeadColumns, "too many columns");

    auto* scratch = static_cast<std::uint8_t*>(bound.scratch.data);
    PrunedHeadCall call;
    call.head    = generic::weight_args(head);
    call.copy    = generic::weight_args(bound.copy);
    call.errors  = static_cast<const float*>(bound.errors.data);
    call.hidden  = hidden.data;
    call.logits  = logits.data;
    call.rows    = head.n;
    call.k       = head.k;
    call.columns = columns;
    call.reading = reading;
    call.turns   = head_bound_turns(head.n);
    // Wide rounds may lose where narrow ones of the same chats gain: each width's count is its own.
    const int width = columns <= 8 ? 0 : columns <= 16 ? 1 : 2;
    call.rest       = reinterpret_cast<std::int32_t*>(scratch) + 3 * width;
    call.pause      = call.rest + 1;
    call.credit     = reinterpret_cast<float*>(call.rest) + 2;
    call.count      = reinterpret_cast<std::int32_t*>(scratch) + 9;
    scratch += 256;
    call.norms = reinterpret_cast<float*>(scratch);
    call.bars  = call.norms + kPrunedHeadColumns;
    scratch += 2 * kPrunedHeadColumns * sizeof(float);
    call.kept = reinterpret_cast<std::int32_t*>(scratch);
    scratch += head_bound_bytes(head.n, head.k).errors; // four bytes a row, as the errors take
    call.best = reinterpret_cast<std::int32_t*>(scratch);
    // At least the copy is read, at the end of a round's layers: the companion stops before it.
    WeightWalk::passes(stream, head_copy_geometry(head.n, head.k).bytes, true);
    const DeviceClass& board = device_class();
    call.leaves = static_cast<float>(head_copy_leaves(head.n, head.k, columns, board.sms,
                                                      clock_hz(board), board.dram_gbps() * 1e9));
    pruned_head_launch(
        call, order, copy.value_or(head_copy_tile(columns, head.n, head.k, memory_of_an_sm(board))),
        board.sms, stream);
}

} // namespace ninferno::ops
