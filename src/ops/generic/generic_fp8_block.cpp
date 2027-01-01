// Host side of the block-scaled FP8 prefill tile (generic_fp8_block.h): which calls take it and
// the workspace it reads. A host object of the selector's closure (host_sources.cmake), beside the
// workspace sizing that asks it; the kernels are generic_fp8_block.cu's.

#include "ops/generic/generic_fp8_block.h"

#include "ninferno/ops/prefill_routes.h"
#include "ops/common/native_nvfp4.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_policy.h"
#include "ops/route_pins.h"

#include <atomic>

namespace ninferno::ops::detail::generic {
namespace {

std::atomic<std::uint64_t> calls{0};

std::size_t aligned256(std::size_t bytes) {
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

// A shape with FP8 kernels of its own keeps their 16-bit arithmetic where the generic path takes a
// call from them (a route table's band): their workspace queries hold no planes for the tile.
bool own_fp8_shape(const Problem& p) {
    if (!fp8_shape_kernels(p.qtype)) return false;
    const std::int32_t rows = p.epilogue == Epilogue::SwiGlu ? 2 * p.n : p.n;
    const auto is           = [&]<class Geometry>() {
        return rows == Geometry::kOutputRows && p.k == Geometry::kInputRows;
    };
    return is.template operator()<Fp8N14336K5120>() || is.template operator()<Fp8N16384K5120>() ||
           is.template operator()<Fp8N34816K5120>() || is.template operator()<Fp8N248320K5120>() ||
           is.template operator()<Fp8N5120K6144>() || is.template operator()<Fp8N5120K17408>();
}

} // namespace

std::uint64_t fp8_block_a8_call_count() noexcept { return calls.load(std::memory_order_relaxed); }

void note_fp8_block_a8_call() noexcept { calls.fetch_add(1, std::memory_order_relaxed); }

bool fp8_row_a8_policy(LinearPolicy policy) {
    return kNativeNvfp4 && allows_a4(policy) && current_features().mma_mxf4nvf4;
}

int fp8_row_terms(LinearPolicy policy) {
    if (!kNativeNvfp4 || !current_features().mma_mxf4nvf4) return 0;
    return fp8_row_a8_policy(policy) ? 1 : 2;
}

bool fp8_block_a8_admits(const Problem& p, std::int32_t tokens) {
    // A pin (--prefill-route) acts in the selector's pinned walk, before the rules: a16 takes the
    // register MMA, a family this format cannot compute keeps the automatic route.
    const bool format =
        fp8_row_scaled(p.qtype)
            ? fp8_row_terms(p.policy) == 1 || (fp8_row_terms(p.policy) == 2 && !own_fp8_shape(p))
            : p.qtype == QType::FP8_E4M3FN_B128_F32 && allows_a8(p.policy);
    return format && current_features().mma_fp8 && route_probe_state.quantized_act != 0 &&
           !invariant_routes_active() && prefill_route_tokens(tokens) >= kPrefillBandMinTokens &&
           p.k > 0 && (p.k % kFp8BlockK) == 0;
}

std::size_t fp8_block_a8_workspace_bytes(std::int32_t k, std::int32_t tokens) {
    const auto t  = static_cast<std::size_t>(tokens);
    const auto kk = static_cast<std::size_t>(k);
    return aligned256(t * kk) + aligned256(t * (kk / kFp8BlockK) * sizeof(float)) + 256U;
}

bool fp8_block_a8_shape(const GemmArgs& a, Epilogue epilogue) {
    const int row_align = epilogue == Epilogue::SwiGlu ? kFp8BlockRows / 2 : kFp8BlockRows;
    return a.k > 0 && (a.k % kFp8BlockK) == 0 && a.scale_tiles == a.k / kFp8BlockK &&
           a.scales != nullptr && a.codes != nullptr && a.rows > 0 && (a.rows % row_align) == 0 &&
           (a.row_begin % row_align) == 0 &&
           (epilogue != Epilogue::SwiGlu || (a.up_offset % row_align) == 0) && (a.ldx % 4) == 0 &&
           (reinterpret_cast<std::uintptr_t>(a.x) % 8) == 0 && a.tokens > 0;
}

} // namespace ninferno::ops::detail::generic
