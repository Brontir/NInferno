#include "ops/generic/generic_staged.cuh"
namespace ninferno::ops::detail::generic {
// An unsplit BF16 K chain. The staged tile only contributes weight
// row zero. Broadcast its four aligned chunks instead of zero-filling
// and staging 63 inactive rows. One warp owns eight token columns.
__global__ __launch_bounds__(32) void single_row_staged(GemmArgs a) {
    constexpr int kStep = 4 * Bf16Decoder::kRun;
    const int quad = threadIdx.x % 4;
    const int token = blockIdx.x * 8 + threadIdx.x / 4;
    const auto* x = static_cast<const __nv_bfloat16*>(a.x) +
                    static_cast<std::int64_t>(token < a.tokens ? token : 0) * a.ldx;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(a.codes) +
                    static_cast<std::int64_t>(a.row_begin) * a.k;

    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll 16
    for (int step = 0; step < a.k; step += kStep) {
        const int col = step + quad * Bf16Decoder::kRun;
        const uint4 v = load_vec<uint4>(x + col);
        const uint4 r = load_vec<uint4>(w + col);
        mma_bf16(c0, c1, c2, c3, r.x, 0, r.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, r.z, 0, r.w, 0, v.z, v.w);
    }
    if (threadIdx.x >= 4) return;
    const int t = blockIdx.x * 8 + 2 * quad;
    if (t < a.tokens) store_output<Epilogue::Store>(a, 0, t, c0);
    if (t + 1 < a.tokens) store_output<Epilogue::Store>(a, 0, t + 1, c1);
}

__global__ __launch_bounds__(32) void single_row_staged_full(GemmArgs a) {
    constexpr int kStep = 4 * Bf16Decoder::kRun;
    const int quad = threadIdx.x % 4;
    const int token = blockIdx.x * 8 + threadIdx.x / 4;
    const auto* x = static_cast<const __nv_bfloat16*>(a.x) +
                    static_cast<std::int64_t>(token < a.tokens ? token : 0) * a.ldx;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(a.codes) +
                    static_cast<std::int64_t>(a.row_begin) * a.k;
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int step = 0; step < 2048; step += kStep) {
        const int col = step + quad * Bf16Decoder::kRun;
        const uint4 v = load_vec<uint4>(x + col);
        const uint4 r = load_vec<uint4>(w + col);
        mma_bf16(c0, c1, c2, c3, r.x, 0, r.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, r.z, 0, r.w, 0, v.z, v.w);
    }
    if (threadIdx.x >= 4) return;
    const int t = blockIdx.x * 8 + 2 * quad;
    if (t < a.tokens) store_output<Epilogue::Store>(a, 0, t, c0);
    if (t + 1 < a.tokens) store_output<Epilogue::Store>(a, 0, t + 1, c1);
}

}
