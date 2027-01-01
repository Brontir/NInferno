// FP8 E4M3 weights of any [N,K] with one multiplier a row (BF16 or FP32) times activations of a
// 16-bit policy, each given as two E4M3 rows: the second holds what the first leaves (decision
// 441). A BF16 value has eight significant bits and a code four, so under a scale that is a power
// of two the pair is the value itself, down to 2^-14 of the token's largest. The products run at
// half the E4M3 rate, twice BF16's. Built beside the W4A4 kernels (fp8_row_terms).
//
// The tile is generic_fp8_row.cu's with half the tokens: a token's rows are two of the sixteen of
// one product, and the epilogue adds its two sums. An output is one sum over K in order at every
// depth of the tile, so a token's bytes do not depend on the call's width.
//
// Apart from generic/: no fit of the route ranking has timed it (relative_fit_inputs.txt).

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/warp_magnitude.cuh"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_tile_finish.cuh"
#include "ops/linear/fp8/fp8_template_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

namespace {

constexpr int kThreads = 256; // of the quantizer's CTA, one a token

// The codes of x, then those of what they leave, sixteen times as large.
// Eight tokens' first terms and then their second ones are the sixteen rows of one MMA, so a lane
// holds both sums of a token. A row past the call's tokens is zero.
constexpr float kSecondTerm = 1.0F / 16.0F;

// The least power of two that brings `largest` within E4M3's 448. No other scale would leave a
// value the eight bits the two codes hold.
__device__ __forceinline__ float scale_of(float largest) {
    const unsigned bits = __float_as_uint(fmaxf(largest / 448.0F, 0x1p-100F));
    return __uint_as_float((bits + 0x7fffffU) & 0x7f800000U);
}

// Four uint2 loads per lane cover a row of 4096 values. Keep them across the
// reduction instead of reading the same row again. Longer rows stream as before.
constexpr int kHeldParts = 4;

template <bool Keep>
__global__ __launch_bounds__(kThreads, 2) void quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                               int ldx, int k, int tokens,
                                                               std::uint8_t* __restrict__ codes,
                                                               float* __restrict__ scales) {
    __shared__ float maxima[kThreads / 32];
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int row   = token / kFp8TermGroup * (2 * kFp8TermGroup) + token % kFp8TermGroup;
    auto* const to  = reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(row) * k);
    auto* const rest =
        reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(row + kFp8TermGroup) * k);
    const int quarter = k / 4;
    if (token >= tokens) {
        for (int i = tid; i < quarter; i += kThreads) { to[i] = 0U, rest[i] = 0U; }
        if (tid == 0) { scales[row] = 0.0F, scales[row + kFp8TermGroup] = 0.0F; }
        return;
    }
    const auto* from = reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx);

    uint2 values[kHeldParts];
    const int parts = Keep ? kHeldParts : div_up(quarter, kThreads);
    auto held = __float2bfloat162_rn(0.0F);
    for (int part = 0; part < parts; ++part) {
        const int i = part * kThreads + tid;
        if (i >= quarter) continue;
        const uint2 v = load_ldg<uint2>(from + i);
        if constexpr (Keep) values[part] = v;
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.x)));
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.y)));
    }
    const float2 pair = __bfloat1622float2(held);
    const float most  = warp_max_magnitude(fmaxf(pair.x, pair.y));
    if (lane == 0) maxima[tid >> 5] = most;
    __syncthreads();
    const float largest = warp_max_magnitude(lane < kThreads / 32 ? maxima[lane] : 0.0F);
    const float scale   = largest > 0.0F ? scale_of(largest) : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto code     = [](float2 v) {
        return __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    };
    // Two values' codes, the first terms' in the low half.
    const auto encode = [&](unsigned bits) {
        const float2 raw  = bf16x2_bits_to_float2(bits);
        const float2 v    = make_float2(raw.x * inverse, raw.y * inverse);
        const auto first  = code(v);
        const __half2 had = __nv_cvt_fp8x2_to_halfraw2(first, __NV_E4M3);
        const float2 rounded = __half22float2(had);
        const auto second    = code(make_float2((v.x - rounded.x) * (1.0F / kSecondTerm),
                                                (v.y - rounded.y) * (1.0F / kSecondTerm)));
        return static_cast<unsigned>(first) | (static_cast<unsigned>(second) << 16);
    };
    for (int part = 0; part < parts; ++part) {
        const int i = part * kThreads + tid;
        if (i >= quarter) continue;
        const uint2 v      = Keep ? values[part] : load_ldg<uint2>(from + i);
        const unsigned low = encode(v.x), high = encode(v.y);
        to[i]   = (low & 0xffffU) | (high << 16);
        rest[i] = (low >> 16) | (high & 0xffff0000U);
    }
    if (tid == 0) { scales[row] = scale, scales[row + kFp8TermGroup] = scale * kSecondTerm; }
}

// The tile of a call's tokens whose MMAs take two terms of each.
template <class S>
struct TokensOfTerms : S {
    static_assert(S::kMmaTokens % 2 == 0);
    static constexpr int kBlockTokens = S::kBlockTokens / 2;
    static constexpr int kWarpTokens  = S::kWarpTokens / 2;
    static constexpr int kMmaTokens   = S::kMmaTokens / 2;
};

// The gate rows of a warp, then its up rows `up_offset` below them.
template <class Schedule>
struct CallPairs {
    static constexpr bool kPaired          = true;
    static constexpr bool kWarpPaired      = true;
    static constexpr bool kContiguousPairs = true;
    int up_offset;
    int plane_rows; // the rows the codes' TMA map spans

    __device__ __forceinline__ int weight_row(int begin, int row, int) const {
        constexpr int half = Schedule::kWarpRows / 2;
        const int within   = row % Schedule::kWarpRows;
        return begin + row / Schedule::kWarpRows * half + within % half +
               (within >= half ? up_offset : 0);
    }
};

// The rows of a matrix whose last tile reaches past them: the codes there are zeros (the map ends
// at `plane_rows`), and a multiplier there is the last row's.
struct PaddedRows {
    static constexpr bool kPaired     = false;
    static constexpr bool kWarpPaired = false;
    int plane_rows;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const {
        return min(begin + row, plane_rows - 1);
    }
};

// The tile has multiplied a sum by its token's and its row's scale (fp8_finish_mma_tile).
struct ScaledRows {
    __device__ __forceinline__ float operator()(const GemmArgs&, int) const { return 1.0F; }
};

// TileFinish over the sums of both terms, which the tile has scaled each by its own.
template <Epilogue E>
struct PairFinish {
    TileFinish<E, ScaledRows> tile;

    template <class S>
    static constexpr int kSharedBytes =
        TileFinish<E, ScaledRows>::template kSharedBytes<TokensOfTerms<S>>;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int rows, int) const {
        float sum[S::kMmaTokens / 2][S::kMmaRows][4];
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                // __fadd_rn: a contraction with the scales' products would differ by element.
                sum[mt / 2][mr][mt % 2 * 2]     = __fadd_rn(acc[mt][mr][0], acc[mt][mr][2]);
                sum[mt / 2][mr][mt % 2 * 2 + 1] = __fadd_rn(acc[mt][mr][1], acc[mt][mr][3]);
            }
        }
        tile.template finish_tile<TokensOfTerms<S>, Full>(output, scratch, sum, row_begin,
                                                          token_begin / 2, rows, tile.a.tokens);
    }
};

template <class S, Epilogue E, class Scale>
void launch_tile(const GemmArgs& a, const Fp8A8Workspace& x, cudaStream_t stream) {
    constexpr bool kPair = E == Epilogue::SwiGlu;
    using Finish         = PairFinish<E>;
    using Rows           = std::conditional_t<kPair, CallPairs<S>, PaddedRows>;
    const Fp8A8Operands<Scale> p{.x        = x.codes,
                                 .x_scales = x.scales,
                                 .codes    = a.codes + static_cast<std::int64_t>(a.row_begin) * a.k,
                                 .scales   = reinterpret_cast<const Scale*>(a.scales) + a.row_begin,
                                 .rows     = kPair ? 2 * a.rows
                                                   : div_up(a.rows, S::kBlockRows) * S::kBlockRows,
                                 .k        = a.k,
                                 .tokens   = fp8_pair_rows(a.tokens)};
    Rows rows{};
    if constexpr (kPair)
        rows = {a.up_offset, a.up_offset + a.rows};
    else
        rows = {a.rows};
    // A described launch (route_resources) names the matrix kernel, not the quantizer.
    if (KernelResources* described = kernel_describe_target()) {
        const auto describe = [&](auto kernel, int bytes) {
            cudaFuncAttributes attributes{};
            CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
            const int grid = p.rows / S::kBlockRows * div_up(p.tokens, S::kBlockTokens);
            describe_kernel(*described, attributes, dim3(grid), S::kThreads, bytes, false);
        };
        const auto pick = [&]<bool Full>() {
            describe(fp8_a8_tma_mma_kernel<S, Full, TileFinishOutput, Finish, false, Rows, Scale>,
                     fp8_tma_scratch_bytes<S, Finish> + S::kBarrierBytes);
        };
        if (p.tokens % S::kBlockTokens == 0)
            pick.template operator()<true>();
        else
            pick.template operator()<false>();
        return;
    }
    launch_fp8_a8_tma_mma_native<S>(p, TileFinishOutput{}, Finish{{a, {}}}, stream, nullptr, rows);
}

} // namespace

void launch_fp8_row_pairs(int schedule, Epilogue epilogue, const GemmArgs& a, bool f32_scales,
                          WorkspaceArena* workspace, cudaStream_t stream) {
    const auto tile = [&](const Fp8A8Workspace& x) {
        const auto scaled = [&]<class Tile, class Scale>() {
            switch (epilogue) {
            case Epilogue::Store:
                return launch_tile<Tile, Epilogue::Store, Scale>(a, x, stream);
            case Epilogue::AddResidual:
                return launch_tile<Tile, Epilogue::AddResidual, Scale>(a, x, stream);
            case Epilogue::SwiGlu:
                return launch_tile<Tile, Epilogue::SwiGlu, Scale>(a, x, stream);
            }
            throw std::invalid_argument("FP8 tile of two terms: unknown epilogue");
        };
        const auto launch = [&]<class Tile>() {
            static_assert(Tile::kBlockK == kFp8BlockK);
            if (f32_scales) return scaled.template operator()<Tile, float>();
            scaled.template operator()<Tile, __nv_bfloat16>();
        };
        // The tiles of kFp8BlockSchedules, by rows of both terms.
        switch (schedule - kFp8PairSchedules) {
        case 0:
            return launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>>();
        case 1:
            return launch.template operator()<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>>();
        case 2:
            return launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>>();
        default:
            throw std::invalid_argument("FP8 tile of two terms: unknown schedule");
        }
    };
    if (kernel_describe_target() != nullptr) return tile({});
    if (workspace == nullptr) throw std::invalid_argument("FP8 tile of two terms: no workspace");
    auto scope     = workspace->scope();
    const int rows = fp8_pair_rows(a.tokens);
    const auto x   = allocate_fp8_a8_workspace(*workspace, rows, a.k);
    const auto quantize =
        a.k <= kHeldParts * kThreads * 4 ? quantize_kernel<true> : quantize_kernel<false>;
    quantize<<<static_cast<unsigned>(rows / 2), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens, x.codes, x.scales);
    CUDA_CHECK(cudaGetLastError());
    note_fp8_block_a8_call();
    tile(x);
}

} // namespace ninferno::ops::detail::generic
