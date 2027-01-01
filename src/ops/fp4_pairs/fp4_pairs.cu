// The wide tile's prompt calls of an NVFP4 weight where the chip has the four-bit products (sm_120a):
// an activation of 16 or 8 bits is given as two NVFP4 rows (nvfp4_a4_terms.cuh, decision 455).
//
// The tile is generic_w4a4.cu's with half the tokens: eight tokens' first rows and then their
// second ones are the sixteen rows of one product, so a thread holds both sums of a token and its
// epilogue adds them. An output is one sum over K in order at either depth of the tile, so a
// token's bytes do not depend on the call's width.
//
// Apart from generic/: no fit of the route ranking has timed it (relative_fit_inputs.txt).

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_w4a4.cuh"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/generic_wide.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_terms.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::generic {
namespace {

constexpr int kThreads = 256; // of the quantizer's CTA, one a token
constexpr int kTogether = 8;  // tokens whose first rows lie together, before their second ones

__host__ __device__ constexpr int first_row(int token) { return token / kTogether * (2 * kTogether) + token % kTogether; }

__host__ __device__ constexpr int pair_rows(int tokens) { return div_up(tokens, kTogether) * (2 * kTogether); }

struct Planes {
    std::uint8_t* codes;
    std::uint8_t* scales;
    float* factors; // what takes a token's sums back to its units
};

// The tile reads whole tiles of scales: those past the call's tokens and past K are zeros, and with
// them the products of what the codes' plane holds there.
template <Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(kThreads) void quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                            int ldx, int k, int tokens,
                                                            Planes to) {
    __shared__ float part[kThreads / 32];
    const int token = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int groups = token < tokens ? k / 16 : 0;
    const int row    = first_row(token);
    const auto load  = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + static_cast<std::int64_t>(token) * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#pragma unroll 1
    for (int g = tid; g < groups; g += kThreads) {
        load(g, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
    most = warp_max(most);
    if ((tid & 31) == 0) { part[tid >> 5] = most; }
    __syncthreads();
    most                         = warp_max((tid & 31) < kThreads / 32 ? part[tid & 31] : 0.0F);
    const auto [factor, inverse] = nvfp4_term_factor(most);
    const int written            = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
#pragma unroll 1
    for (int g = tid; g < written; g += kThreads) {
        Nvfp4QuantizedK16 terms[kNvfp4Terms]{};
        if (g < groups) {
            load(g, v);
#pragma unroll
            for (int p = 0; p < 8; ++p) { v[p] = {v[p].x * factor, v[p].y * factor}; }
            take_terms(v, terms);
        }
#pragma unroll
        for (int term = 0; term < kNvfp4Terms; ++term) {
            const int at = row + term * kTogether;
            if (g < groups) {
                store_vec(to.codes + static_cast<std::int64_t>(at) * (k / 2) + g * 8,
                          make_uint2(terms[term].codes_lo, terms[term].codes_hi));
            }
            to.scales[nvfp4_a4_scale_offset<Layout>(k, at, g)] = terms[term].scale;
        }
    }
    if (tid == 0 && token < tokens) { to.factors[token] = inverse; }
}

// The tile's tokens where its rows are two of each.
template <class S>
struct TokensOfPairs : S {
    static_assert(S::kMmaTokens % 2 == 0);
    static constexpr int kBlockTokens = S::kBlockTokens / 2;
    static constexpr int kWarpTokens  = S::kWarpTokens / 2;
    static constexpr int kMmaTokens   = S::kMmaTokens / 2;
};

// W4a4TileFinish over the sums of both rows, in the token's units.
template <Epilogue E>
struct PairFinish {
    W4a4TileFinish<E> tile;
    const float* factors;

    template <class S>
    static constexpr int kSharedBytes = W4a4TileFinish<E>::template kSharedBytes<TokensOfPairs<S>>;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int rows, int) const {
        const int thread = static_cast<int>(threadIdx.x) - S::kProducerThreads;
        const int first  = token_begin / 2 + (thread >> 5) / S::kWarpsRows * (S::kWarpTokens / 2) +
                          ((thread & 31) >> 2);
        float sum[S::kMmaTokens / 2][S::kMmaRows][4];
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token    = first + mt * kTogether;
            const float factor = token < tile.a.tokens ? factors[token] : 0.0F;
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                // __fadd_rn: a contraction with what follows would differ by element.
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    sum[mt / 2][mr][mt % 2 * 2 + i] =
                        __fmul_rn(__fadd_rn(acc[mt][mr][i], acc[mt][mr][2 + i]), factor);
                }
            }
        }
        tile.template finish_tile<TokensOfPairs<S>, Full>(output, scratch, sum, row_begin,
                                                          token_begin / 2, rows, tile.a.tokens);
    }
};

template <class S, Epilogue E>
void launch_tile(const GemmArgs& a, WorkspaceArena* workspace, cudaStream_t stream) {
    using Rows =
        std::conditional_t<E == Epilogue::SwiGlu, SwiGluTokenMajorMmaRows<S>, Nvfp4IdentityRows>;
    using Tile     = Nvfp4A4TmaTile<S, TileFinishOutput, PairFinish<E>, Rows>;
    const int rows = pair_rows(a.tokens);
    // A described launch (route_resources) names the matrix kernel, not the quantizer.
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, Tile::kKernel));
        describe_kernel(*described, attributes, Tile::grid(a.rows, rows), S::kThreads,
                        Tile::kSharedBytes, false);
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("FP4 tile of two rows: no workspace");
    // Less than the wide tile's own planes of the call, which the plans hold (wide_workspace_bytes):
    // 5/8 K bytes a token of a whole tile of 128 against 2 K a token of a whole unit of 32.
    auto scope        = workspace->scope();
    const auto planes = allocate_nvfp4_a4_workspace(*workspace, rows, a.k);
    const Planes x{planes.codes, planes.scales,
                   static_cast<float*>(workspace->alloc_bytes(a.tokens * sizeof(float), 256).data)};
    quantize_kernel<S::kScaleLayout>
        <<<static_cast<unsigned>(nvfp4_a4_padded_tokens(rows, S::kScaleLayout) / 2), kThreads, 0,
           stream>>>(static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens, x);
    CUDA_CHECK(cudaGetLastError());
    const Nvfp4A4RowSpan span{a.row_begin, a.rows, E == Epilogue::SwiGlu ? a.up_offset : 0};
    Tile::launch({.x            = x.codes,
                  .x_scales     = x.scales,
                  .codes        = a.codes,
                  .scales       = a.scales,
                  .rows         = span.first + span.up_offset + span.count,
                  .k            = a.k,
                  .tokens       = rows,
                  .alpha        = 1.0F, // the epilogue scales: a row has its own divisor
                  .scale_layout = S::kScaleLayout},
                 span, {}, {{a, {1.0F}}, x.factors}, stream);
}

} // namespace

void launch_fp4_pairs(Epilogue epilogue, const GemmArgs& a, WorkspaceArena* workspace,
                      cudaStream_t stream) {
    const auto launch = [&]<class S>() {
        switch (epilogue) {
        case Epilogue::Store: return launch_tile<S, Epilogue::Store>(a, workspace, stream);
        case Epilogue::AddResidual:
            return launch_tile<S, Epilogue::AddResidual>(a, workspace, stream);
        case Epilogue::SwiGlu: return launch_tile<S, Epilogue::SwiGlu>(a, workspace, stream);
        }
        throw std::invalid_argument("FP4 tile of two rows: unknown epilogue");
    };
    const Problem p{QType::NVFP4, LinearPolicy::AllowA4, a.rows, a.k, epilogue};
    if (heuristic_w4a4(p, pair_rows(a.tokens)) == 0)
        return launch.template operator()<Nvfp4A4TmaMmaSchedule<128, 4, 1>>();
    launch.template operator()<Nvfp4A4TmaMmaSchedule<256, 3, 1>>();
}

} // namespace ninferno::ops::detail::generic
