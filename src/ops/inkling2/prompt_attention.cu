// inkling2_attention over a prompt's columns, on the tensor cores (include/ninferno/ops/inkling2.h
// has the mathematics).
//
//   * A CTA has 128 rows of one key head, or 64: the (token, query head) pairs in order, the heads
//     of a token side by side, 16 rows a warp. It walks the keys its rows see in tiles of 64, each
//     loaded once for all of them: what bounds a wide prompt is the bytes that the SMs take from
//     L2. The queries stay in registers.
//   * q . k and the values' MMA in FP16, which the tensor cores sum at twice the rate of FP32: the
//     rows of the cache turn from BF16 to FP16 where they land (exact from 2^-14 to FP16's
//     largest), a sum runs over half a head or one tile of keys, and FP32 adds those up.
//   * r . B by distance: a row's distances to the keys of a tile are neighbours, so a warp
//     multiplies its rows by a strip of B and each score takes its own from the strip. These sums,
//     which no square root divides, are of FP32.
//   * The softmax runs along: the sink is the state it starts from, a value of zero at the sink's
//     logit. The probabilities are rounded to FP16 for the values' MMA.
#include "ops/inkling2/prompt_attention.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/arch_limits.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

#include <cmath>

namespace ninferno::ops::detail {
namespace {

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8, bool DeepFirst = false>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.z;
    const int first = (DeepFirst ? gridDim.y - 1 - blockIdx.y : blockIdx.y) * kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    // The queries, 16 rows a warp.
    const auto query = [&](int j) { return j < rows ? p.q + head_row(j) * kDim : nullptr; };
    load_rows<Warps>(tile.k[0], p.q, query);
    if constexpr (kRows > kKeys) {
        load_rows<Warps>(tile.k[1], p.q, [&](int j) { return query(kKeys + j); });
    }
    cp_commit();
    cp_wait<0>();
    to_f16<Warps>(tile.k[0]);
    if constexpr (kRows > kKeys) { to_f16<Warps>(tile.k[1]); }
    __syncthreads();
    // Keep the four-warp tile's addresses and key tests as in its single-buffer loop.
    const auto& query_rows =
        Ring ? tile.k[warp / (kKeys / 16)] : (warp < kKeys / 16 ? tile.k[0] : tile.v[0]);
    unsigned q[kDim / 16][4];
#pragma unroll
    for (int s = 0; s < kDim / 16; ++s) {
        ldmatrix_x4(
            q[s][0], q[s][1], q[s][2], q[s][3],
            fragment(query_rows, warp % (kKeys / 16) * 16 + (lane & 15), s * 16 + (lane >> 4) * 8));
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

} // namespace

bool inkling2_prompt_takes(std::int32_t head_dim, std::int32_t relative_dim, std::int32_t tokens) {
    // Volta computes these MMAs without tensor cores (ops/common/mma.cuh).
    return tokens >= kInkling2PromptTokens && head_dim == kDim && relative_dim == kRel &&
           device_class().compute_capability() >= 75 && !invariant_routes_active();
}

void inkling2_prompt_attention(const Inkling2PromptArgs& args, std::int32_t batch,
                               cudaStream_t stream) {
    const auto run = [&]<int G, int Warps, bool Ring = Warps == 8, bool DeepFirst = false>() {
        constexpr auto kernel = inkling2_prompt_kernel<G, Warps, Ring, DeepFirst>;
        static ::ninferno::PerDevice<bool> raised;
        ::ninferno::allow_dynamic_smem(raised, kernel, sizeof(PromptTile<G, Warps, Ring>));
        const dim3 grid(args.kv_heads, (args.tokens * G + Warps * 16 - 1) / (Warps * 16), batch);
        kernel<<<grid, 32 * Warps, sizeof(PromptTile<G, Warps, Ring>), stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    };
    // A CTA reads every key and value its rows see, so 128 rows a CTA read them half as often. A
    // launch that leaves SMs empty with those takes 64.
    const auto launch = [&]<int G>() {
        const int wide = args.kv_heads * ((args.tokens * G + 127) / 128) * batch;
        if constexpr (sizeof(PromptTile<G, 8>) <= kMaxSharedBytesPerBlock) {
            // On a single full prompt the last query tiles walk the most keys.
            // Issue them first to leave shorter work on the final wave. A sliding
            // window caps this imbalance and multiple requests start new walks.
            if constexpr (G == 3) {
                if (batch == 1 && !args.window && wide > device_class().sms)
                    return run.template operator()<G, 8, true, true>();
            }
            if (wide >= device_class().sms) { return run.template operator()<G, 8>(); }
        }
        // The extra planes allow only one CTA per SM on most cards.
        // Do not pay for them when the narrow grid needs more.
        if constexpr (G == 3 && sizeof(PromptTile<G, 4, true>) <= kMaxSharedBytesPerBlock) {
            const auto narrow = static_cast<std::int64_t>(args.kv_heads) *
                                ((static_cast<std::int64_t>(args.tokens) * G + 63) / 64) * batch;
            if (narrow <= device_class().sms) return run.template operator()<G, 4, true>();
        }
        run.template operator()<G, 4>();
    };
    // With exactly two pages of new queries, widening the CTA
    // removes a second wave of reads if the narrow grid exceeds
    // one CTA per SM. Count the actual tail, including an odd tile.
    if constexpr (sizeof(PromptTile<3, 8>) <= kMaxSharedBytesPerBlock) {
        if (args.q_heads / args.kv_heads == 3 && args.tokens > kKeys && args.tokens <= 2 * kKeys) {
            const auto narrow =
                static_cast<std::int64_t>(args.kv_heads) * ((args.tokens * 3 + 63) / 64) * batch;
            if (narrow > device_class().sms) return run.template operator()<3, 8>();
        }
    }
    switch (args.q_heads / args.kv_heads) {
    case 1:
        return launch.template operator()<1>();
    case 2:
        return launch.template operator()<2>();
    case 3:
        return launch.template operator()<3>();
    default:
        return launch.template operator()<4>();
    }
}

} // namespace ninferno::ops::detail
