#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_gemm.h"
namespace ninferno::ops {
bool on=true;
bool prefill_routes_active() noexcept{return on;}
}
namespace ninferno::ops::detail::generic {
// The activation quantization of one 32-value block, shared by the W4A8 quantizer and the register
// int8 decode kernel so both make the same codes: rint(x*127/amax) clamped to +-127, scale
// amax/127 (0 for an all-zero block) and the codes' integer sum. `words` receives the codes four
// per word, in value order.
__device__ __forceinline__ void w4a8_quantize_block(const float (&v)[32], unsigned (&words)[8],
                                                    float& scale, int& qsum) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
    qsum            = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = max(-127, min(127, __float2int_rn(v[4 * i + j] * inv)));
            w |= (static_cast<unsigned>(q) & 0xffU) << (8 * j);
            qsum += q;
        }
        words[i] = w;
    }
    scale = amax / 127.0F;
}

// The 32 BF16 values at `src` (16-byte aligned) as floats.
__device__ __forceinline__ void w4a8_load_block(const __nv_bfloat16* src, float (&v)[32]) {
    const auto* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w       = p[i];
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
        }
    }
}

// Activation quantization: one thread per (token, 32-value block): int8 codes rint(x*127/amax),
// scale amax/127 (0 for an all-zero block), and the sum of the quantized block (scale times the
// codes' integer sum): the min term m*sum then completes sum_i (d*q_i + m)*x_q_i exactly, so the
// activation error enters as sum_i w_i*(x_q_i - x_i) whatever the min (as ggml's Q8_1 sum).
// Rows of `ld` values (ld >= k, whole blocks): the blocks past k are zero codes, scale and sum.
// `group` > 1 lays each row's blocks group-major for R8 (codec_traits.h r8_group_blocks, #1248):
// block b at (b % group) * (blocks / group) + b / group, its codes, scale and sum alike.
// The block and the CTA are the kernel's own constants below, which its indexing, its launch
// bounds, its launch and the cost model's counts (the asserts after it) all read.
constexpr int kW4a8QuantBlock   = 32;  // values a thread quantizes (w4a8_load_block's block)
constexpr int kW4a8QuantThreads = 256; // threads a CTA
using W4a8QuantCodes            = unsigned[kW4a8QuantBlock / 4]; // a block's int8 codes, packed

__global__ __launch_bounds__(kW4a8QuantThreads) void w4a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int tokens, int group,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ sums) {
    const int blocks = ld / kW4a8QuantBlock;
    const std::int64_t task =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (task >= static_cast<std::int64_t>(tokens) * blocks) return;
    const int token = static_cast<int>(task / blocks);
    const int block = static_cast<int>(task - static_cast<std::int64_t>(token) * blocks);
    W4a8QuantCodes words = {};
    float scale       = 0.0F;
    int qsum          = 0;
    if (block * kW4a8QuantBlock < k) {
        float v[kW4a8QuantBlock];
        w4a8_load_block(x + static_cast<std::int64_t>(token) * ldx + block * kW4a8QuantBlock, v);
        w4a8_quantize_block(v, words, scale, qsum);
    }
    const int at = group > 1 ? (block % group) * (blocks / group) + block / group : block;
    auto* dst    = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(token) * ld +
                                            at * kW4a8QuantBlock);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
    const std::int64_t slot = static_cast<std::int64_t>(token) * blocks + at;
    scales[slot]            = scale;
    sums[slot]              = scale * static_cast<float>(qsum);
}

// Four adjacent lanes share a 32-value block. A complete four-lane
// group takes each branch together, including the final partial CTA.
// The 8-byte packet from each lane occupies its part of the same
// 32-byte slot. Only the leader stores the common scale and sum.
template <int Threads>
__global__ __launch_bounds__(Threads) void w4a8_quads(const __nv_bfloat16* __restrict__ x, int ldx,
                                                      int k, int ld, int tokens, int group,
                                                      std::int8_t* __restrict__ codes,
                                                      float* __restrict__ scales,
                                                      float* __restrict__ sums) {
    constexpr int width = 4;
    const int blocks    = ld / kW4a8QuantBlock;
    const int lane      = threadIdx.x & (width - 1);
    const auto task =
        static_cast<std::int64_t>(blockIdx.x) * (Threads / width) + (threadIdx.x >> 2);
    const unsigned mask = 0xfU << (threadIdx.x & 28);
    if (task >= static_cast<std::int64_t>(tokens) * blocks) return;
    auto slot = task;
    auto pos  = task * kW4a8QuantBlock + lane * 8;
    bool pad  = false;
    if (ldx != ld || k != ld || group > 1) {
        const int token = static_cast<int>(task / blocks);
        const int block = static_cast<int>(task - static_cast<std::int64_t>(token) * blocks);
        pos += static_cast<std::int64_t>(token) * (ldx - ld);
        pad = block * kW4a8QuantBlock >= k;
        if (group > 1) slot += (block % group) * (blocks / group) + block / group - block;
    }
    float scale = 0.f;
    int sum     = 0;
    uint2 out   = make_uint2(0, 0);
    if (!pad) {
        const auto v          = *reinterpret_cast<const uint4*>(x + pos);
        const float2 pairs[4] = {bf16x2_bits_to_float2(v.x), bf16x2_bits_to_float2(v.y),
                                 bf16x2_bits_to_float2(v.z), bf16x2_bits_to_float2(v.w)};
        float m               = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fmaxf(fabsf(pairs[j].x), fabsf(pairs[j].y)));
        m                 = warp_max<width>(m, mask);
        scale             = m / 127.f;
        const float inv   = m > 0.0F ? 127.f / m : 0.f;
        unsigned words[2] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int a = max(-127, min(127, __float2int_rn(pairs[j].x * inv)));
            const int b = max(-127, min(127, __float2int_rn(pairs[j].y * inv)));
            words[j / 2] |= (__byte_perm(a, b, 0x4440) & 0xffffU) << (16 * (j & 1));
        }
        out = make_uint2(words[0], words[1]);
        sum = __dp4a(static_cast<int>(out.x), 0x01010101,
                     __dp4a(static_cast<int>(out.y), 0x01010101, 0));
#pragma unroll
        for (int j = 2; j > 0; j >>= 1) sum += __shfl_xor_sync(mask, sum, j, width);
    }
    reinterpret_cast<uint2*>(codes + slot * kW4a8QuantBlock)[lane] = out;
    if (lane == 0) {
        scales[slot] = scale;
        sums[slot]   = scale * static_cast<float>(sum);
    }
}

constexpr bool share_w4a8_block(std::int64_t tasks, int sms, bool prefill) {
    // Use the short grid once it spans multiple stock CTAs and as long
    // as all split CTAs fit into one wave at one CTA per SM.
    return prefill && tasks > kW4a8QuantThreads &&
           tasks <= static_cast<std::int64_t>(sms) * (kW4a8QuantThreads / 4);
}

static_assert(!share_w4a8_block(256, 5, true) && share_w4a8_block(257, 5, true));
static_assert(share_w4a8_block(320, 5, true) && !share_w4a8_block(321, 5, true));
static_assert(!share_w4a8_block(320, 5, false));

void launch_w4a8_quantize(const GemmArgs& args, std::int8_t* codes, float* scales, float* sums,
                          cudaStream_t stream, int ld, int group) {
    if (ld <= 0) ld = args.k;
    if (group > 1 && (ld / kW4a8QuantBlock) % group != 0) {
        throw std::invalid_argument("W4A8 quantizer: a group-major row needs whole groups");
    }
    // R8 reads a group-major row over K / 32 blocks: a padded row (ld > K) would be permuted over
    // other blocks than it reads.
    if (group > 1 && ld != args.k) {
        throw std::invalid_argument("W4A8 quantizer: a group-major row is not padded (ld == K)");
    }
    const std::int64_t tasks = static_cast<std::int64_t>(args.tokens) * (ld / kW4a8QuantBlock);
    if (tasks > 0) {
        const bool share = share_w4a8_block(tasks, device_class().sms, prefill_routes_active());
        const auto pack  = share ? w4a8_quads<kW4a8QuantThreads> : w4a8_quantize_kernel;
        const int groups = share ? kW4a8QuantThreads / 4 : kW4a8QuantThreads;
        pack<<<static_cast<unsigned>((tasks + groups - 1) / groups), kW4a8QuantThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args.x), args.ldx, args.k, ld, args.tokens, group, codes,
            scales, sums);
        CUDA_CHECK(cudaGetLastError());
    }
}


}
