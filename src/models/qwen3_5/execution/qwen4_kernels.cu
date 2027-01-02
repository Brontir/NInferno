#include "models/qwen3_5/execution/qwen4.h"

#include "core/device.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/types.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ninferno::models::qwen3_5::execution {
namespace {
__global__ void prompt_windows(const __grid_constant__ Qwen4PromptBorders borders, int count,
                               int columns, const int* ids, int* context, int* slots) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) slots[i] = borders.rows[i].slot;
    if (i >= columns) return;
    int b = 0;
    while (b + 1 < count && i >= borders.rows[b].end) ++b;
    const auto row = borders.rows[b];
    const int n    = i - row.begin;
    auto* out      = context + std::size_t(i) * 3;
    out[0]         = ids[i];
    out[1]         = n ? ids[i - 1] : row.previous;
    out[2]         = n >= 2 ? ids[i - 2] : n ? row.previous : row.older;
}
} // namespace

void qwen4_prompt_windows(const Qwen4PromptBorders& borders, int count, int columns, const int* ids,
                          int* context, int* slots, cudaStream_t stream) {
    if (count < 1 || count > 8 || columns < count)
        throw std::invalid_argument("Qwen4: invalid prompt shape");
    prompt_windows<<<(columns + 255) / 256, 256, 0, stream>>>(borders, count, columns, ids, context,
                                                              slots);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// The aux row of a slot (bytes from its start): the token history (2 I32), then from byte 256 the
// tails' keys (layer l: 128 x 4 BF16 at 256 + 1024 l), then their positions (layer l: 3 I32 at
// 256 + 1024 L + 12 l), L the bound QSA layers.
constexpr std::size_t kAuxKeys  = 256;
constexpr std::size_t kTailKeyB = 128 * 4 * 2;

struct SyncArgs {
    float* plane;
    std::int64_t slot_stride; // floats
    std::int64_t aux_offset;  // floats
    const std::int32_t* slots;
    const std::int32_t* token_slots; // of the working token history
    const std::int32_t* rows;
    std::int32_t* tokens;
    std::byte* tails;
    std::size_t layer_bytes;
    std::size_t key_bytes; // a layer's keys block (aligned), then its [3, rows], then its [1, rows]
    std::size_t pos_bytes;
    int layer_begin; // synced layers [layer_begin, layer_end)
    int layer_end;
    int bound_layers;
    int axes;
    bool tokens_too;
};

template <bool Store, bool Split>
__device__ __forceinline__ void sync_layer(SyncArgs a, int b, int part, int step,
                                           float* saved = nullptr) {
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux = reinterpret_cast<std::byte*>(
        (saved ? saved : a.plane + std::int64_t(slot) * a.slot_stride) + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && (!Split || part == 0) && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * a.token_slots[b] + threadIdx.x];
        } else {
            a.tokens[2 * a.token_slots[b] + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin + (Split ? part : 0); l < a.layer_end; l += Split ? step : 1) {
        std::byte* layer = a.tails + std::size_t(l) * a.layer_bytes;
        auto* keys       = reinterpret_cast<std::uint32_t*>(layer + std::size_t(row) * kTailKeyB);
        auto* aux_keys   = reinterpret_cast<std::uint32_t*>(aux + kAuxKeys + kTailKeyB * l);
        for (int i = threadIdx.x; i < int(kTailKeyB / 4); i += blockDim.x) {
            if constexpr (Store) {
                aux_keys[i] = keys[i];
            } else {
                keys[i] = aux_keys[i];
            }
        }
        auto* pos3 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes) + 3 * row;
        auto* pos1 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes + a.pos_bytes) + row;
        if (threadIdx.x < 3) {
            std::int32_t* p = aux_pos + 3 * l + threadIdx.x;
            if constexpr (Store) {
                *p = a.axes == 3 ? pos3[threadIdx.x] : pos1[0];
            } else {
                pos3[threadIdx.x] = *p;
                if (threadIdx.x == 0) { pos1[0] = *p; }
            }
        }
    }
}

template <bool Store, bool Split>
__global__ void state_sync_kernel(SyncArgs a) {
    sync_layer<Store, Split>(a, blockIdx.x, blockIdx.y, gridDim.y);
}

// Each row reads the old slot, including its auxiliary history. The caller
// checked that no written slot is an input to any other row in this grid.
__global__ void bring_histories(SyncArgs a, Qwen4Sources sources, int stripes) {
    const int b    = blockIdx.y;
    const int dest = a.slots[b];
    const int src  = sources.from[b];
    if (src < 0 || dest < 0) return;
    auto* input = a.plane + src * a.slot_stride;
    if (blockIdx.x < stripes) {
        if (src == dest) return;
        auto* output = a.plane + dest * a.slot_stride;
        for (auto k = blockIdx.x * blockDim.x + threadIdx.x; k < a.slot_stride / 4;
             k += stripes * blockDim.x)
            reinterpret_cast<float4*>(output)[k] = reinterpret_cast<const float4*>(input)[k];
    } else {
        sync_layer<false, true>(a, b, blockIdx.x - stripes, gridDim.x - stripes, input);
    }
}

template <bool Rows>
__global__ void gdn_gating_kernel(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g, float* beta, int heads, int tokens) {
    int h, t, i;
    if constexpr (Rows) {
        h = threadIdx.x;
        t = blockIdx.x * blockDim.y + threadIdx.y;
        if (t >= tokens) { return; }
        i = t * heads + h;
    } else {
        i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= heads * tokens) { return; }
        h = i % heads;
        t = i / heads;
    }
    const float b        = __bfloat162float(ba[t * 2 * heads + h]);
    const float a        = __bfloat162float(ba[t * 2 * heads + heads + h]) + dt_bias[h];
    const float softplus = a > 20.0F ? a : log1pf(expf(a));
    g[i]                 = -expf(a_log[h]) * softplus;
    beta[i]              = 1.0F / (1.0F + expf(-b));
}

// One float4 per lane while 16 stripes per sequence would leave the device
// below two CTAs per SM. Keep the strided loop for larger grids and guard
// the conversion to dim3 (at most 65536 stripes of 1024 floats).
dim3 slot_grid(std::int64_t stride, std::int32_t sequences) {
    constexpr int stripes = 16;
    constexpr int words   = 256 * 4;
    if (stride > stripes * words && stride <= 65536 * words &&
        std::int64_t(stripes) * sequences < device_class().wave(2)) {
        return dim3(static_cast<unsigned>((stride + words - 1) / words), sequences);
    }
    return dim3(stripes, sequences);
}

// Head and token are independent launch coordinates.
__global__ void gdn_gating_strip(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                 float* g, float* beta, int heads, int tokens) {
    const int h       = threadIdx.x;
    const float scale = -expf(a_log[h]), bias = dt_bias[h];
    const int t = blockIdx.x * blockDim.y + threadIdx.y;
    if (t >= tokens) return;
    const auto i   = std::int64_t(t) * heads + h;
    const float b  = __bfloat162float(ba[i * 2 - h]);
    const float a  = __bfloat162float(ba[i * 2 - h + heads]) + bias;
    const float sp = a > 20.0F ? a : log1pf(expf(a));
    g[i]           = scale * sp;
    beta[i]        = 1.0F / (1.0F + expf(-b));
}

// `kept` (or null): row b's source slot goes there too.
__global__ void move_slots_kernel(const std::int32_t* source, const std::int32_t* destination,
                                  float* conv, std::int64_t conv_stride, std::int32_t* tokens,
                                  float* kept) {
    const int b      = blockIdx.y;
    const int s      = source[b];
    const int d      = destination[b];
    const bool moves = s != d;
    if (!moves && kept == nullptr) { return; }
    const auto* from = reinterpret_cast<const float4*>(conv + s * conv_stride);
    auto* to         = reinterpret_cast<float4*>(conv + d * conv_stride);
    auto* copy = kept == nullptr ? nullptr : reinterpret_cast<float4*>(kept + b * conv_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const float4 v = from[i];
        if (moves) { to[i] = v; }
        if (copy != nullptr) { copy[i] = v; }
    }
    if (moves && blockIdx.x == 0 && threadIdx.x < 2) {
        tokens[2 * d + threadIdx.x] = tokens[2 * s + threadIdx.x];
    }
}

__device__ __forceinline__ void copy_slot(const float* kept, float* conv, std::int64_t conv_stride,
                                          int stripes) {
    const auto* from = reinterpret_cast<const float4*>(kept);
    auto* to         = reinterpret_cast<float4*>(conv);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(stripes) * blockDim.x) {
        to[i] = from[i];
    }
}

__global__ void return_slots_kernel(const float* kept, const std::int32_t* destination, float* conv,
                                    std::int64_t conv_stride) {
    const int b      = blockIdx.y;
    copy_slot(kept + b * conv_stride, conv + destination[b] * conv_stride, conv_stride, gridDim.x);
}

// Both grids can source the immutable saved slot. Never read a destination
// while another CTA is still copying it. The row id masks publication
// only, since a skipped row still needs its whole slot restored.
__global__ void restore_parallel(SyncArgs a, float* kept, int stripes) {
    const int b = blockIdx.y;
    auto* saved = kept + std::int64_t(b) * a.slot_stride;
    if (blockIdx.x >= stripes) {
        sync_layer<false, true>(a, b, blockIdx.x - stripes, gridDim.x - stripes, saved);
        return;
    }
    copy_slot(saved, a.plane + a.slots[b] * a.slot_stride, a.slot_stride, stripes);
}

__global__ void advance_tokens_kernel(const std::int32_t* tokens, int rows, int sequences,
                                      const std::int32_t* slots, std::int32_t* history) {
    const int b = threadIdx.x;
    if (b >= sequences) { return; }
    std::int32_t* h         = history + 2 * slots[b];
    const std::int32_t last = tokens[rows * b + rows - 1];
    const std::int32_t prev = rows >= 2 ? tokens[rows * b + rows - 2] : h[0];
    h[0]                    = last;
    h[1]                    = prev;
}

// Of FP32 values, or of FP16 ones (ops::kQwen4HcHalfUnit).
template <class Four>
__global__ void residual_bf16_kernel(const Four* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v;
        if constexpr (std::is_same_v<Four, float4>) {
            v = in[i];
        } else {
            constexpr float unit = ops::kQwen4HcHalfUnit;
            const uint2 two      = in[i];
            const float2 a       = __half22float2(*reinterpret_cast<const __half2*>(&two.x));
            const float2 b       = __half22float2(*reinterpret_cast<const __half2*>(&two.y));
            v                    = make_float4(a.x * unit, a.y * unit, b.x * unit, b.y * unit);
        }
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

// Four hidden rows and one shared embedding. On a thin grid, two
// independent CTAs each broadcast to two streams to shorten the
// embedding store tail. Both forms use the original 256-lane tree.
constexpr int kQwen4PackStreams = 4;

constexpr bool mtp_pack_pairs(int tokens, int sms) {
    return (kQwen4PackStreams + 2) * std::int64_t(tokens) <= sms;
}

template <int Rounds, bool Pairs = false>
__global__ void mtp_rows_kernel(const __nv_bfloat16* __restrict__ embedding,
                                const __nv_bfloat16* __restrict__ hidden,
                                const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                float eps, int width, __nv_bfloat16* __restrict__ out) {
    constexpr int S      = kQwen4PackStreams;
    constexpr int copies = Pairs ? 2 : 1;
    const int H          = Pairs ? Rounds * 256 : width;
    const bool emb       = Pairs ? blockIdx.x < 2 : blockIdx.x == 0;
    const int s    = emb ? (Pairs ? int(blockIdx.x) * (S / copies) : 0) : int(blockIdx.x) - copies;
    const auto row = int(blockIdx.y) * S + s;
    const auto src = emb ? std::int64_t(blockIdx.y) * H : row * H;
    const auto* gain = emb ? enorm : hnorm + s * H;
    float values[Rounds], gains[Rounds];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int c = threadIdx.x + 256 * j;
        if (c < H) {
            const auto idx = src + c;
            const float v  = __bfloat162float(emb ? embedding[idx] : hidden[idx]);
            gains[j]       = gain[c];
            values[j]      = v;
            sum += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ __align__(16) float red[8];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float inv;
    if constexpr (Pairs) {
        // Every warp reads the same eight sums of squares. The
        // original XOR-16 and XOR-8 partners are all positive zero.
        // Match XOR-4, XOR-2 and XOR-1 before the final rsqrt.
        const auto* partials = reinterpret_cast<const float4*>(red);
        const auto a = partials[0], b = partials[1];
        sum = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
        inv = rsqrtf(__fadd_rn(__fdiv_rn(sum, float(H)), eps));
    } else {
        if (warp == 0) {
            sum = lane < 8 ? red[lane] : 0.f;
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) red[0] = rsqrtf(sum / float(H) + eps);
        }
        __syncthreads();
        inv = red[0];
    }
    const auto base = row * 2 * H;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int c = threadIdx.x + 256 * j;
        if (c < H) {
            const auto v = __float2bfloat16_rn(values[j] * inv * gains[j]);
            if (emb) {
#pragma unroll
                for (int p = 0; p < S / copies; ++p) out[base + p * 2 * H + c] = v;
            } else
                out[base + H + c] = v;
        }
    }
}

// Adjacent scalar lanes share a BF16 packet and keep separate partial sums.
template <int Runs>
__global__ void mtp_channels_kernel(const __nv_bfloat16* embedding, const __nv_bfloat16* hidden,
                                    const float* enorm, const float* hnorm, float eps, int H, int S,
                                    __nv_bfloat16* out) {
    const bool emb         = blockIdx.x == 0;
    const int s            = emb ? 0 : int(blockIdx.x) - 1;
    const std::int64_t row = std::int64_t(blockIdx.y) * S + s;
    const auto* src        = reinterpret_cast<const __nv_bfloat162*>(
        emb ? embedding + std::int64_t(blockIdx.y) * H : hidden + row * H);
    const auto* gain = reinterpret_cast<const float2*>(emb ? enorm : hnorm + std::int64_t(s) * H);
    auto* dst        = reinterpret_cast<__nv_bfloat162*>(out + row * 2 * H);
    float2 v[Runs], g[Runs];
    float lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < Runs; ++j) {
        const int c = threadIdx.x + 128 * j;
        if (c < H / 2) {
            v[j] = __bfloat1622float2(src[c]);
            g[j] = gain[c];
            lo += v[j].x * v[j].x;
            hi += v[j].y * v[j].y;
        }
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        lo += __shfl_xor_sync(0xffffffffu, lo, d, 16);
        hi += __shfl_xor_sync(0xffffffffu, hi, d, 16);
    }
    // Each half warp represents one old warp. The final addition
    // pairs the old even and odd lanes at XOR distance one.
    __shared__ __align__(16) float red[8];
    if (threadIdx.x % 16 == 0) red[threadIdx.x / 16] = lo + hi;
    __syncthreads();
    const auto a    = reinterpret_cast<const float4*>(red)[0],
               b    = reinterpret_cast<const float4*>(red)[1];
    const float sum = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
    const float inv = rsqrtf(sum / float(H) + eps);
#pragma unroll
    for (int j = 0; j < Runs; ++j) {
        const int c = threadIdx.x + 128 * j;
        if (c < H / 2) {
            const auto o = __floats2bfloat162_rn(v[j].x * inv * g[j].x, v[j].y * inv * g[j].y);
            if (emb) {
#pragma unroll
                for (int p = 0; p < 4; ++p) dst[p * H + c] = o;
            } else
                dst[H / 2 + c] = o;
        }
    }
}

// One block a (column, stream): 2H outputs.
__global__ void mtp_pack_kernel(const __nv_bfloat16* embedding, const __nv_bfloat16* hidden,
                                const float* enorm, const float* hnorm, float eps, int H, int S,
                                __nv_bfloat16* out) {
    const int s            = blockIdx.x;
    const int t            = blockIdx.y;
    const __nv_bfloat16* e = embedding + std::size_t(t) * H;
    const __nv_bfloat16* h = hidden + (std::size_t(t) * S + s) * H;
    __nv_bfloat16* o       = out + (std::size_t(t) * S + s) * 2 * H;
    float se               = 0.0F;
    float sh               = 0.0F;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float ev = __bfloat162float(e[c]);
        const float hv = __bfloat162float(h[c]);
        se += ev * ev;
        sh += hv * hv;
    }
    __shared__ float red[2][32];
    for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor_sync(0xffffffffU, se, off);
        sh += __shfl_xor_sync(0xffffffffU, sh, off);
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        red[0][warp] = se;
        red[1][warp] = sh;
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = blockDim.x / 32;
        se              = lane < warps ? red[0][lane] : 0.0F;
        sh              = lane < warps ? red[1][lane] : 0.0F;
        for (int off = 16; off > 0; off >>= 1) {
            se += __shfl_xor_sync(0xffffffffU, se, off);
            sh += __shfl_xor_sync(0xffffffffU, sh, off);
        }
        if (lane == 0) {
            red[0][0] = rsqrtf(se / float(H) + eps);
            red[1][0] = rsqrtf(sh / float(H) + eps);
        }
    }
    __syncthreads();
    const float ie = red[0][0];
    const float ih = red[1][0];
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        o[c]     = __float2bfloat16_rn(__bfloat162float(e[c]) * ie * enorm[c]);
        o[H + c] = __float2bfloat16_rn(__bfloat162float(h[c]) * ih * hnorm[std::size_t(s) * H + c]);
    }
}

} // namespace

namespace {
__global__ void bridge_inputs(int position, int x, int y, int z, int slot, int* at, int* axes,
                              int* count, int* destination) {
    *at          = position;
    axes[0]      = x;
    axes[1]      = y;
    axes[2]      = z;
    *count       = 1;
    *destination = slot;
}
} // namespace

void qwen4_bridge_inputs(int position, const int* rope, int slot, int* at, int* axes, int* count,
                         int* destination, cudaStream_t stream) {
    bridge_inputs<<<1, 1, 0, stream>>>(position, rope[0], rope[1], rope[2], slot, at, axes, count,
                                       destination);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_mtp_pack(const Tensor& embedding, const Tensor& hidden, const Tensor& enorm,
                    const Tensor& hnorm, float eps, Tensor& out, cudaStream_t stream) {
    const int H = embedding.ne[0];
    const int T = static_cast<int>(embedding.numel() / H);
    const int S = static_cast<int>(hidden.numel() / (std::int64_t(H) * T));
    if (embedding.dtype != DType::BF16 || hidden.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        enorm.dtype != DType::FP32 || hnorm.dtype != DType::FP32 || enorm.numel() != H ||
        hnorm.numel() != std::int64_t(S) * H || out.numel() != std::int64_t(2) * H * S * T ||
        S < 1) {
        throw std::invalid_argument("qwen4_mtp_pack: shapes or dtypes mismatch");
    }
    const bool four = S == kQwen4PackStreams && T > 0 && T <= 65535 && !overlaps(out, embedding) &&
                      !overlaps(out, hidden) && !overlaps(out, enorm) && !overlaps(out, hnorm);
    const bool rows = four && (H == 2048 || H == 2560) && T <= 256;
    // Keep the existing two-copy split while six blocks per token fit in one wave.
    const bool pairs = rows && mtp_pack_pairs(T, device_class().sms);
    if (four && !pairs && H >= 1024 && H <= 4096 && H % 2 == 0 &&
        reinterpret_cast<std::uintptr_t>(embedding.data) % alignof(__nv_bfloat162) == 0 &&
        reinterpret_cast<std::uintptr_t>(hidden.data) % alignof(__nv_bfloat162) == 0 &&
        reinterpret_cast<std::uintptr_t>(out.data) % alignof(__nv_bfloat162) == 0 &&
        reinterpret_cast<std::uintptr_t>(enorm.data) % alignof(float2) == 0 &&
        reinterpret_cast<std::uintptr_t>(hnorm.data) % alignof(float2) == 0) {
        const auto kernel = H <= 2048   ? mtp_channels_kernel<8>
                            : H <= 2560 ? mtp_channels_kernel<10>
                            : H <= 3072 ? mtp_channels_kernel<12>
                                        : mtp_channels_kernel<16>;
        kernel<<<dim3(S + 1, T), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(embedding.data),
            static_cast<const __nv_bfloat16*>(hidden.data), static_cast<const float*>(enorm.data),
            static_cast<const float*>(hnorm.data), eps, H, S,
            static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (rows) {
        const auto kernel = pairs
                                ? (H == 2048 ? mtp_rows_kernel<8, true> : mtp_rows_kernel<10, true>)
                                : (H == 2048 ? mtp_rows_kernel<8> : mtp_rows_kernel<10>);
        kernel<<<dim3(S + (pairs ? 2 : 1), T), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(embedding.data),
            static_cast<const __nv_bfloat16*>(hidden.data), static_cast<const float*>(enorm.data),
            static_cast<const float*>(hnorm.data), eps, H, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    mtp_pack_kernel<<<dim3(S, T), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data),
        static_cast<const __nv_bfloat16*>(hidden.data), static_cast<const float*>(enorm.data),
        static_cast<const float*>(hnorm.data), eps, H, S, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_residual_to_bf16(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    const bool half = residual.dtype == DType::FP16;
    if ((residual.dtype != DType::FP32 && !half) || out.dtype != DType::BF16 ||
        residual.numel() != out.numel() || residual.numel() % 4 != 0 || !residual.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("qwen4_residual_to_bf16: shapes or dtypes mismatch");
    }
    const std::int64_t quads = residual.numel() / 4;
    const int blocks         = static_cast<int>(std::min<std::int64_t>((quads + 255) / 256, 1024));
    const auto run           = [&]<class Four>() {
        residual_bf16_kernel<Four><<<blocks, 256, 0, stream>>>(
            static_cast<const Four*>(residual.data), static_cast<__nv_bfloat162*>(out.data), quads);
    };
    half ? run.template operator()<uint2>() : run.template operator()<float4>();
    CUDA_CHECK(cudaGetLastError());
}

bool qwen4_qsa_available() noexcept { return true; }

namespace {
struct Qwen4TailGrid {
    Qwen4TailPrompt prompts[8];
    const std::int32_t* ranks;
    const std::int32_t* positions;
    const __nv_bfloat16* keys;
    int columns;
    int bound_layers;
    std::int32_t* tokens;
    std::byte* tails;
    std::size_t layer_bytes;
    std::size_t pos_offset;
};

// A block owns one layer of a single prompt. Each lane keeps its
// fraction of a working pool member across the capture boundaries.
template <class Word>
__global__ void publish_tail_kernel(const __grid_constant__ Qwen4TailGrid a) {
    const auto& prompt = a.prompts[blockIdx.y];
    const int tid = threadIdx.x, layer = blockIdx.x, row = *prompt.row;
    constexpr int width = 128 * 2 / sizeof(Word);
    const int rank = tid / width, lane = tid % width;
    auto* store           = a.tails + std::size_t(layer) * a.layer_bytes;
    auto* dest            = reinterpret_cast<Word*>(store) + std::size_t(row) * 4 * width;
    auto* stored_position = reinterpret_cast<std::int32_t*>(store + a.pos_offset) + row;
    const auto* keys =
        reinterpret_cast<const Word*>(a.keys) + std::size_t(layer) * a.columns * width;
    Word key     = dest[tid];
    int position = tid == 0 ? *stored_position : 0;
    int begin    = prompt.begin;
    for (int i = 0; i < 3; i++) {
        const auto& cut = prompt.cuts[i];
        if (!cut.aux) break;
        const int first  = a.ranks[begin];
        const int next   = first + (cut.end - begin);
        const int head   = (next - 1) & ~3;
        const int member = head + rank;
        if (member >= first && member < next)
            key = keys[std::size_t(begin + (member - first)) * width + lane];
        if (tid == 0 && head >= first) position = a.positions[begin + (head - first)];
        auto* image = reinterpret_cast<std::byte*>(cut.aux);
        auto* out   = reinterpret_cast<Word*>(image + kAuxKeys + kTailKeyB * layer);
        out[tid]    = key;
        if (!tid) {
            auto* positions =
                reinterpret_cast<int*>(image + kAuxKeys + kTailKeyB * a.bound_layers) + 3 * layer;
            positions[0] = positions[1] = positions[2] = position;
        }
        if (!layer && tid < 2) {
            reinterpret_cast<int*>(image)[tid] = cut.tokens[tid];
            if (i == 2 || !prompt.cuts[i + 1].aux)
                a.tokens[2 * prompt.home + tid] = cut.tokens[tid];
        }
        begin = cut.end;
    }
    dest[tid] = key;
    if (!tid) *stored_position = position;
}
} // namespace

bool qwen4_publish_prompt_tails(Qwen4RuntimeState& state, const Tensor& keys, const Tensor& ranks,
                                const Tensor& positions, std::span<const Qwen4TailPrompt> prompts,
                                cudaStream_t stream) {
    const int n = keys.ne[1], layers = state.trunk_layers;
    if (prompts.empty() || prompts.size() > 8 || !state.tail_storage.p ||
        !state.token_history.data || !keys.data || !ranks.data || !positions.data ||
        keys.dtype != DType::BF16 || keys.ne[0] != 128 || keys.ne[2] != layers || keys.ne[3] != 1 ||
        n < 1 || layers < 1 || layers > 16 || ranks.dtype != DType::I32 ||
        positions.dtype != DType::I32 || ranks.numel() != n || positions.numel() != n ||
        !keys.is_contiguous() || !ranks.is_contiguous() || !positions.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(keys.data) % 8 != 0)
        return false;
    Qwen4TailGrid grid{};
    int i = 0, at = 0;
    for (const auto& p : prompts) {
        if (!p.row || p.begin != at || !p.cuts[0].aux || p.home < 0 ||
            p.home >= state.token_history.ne[1])
            return false;
        for (const auto& cut : p.cuts) {
            if (!cut.aux) break;
            if (cut.end <= at || cut.end > n || reinterpret_cast<std::uintptr_t>(cut.aux) % 8 != 0)
                return false;
            at = cut.end;
        }
        grid.prompts[i++] = p;
    }
    if (at != n) return false;
    grid.ranks        = static_cast<const int*>(ranks.data);
    grid.positions    = static_cast<const int*>(positions.data);
    grid.keys         = static_cast<const __nv_bfloat16*>(keys.data);
    grid.columns      = n;
    grid.bound_layers = static_cast<int>(state.tail_keys.size());
    grid.tokens       = static_cast<int*>(state.token_history.data);
    grid.tails        = static_cast<std::byte*>(state.tail_storage.p);
    grid.layer_bytes  = state.tail_layer_bytes;
    grid.pos_offset   = static_cast<std::byte*>(state.tail_positions1.front().data) - grid.tails;
    publish_tail_kernel<uint2><<<dim3(layers, i), 128, 0, stream>>>(grid);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

Tensor qwen4_round_index_keys(const Qwen4RuntimeState& state, std::int32_t columns,
                              std::int32_t layers) {
    const Tensor& keys = state.round_index_keys;
    if (keys.data == nullptr ||
        std::int64_t(columns) * layers > std::int64_t(keys.ne[1]) * keys.ne[2]) {
        throw std::logic_error("Qwen4 verify round exceeds its kept QSA keys");
    }
    return Tensor(keys.data, DType::BF16, {keys.ne[0], columns, layers});
}

namespace {

__global__ void prepare_backend(const __grid_constant__ Qwen4Shift shift, int rows, int tokens,
                                const int* ids, const int* sampled, int* shifted, int* backend) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) backend[i] = shift.ends[i].backend;
    if (i >= tokens) return;
    for (int j = 0; j < rows; ++j) {
        const auto e = shift.ends[j];
        if (e.last == i) {
            shifted[i] = e.sample < 0 ? e.next : sampled[e.sample];
            return;
        }
    }
    shifted[i] = ids[i + 1];
}

} // namespace

void qwen4_prepare_backend(const Qwen4Shift& shift, int rows, int tokens, const int* ids,
                           const int* sampled, int* shifted, int* backend, cudaStream_t stream) {
    if (rows < 1 || rows > 8 || tokens < rows || shift.ends[rows - 1].last != tokens - 1) {
        throw std::invalid_argument("Qwen4 MTP prompt boundaries");
    }
    prepare_backend<<<(static_cast<unsigned>(tokens) + 255) / 256, 256, 0, stream>>>(
        shift, rows, tokens, ids, sampled, shifted, backend);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_bind_state(Qwen4RuntimeState& state, const Tensor& plane, std::int32_t conv_rows,
                      std::int32_t trunk_layers, std::int32_t mtp_layers, std::int32_t table_rows) {
    const Tensor& conv_history    = plane;
    const std::int32_t qsa_layers = trunk_layers + mtp_layers;
    if (plane.data == state.conv_history.data && state.storage.p != nullptr &&
        plane.ne[0] == state.conv_history.ne[0] && plane.ne[1] == state.conv_history.ne[1] &&
        plane.ne[2] == state.conv_history.ne[2] && conv_rows == state.conv_rows &&
        trunk_layers == state.trunk_layers &&
        qsa_layers == static_cast<std::int32_t>(state.tail_keys.size()) &&
        table_rows == state.tail_rows) {
        return;
    }
    if (plane.dtype != DType::FP32 || plane.ne[0] % 4 != 0 || plane.ne[1] != conv_rows + 1 ||
        conv_rows < 0 || trunk_layers < 0 || mtp_layers < 0) {
        throw std::invalid_argument(
            "Qwen4 state plane must be FP32 [channels, conv rows + 1, slots]");
    }
    if (kAuxKeys + (kTailKeyB + 12) * std::size_t(qsa_layers) >
        std::size_t(plane.ne[0]) * sizeof(float)) {
        throw std::invalid_argument("Qwen4 state plane's aux row is too small for the QSA tails");
    }
    const auto align         = [](std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); };
    const std::int32_t slots = conv_history.ne[2];
    state.conv_history       = conv_history;
    state.conv_rows          = conv_rows;
    state.trunk_layers       = trunk_layers;
    const std::size_t token_bytes = std::size_t(2) * slots * sizeof(std::int32_t);
    const std::size_t ones_offset   = align(token_bytes);
    state.storage                   = DeviceBuffer(ones_offset + 256);
    const std::vector<std::int32_t> host(std::size_t(2) * slots, -1);
    state.storage.copy_from_host(host.data(), token_bytes);
    const std::vector<std::int32_t> ones(32, 1);
    state.storage.copy_from_host(ones.data(), ones.size() * sizeof(std::int32_t), ones_offset);
    auto* base          = static_cast<std::byte*>(state.storage.p);
    state.token_history = Tensor(base, DType::I32, {2, slots});
    state.ones          = Tensor(base + ones_offset, DType::I32, {32});
    // A verify round's state up to 8 sequences x 32 rows.
    {
        constexpr std::int32_t kRoundColumns = 8 * 32;
        const std::size_t keys_bytes         = align(std::size_t(128) * kRoundColumns * 2 * 16);
        const std::size_t inputs_bytes = align(std::size_t(conv_history.ne[0]) * kRoundColumns * 4);
        const std::size_t mtp_bytes    = align(std::size_t(128) * kRoundColumns * 2);
        const std::size_t slots_bytes  = std::size_t(conv_history.ne[0]) * conv_history.ne[1] *
                                        kMaximumConcurrency * sizeof(float);
        state.round_storage = DeviceBuffer(keys_bytes + inputs_bytes + mtp_bytes + slots_bytes);
        auto* round                    = static_cast<std::byte*>(state.round_storage.p);
        state.round_index_keys         = Tensor(round, DType::BF16, {128, kRoundColumns, 16});
        state.round_ple_inputs =
            Tensor(round + keys_bytes, DType::FP32, {conv_history.ne[0], kRoundColumns});
        round += keys_bytes + inputs_bytes;
        state.round_mtp_index_keys = Tensor(round, DType::BF16, {128, kRoundColumns});
        state.round_slots          = Tensor(round + mtp_bytes, DType::FP32,
                                            {conv_history.ne[0], conv_history.ne[1],
                                             static_cast<std::int32_t>(kMaximumConcurrency)});
    }
    // The QSA tails: per layer BF16 [128, 4, rows], then I32 [3, rows], then I32 [1, rows].
    const std::size_t key_bytes  = align(std::size_t(128) * 4 * table_rows * 2);
    const std::size_t pos_bytes  = align(std::size_t(3) * table_rows * 4);
    const std::size_t pos1_bytes = align(std::size_t(table_rows) * 4);
    state.tail_keys.clear();
    state.tail_positions.clear();
    state.tail_positions1.clear();
    state.tail_storage     = DeviceBuffer{};
    state.tail_layer_bytes = key_bytes + pos_bytes + pos1_bytes;
    state.tail_rows        = table_rows;
    if (qsa_layers > 0 && table_rows > 0) {
        state.tail_storage = DeviceBuffer(std::size_t(qsa_layers) * state.tail_layer_bytes);
        state.tail_storage.fill(0);
        auto* tails = static_cast<std::byte*>(state.tail_storage.p);
        for (std::int32_t l = 0; l < qsa_layers; ++l) {
            auto* at = tails + std::size_t(l) * state.tail_layer_bytes;
            state.tail_keys.push_back(Tensor(at, DType::BF16, {128, 4, table_rows}));
            state.tail_positions.push_back(Tensor(at + key_bytes, DType::I32, {3, table_rows}));
            state.tail_positions1.push_back(
                Tensor(at + key_bytes + pos_bytes, DType::I32, {1, table_rows}));
        }
    }
}

namespace {


__global__ void store_prompt_tail(SyncArgs a, Qwen4TokenTail tail) {
    if (blockIdx.y == 0 && threadIdx.x < 2) {
        const int slot = a.slots[0];
        if (slot >= 0) {
            const int token                  = threadIdx.x ? tail.previous : tail.latest;
            a.tokens[2 * slot + threadIdx.x] = token;
            if (a.rows[0] >= 0) {
                auto* aux = a.plane + slot * a.slot_stride + a.aux_offset;
                reinterpret_cast<int*>(aux)[threadIdx.x] = token;
            }
        }
    }
    a.tokens_too = false;
    sync_layer<true, true>(a, 0, blockIdx.y, gridDim.y);
}

template <bool Store, bool Restore = false>
void state_sync(const Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                std::int32_t sequences, std::int32_t axes, bool mtp, cudaStream_t stream,
                const Qwen4StatePlace& place = {}, const Qwen4Sources* sources = nullptr) {
    if (state.conv_history.data == nullptr || state.token_history.data == nullptr) {
        throw std::logic_error("Qwen4 state is unbound");
    }
    if (rows.dtype != DType::I32 || rows.numel() < sequences || sequences <= 0 ||
        (axes != 1 && axes != 3)) {
        throw std::invalid_argument("qwen4 state sync: I32 [B] rows and 1 or 3 axes expected");
    }
    const std::int32_t rows_n = state.tail_rows;
    SyncArgs a{};
    a.plane = place.plane != nullptr ? place.plane : static_cast<float*>(state.conv_history.data);
    a.slot_stride  = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    a.aux_offset   = std::int64_t(state.conv_history.ne[0]) * state.conv_rows;
    a.slots        = place.plane != nullptr ? place.slots : slots;
    a.token_slots  = slots;
    a.rows         = static_cast<const std::int32_t*>(rows.data);
    a.tokens       = static_cast<std::int32_t*>(state.token_history.data);
    a.tails        = static_cast<std::byte*>(state.tail_storage.p);
    a.layer_bytes  = state.tail_layer_bytes;
    a.key_bytes    = (std::size_t(128) * 4 * rows_n * 2 + 255) & ~std::size_t(255);
    a.pos_bytes    = (std::size_t(3) * rows_n * 4 + 255) & ~std::size_t(255);
    a.bound_layers = static_cast<int>(state.tail_keys.size());
    a.layer_begin  = mtp ? state.trunk_layers : 0;
    a.layer_end    = a.tails == nullptr ? a.layer_begin : mtp ? a.bound_layers : state.trunk_layers;
    a.tokens_too   = !mtp;
    a.axes         = axes;
    // Distinct layers occupy disjoint key and position ranges. Block
    // zero also handles the token history, even without any tails.
    const int layers = std::clamp(a.layer_end - a.layer_begin, 1, 65535);
    if (sources) {
        if (Store || Restore || mtp || sequences > 8 || a.slot_stride != 81920)
            throw std::invalid_argument("invalid Qwen4 prompt history transfer");
        constexpr int stripes = 80;
        bring_histories<<<dim3(stripes + layers, sequences), 256, 0, stream>>>(a, *sources,
                                                                               stripes);
    } else if constexpr (Restore) {
        static_assert(!Store);
        const int stripes = slot_grid(a.slot_stride, sequences).x;
        restore_parallel<<<dim3(stripes + layers, sequences), 256, 0, stream>>>(
            a, static_cast<float*>(state.round_slots.data), stripes);
    } else if (Store && place.prompt) {
        if (mtp || sequences != 1 || place.plane)
            throw std::invalid_argument("Qwen4 token tail requires one prompt in its own slot");
        store_prompt_tail<<<dim3(1, layers), 256, 0, stream>>>(a, *place.prompt);
    } else if (layers > 1) {
        state_sync_kernel<Store, true><<<dim3(sequences, layers), 256, 0, stream>>>(a);
    } else {
        state_sync_kernel<Store, false><<<sequences, 256, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void qwen4_state_load(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                      std::int32_t sequences, cudaStream_t stream, bool mtp,
                      const Qwen4Sources* sources) {
    state_sync<false>(state, slots, rows, sequences, 3, mtp, stream, {}, sources);
}

void qwen4_state_store(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                       std::int32_t sequences, std::int32_t axes, cudaStream_t stream, bool mtp,
                       const Qwen4StatePlace& place) {
    state_sync<true>(state, slots, rows, sequences, axes, mtp, stream, place);
}

void qwen4_gdn_gating(const Tensor& ba, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                      Tensor& beta, cudaStream_t stream) {
    const int heads  = g.ne[0];
    const int tokens = static_cast<int>(g.numel() / heads);
    if (ba.dtype != DType::BF16 || ba.ne[0] != 2 * heads || !ba.is_contiguous() ||
        g.dtype != DType::FP32 || beta.dtype != DType::FP32 || a_log.dtype != DType::FP32 ||
        dt_bias.dtype != DType::FP32 || a_log.numel() != heads || dt_bias.numel() != heads) {
        throw std::invalid_argument("qwen4_gdn_gating: shapes or dtypes mismatch");
    }
    const int n = heads * tokens;
    // Short gate grids have few warps to hide the variable integer divide.
    if (n <= 4096 && heads >= 16 && heads <= 64 && heads % 16 == 0) {
        const int rows = 128 / heads;
        gdn_gating_kernel<true><<<(tokens + rows - 1) / rows, dim3(heads, rows), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(ba.data), static_cast<const float*>(a_log.data),
            static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
            static_cast<float*>(beta.data), heads, tokens);
    } else if (n > 4096 && heads >= 16 && heads <= 128 && heads % 8 == 0 &&
               n >= 512 * device_class().sms) {
        // With two full 256-thread blocks per SM, keep the same access
        // pattern as the short path but use the larger block budget.
        const int rows = 256 / heads;
        gdn_gating_strip<<<(tokens + rows - 1) / rows, dim3(heads, rows), 0, stream>>>(
            static_cast<const __nv_bfloat16*>(ba.data), static_cast<const float*>(a_log.data),
            static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
            static_cast<float*>(beta.data), heads, tokens);
    } else {
        gdn_gating_kernel<false><<<(n + 255) / 256, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(ba.data), static_cast<const float*>(a_log.data),
            static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
            static_cast<float*>(beta.data), heads, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_move_slots(Qwen4RuntimeState& state, const std::int32_t* source,
                          const std::int32_t* destination, std::int32_t sequences,
                          cudaStream_t stream, bool keep) {
    if (state.conv_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is unbound");
    }
    if (keep && sequences > state.round_slots.ne[2]) {
        throw std::logic_error("Qwen4 verify round exceeds its kept slots");
    }
    const std::int64_t stride = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    move_slots_kernel<<<slot_grid(stride, sequences), 256, 0, stream>>>(
        source, destination, static_cast<float*>(state.conv_history.data), stride,
        static_cast<std::int32_t*>(state.token_history.data),
        keep ? static_cast<float*>(state.round_slots.data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_return_slots(Qwen4RuntimeState& state, const std::int32_t* destination,
                        const Tensor& rows, std::int32_t sequences, cudaStream_t stream) {
    if (state.conv_history.data == nullptr || state.round_slots.data == nullptr ||
        sequences > state.round_slots.ne[2]) {
        throw std::logic_error("Qwen4 keeps no slots of this round");
    }
    // Limit the fused grid to short rounds. Once the copy saturates
    // memory bandwidth the extra CTAs may slow down the transfer.
    if (sequences <= 4) {
        state_sync<false, true>(state, destination, rows, sequences, 3, false, stream);
        return;
    }
    const std::int64_t stride = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    return_slots_kernel<<<slot_grid(stride, sequences), 256, 0, stream>>>(
        static_cast<const float*>(state.round_slots.data), destination,
        static_cast<float*>(state.conv_history.data), stride);
    CUDA_CHECK(cudaGetLastError());
    qwen4_state_load(state, destination, rows, sequences, stream);
}

void qwen4_ple_advance_tokens(Qwen4RuntimeState& state, const std::int32_t* tokens,
                              std::int32_t rows, std::int32_t sequences, const std::int32_t* slots,
                              cudaStream_t stream) {
    if (state.token_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is unbound");
    }
    advance_tokens_kernel<<<1, 32, 0, stream>>>(
        tokens, rows, sequences, slots, static_cast<std::int32_t*>(state.token_history.data));
    CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void piece_words_kernel(const __grid_constant__ Qwen4PieceWords pack, int count) {
    const int i = threadIdx.x;
    if (i < count) *pack.words[i].address = pack.words[i].value;
}
} // namespace

void qwen4_write_piece_words(const Qwen4PieceWords& pack, int count, cudaStream_t stream) {
    if (count < 1 || count > 24) throw std::invalid_argument("Qwen4: invalid piece metadata count");
    piece_words_kernel<<<1, 32, 0, stream>>>(pack, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
