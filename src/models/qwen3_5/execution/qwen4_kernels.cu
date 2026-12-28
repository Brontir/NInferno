#include "models/qwen3_5/execution/qwen4.h"

#include "ninferno/ops/embedding.h"
#include "core/device.h"
#include "core/device_class.h"

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninferno::models::qwen3_5::execution {
namespace {

constexpr std::int32_t kChainRows      = 32;
constexpr std::int32_t kChainSequences = 8;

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

template <bool Store>
__global__ void state_sync_kernel(SyncArgs a) {
    const int b    = blockIdx.x;
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux =
        reinterpret_cast<std::byte*>(a.plane + std::int64_t(slot) * a.slot_stride + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * slot + threadIdx.x];
        } else {
            a.tokens[2 * slot + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin; l < a.layer_end; ++l) {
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

__global__ void gdn_gating_kernel(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g, float* beta, int heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * tokens) { return; }
    const int h          = i % heads;
    const int t          = i / heads;
    const float b        = __bfloat162float(ba[t * 2 * heads + h]);
    const float a        = __bfloat162float(ba[t * 2 * heads + heads + h]) + dt_bias[h];
    const float softplus = a > 20.0F ? a : log1pf(expf(a));
    g[i]                 = -expf(a_log[h]) * softplus;
    beta[i]              = 1.0F / (1.0F + expf(-b));
}

__global__ void move_slots_kernel(const std::int32_t* source, const std::int32_t* destination,
                                  float* conv, std::int64_t conv_stride, std::int32_t* tokens) {
    const int b = blockIdx.y;
    const int s = source[b];
    const int d = destination[b];
    if (s == d) { return; }
    const auto* from = reinterpret_cast<const float4*>(conv + s * conv_stride);
    auto* to         = reinterpret_cast<float4*>(conv + d * conv_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        to[i] = from[i];
    }
    if (blockIdx.x == 0 && threadIdx.x < 2) {
        tokens[2 * d + threadIdx.x] = tokens[2 * s + threadIdx.x];
    }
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

__global__ void residual_bf16_kernel(const float4* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const float4 v = in[i];
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

template <int Rounds>
__device__ __forceinline__ void mtp_emit_rows(bool emb, int row, int S, float (&values)[Rounds],
                                              float (&gains)[Rounds], float sum, float eps, int H,
                                              __nv_bfloat16* out) {
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float red[8];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < 8 ? red[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (lane == 0) red[0] = rsqrtf(sum / float(H) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const auto base = row * 2 * H;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int c = threadIdx.x + 256 * j;
        if (c < H) {
            const auto v = __float2bfloat16_rn(values[j] * inv * gains[j]);
            if (emb) {
#pragma unroll
                for (int p = 0; p < S; ++p) out[base + p * 2 * H + c] = v;
            } else
                out[base + H + c] = v;
        }
    }
}


// One embedding CTA broadcasts the first half of every packed row.
// Each remaining CTA owns one hidden half. The two reductions from
// the original kernel have the same lane order and rounding.
template <int Rounds, int Streams>
__global__ void mtp_rows_kernel(const __nv_bfloat16* __restrict__ embedding,
                                const __nv_bfloat16* __restrict__ hidden,
                                const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                float eps, int H, int streams, __nv_bfloat16* __restrict__ out) {
    const int S      = Streams ? Streams : streams;
    const bool emb   = blockIdx.x == 0;
    const int s      = emb ? 0 : int(blockIdx.x) - 1;
    const auto row   = int(blockIdx.y) * S + s;
    const auto src   = emb ? std::int64_t(blockIdx.y) * H : row * H;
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
    mtp_emit_rows<Rounds>(emb, row, S, values, gains, sum, eps, H, out);
}

// Use exact stripe counts. Issue all code, high and scale loads before
// decoding and round into BF16 before the unchanged normalization.
struct PackRows {
    const std::int32_t* ids  = nullptr;
    const void* codes        = nullptr;
    const std::uint8_t* high = nullptr;
    const __half* scales     = nullptr;
};

template <int Rounds, int Bits>
__global__ void mtp_lookup_kernel(PackRows lookup, const __nv_bfloat16* __restrict__ hidden,
                                  const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                  float eps, int H, int /*streams*/,
                                  __nv_bfloat16* __restrict__ out) {
    constexpr int S  = 4;
    const bool emb   = blockIdx.x == 0;
    const int s      = emb ? 0 : int(blockIdx.x) - 1;
    const auto row   = int(blockIdx.y) * S + s;
    const auto src   = emb ? std::int64_t(lookup.ids[blockIdx.y]) * H : std::int64_t(row) * H;
    const auto* gain = emb ? enorm : hnorm + s * H;
    float values[Rounds], gains[Rounds];
#pragma unroll
    for (int j = 0; j < Rounds; ++j) gains[j] = gain[threadIdx.x + 256 * j];
    if (!emb || Bits == 16) {
        const auto* p = emb ? static_cast<const __nv_bfloat16*>(lookup.codes) : hidden;
#pragma unroll
        for (int j = 0; j < Rounds; ++j)
            values[j] = __bfloat162float(p[src + threadIdx.x + 256 * j]);
    } else {
        std::uint8_t lo[Rounds], hi[Rounds];
        __half scales[Rounds];
#pragma unroll
        for (int j = 0; j < Rounds; ++j) {
            const auto idx = src + threadIdx.x + 256 * j;
            scales[j]      = lookup.scales[idx / (Bits == 8 ? 32 : 64)];
            lo[j] = static_cast<const std::uint8_t*>(lookup.codes)[idx / (Bits == 8 ? 1 : 2)];
            if constexpr (Bits == 6) hi[j] = lookup.high[idx / 4];
        }
#pragma unroll
        for (int j = 0; j < Rounds; ++j) {
            int code;
            if constexpr (Bits == 8)
                code = int(lo[j] ^ 128u) - 128;
            else {
                const unsigned bits = ((lo[j] >> (4 * (threadIdx.x & 1))) & 15u) |
                                      (((hi[j] >> (2 * (threadIdx.x & 3))) & 3u) << 4);
                code = int(bits ^ 32u) - 32;
            }
            const float f = __half2float(scales[j]);
            values[j]     = __bfloat162float(__float2bfloat16_rn(float(code) * f));
        }
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) sum += values[j] * values[j];
    mtp_emit_rows<Rounds>(emb, row, S, values, gains, sum, eps, H, out);
}

// One block a (column, stream): 2H outputs.
template <int Rounds>
__global__ void mtp_pack_kernel(const __nv_bfloat16* embedding, const __nv_bfloat16* hidden,
                                const float* enorm, const float* hnorm, float eps, int H, int S,
                                __nv_bfloat16* out) {
    const int s            = blockIdx.x;
    const int t            = blockIdx.y;
    const __nv_bfloat16* e = embedding + std::size_t(t) * H;
    const __nv_bfloat16* h = hidden + (std::size_t(t) * S + s) * H;
    __nv_bfloat16* o       = out + (std::size_t(t) * S + s) * 2 * H;
    // Retain input packets across the same pair of ordered reductions.
    float emb[Rounds ? Rounds : 1], hid[Rounds ? Rounds : 1];
    float se               = 0.0F;
    float sh               = 0.0F;
    for (int i = 0, c = threadIdx.x; Rounds ? i < Rounds : c < H; ++i, c += blockDim.x) {
        if constexpr (Rounds > 0) {
            if (c >= H) continue;
        }
        const float ev = __bfloat162float(e[c]);
        const float hv = __bfloat162float(h[c]);
        if constexpr (Rounds > 0) {
            emb[i] = ev;
            hid[i] = hv;
        }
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
    for (int i = 0, c = threadIdx.x; Rounds ? i < Rounds : c < H; ++i, c += blockDim.x) {
        if constexpr (Rounds > 0) {
            if (c >= H) continue;
        }
        o[c]     = __float2bfloat16_rn((Rounds ? emb[i] : __bfloat162float(e[c])) * ie * enorm[c]);
        o[H + c] = __float2bfloat16_rn((Rounds ? hid[i] : __bfloat162float(h[c])) * ih *
                                       hnorm[std::size_t(s) * H + c]);
    }
}

__global__ void round_committed_kernel(const std::int32_t* accepted, std::int32_t* committed,
                                       int n) {
    const int i = threadIdx.x;
    if (i < n) { committed[i] = accepted[i] + 1; }
}

__global__ void chain_parents_kernel(std::int32_t* parents, int width, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { parents[i] = i % width - 1; }
}

} // namespace

void qwen4_fill_chain_parents(Tensor& parents, cudaStream_t stream) {
    const int n = static_cast<int>(parents.numel());
    if (parents.dtype != DType::I32 || n <= 0) {
        throw std::invalid_argument("qwen4_fill_chain_parents: I32 [W, B] expected");
    }
    chain_parents_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        static_cast<std::int32_t*>(parents.data), parents.ne[0], n);
    CUDA_CHECK(cudaGetLastError());
}

bool try_qwen4_mtp_lookup_pack(const Tensor& ids, const Weight& table, const Tensor& hidden,
                               const Tensor& enorm, const Tensor& hnorm, float eps, Tensor& out,
                               cudaStream_t stream) {
    const auto H = enorm.ne[0], T = ids.ne[0];
    constexpr int S = 4;
    // Wide or underfilled Q6 grids expose the latency of three cold planes.
    if (H < 1536 || H > 3072 || H % 256 != 0 || T < 1 || T > 256 ||
        (table.qtype == QType::Q6_G64_FP16 && (H > 2048 || T < 16)))
        return false;
    const auto valid = [](const Tensor& x, DType dtype, int n) {
        return x.dtype == dtype && x.data != nullptr && x.is_contiguous() && x.numel() == n;
    };
    if (!valid(ids, DType::I32, T) || !valid(hidden, DType::BF16, S * H * T) ||
        !valid(enorm, DType::FP32, H) || !valid(hnorm, DType::FP32, S * H) ||
        !valid(out, DType::BF16, 2 * S * H * T) || overlaps(out, ids) || overlaps(out, hidden) ||
        overlaps(out, enorm) || overlaps(out, hnorm) ||
        !ops::validate_native_embedding_table(table, H))
        return false;
    const PackRows rows{static_cast<const std::int32_t*>(ids.data), table.qdata,
                        static_cast<const std::uint8_t*>(table.qhigh),
                        static_cast<const __half*>(table.scales)};
    const auto run = [&]<int Rounds>() {
        auto kernel = table.qtype == QType::BF16 ? mtp_lookup_kernel<Rounds, 16>
                                                 : mtp_lookup_kernel<Rounds, 8>;
        if constexpr (Rounds <= 8) {
            if (table.qtype == QType::Q6_G64_FP16) kernel = mtp_lookup_kernel<Rounds, 6>;
        }
        kernel<<<dim3(S + 1, T), 256, 0, stream>>>(
            rows, static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const float*>(enorm.data), static_cast<const float*>(hnorm.data), eps, H, S,
            static_cast<__nv_bfloat16*>(out.data));
    };
    switch (H / 256) {
    case 6:
        run.template operator()<6>();
        break;
    case 7:
        run.template operator()<7>();
        break;
    case 8:
        run.template operator()<8>();
        break;
    case 9:
        run.template operator()<9>();
        break;
    case 10:
        run.template operator()<10>();
        break;
    case 11:
        run.template operator()<11>();
        break;
    case 12:
        run.template operator()<12>();
        break;
    default:
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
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
    // Keep the generic broadcast on short grids. Its extra block can
    // cost a full wave on larger prompts. The fixed four-stream path
    // issues the four stores together.
    if (H >= 1536 && H <= 3072 && H % 256 == 0 && S >= 2 && S <= 4 && T > 0 &&
        T <= (S == 4 ? 256 : 64) && !overlaps(out, embedding) && !overlaps(out, hidden) &&
        !overlaps(out, enorm) && !overlaps(out, hnorm)) {
        const auto run = [&]<int Rounds>() {
            auto kernel = S == 4 ? mtp_rows_kernel<Rounds, 4> : mtp_rows_kernel<Rounds, 0>;
            kernel<<<dim3(S + 1, T), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(embedding.data),
                static_cast<const __nv_bfloat16*>(hidden.data),
                static_cast<const float*>(enorm.data), static_cast<const float*>(hnorm.data), eps,
                H, S, static_cast<__nv_bfloat16*>(out.data));
        };
        if (H <= 2048)
            run.template operator()<8>();
        else if (H <= 2560)
            run.template operator()<10>();
        else
            run.template operator()<12>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto cache = std::int64_t(S) * T <= std::min(128, 2 * device_class().sms);
    auto kernel      = !cache      ? mtp_pack_kernel<0>
                       : H <= 2048 ? mtp_pack_kernel<8>
                       : H <= 2560 ? mtp_pack_kernel<10>
                                   : mtp_pack_kernel<0>;
    kernel<<<dim3(S, T), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data),
        static_cast<const __nv_bfloat16*>(hidden.data), static_cast<const float*>(enorm.data),
        static_cast<const float*>(hnorm.data), eps, H, S, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_round_committed(const Tensor& accepted, Tensor& committed, cudaStream_t stream) {
    const int n = static_cast<int>(accepted.numel());
    if (accepted.dtype != DType::I32 || committed.dtype != DType::I32 || committed.numel() < n ||
        n > 32) {
        throw std::invalid_argument("qwen4_round_committed: shapes or dtypes mismatch");
    }
    round_committed_kernel<<<1, 32, 0, stream>>>(static_cast<const std::int32_t*>(accepted.data),
                                                 static_cast<std::int32_t*>(committed.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_residual_to_bf16(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    if (residual.dtype != DType::FP32 || out.dtype != DType::BF16 ||
        residual.numel() != out.numel() || residual.numel() % 4 != 0 || !residual.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("qwen4_residual_to_bf16: shapes or dtypes mismatch");
    }
    const std::int64_t quads = residual.numel() / 4;
    const int blocks         = static_cast<int>(std::min<std::int64_t>((quads + 255) / 256, 1024));
    residual_bf16_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float4*>(residual.data),
                                                     static_cast<__nv_bfloat162*>(out.data), quads);
    CUDA_CHECK(cudaGetLastError());
}

bool qwen4_qsa_available() noexcept { return true; }

Tensor qwen4_round_index_keys(const Qwen4RuntimeState& state, std::int32_t columns,
                              std::int32_t layers) {
    const Tensor& keys = state.round_index_keys;
    if (keys.data == nullptr ||
        std::int64_t(columns) * layers > std::int64_t(keys.ne[1]) * keys.ne[2]) {
        throw std::logic_error("Qwen4 verify round exceeds its kept QSA keys");
    }
    return Tensor(keys.data, DType::BF16, {keys.ne[0], columns, layers});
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
    const std::size_t parent_bytes =
        std::size_t(kChainRows) * kChainSequences * sizeof(std::int32_t);
    const std::size_t parent_offset = align(token_bytes);
    const std::size_t ones_offset   = parent_offset + align(parent_bytes);
    state.storage                   = DeviceBuffer(ones_offset + 256);
    const std::vector<std::int32_t> host(std::size_t(2) * slots, -1);
    state.storage.copy_from_host(host.data(), token_bytes);
    std::vector<std::int32_t> parents(std::size_t(kChainRows) * kChainSequences);
    for (int b = 0; b < kChainSequences; ++b) {
        for (int t = 0; t < kChainRows; ++t) { parents[std::size_t(b) * kChainRows + t] = t - 1; }
    }
    state.storage.copy_from_host(parents.data(), parent_bytes, parent_offset);
    const std::vector<std::int32_t> ones(32, 1);
    state.storage.copy_from_host(ones.data(), ones.size() * sizeof(std::int32_t), ones_offset);
    auto* base          = static_cast<std::byte*>(state.storage.p);
    state.token_history = Tensor(base, DType::I32, {2, slots});
    state.chain_parents = Tensor(base + parent_offset, DType::I32, {kChainRows, kChainSequences});
    state.ones          = Tensor(base + ones_offset, DType::I32, {32});
    // A verify round's state up to 8 sequences x 32 rows.
    {
        constexpr std::int32_t kRoundColumns = 8 * 32;
        const std::size_t keys_bytes         = align(std::size_t(128) * kRoundColumns * 2 * 16);
        const std::size_t inputs_bytes = align(std::size_t(conv_history.ne[0]) * kRoundColumns * 4);
        state.round_storage            = DeviceBuffer(keys_bytes + inputs_bytes + 256);
        auto* round                    = static_cast<std::byte*>(state.round_storage.p);
        state.round_index_keys         = Tensor(round, DType::BF16, {128, kRoundColumns, 16});
        state.round_ple_inputs =
            Tensor(round + keys_bytes, DType::FP32, {conv_history.ne[0], kRoundColumns});
        state.round_committed = Tensor(round + keys_bytes + inputs_bytes, DType::I32, {32});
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

template <bool Store>
void state_sync(const Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                std::int32_t sequences, std::int32_t axes, bool mtp, cudaStream_t stream) {
    if (state.conv_history.data == nullptr || state.token_history.data == nullptr) {
        throw std::logic_error("Qwen4 state is unbound");
    }
    if (rows.dtype != DType::I32 || rows.numel() < sequences || sequences <= 0 ||
        (axes != 1 && axes != 3)) {
        throw std::invalid_argument("qwen4 state sync: I32 [B] rows and 1 or 3 axes expected");
    }
    const std::int32_t rows_n = state.tail_rows;
    SyncArgs a{};
    a.plane        = static_cast<float*>(state.conv_history.data);
    a.slot_stride  = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    a.aux_offset   = std::int64_t(state.conv_history.ne[0]) * state.conv_rows;
    a.slots        = slots;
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
    state_sync_kernel<Store><<<sequences, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void qwen4_state_load(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                      std::int32_t sequences, cudaStream_t stream, bool mtp) {
    state_sync<false>(state, slots, rows, sequences, 3, mtp, stream);
}

void qwen4_state_store(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                       std::int32_t sequences, std::int32_t axes, cudaStream_t stream, bool mtp) {
    state_sync<true>(state, slots, rows, sequences, axes, mtp, stream);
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
    gdn_gating_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(ba.data), static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
        static_cast<float*>(beta.data), heads, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_move_slots(Qwen4RuntimeState& state, const std::int32_t* source,
                          const std::int32_t* destination, std::int32_t sequences,
                          cudaStream_t stream) {
    if (state.conv_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is unbound");
    }
    const std::int64_t stride = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    move_slots_kernel<<<dim3(16, sequences), 256, 0, stream>>>(
        source, destination, static_cast<float*>(state.conv_history.data), stride,
        static_cast<std::int32_t*>(state.token_history.data));
    CUDA_CHECK(cudaGetLastError());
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

} // namespace ninferno::models::qwen3_5::execution
