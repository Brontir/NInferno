#include "bench.h"
template<class L,class R> void bench_restore(const char* tag, int width,int batch,int heads,int arg,int kind,int repeats,L launch,R restore){
    CK(cudaDeviceSynchronize());
    for(int i=0;i<4;i++){launch(false);launch(true);}CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    cudaGraphExec_t graphs[2];
    for(int a=0;a<2;a++){
        CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<repeats;i++)launch(a);
        cudaGraph_t g;CK(cudaStreamEndCapture(s,&g));CK(cudaGraphInstantiate(graphs+a,g,0));CK(cudaGraphDestroy(g));
    }
    cudaEvent_t t[2];CK(cudaEventCreate(&t[0]));CK(cudaEventCreate(&t[1]));
    for(int a=0;a<2;a++)CK(cudaGraphLaunch(graphs[a],s));
    CK(cudaStreamSynchronize(s));
    for(int j=0;j<samples;j++){
        bool flip=order_rng()&1;
        double timing[2][2];int count[2]={};
        for(int i=0;i<4;i++){
            int arm=(i==0||i==3)?flip:!flip;
            restore();
            CK(cudaEventRecord(t[0],s));CK(cudaGraphLaunch(graphs[arm],s));CK(cudaEventRecord(t[1],s));
            CK(cudaEventSynchronize(t[1]));float ms;CK(cudaEventElapsedTime(&ms,t[0],t[1]));
            timing[arm][count[arm]++]=ms*1000./repeats;
        }
        printf("%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
               tag,seed,width,batch,heads,arg,kind,repeats,j,int(flip),
               timing[0][0],timing[0][1],timing[1][0],timing[1][1]);
    }
    for(int a=0;a<2;a++){CK(cudaGraphExecDestroy(graphs[a]));CK(cudaEventDestroy(t[a]));}
    fflush(stdout);
}
namespace ik {
struct Inkling2ConvState {
    void* data                    = nullptr; // BF16
    std::int64_t stride           = 0;       // values between the rows of two positions, >= C
    std::int32_t rows             = 0;       // positions the ring holds: a power of two, >= 4
    std::int64_t slot_stride      = 0;       // values between two slots' planes
    const std::int32_t* slots     = nullptr;
    const std::int32_t* positions = nullptr; // device I32 [T, B]; read at column 0
    const std::int32_t* stored    = nullptr; // device I32 [B], with T + 3 <= rows; null: all T

    // The same ring's channels from `channel` on.
    [[nodiscard]] Inkling2ConvState from(std::int64_t channel) const noexcept {
        Inkling2ConvState out = *this;
        out.data              = static_cast<unsigned char*>(data) + channel * 2;
        return out;
    }
};

// The fewest rows a ring takes for calls that write each of `columns` columns.
[[nodiscard]] constexpr std::int32_t inkling2_conv_rows(std::int32_t columns) noexcept {
    std::int32_t rows = 4;
    while (rows < columns + 3) { rows *= 2; }
    return rows;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}
constexpr int kConvThreads = 256;

int conv_threads(bool dynamic, int tokens) {
    return !dynamic && tokens > 1 && tokens < 8 ? 128 : kConvThreads;
}

// With two to seven static columns, read every input before the first
// in-place store. One column keeps the original launch.
template <class Launch>
void launch_static_conv(int tokens, const Launch& launch) {
    if (tokens == 1)
        launch.template operator()<1>();
    else if (tokens <= 4)
        launch.template operator()<4>();
    else if (tokens < 8)
        launch.template operator()<7>();
    else
        launch.template operator()<8>();
}

// One batch row's ring of inputs (Inkling2ConvState), a channel at a time.
struct ConvRing {
    __nv_bfloat16* plane;
    std::int64_t stride;
    int mask, base, stored;
    bool whole; // the call writes each of its columns, else its last three

    __device__ __forceinline__ ConvRing(const Inkling2ConvState& st, int b, int tokens)
        : plane(static_cast<__nv_bfloat16*>(st.data) +
                (st.slots ? st.slots[b] : b) * st.slot_stride),
          stride(st.stride), mask(st.rows - 1),
          base(st.positions[static_cast<std::int64_t>(b) * tokens]),
          stored(st.stored ? st.stored[b] : tokens), whole(tokens + 3 <= st.rows) {}

    // The place of channel c's input `t` columns into the call (t < 0: before it).
    __device__ __forceinline__ __nv_bfloat16& at(int t, int c) const {
        return plane[((base + t) & mask) * stride + c];
    }

    __device__ __forceinline__ float read(int t, int c) const { return __bfloat162float(at(t, c)); }

    __device__ __forceinline__ void write(int t, int c, float x) const {
        at(t, c) = __float2bfloat16(x);
    }
};

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__device__ __forceinline__ void
apply_conv(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps, int heads,
           Inkling2ConvState st, __nv_bfloat16* out, int channels, int tokens, float scale,
           const __nv_bfloat16* residual, float* filtered = nullptr, int kv_head = 0,
           int sequence = 0) {
    const int block = filtered ? kv_head : int(blockIdx.x);
    const int c = block * blockDim.x + threadIdx.x, b = filtered ? sequence : int(blockIdx.y);
    if (c >= channels) { return; }
    const int head = Dynamic ? c / (channels / heads) : 0;
    const ConvRing ring(st, b, tokens);
    x += static_cast<std::int64_t>(b) * tokens * channels;
    out += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Add) residual += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Dynamic) { taps += static_cast<std::int64_t>(b) * tokens * heads * 4; }
    const int first = Tile ? int(blockIdx.z) * kStep : 0;
    float u0, u1, u2;
    if (first == 0) {
        u0 = ring.read(-3, c);
        u1 = ring.read(-2, c);
        u2 = ring.read(-1, c);
    } else {
        u0 = bf(x, std::int64_t(first - 3) * channels + c);
        u1 = bf(x, std::int64_t(first - 2) * channels + c);
        u2 = bf(x, std::int64_t(first - 1) * channels + c);
    }
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    // A channel owns its history for the entire sequence. Bring the raw inputs in
    // together before any in-place stores, then advance the history in token order.
    for (int start = first; start < tokens;) {
        float raw[kStep], coeff[kStep][4], skip[kStep];
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            if (start + j < tokens) {
                if constexpr (Add) skip[j] = bf(residual, std::int64_t(start + j) * channels + c);
                raw[j] = bf(x, static_cast<std::int64_t>(start + j) * channels + c);
                if constexpr (Dynamic) {
                    const std::int64_t tb =
                        (static_cast<std::int64_t>(start + j) * heads + head) * 4;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) coeff[j][lag] = bf(taps, tb + lag);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            const int t = start + j;
            if (t >= tokens) { break; }
            const std::int64_t i = static_cast<std::int64_t>(t) * channels + c;
            const float xt       = raw[j];
            float y              = xt + w0 * u0 + w1 * u1 + w2 * u2 + w3 * xt;
            if constexpr (Dynamic) {
                // lag 0 reads u[t], lag 1 u[t-1], lag 2 u[t-2], lag 3 u[t-3]
                y += coeff[j][0] * xt + coeff[j][1] * u2 + coeff[j][2] * u1 + coeff[j][3] * u0;
            }
            const auto v = __float2bfloat16(y * scale);
            if constexpr (Add) {
                out[i] = __float2bfloat16(skip[j] + __bfloat162float(v));
            } else if (filtered) {
                // A short K/V head is consumed by this block after the BF16 boundary.
                filtered[t * 128 + threadIdx.x] = __bfloat162float(v);
            } else {
                out[i] = v;
            }
            if (ring.whole && t < ring.stored) { ring.write(t, c, xt); }
            u0 = u1;
            u1 = u2;
            u2 = xt;
        }
        // launch_static_conv covers the entire short sequence. Dynamic taps
        // still advance one step at a time, and long calls use steps of eight.
        if (Tile || filtered || kStep == 4 || kStep == 7 || tokens - start <= kStep) { break; }
        start += kStep;
    }
    if (ring.whole) { return; }
    if constexpr (Tile) {
        // Tile zero alone reads the ring and writes the last inputs to it. Later tiles read the
        // three preceding inputs from the disjoint, immutable source.
        if (first != 0) return;
        u0 = bf(x, std::int64_t(tokens - 3) * channels + c);
        u1 = bf(x, std::int64_t(tokens - 2) * channels + c);
        u2 = bf(x, std::int64_t(tokens - 1) * channels + c);
    }
    ring.write(tokens - 3, c, u0);
    ring.write(tokens - 2, c, u1);
    ring.write(tokens - 1, c, u2);
}

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__global__ void conv_kernel(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps,
                            int heads, Inkling2ConvState st, __nv_bfloat16* out, int channels,
                            int tokens, float scale, const __nv_bfloat16* residual) {
    apply_conv<kStep, Dynamic, Add, Tile>(x, w, taps, heads, st, out, channels, tokens, scale,
                                          residual);
}

namespace pdl {
__device__ __forceinline__ void trigger_dependents() {
#if __CUDA_ARCH__>=900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ void wait_for_dependencies() {
#if __CUDA_ARCH__>=900
    cudaGridDependencySynchronize();
#endif
}
}
namespace detail::moe {
struct CombineArgs {
    const void* y           = nullptr; // BF16 [A, H] in slot order
    const int* slot_of      = nullptr; // [A]
    const float* weights    = nullptr; // [T, k]
    const void* shared      = nullptr; // optional BF16 [T, H] shared-expert output
    const void* shared_gate = nullptr; // optional BF16 [T] gate logit (sigmoid applied here)
    void* out               = nullptr; // BF16 [T, H]
    int hidden              = 0;
    int top_k               = 0;
    int tokens              = 0;
    int add_residual        = 0;
    int pdl                 = 0; // host only, as GemmArgs::pdl
};

}
using detail::moe::CombineArgs;
constexpr int kCombineBatch=8,kCombineThreads=64;
template <int FixedK>
__global__ __launch_bounds__(kCombineThreads) void combine_kernel(CombineArgs a) {
    const int top_k = FixedK != 0 ? FixedK : a.top_k;
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.x);
    const int h =
        (static_cast<int>(blockIdx.y) * kCombineThreads + static_cast<int>(threadIdx.x)) * 8;
    if (h >= a.hidden) return;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(t) * a.hidden;
    const int* slots     = a.slot_of + static_cast<std::int64_t>(t) * top_k;
    const float* weights = a.weights + static_cast<std::int64_t>(t) * top_k;
    uint4 shared{};
    uint4 residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.shared) +
                                                 static_cast<std::int64_t>(t) * a.hidden + h);
    }
    if (a.add_residual) residual = *reinterpret_cast<const uint4*>(out + h);
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < top_k; k0 += kCombineBatch) {
        uint4 raw[kCombineBatch];
        float w[kCombineBatch];
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                w[i]   = weights[k0 + i];
                raw[i] = *reinterpret_cast<const uint4*>(
                    y + static_cast<std::int64_t>(slots[k0 + i]) * a.hidden + h);
            }
        }
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                const auto* v = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(v[j]);
                    acc[2 * j]     = fmaf(w[i], f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(w[i], f.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (a.shared != nullptr) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(&shared);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v[j]);
            acc[2 * j]     = fmaf(gate, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(gate, f.y, acc[2 * j + 1]);
        }
    }
    if (a.add_residual) {
        const auto* r = reinterpret_cast<const __nv_bfloat162*>(&residual);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(r[j]);
            acc[2 * j] += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<uint4*>(out + h) = packed;
}
__global__ void combine_pairs_kernel(CombineArgs a) {
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.y);
    const int h =
        (static_cast<int>(blockIdx.x) * kCombineThreads + static_cast<int>(threadIdx.x)) * 2;
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    int slot[kCombineBatch];
    float weight[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        slot[i]   = a.slot_of[t * kCombineBatch + i];
        weight[i] = a.weights[t * kCombineBatch + i];
    }
    if (h >= a.hidden) return;
    const auto offset = static_cast<std::int64_t>(t) * a.hidden + h;
    auto* out = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(a.out) + offset);
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const __nv_bfloat162*>(
            static_cast<const __nv_bfloat16*>(a.shared) + offset);
    }
    if (a.add_residual) residual = *out;
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    __nv_bfloat162 raw[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + h);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        sum.x        = fmaf(gate, v.x, sum.x);
        sum.y        = fmaf(gate, v.y, sum.y);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        sum.x += v.x;
        sum.y += v.y;
    }
    *out = __floats2bfloat162_rn(sum.x, sum.y);
}
struct ExpertFilter {
    Inkling2ConvState state;
    const float* weight;
    const __nv_bfloat16* residual;
    __nv_bfloat16* out;
    float scale;
    int tokens;
};

// A warp owns 64 channels of one token, a block their history for the call.
// Keep both BF16 boundaries of the separate Store and convolution.
template <bool Window>
__global__ void expert_filter_kernel(detail::moe::CombineArgs a, ExpertFilter p) {
    constexpr int width = 64;
    __shared__ float input[Window ? 19 : 8][width];
    const int t = threadIdx.x / 32, lane = 2 * (threadIdx.x % 32);
    const int b = blockIdx.y, c = blockIdx.x * width + lane;
    const int token   = b * p.tokens + t;
    const auto offset = static_cast<std::int64_t>(token) * a.hidden + c;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const ConvRing ring(p.state, b, p.tokens);
    float4 coeff[2];
    float residual[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        coeff[j]    = reinterpret_cast<const float4*>(p.weight)[c + j];
        residual[j] = bf(p.residual, offset + j);
    }
    // For longer calls stage all three history pairs alongside the rank
    // loads. The same barrier will protect reads of both the halo and
    // the gathered rows, even when the tail overwrites the entry ring.
    constexpr int halo = Window ? 3 : 0;
    if constexpr (Window) {
        if (t < halo) {
            input[t][lane]     = ring.read(t - halo, c);
            input[t][lane + 1] = ring.read(t - halo, c + 1);
        }
    }
    int slot[8];
    float weight[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        slot[i]   = a.slot_of[8 * token + i];
        weight[i] = a.weights[8 * token + i];
    }
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    __nv_bfloat162 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + c);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    const float2 pair  = __bfloat1622float2(__floats2bfloat162_rn(sum.x, sum.y));
    input[halo + t][lane]     = pair.x;
    input[halo + t][lane + 1] = pair.y;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto w  = coeff[j];
        const float x = j ? pair.y : pair.x;
        float prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int u = t + i - 3;
            if constexpr (Window)
                prev[i] = input[t + i][lane + j];
            else
                prev[i] = u < 0 ? ring.read(u, c + j) : input[u][lane + j];
        }
        const float z     = x + w.x * prev[0] + w.y * prev[1] + w.z * prev[2] + w.w * x;
        const auto v      = __float2bfloat16(z * p.scale);
        p.out[offset + j] = __float2bfloat16(residual[j] + __bfloat162float(v));
    }
    // A four-row ring can wrap onto history another warp is still reading.
    if (!Window && !ring.whole) __syncthreads();
    if (ring.whole ? t < ring.stored : t >= p.tokens - 3) {
        ring.write(t, c, pair.x);
        ring.write(t, c + 1, pair.y);
    }
    if (!Window && !ring.whole && p.tokens == 2 && t == 0) {
        ring.write(-1, c, ring.read(-1, c));
        ring.write(-1, c + 1, ring.read(-1, c + 1));
    }
}

__global__ void old_filter_kernel(detail::moe::CombineArgs a, ExpertFilter p) {
    constexpr int width = 64;
    __shared__ float input[16][width];
    const int t = threadIdx.x / 32, lane = 2 * (threadIdx.x % 32);
    const int b = blockIdx.y, c = blockIdx.x * width + lane;
    const int token   = b * p.tokens + t;
    const auto offset = static_cast<std::int64_t>(token) * a.hidden + c;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const ConvRing ring(p.state, b, p.tokens);
    float4 coeff[2];
    float residual[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        coeff[j]    = reinterpret_cast<const float4*>(p.weight)[c + j];
        residual[j] = bf(p.residual, offset + j);
    }
    int slot[8];
    float weight[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        slot[i]   = a.slot_of[8 * token + i];
        weight[i] = a.weights[8 * token + i];
    }
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    __nv_bfloat162 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + c);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    const float2 pair  = __bfloat1622float2(__floats2bfloat162_rn(sum.x, sum.y));
    input[t][lane]     = pair.x;
    input[t][lane + 1] = pair.y;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto w  = coeff[j];
        const float x = j ? pair.y : pair.x;
        float prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int u = t + i - 3;
            prev[i]     = u < 0 ? ring.read(u, c + j) : input[u][lane + j];
        }
        const float z     = x + w.x * prev[0] + w.y * prev[1] + w.z * prev[2] + w.w * x;
        const auto v      = __float2bfloat16(z * p.scale);
        p.out[offset + j] = __float2bfloat16(residual[j] + __bfloat162float(v));
    }
    // A four-row ring can wrap onto history another warp is still reading.
    if (!ring.whole) __syncthreads();
    if (ring.whole ? t < ring.stored : t >= p.tokens - 3) {
        ring.write(t, c, pair.x);
        ring.write(t, c + 1, pair.y);
    }
    if (!ring.whole && p.tokens == 2 && t == 0) {
        ring.write(-1, c, ring.read(-1, c));
        ring.write(-1, c + 1, ring.read(-1, c + 1));
    }
}
void trial(int T,int C,int Bn,int kind){
 const int rows=kind==1?inkling2_conv_rows(T):4, stride=C+17,slot=stride*rows+31,N=T*Bn;
 Buf<int> pos(N),slots(Bn),stored(Bn),experts(8*N);
 Buf<B> skip(N*C),y(size_t(N)*8*C),out(skip.n),tmp(out.n),ring(size_t(Bn)*slot),orig(ring.n);
 Buf<float> coeff(4*C),weights(8*N);
 auto coeffs=vals<float>(4*C,.65f),ws=vals<float>(weights.n,.2f);
 auto experts_y=vals<B>(y.n,1.f),res=vals<B>(out.n,1.f),state=vals<B>(ring.n,1.f);
 std::vector<int> pp(N),idx(Bn),keep(Bn),rank(8*N);
 for(int b=0;b<Bn;b++){
   idx[b]=Bn-1-b;keep[b]=b%3?T-1:T/2;
   for(int t=0;t<T;t++)pp[b*T+t]=117+43*b+t;
 }
 for(int i=0;i<8*N;i++){
    rank[i]=i;
    ws[i]=std::abs(ws[i]);
 }
 for(int t=0;t<N;t++){
    float total=0;
    for(int j=0;j<8;j++)total+=ws[t*8+j];
    for(int j=0;j<8;j++)ws[t*8+j]/=total;
 }
 if(kind)std::shuffle(rank.begin(),rank.end(),rng);
 y.up(experts_y);weights.up(ws);skip.up(res);ring.up(state);orig.up(state);coeff.up(coeffs);
 pos.up(pp);slots.up(idx);stored.up(keep);experts.up(rank);
 Inkling2ConvState st{ring.p,stride,rows,slot,slots.p,pos.p,kind==1?stored.p:nullptr};
 detail::moe::CombineArgs a{y.p,experts.p,weights.p,nullptr,nullptr,tmp.p,C,8,N,0,0};
 ExpertFilter p{st,coeff.p,skip.p,out.p,1.f/std::sqrt(5.f),T};
 const bool pairs=N*((C+511)/512)<=96;
 auto restore=[&](){CK(cudaMemcpyAsync(ring.p,orig.p,ring.n*2,cudaMemcpyDeviceToDevice,s));};
 const bool active=T>=9&&T<=16;
 for(int mode=0;mode<=(active?1:0);++mode){
    auto launch=[&](bool cand){
       if(!cand&&mode){
          old_filter_kernel<<<dim3(C/64,Bn),32*T,0,s>>>(a,p);
       }else if(!cand||!active){
          if(pairs)combine_pairs_kernel<<<dim3((C+127)/128,N),64,0,s>>>(a);
          else combine_kernel<0><<<dim3(N,(C+511)/512),64,0,s>>>(a);
          conv_kernel<4,false,true,true><<<dim3((C+255)/256,Bn,(T+3)/4),256,0,s>>>(tmp.p,coeff.p,nullptr,1,st,out.p,C,T,p.scale,skip.p);
       }else{
          expert_filter_kernel<true><<<dim3(C/64,Bn),32*T,0,s>>>(a,p);
       }
    };
    std::vector<B> reference,history;
    out.reset();tmp.reset();ring.up(state);
    check(launch,[&](bool cand){
      auto got=out.get(),mem=ring.get();
      auto raw=tmp.get();
      if(cand||mode){if(!cand){reference=got;history=mem;}
        compare(reference,got);compare(history,mem);
        if(active)compare(raw,blank<B>(raw.size()));}
      else{
        reference=got;history=mem;
        auto want_state=state;
        for(int b=0;b<Bn;b++)for(int t=0;t<T;t++){
          int off=(b*T+t)*C;
          if(kind==1?t<keep[b]:t>=T-3)std::copy(raw.begin()+off,raw.begin()+off+C,want_state.begin()+idx[b]*slot+(pp[b*T+t]&(rows-1))*stride);
          for(int c=0;c<C;c++){
            float sum=0;
            for(int j=0;j<8;j++)sum=std::fma(float(experts_y[rank[8*(b*T+t)+j]*C+c]),ws[8*(b*T+t)+j],sum);
            VALID(float(raw[off+c])==float(B(sum)));
            double f=float(raw[off+c]);
            for(int j=0;j<4;j++){
               int u=t-3+j;
               f+=double(coeffs[c*4+j])*float(u<0?state[idx[b]*slot+((pp[b*T]+u)&(rows-1))*stride+c]:raw[(b*T+u)*C+c]);
            }
            f/=std::sqrt(5.);
            double want=f+float(res[off+c]);
            VALID(std::abs(want-float(reference[off+c]))<.0041*(std::abs(f)+std::abs(want))+0.000002);
          }
        }
        compare(history,want_state);
      }
      out.reset();tmp.reset();ring.up(state);
    });
    std::string label=mode?"enlarged":"v44f";
    bench_restore(label.c_str(),T,Bn,C,int(active),kind,N>64?3:12,launch,restore);
 }
}
void run(){
 for(int T:{9,11,13,16,17})
  for(int C:{512,1536,2304,3072})for(int kind:{0,1,2})trial(T,C,kind==2?3:1,kind);
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ik::run();CK(cudaStreamDestroy(s));return 0;}
