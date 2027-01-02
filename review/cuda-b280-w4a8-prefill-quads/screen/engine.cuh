#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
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

template<int Sweep>
__global__ __launch_bounds__(kW4a8QuantThreads) void w4a8_quads(
    const __nv_bfloat16* __restrict__ x, int ldx,int k,int ld,int tokens,int group,
    std::int8_t* __restrict__ codes,float* __restrict__ scales,float* __restrict__ sums) {
    constexpr int width=4;
    const int blocks=ld/kW4a8QuantBlock;
    const int lane=threadIdx.x&(width-1);
    const auto start=static_cast<std::int64_t>(blockIdx.x)*(kW4a8QuantThreads/width)*Sweep+(threadIdx.x>>2);
    const unsigned mask=0xfU<<(threadIdx.x&28);
#pragma unroll 1
    for(int it=0;it<Sweep;++it){
        const auto task=start+it*(kW4a8QuantThreads/width);
        if(task>=static_cast<std::int64_t>(tokens)*blocks)return;
        auto slot=task;
        auto pos=task*kW4a8QuantBlock+lane*8;
        bool pad=false;
        if(ldx!=ld || k!=ld || group>1){
            const int token=static_cast<int>(task/blocks);
            const int block=static_cast<int>(task-static_cast<std::int64_t>(token)*blocks);
            pos+=static_cast<std::int64_t>(token)*(ldx-ld);
            pad=block*kW4a8QuantBlock>=k;
            if(group>1)slot+=(block%group)*(blocks/group)+block/group-block;
        }
        float scale=0.f;
        int sum=0;
        uint2 out=make_uint2(0,0);
        if(!pad){
            const auto v=*reinterpret_cast<const uint4*>(x+pos);
            float2 pairs[4]={bf16x2_bits_to_float2(v.x),bf16x2_bits_to_float2(v.y),bf16x2_bits_to_float2(v.z),bf16x2_bits_to_float2(v.w)};
            float m=0.f;
#pragma unroll
            for(int j=0;j<4;++j)m=fmaxf(m,fmaxf(fabsf(pairs[j].x),fabsf(pairs[j].y)));
            m=warp_max<width>(m,mask);
            scale=m/127.f;
            const float inv=m>0.0F?127.f/m:0.f;
            unsigned words[2]={};
#pragma unroll
            for(int j=0;j<4;++j){
                const int a=max(-127,min(127,__float2int_rn(pairs[j].x*inv)));
                const int b=max(-127,min(127,__float2int_rn(pairs[j].y*inv)));
                words[j/2]|=(__byte_perm(a,b,0x4440)&0xffffU)<<(16*(j&1));
            }
            out=make_uint2(words[0],words[1]);
            sum=__dp4a(static_cast<int>(out.x),0x01010101,__dp4a(static_cast<int>(out.y),0x01010101,0));
#pragma unroll
            for(int j=2;j>0;j>>=1)sum+=__shfl_xor_sync(mask,sum,j,width);
        }
        reinterpret_cast<uint2*>(codes+slot*kW4a8QuantBlock)[lane]=out;
        if(lane==0){scales[slot]=scale;sums[slot]=scale*static_cast<float>(sum);}
    }
}
template <int Path>
__global__ __launch_bounds__(kW4a8QuantThreads) void stream_w4(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int tokens, int group,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ sums) {
    const int blocks = ld / 32;
    const auto task  = static_cast<std::int64_t>(blockIdx.x) * kW4a8QuantThreads + threadIdx.x;
    if (task >= static_cast<std::int64_t>(tokens) * blocks) return;
    auto slot = task;
    auto pos  = task * 32;
    bool pad  = false;
    if (ldx != ld || k != ld || group > 1) {
        const int row   = static_cast<int>(task / blocks);
        const int block = static_cast<int>(task - static_cast<std::int64_t>(row) * blocks);
        pos += static_cast<std::int64_t>(row) * (ldx - ld);
        pad = block * 32 >= k;
        if (group > 1) slot += (block % group) * (blocks / group) + block / group - block;
    }
    float scale           = 0.f;
    int sum               = 0;
    W4a8QuantCodes result = {};
    if (!pad) {
        uint4 bytes[4];
        float v[32];
        float peak = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) bytes[i] = reinterpret_cast<const uint4*>(x + pos)[i];
        auto* raw = reinterpret_cast<unsigned*>(bytes);
        if constexpr (Path >= 1) {
            auto mz  = __float2bfloat162_rn(0.f);
            auto acc = mz;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                auto h = reinterpret_cast<const __nv_bfloat162*>(bytes)[i];
                acc    = __hmax2(acc, __habs2(h));
            }
            const auto upper = __bfloat1622float2(acc);
            peak             = fmaxf(upper.x, upper.y);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[2 * i]     = __uint_as_float(raw[i] << 16);
            v[2 * i + 1] = __uint_as_float(raw[i] & 0xffff0000U);
        }
        if constexpr (Path == 0) {
            float peaks[4] = {};
#pragma unroll
            for (int i = 0; i < 32; ++i) peaks[i & 3] = fmaxf(peaks[i & 3], fabsf(v[i]));
            peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
        }
        const float inv = peak > 0.f ? 127.f / peak : 0.f;
        scale           = peak / 127.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                q[j] = max(-127, min(127, __float2int_rn(v[4 * i + j] * inv)));
            unsigned word;
            if constexpr (Path == 2) {
                word = __byte_perm(__byte_perm(q[0], q[1], 0x40), __byte_perm(q[2], q[3], 0x40),
                                   0x5410);
            } else {
                word = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) word |= (unsigned(q[j]) & 255U) << (8 * j);
            }
            result[i] = word;
            sum       = __dp4a(static_cast<int>(word), 0x01010101, sum);
        }
    }
    auto* out    = reinterpret_cast<uint4*>(codes + slot * 32);
    out[0]       = make_uint4(result[0], result[1], result[2], result[3]);
    out[1]       = make_uint4(result[4], result[5], result[6], result[7]);
    scales[slot] = scale;
    sums[slot]   = scale * static_cast<float>(sum);
}

}
