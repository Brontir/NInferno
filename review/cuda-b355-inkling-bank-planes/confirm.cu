#include "bench.h"
namespace ink {
struct Config {
 int layers=0,block_size=0,core_start=0,core_end=0,passes=1;
 bool looped()const{return passes>1;}
 int core_layers()const{return core_end-core_start;}
 int visits()const{return layers+(passes-1)*core_layers();}
};
struct Visit {int layer,slot,pass;};
std::vector<Visit> visit_schedule(const Config& c) {
    std::vector<Visit> out;
    out.reserve(static_cast<std::size_t>(c.visits()));
    const auto start = c.looped() ? c.core_start : c.layers;
    const auto end   = c.looped() ? c.core_end : c.layers;
    for (std::int32_t i = 0; i < start; ++i) { out.push_back({i, i, 0}); }
    for (std::int32_t pass = 0; pass < c.passes && c.looped(); ++pass) {
        for (std::int32_t i = start; i < end; ++i) {
            const auto slot = pass == 0 ? i : c.layers + (pass - 1) * c.core_layers() + (i - start);
            out.push_back({i, slot, pass});
        }
    }
    for (std::int32_t i = end; i < c.layers; ++i) { out.push_back({i, i, 0}); }
    return out;
}
struct StreamPlanes {
    enum Id : std::int32_t { kCur0, kCur1, kX, kAttn, kPass0, kPass1, kHidden, kBlocks };

    static std::int32_t output(const Config& c, Visit v, std::int32_t current) {
        const auto next = v.layer + 1;
        if (next % c.block_size == 0) {
            if (c.looped() && next == c.core_end) return v.pass % 2 ? kPass1 : kPass0;
            if (next < c.layers) {
                if (v.pass % 2)
                    return kBlocks + c.layers / c.block_size +
                           (next - c.core_start) / c.block_size - 1;
                return kBlocks + next / c.block_size;
            }
        }
        return current == kCur0 ? kCur1 : kCur0;
    }
};


namespace ink=::ink;
void check(bool v,const char* msg){if(!v){fprintf(stderr,"%s\n",msg);exit(5);}}
// Check retention against immutable visit IDs, including an empty prelude,
// a last core block with no suffix, and repeated use of both plane sets.
void inkling_stream_planes() {
    using S=ink::StreamPlanes;
    for(int bs:{1,3,6})for(int start:{0,1,2})for(int end:{start+1,4})for(int visits:{1,2,3,4,5}){
        ink::Config c;
        c.layers=4*bs;
        c.block_size=bs;
        c.core_start=start*bs;
        c.core_end=end*bs;
        c.passes=visits;
        const int max_bank=c.looped()?end-start:0;
        std::vector<int> data(S::kBlocks+4+max_bank,-1);
        struct Record{int at,value;};
        std::vector<Record> blocks,bank;
        Record cur{S::kBlocks,0},prelude=cur;
        data[cur.at]=0;
        int id=0;
        const auto inspect=[&](Record r){
            check(data.at(r.at)==r.value,"Inkling 2: overwritten residual");
        };
        for(auto v:ink::visit_schedule(c)){
            if(c.looped()&&v.layer==c.core_start){
                if(!v.pass)prelude=cur;
                else{
                    bank.assign(blocks.begin()+start+1,blocks.end());
                    bank.push_back(cur);
                    blocks.resize(start);
                    cur=prelude;
                }
            }
            if(v.layer%bs==0)blocks.push_back(cur);
            const int next=S::output(c,v,cur.at);
            check(next==S::kCur0||next==S::kCur1||next==S::kPass0||next==S::kPass1||next>=S::kBlocks,"Inkling 2: reserved plane");
            data.at(next)=++id;
            inspect(cur);
            for(auto r:blocks)inspect(r);
            if(v.layer<c.core_end)for(auto r:bank)inspect(r);
            cur={next,id};
        }
        check(id==c.visits()&&blocks.size()==4,"Inkling 2: residual schedule");
    }
}
constexpr int kInkling2MaxMixStates=12,kInkling2MaxMixQueries=4;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, o)); }
    return v;
}

// Sum over a block of blockDim.x (a multiple of 32, <= 1024) threads; every thread gets it.
__device__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0;
    for (int w = 0; w < warps; ++w) { total += scratch[w]; }
    return total;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}

struct MixParams {
    const __nv_bfloat16* states[kInkling2MaxMixStates];
    __nv_bfloat16* out[kInkling2MaxMixQueries];
    const float* query;
    int count, queries, hidden;
};

constexpr int kMixThreads = 256;
constexpr int kMixSums    = kInkling2MaxMixStates * (kInkling2MaxMixQueries + 1);

// One query, nine 256-channel chunks. Stage the two live sums of each
// chunk consecutively. Fold the eight warp contributions in warp order.
template <int Live>
__global__ void depth_short_sums(MixParams p, float* part) {
    __shared__ float halves[8][2 * Live];
    constexpr int Chunks = 9;
    const int tid = threadIdx.x, h = blockIdx.x * kMixThreads + tid;
    const int t = blockIdx.y, lane = tid % 32, warp = tid / 32;
    const float q = p.query[h];
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) {
        x[s] = s < p.count ? bf(p.states[s], t * p.hidden + h) : 0.0F;
    }
#pragma unroll
    for (int s = 0; s < Live; ++s) {
        const float sq = warp_sum(x[s] * x[s]), dot = warp_sum(x[s] * q);
        if (lane == 0) {
            halves[warp][s]        = sq;
            halves[warp][Live + s] = dot;
        }
    }
    __syncthreads();
    if (tid < 2 * Live) {
        float v = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += halves[w][tid];
        part[(t * Chunks + blockIdx.x) * 2 * Live + tid] = v;
    }
}

// One warp gathers two, four or eight chunks per iteration. A packet holds
// squares then dots, each padded to N lanes. The shuffle reconstructs
// each state's original sequence of nine additions.
template <int Live>
__global__ void depth_short_out(MixParams p, const float* part) {
    constexpr int Chunks = 9, Pitch = 2 * Live, Stride = Live;
    constexpr int N = Live == 6 ? 8 : Live, Steps = 32 / (2 * N);
    constexpr int Groups = (Chunks + Steps - 1) / Steps;
    __shared__ float factor[Live];
    const int t = blockIdx.y, tid = threadIdx.x;
    const int row = t * p.hidden + blockIdx.x * kMixThreads + tid;
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) x[s] = s < p.count ? bf(p.states[s], row) : 0.0F;
    if (tid < 32) {
        const float* src = part + t * Chunks * Pitch;
        const int slot   = tid % (2 * N);
        const int off    = slot % N + (slot >= N ? Stride : 0);
        float v[Groups];
#pragma unroll
        for (int i = 0; i < Groups; ++i) {
            const int c = i * Steps + tid / (2 * N);
            v[i]        = c < Chunks && slot % N < Live ? src[c * Pitch + off] : 0.0F;
        }
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < Chunks; ++i) {
            sum += __shfl_sync(0xffffffffU, v[i / Steps], slot + (i % Steps) * (2 * N));
        }
        const float dot   = __shfl_sync(0xffffffffU, sum, (tid + N) & 31);
        const float inv   = tid < p.count ? rsqrtf(sum / p.hidden + 1e-6F) : 0.0F;
        const float score = tid < p.count ? dot * inv * rsqrtf(float(p.hidden)) : -INFINITY;
        float m           = score;
#pragma unroll
        for (int off = (Live == 2 ? 1 : Live == 4 ? 2 : 4); off; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
        const float e = tid < p.count ? expf(score - m) : 0.0F;
        float z       = 0.0F;
#pragma unroll
        for (int s = 0; s < Live; ++s) z += __shfl_sync(0xffffffffU, e, s);
        if (tid < Live) factor[tid] = tid < p.count ? e / z * inv : 0.0F;
    }
    __syncthreads();
    float a = 0.0F;
#pragma unroll
    for (int s = 0; s < Live; ++s) a += factor[s] * x[s];
    p.out[0][row] = __float2bfloat16(__fadd_rn(a, 0.0F));
}

// A warp reduces one 256-channel partial at a time. Use the same XOR
// trees and the same order within and between chunks as the two-stage mix.
template <int S, int Block>
__global__ void depth_mix_token_kernel(MixParams p, int chunks) {
    __shared__ float2 parts[S * 12];
    __shared__ float weight[S];
    const int lane  = threadIdx.x % 32;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * p.hidden;
    for (int i = threadIdx.x / 32; i < p.count * chunks; i += Block / 32) {
        const int st = i / chunks, c = i % chunks;
        const int start = c * kMixThreads + lane;
        const auto* x   = p.states[st] + base;
        float square = 0, dot = 0;
#pragma unroll
        for (int w = 0; w < kMixThreads / 32; ++w) {
            const int h   = start + w * 32;
            const float a = bf(x, h), q = p.query[h];
            square += warp_sum(a * a);
            dot += warp_sum(a * q);
        }
        if (lane == 0) parts[i] = {square, dot};
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float square = 0, dot = 0;
        if (lane < p.count) {
            for (int i = 0; i < chunks; ++i) {
                const auto v = parts[lane * chunks + i];
                square += v.x;
                dot += v.y;
            }
        }
        const float inv = rsqrtf(square / p.hidden + 1e-6F);
        const float score =
            lane < p.count ? dot * inv * rsqrtf(static_cast<float>(p.hidden)) : -INFINITY;
        const float maximum = warp_max(score);
        const float e       = lane < p.count ? expf(score - maximum) : 0.0F;
        float z             = 0;
#pragma unroll
        for (int st = 0; st < S; ++st) z += __shfl_sync(0xffffffffU, e, st);
        if (lane < p.count) weight[lane] = e / z * inv;
    }
    __syncthreads();
    for (int h = threadIdx.x; h < p.hidden; h += Block) {
        float sum = 0;
#pragma unroll
        for (int st = 0; st < S; ++st)
            if (st < p.count) sum += weight[st] * bf(p.states[st], base + h);
        p.out[0][base + h] = __float2bfloat16(sum);
    }
}

// Two kernels, a block a chunk of kMixThreads channels a token (9 blocks a token at H 2304, where
// one block a token took 9.8 us a call on the RTX 4090: its loop over H waited on the loads one
// after another). The first gathers every sum the weights need over its chunk (each state's sum of
// squares, its dot with every query) into `part`; the second adds the chunks' sums, takes the
// softmax, and writes its chunk of every output.
// Allocate shared storage in each entry point. Function-local shared variables
// can make nvlink charge unrelated static storage to these kernels under RDC.
template <int S, int Q>
__device__ __forceinline__ void mix_sums(const MixParams& p, float* part,
                                         float (*warp_part)[S * (Q + 1)]) {
    constexpr int kLive  = S * (Q + 1);
    constexpr int kWarps = kMixThreads / 32;
    const int chunk = blockIdx.x, chunks = gridDim.x, t = blockIdx.y;
    const int h             = chunk * kMixThreads + threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * p.hidden;
    float acc[kLive];
#pragma unroll
    for (int i = 0; i < kLive; ++i) { acc[i] = 0.0F; }
    if (h < p.hidden) {
        float qv[Q];
#pragma unroll
        for (int r = 0; r < Q; ++r) {
            qv[r] = r < p.queries ? p.query[static_cast<std::int64_t>(r) * p.hidden + h] : 0.0F;
        }
#pragma unroll
        for (int st = 0; st < S; ++st) {
            if (st < p.count) {
                const float x = bf(p.states[st], base + h);
                acc[st]       = x * x;
#pragma unroll
                for (int r = 0; r < Q; ++r) { acc[S + r * S + st] = x * qv[r]; }
            }
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < kLive; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0) { warp_part[warp][i] = v; }
    }
    __syncthreads();
    // Keep the full scratch pitch. The output stage reads all slots, so give
    // even the skipped states and queries defined zero values.
    if (threadIdx.x < kMixSums) {
        const int group = threadIdx.x / kInkling2MaxMixStates,
                  st    = threadIdx.x % kInkling2MaxMixStates;
        float sum       = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (group <= Q && st < S) { sum += warp_part[w][group * S + st]; }
        }
        part[(static_cast<std::int64_t>(t) * chunks + chunk) * kMixSums + threadIdx.x] = sum;
    }
}

template <int Live>
__device__ __forceinline__ void mix_out(const MixParams& p, const float* part, float* total,
                                        float (*weight)[Live]) {
    constexpr int S = kInkling2MaxMixStates;
    const int chunk = blockIdx.x, chunks = gridDim.x, t = blockIdx.y;
    if (threadIdx.x < kMixSums) {
        float sum = 0.0F;
        for (int c = 0; c < chunks; ++c) {
            sum += part[(static_cast<std::int64_t>(t) * chunks + c) * kMixSums + threadIdx.x];
        }
        total[threadIdx.x] = sum;
    }
    __syncthreads();
    // One warp per query, one lane per state. The denominator is still
    // accumulated in state order so the final BF16 output stays bit exact.
    const int query = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (query < p.queries) {
        const float scale = rsqrtf(static_cast<float>(p.hidden));
        const float inv   = lane < p.count ? rsqrtf(total[lane] / p.hidden + 1e-6F) : 0.0F;
        const float score = lane < p.count ? total[S + query * S + lane] * inv * scale : -INFINITY;
        const float m     = warp_max(score);
        const float e     = lane < p.count ? expf(score - m) : 0.0F;
        float z           = 0.0F;
#pragma unroll
        for (int st = 0; st < Live; ++st) { z += __shfl_sync(0xffffffffU, e, st); }
        if (lane < Live) { weight[query][lane] = lane < p.count ? e / z * inv : 0.0F; }
    }
    __syncthreads();
    const int h = chunk * kMixThreads + threadIdx.x;
    if (h >= p.hidden) { return; }
    const std::int64_t base = static_cast<std::int64_t>(t) * p.hidden;
    float x[Live];
#pragma unroll
    for (int st = 0; st < Live; ++st) { x[st] = st < p.count ? bf(p.states[st], base + h) : 0.0F; }
    for (int r = 0; r < p.queries; ++r) {
        float a = 0.0F;
#pragma unroll
        for (int st = 0; st < Live; ++st) { a += weight[r][st] * x[st]; }
        // Trailing zero-weight terms are all +0. Keep one for the sign of a
        // rounded negative zero in the last live state.
        if constexpr (Live < S) { a = __fadd_rn(a, 0.0F); }
        p.out[r][base + h] = __float2bfloat16(a);
    }
}

template <int S, int Q>
__global__ void depth_mix_sums_kernel(MixParams p, float* part) {
    __shared__ float partial[kMixThreads / 32][S * (Q + 1)];
    mix_sums<S, Q>(p, part, partial);
}

template <int Live>
__global__ void depth_mix_out_kernel(MixParams p, const float* part) {
    __shared__ float total[kMixSums], weight[kInkling2MaxMixQueries][Live];
    mix_out<Live>(p, part, total, weight);
}

// Independent CTAs consume the same two-stage partial format. Axis z is
// uniform within a block, including every shuffle and barrier.
template <int Q>
__global__ void depth_pair_sums_kernel(const __grid_constant__ MixParams msg,
                                       const __grid_constant__ MixParams attn, float* part,
                                       float* other) {
    if (blockIdx.z) {
        __shared__ float partial[kMixThreads / 32][4 * (Q + 1)];
        mix_sums<4, Q>(attn, other, partial);
    } else {
        __shared__ float partial[kMixThreads / 32][2 * (4 + 1)];
        mix_sums<2, 4>(msg, part, partial);
    }
}

// A paired grid has at most nine chunks. In the first warp each group
// sums the same state across chunks. Group zero provides square sums
// to the query groups. The other warps can fetch the inputs in parallel.
template <int Live, int Q>
__device__ __forceinline__ void pair_out(const MixParams& p, const float* part,
                                         float (*weight)[Live]) {
    static_assert((Q + 1) * Live <= 32 && (Live == 2 || Live == 4));
    const int tid = threadIdx.x, chunks = gridDim.x, t = blockIdx.y;
    const int h = t * p.hidden + blockIdx.x * kMixThreads + tid;
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) x[s] = s < p.count ? bf(p.states[s], h) : 0.0F;
    if (tid < 32) {
        const int group = tid / Live, st = tid % Live;
        const float* src = part + t * chunks * kMixSums;
        float sum        = 0.0F;
#pragma unroll
        for (int c = 0; c < 9; ++c) {
            if (c < chunks && group <= Q)
                sum += src[c * kMixSums + group * kInkling2MaxMixStates + st];
        }
        const float sq    = __shfl_sync(0xffffffffU, sum, st);
        const float scale = rsqrtf(float(p.hidden));
        const float inv   = st < p.count ? rsqrtf(sq / p.hidden + 1e-6F) : 0.0F;
        const float score = st < p.count ? sum * inv * scale : -INFINITY;
        float m           = score;
#pragma unroll
        for (int d = Live / 2; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        const float e = st < p.count ? expf(score - m) : 0.0F;
        float z       = 0.0F;
#pragma unroll
        for (int s = 0; s < Live; ++s) z += __shfl_sync(0xffffffffU, e, s, Live);
        if (group > 0 && group <= Q) weight[group - 1][st] = st < p.count ? e / z * inv : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        if (q < p.queries) {
            float v = 0.0F;
#pragma unroll
            for (int s = 0; s < Live; ++s) v += weight[q][s] * x[s];
            p.out[q][h] = __float2bfloat16(__fadd_rn(v, 0.0F));
        }
    }
}

// An independent request can also use the paired warp gather
// when all nine scratch chunks are present and full.
template <int Live>
__global__ void depth_gather_kernel(const __grid_constant__ MixParams p, const float* part) {
    __shared__ float weight[kInkling2MaxMixQueries][Live];
    pair_out<Live, kInkling2MaxMixQueries>(p, part, weight);
}

__global__ void depth_pair_out_kernel(const __grid_constant__ MixParams msg,
                                      const __grid_constant__ MixParams attn, const float* part,
                                      const float* other) {
    if (blockIdx.z) {
        __shared__ float weight[3][4];
        pair_out<4, 3>(attn, other, weight);
    } else {
        __shared__ float weight[4][2];
        pair_out<2, 4>(msg, part, weight);
    }
}

// ---------------------------------------------------------------------------------------------
// Whole-token mix. Keep the 256-channel sum boundaries and the
// eight-warp addition order, even when distributing over more warps.
template <int Live, int Q>
__global__ void depth_resident_kernel(const __grid_constant__ MixParams p) {
    constexpr int Threads = 384, H = 2304, Rows = H / Threads, Fields = Live * (1 + Q);
    static_assert(H % Threads == 0);
    constexpr int Pitch = Fields | 1;
    __shared__ float field[H / 32][Pitch], factor[Q][Live];
    const int tid = threadIdx.x, lane = tid % 32;
    const auto offset = std::int64_t(blockIdx.x) * H;
    float x[Rows][Live];
#pragma unroll
    for (int i = 0; i < Rows; i++) {
        const int col = tid + i * Threads;
        float q[Q];
#pragma unroll
        for (int j = 0; j < Q; j++) q[j] = p.query[col + j * H];
#pragma unroll
        for (int st = 0; st < Live; st++) {
            const float a  = st < p.count ? bf(p.states[st], offset + col) : 0.f;
            x[i][st]       = a;
            const float sq = warp_sum(a * a);
            if (lane == 0) field[col / 32][st] = sq;
#pragma unroll
            for (int j = 0; j < Q; j++) {
                const float dot = warp_sum(a * q[j]);
                if (lane == 0) field[col / 32][st + (j + 1) * Live] = dot;
            }
        }
    }
    __syncthreads();
    if (tid < 9 * Fields) {
        const int c = tid / Fields, which = tid % Fields;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) sum += field[c * 8 + w][which];
        field[c * 8][which] = sum;
    }
    __syncthreads();
    if (tid < 32 * Q) {
        const int q = tid / 32;
        float sq = 0.f, dot = 0.f;
        if (lane < p.count) {
#pragma unroll
            for (int c = 0; c < 9; c++) {
                sq += field[c * 8][lane];
                dot += field[c * 8][(q + 1) * Live + lane];
            }
        }
        const float inv   = rsqrtf(sq / p.hidden + 1.e-6f);
        const float score = lane < p.count ? dot * inv * rsqrtf(float(p.hidden)) : -INFINITY;
        const float top   = warp_max(score);
        const float e     = lane < p.count ? expf(score - top) : 0.f;
        float z           = 0.f;
#pragma unroll
        for (int j = 0; j < Live; j++) z += __shfl_sync(0xffffffffU, e, j);
        if (lane < Live) factor[q][lane] = lane < p.count ? e / z * inv : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Q; q++) {
#pragma unroll
        for (int row = 0; row < Rows; row++) {
            float y = 0.f;
#pragma unroll
            for (int j = 0; j < Live; j++) { y += factor[q][j] * x[row][j]; }
            y                                      = __fadd_rn(y, 0.f);
            p.out[q][offset + row * Threads + tid] = __float2bfloat16(y);
        }
    }
}

struct Input{
 int H,T,C,Q,D;
 Buf<B> input,out;
 Buf<float> query,part;
 MixParams p{};
 std::vector<B> x;
 std::vector<float> q;
 Input(int h,int t,int count,int queries):H(h),T(t),C(count),Q(queries),D(h*t),
    input(C*D),out(Q*D),query(Q*H),part(((H+255)/256)*T*60),x(input.n),q(vals<float>(query.n,.5f)){
    auto block=vals<B>(4093,.75f);
    for(size_t i=0;i<x.size();++i)x[i]=block[i%block.size()];
    input.up(x);query.up(q);
    p.hidden=H;p.queries=Q;p.count=C;p.query=query.p;
    for(int i=0;i<C;++i)p.states[i]=input.p+i*D;
    for(int i=0;i<Q;++i)p.out[i]=out.p+i*D;
 }
 void validate(const std::vector<B>& gold)const{
   for(int t=0;t<T;++t){
    if(t>2&&t+1<T&&t!=T/2&&t!=T/3)continue;
    double factor[12],score[12];
    for(int j=0;j<Q;++j){
     double top=-1e30,total=0;
     for(int i=0;i<C;++i){
      double dot=0,sq=0;
      for(int h=0;h<H;++h){
       double v=float(x[i*D+t*H+h]);
       dot+=v*q[j*H+h];sq+=v*v;
      }
      factor[i]=1./std::sqrt(sq/H+1e-6);
      score[i]=dot*factor[i]/std::sqrt(double(H));top=std::max(top,score[i]);
     }
     for(int i=0;i<C;++i)total+=std::exp(score[i]-top);
     for(int i=0;i<C;++i)factor[i]*=std::exp(score[i]-top)/total;
     for(int h=0;h<H;++h){
      double v=0;
      for(int i=0;i<C;++i)v+=double(float(x[i*D+t*H+h]))*factor[i];
      VALID(std::abs(v-float(gold[j*D+t*H+h])) <= .00005+.005*std::abs(v));
     }
    }
   }
 }
};

void all_saves(int T) {
    constexpr int H=2304;
    int n=T*H;
    Input x(H,T,5,1);
    Buf<B> pending(4*n),held(7*n);
    pending.up(vals<B>(4*n));
    auto issue=[&](bool candidate){
        auto p=x.p;
        if(!candidate){
            auto cp=[&](int dst,const B* src){
                CK(cudaMemcpyAsync(held.p+n*dst,src,size_t(n)*2,cudaMemcpyDeviceToDevice,s));
            };
            // Slot 4: prelude. 5: bank[0]. 6: bank_out.
            cp(0,p.states[0]);                       // layer 0
            cp(4,p.states[1]);                       // prelude
            for(int pass=0;pass<3;++pass){
                if(pass){
                    cp(5,held.p+2*n);                 // inner core boundary
                    cp(6,pending.p+n*(2*pass-1));     // preceding pass output
                }
                cp(1,pass?held.p+4*n:p.states[1]);    // layer 6
                cp(2,pass==2?p.states[2]:pending.p+2*pass*n); // layer 12
            }
            cp(3,p.states[3]);                       // layer 18
            for(int j=0;j<4;++j)p.states[j]=held.p+n*j;
        }
        dim3 grid(9,T);
        if(T>=2*sms)depth_mix_token_kernel<6,512><<<T,512,0,s>>>(p,9);
        else if(T<=16) {
            depth_short_sums<6><<<grid,256,0,s>>>(p,x.part.p);
            depth_short_out<6><<<grid,256,0,s>>>(p,x.part.p);
        }else{
            depth_mix_sums_kernel<6,1><<<grid,256,0,s>>>(p,x.part.p);
            depth_mix_out_kernel<6><<<grid,256,0,s>>>(p,x.part.p);
        }
    };
    std::vector<B> gold;
    ::check(issue,[&](bool candidate){
        auto y=x.out.get();
        if(candidate)compare(y,gold);
        else{gold=y;x.validate(gold);x.out.reset();}
    });
    bench("w24f",T,5,1,13,0,T>=512?3:12,issue);
}

void restart(int T){
    constexpr int H=2304;
    int n=T*H;
    Input x(H,T,2,4),y(H,T,2,1);
    Buf<B> bank(2*n);
    auto issue=[&](bool candidate){
        auto m=x.p,a=y.p;
        if(!candidate)for(int j=0;j<2;++j){
            CK(cudaMemcpyAsync(bank.p+j*n,m.states[j],size_t(n)*2,cudaMemcpyDeviceToDevice,s));
            m.states[j]=bank.p+j*n;
        }
        if(T<=16&&T<2*sms){
            dim3 grid(9,T,2);
            depth_pair_sums_kernel<1><<<grid,256,0,s>>>(m,a,x.part.p,y.part.p);
            depth_pair_out_kernel<<<grid,256,0,s>>>(m,a,x.part.p,y.part.p);
        }else{
            dim3 grid(9,T);
            if(T>=4*sms)depth_resident_kernel<2,4><<<T,384,0,s>>>(m);
            else{
                depth_mix_sums_kernel<2,4><<<grid,256,0,s>>>(m,x.part.p);
                if(T<=2*sms)depth_gather_kernel<2><<<grid,256,0,s>>>(m,x.part.p);
                else depth_mix_out_kernel<2><<<grid,256,0,s>>>(m,x.part.p);
            }
            if(T>=2*sms)depth_mix_token_kernel<6,512><<<T,512,0,s>>>(a,9);
            else{
                depth_mix_sums_kernel<2,1><<<grid,256,0,s>>>(a,y.part.p);
                depth_mix_out_kernel<2><<<grid,256,0,s>>>(a,y.part.p);
            }
        }
    };
    std::vector<B> gx,gy;
    ::check(issue,[&](bool candidate){
        auto vx=x.out.get(),vy=y.out.get();
        if(candidate){compare(vx,gx);compare(vy,gy);}
        else{gx=vx;gy=vy;x.validate(gx);y.validate(gy);x.out.reset();y.out.reset();}
    });
    bench("w24f",T,2,4,2,1,T>=512?3:12,issue);
}
void run(){
    inkling_stream_planes();
    for(int t:{2,5,9,15,23,55,119,255,515,733,1331,2120,3073,4095}){all_saves(t);restart(t);}
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ink::run();CK(cudaStreamDestroy(s));return 0;}
