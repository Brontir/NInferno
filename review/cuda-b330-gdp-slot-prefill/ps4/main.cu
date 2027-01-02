#include "ops/linear_attention/gated_delta_net/recurrent.cuh"
#include "ops/linear_attention/gated_delta_net/fold.cuh"
#include "tim.cuh"
namespace ninferno::ops::detail::gated_delta_net {
namespace {
constexpr int kThreads=256;
template <bool NormalizeInputs, class StateT = float>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_bf16_lanes_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                const float* __restrict__ beta,
                                const StateT* __restrict__ state_read,
                                StateT* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                std::int32_t width, head_map heads, float scale) {
    const DirectAccess<StateT> access{q,           k,   v,     g,     beta, state_read,
                                      state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    const int lane = coord.lane, warp = coord.warp;
    // Lanes 0 and 4 of each half warp publish the two output rows.
    const int own = warp * kDvPerWarp + (lane >> 4) * 2 + ((lane >> 2) & 1);
    const int row = coord.state_tile * kBlockDv + own;
    LaneState state;
    load_lanes(state, access.state_read_base(coord), coord.dv_base, lane);
    pdl::wait_for_dependencies();
    constexpr int Tokens = kDirectStageTokens;
    __shared__ __align__(16) __nv_bfloat16 qbuf[Tokens][kStateDim], kbuf[Tokens][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 vbuf[Tokens][kBlockDv];
    __shared__ __align__(16) float factor[Tokens][4];
    static_assert(Tokens <= kWarpSize * kNumWarps / 2);
    for (int first = 0; first < width;) {
        const int count = min(Tokens, width - first);
        const int tid   = warp * kWarpSize + lane;
        if (tid < count) {
            const auto gate = access.load_gate(coord, first + tid);
            factor[tid][0]  = expf(gate.g);
            factor[tid][1]  = gate.beta;
        }
        if (tid < 2 * count) {
            const int pos = tid / 2, shift = (tid & 1) * 8;
            store_vec(vbuf[pos] + shift, load_vec<uint4>(access.value_ptr(coord, first + pos) +
                                                         coord.state_tile * kBlockDv + shift));
        }
        // Place both halves of each vector together. Normalize once per
        // column and block, in the same XOR order as the direct recurrence.
        for (int pos = warp; pos < count; pos += kNumWarps) {
            const auto key = load_raw_qk_lane(access.key_ptr(coord, first + pos), coord.dqk_base);
            const auto query =
                load_raw_qk_lane(access.query_ptr(coord, first + pos), coord.dqk_base);
            store_vec(kbuf[pos] + lane_place(lane), key.bits);
            store_vec(qbuf[pos] + lane_place(lane), query.bits);
            float nk = 1.0f, nq = scale;
            if constexpr (NormalizeInputs) {
                float sums[2] = {};
#pragma unroll
                for (int c = 0; c < kQkPerLane; c++) {
                    sums[0] += key.value[c] * key.value[c];
                    sums[1] += query.value[c] * query.value[c];
                }
                warp_sum_all(sums);
                nk = rsqrtf(sums[0] + kQkL2NormEps);
                nq = rsqrtf(sums[1] + kQkL2NormEps) * scale;
            }
            if (lane == 0) {
                factor[pos][2] = nk;
                factor[pos][3] = nq;
            }
        }
        __syncthreads();
        LaneVector key, query;
        float sums[4]{};
        load_lane_vector(key, kbuf[0], lane);
        lane_products(state, key, sums + 2);
        float mine = mix_sum(sums, lane);
        // The current readout and the next key product share this state.
        // Leave the sums for the next update in the upper two quarters of each half warp.
#pragma unroll 4
        for (int pos = 0; pos < count; pos++) {
            const auto gate = load_vec<float4>(factor[pos]);
            lane_transition(state, state, key, gate, mine, __bfloat162float(vbuf[pos][own]), lane,
                            8, 4);
            load_lane_vector(query, qbuf[pos], lane);
            lane_products(state, query, sums);
            if (pos + 1 < count) {
                load_lane_vector(key, kbuf[pos + 1], lane);
                lane_products(state, key, sums + 2);
            }
            mine = mix_sum(sums, lane);
            if ((lane & 11) == 0)
                access.output_ptr(coord, first + pos)[row] = __float2bfloat16(mine * gate.w);
        }
        __syncthreads();
        first += count;
    }
    store_lanes(state, access.state_write_base(coord), coord.dv_base, lane);
}
__global__ void state_copy_kernel(float* __restrict__ pool, std::int64_t slot_floats,
                                  const int* __restrict__ slots, int row, float* __restrict__ tmp,
                                  bool to_tmp) {
    float* s = pool + static_cast<std::int64_t>(slots[row]) * slot_floats;
    // 128 x 128 FP32 lanes per head. The arena and every slot start aligned.
    auto* slot = reinterpret_cast<float4*>(s);
    auto* buf  = reinterpret_cast<float4*>(tmp);
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < slot_floats / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        if (to_tmp) {
            buf[i] = slot[i];
        } else {
            slot[i] = buf[i];
        }
    }
}

int grid_for(std::size_t n) {
    return static_cast<int>(std::min<std::size_t>((n + kThreads - 1) / kThreads, 4096));
}


template <bool Commit>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_row_kernel(DirectAccess<float> access, const int* slots, int steps, int value_dim,
                   int first_row) {
    const auto coord = access.coordinates();
    if (coord.dv_base >= value_dim) return;
    const auto row    = blockIdx.y + first_row;
    const auto offset = std::int64_t(row) * access.width * access.heads.H_v;
    const auto plane  = std::int64_t(slots[row]) * access.heads.H_v * kStateDim * kStateDim;
    access.state_read += plane;
    if constexpr (Commit) access.state_write += plane;
    access.q += offset * kStateDim;
    access.k += offset * kStateDim;
    access.v += offset * kStateDim;
    access.g += offset;
    access.beta += offset;
    access.out += offset * kStateDim;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    int end = steps;
    for (int t = 0; t < access.width; ++t) {
        const auto gate  = access.load_gate(coord, t);
        const auto key   = load_raw_qk_lane(access.key_ptr(coord, t), coord.dqk_base);
        const auto value = load_value_lane(access.value_ptr(coord, t), coord.lane, coord.dv_base);
        apply_gdn_transition<true>(state, key.value, value.value, gate.g, gate.beta);
        if (t + 1 == end) {
            OutputEffects::publish_output<true>(state, access, coord, t);
            end += steps;
        }
    }
    if constexpr (Commit) store_state_tile(state, access.state_write_base(coord), coord);
}
void trial(int H,int tokens,int steps,int B,int alias,int sms){
 int n=tokens*steps, sz=128*128*H,L=128*H*n*B;
 Buf<bf> q(L),k(L),v(L),o(L);q.fillbf();k.fillbf();v.fillbf();
 Buf<float> pool(sz*(B+2)),tmp(sz),g(H*n*B),b(H*n*B);
 Buf<int> slots(B);
 for(int j=0;j<B;j++)slots.cpu[j]=alias?1:B-j;
 slots.put();
 for(float& x:pool.cpu)x=(int(rng()%2049)-1024)/2048.f;
 for(float& x:g.cpu)x=-float(rng()%256)/256;
 for(float& x:b.cpu)x=float(rng()%256)/256;
 for(int j=0;j<H*n*B;++j){
  for(int d=64;d<128;d++)v.cpu[j*128+d]=__float2bfloat16(0.f);
  if((j/H+1)%steps)for(int d=0;d<128;++d)q.cpu[j*128+d]=__float2bfloat16(0.f);
 }
 q.put();v.put();g.put();b.put();
 auto orig_pool=pool.cpu;
 auto reset=[&]{pool.cpu=orig_pool;pool.put();o.clear();};
 auto heads=head_map::of(H,H);float sc=1.f/sqrtf(128.f);
 dim3 grid(H,1,kStateDim/kBlockDv),block(kWarpSize,kNumWarps);
 fn stock=[&]{
  for(int j=0;j<B;j++){
   int a=j*n*H;
   state_copy_kernel<<<grid_for(sz/4),kThreads,0,ST>>>(pool.d,sz,slots.d,j,tmp.d,true);
   auto kernel=n>6 && grid.x*grid.z>sms ? recurrent_bf16_lanes_kernel<true,float>:recurrent_bf16_staged_kernel<true,float>;
   kernel<<<grid,block,0,ST>>>(q.d+a*128,k.d+a*128,v.d+a*128,g.d+a,b.d+a,tmp.d,tmp.d,o.d+a*128,n,heads,sc);
   state_copy_kernel<<<grid_for(sz/4),kThreads,0,ST>>>(pool.d,sz,slots.d,j,tmp.d,false);
  }
 };
 fn direct=[&]{
  DirectAccess<float> a{q.d,k.d,v.d,g.d,b.d,pool.d,pool.d,o.d,heads,n,sc};
  for(int j=0;j<B;++j)gdp_row_kernel<true><<<grid,block,0,ST>>>(a,slots.d,steps,kStateDim,j);
 };
 vector<float> gold;
 vector<bf> val;
 auto verify=[&]{
  o.get();pool.get();
  if(gold.empty()){gold=pool.cpu;val=o.cpu;return;}
  EQ(!memcmp(gold.data(),pool.cpu.data(),gold.size()*4),H);
  for(int j=0;j<B*n;j++){
   int start=j*128*H;
   if((j+1)%steps==0)EQ(!memcmp(val.data()+start,o.cpu.data()+start,128*H*2),j);
   else for(int i=start;i<start+128*H;i++){
    unsigned short raw;memcpy(&raw,o.cpu.data()+i,2);EQ(raw==0xc1c1,i);
    EQ(float(val[i])==0.f,i);
   }
  }
 };
 bench("gdp",std::to_string(H)+"-"+std::to_string(tokens)+"-"+std::to_string(steps)+"-"+std::to_string(B)+"-"+std::to_string(alias),{{"stock",stock},{"direct",direct}},reset,verify,B==1?5:2,3);
}
}}
int main(int argc,char** argv){
 start(argc,argv);
 int sms=0;CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 for(int h:{4,8,12,16,24,32,48})for(int b:{1,2,3,4,8})for(int steps:{2,3})
 for(int n=2;n*steps<=6;n++)for(int alias=0;alias<=(b>1);alias++)ninferno::ops::detail::gated_delta_net::trial(h,n,steps,b,alias,sms);
}
