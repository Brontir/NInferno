#include "tim.cuh"
namespace test {
namespace pdl {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NINFERNO_HAS_PDL 1
#else
#define NINFERNO_HAS_PDL 0
#endif

__device__ __forceinline__ void trigger_dependents() {
#if NINFERNO_HAS_PDL
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {
#if NINFERNO_HAS_PDL
    cudaGridDependencySynchronize();
#endif
}

}
__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
struct Mamba2FoldRow {
    std::int32_t source_slot = 0;
    std::int32_t dest_slot   = 0;
    std::int32_t commit      = 0;
};
inline constexpr std::size_t kMamba2FoldMaxRows = 8;

struct ScanArgs {
    const __nv_bfloat16* xbc;
    std::int64_t ldxbc; // elements between columns of xbc
    const __nv_bfloat16* dt;
    std::int64_t lddt;
    const float* dt_bias;
    const float* a_log;
    const float* d;
    void* states; // FP32 or BF16 [N, P, H, S]: the scan kernel's StateT
    const std::int32_t* slots;
    __nv_bfloat16* y;         // null: no output (a fold)
    __nv_bfloat16* dt_record; // null: none
    int heads, head_dim, groups, state, row_tokens;
    int row_stride; // columns between rows' first columns
    int store;      // write the final state back
    int tile;       // tokens staged in shared memory at a time
    float dt_min, dt_max;
    // A fold: rows given by value (source, dest, commit) instead of slots / row_tokens.
    int fold;
    // Launched as a programmatic dependent of the conv: the state loads go out under the conv's
    // tail, and the wait comes before the first read of xbc or dt.
    int pdl;
    Mamba2FoldRow rows[kMamba2FoldMaxRows];
    const __nv_bfloat16* conv_record;
    __nv_bfloat16* conv_states;
};

// One CTA per (head, run of `rows` p values, row of the batch): a group of tpp = N / EPT lanes owns
// one p, lane q of it the state entries n = q + e * tpp (a warp's loads and stores of the state are
// whole 128-byte lines). The split over p keeps the SMs busy at decode, where one CTA per head
// left most of them idle.
// The recurrent state is stored as FP32, BF16 or FP16 (--state-dtype); the recurrence runs in FP32
// registers either way and rounds once on the store.
__device__ __forceinline__ float load_state(const float* p) { return *p; }
__device__ __forceinline__ float load_state(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float load_state(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ void store_state(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_state(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
// FP16 saturates at its largest finite value instead of rounding to infinity; NaN stays NaN.
__device__ __forceinline__ void store_state(__half* p, float v) {
    *p = __float2half_rn(v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// A single-token scan has no next tile. Every eight lanes own one output.
// Read the shared B/C column directly and keep the original per-lane and
// butterfly orders, including the state's rounding after the output.
template <class StateT>
__global__ void scan_one_kernel(ScanArgs a) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int kLanes = 8, kState = 128, kItems = kState / kLanes;
    const int h = blockIdx.x, b = blockIdx.z, lane = threadIdx.x % kLanes;
    const int p     = (blockIdx.y * blockDim.x + threadIdx.x) / kLanes;
    const int inner = a.heads * a.head_dim;
    const int g     = h / (a.heads / a.groups);
    const int row   = h * a.head_dim + p;
    auto* s         = static_cast<StateT*>(a.states) +
              (static_cast<std::int64_t>(a.slots[b]) * inner + row) * kState + lane;
    float r[kItems];
#pragma unroll
    for (int e = 0; e < kItems; ++e) r[e] = load_state(s + e * kLanes);
    const float A = -__expf(a.a_log[h]), D = a.d[h], dtb = a.dt_bias[h];
    pdl::wait_for_dependencies();
    const auto* column = a.xbc + b * a.ldxbc;
    const auto* bv     = column + inner + g * kState + lane;
    const auto* cv     = bv + a.groups * kState;
    const float v      = bf(a.dt[b * a.lddt + h]) + dtb;
    float dt           = v > 20.0F ? v : log1pf(__expf(v));
    dt                 = fmaxf(dt, a.dt_min);
    if (a.dt_max > 0.0F) dt = fminf(dt, a.dt_max);
    const float decay = __expf(dt * A);
    const float x = bf(column[row]), dx = dt * x;
    float acc = 0.0F;
#pragma unroll
    for (int e = 0; e < kItems; ++e) {
        r[e] = fmaf(r[e], decay, dx * bf(bv[e * kLanes]));
        acc  = fmaf(r[e], bf(cv[e * kLanes]), acc);
    }
#pragma unroll
    for (int off = kLanes / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffU, acc, off);
    if (lane == 0)
        a.y[static_cast<std::int64_t>(b) * inner + row] = __float2bfloat16_rn(fmaf(D, x, acc));
#pragma unroll
    for (int e = 0; e < kItems; ++e) store_state(s + e * kLanes, r[e]);
}

template <class StateT>
__global__ void permuted_kernel(ScanArgs a) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int kLanes = 8, kState = 128, kItems = kState / kLanes;
    const int h = blockIdx.y, b = blockIdx.z, lane = threadIdx.x % kLanes;
    const int p     = (blockIdx.x * blockDim.x + threadIdx.x) / kLanes;
    const int inner = a.heads * a.head_dim;
    const int g     = h / (a.heads / a.groups);
    const int row   = h * a.head_dim + p;
    auto* s         = static_cast<StateT*>(a.states) +
              (static_cast<std::int64_t>(a.slots[b]) * inner + row) * kState + lane;
    float r[kItems];
#pragma unroll
    for (int e = 0; e < kItems; ++e) r[e] = load_state(s + e * kLanes);
    const float A = -__expf(a.a_log[h]), D = a.d[h], dtb = a.dt_bias[h];
    pdl::wait_for_dependencies();
    const auto* column = a.xbc + b * a.ldxbc;
    const auto* bv     = column + inner + g * kState + lane;
    const auto* cv     = bv + a.groups * kState;
    const float v      = bf(a.dt[b * a.lddt + h]) + dtb;
    float dt           = v > 20.0F ? v : log1pf(__expf(v));
    dt                 = fmaxf(dt, a.dt_min);
    if (a.dt_max > 0.0F) dt = fminf(dt, a.dt_max);
    const float decay = __expf(dt * A);
    const float x = bf(column[row]), dx = dt * x;
    float acc = 0.0F;
#pragma unroll
    for (int e = 0; e < kItems; ++e) {
        r[e] = fmaf(r[e], decay, dx * bf(bv[e * kLanes]));
        acc  = fmaf(r[e], bf(cv[e * kLanes]), acc);
    }
#pragma unroll
    for (int off = kLanes / 2; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffU, acc, off);
    if (lane == 0)
        a.y[static_cast<std::int64_t>(b) * inner + row] = __float2bfloat16_rn(fmaf(D, x, acc));
#pragma unroll
    for (int e = 0; e < kItems; ++e) store_state(s + e * kLanes, r[e]);
}

}

template<class S>
void run(int H,int P,int B,int type){
 int G=8, inner=H*P, ld=inner+G*256,N=inner*128;
 int count=(B+1)*N+16;
 int copies=min(128, max(2, (128*1024*1024)/(B*N*int(sizeof(S)))+1));
 Buf<S> state(count);
 S* bank;CK(cudaMalloc(&bank,size_t(count)*copies*sizeof(S)));
 CK(cudaMemsetAsync(bank,0,size_t(count)*copies*sizeof(S),ST));
 int seq=0;
 Buf<bf> x(ld*B),dt(H*B),y(inner*B+8);x.fillbf();dt.fillbf();
 Buf<float> bias(H),aa(H),dd(H);
 Buf<int> slots(B);
 for(int j=0;j<B;++j)slots.cpu[j]=B-j;slots.put();
 for(auto t:{&bias,&aa,&dd}){for(auto&v:t->cpu)v=(int(rng()%2049)-1024)/2048.f;t->put();}
 for(auto&v:state.cpu)v=S((int(rng()%2049)-1024)/1024.f);
 auto init=state.cpu;
 test::ScanArgs a{x.d,ld,dt.d,H,bias.d,aa.d,dd.d,state.d,slots.d,y.d,nullptr,H,P,G,128,1,1,1,1,.05f,1.25f};
 vector<S> rc;vector<bf> ry;
 Jobs jobs;
 jobs.emplace_back("stock",[&]{a.states=(seq<0?state.d:bank+size_t(count)*seq);seq++;test::scan_one_kernel<S><<<dim3(H,P/32,B),256,0,ST>>>(a);});
 jobs.emplace_back("sub64",[&]{a.states=(seq<0?state.d:bank+size_t(count)*seq);seq++;test::scan_one_kernel<S><<<dim3(H,P/8,B),64,0,ST>>>(a);});

 auto key=to_string(H)+"-"+to_string(P)+"-"+to_string(B)+"-"+to_string(type);
 bench("scan",key,jobs,[&]{seq=-1;state.cpu=init;state.put();y.clear();},[&]{
   state.get();y.get();
   if(rc.empty()){rc=state.cpu;ry=y.cpu;}
   EQ(!memcmp(rc.data(),state.cpu.data(),rc.size()*sizeof(S)),0);
   EQ(!memcmp(ry.data(),y.cpu.data(),ry.size()*2),1);
   EQ(!memcmp(rc.data(),init.data(),N*sizeof(S)),2);
   EQ(!memcmp(rc.data()+N*(B+1),init.data()+N*(B+1),16*sizeof(S)),3);
   for(int i=0;i<8;i++)EQ(!memcmp(&ry[B*inner+i],"\301\301",2),i);
   for(int b=0;b<B;++b)for(int j=0;j<inner;j+=17){
     int h=j/P,g=h/(H/G),s=(slots.cpu[b]*inner+j)*128;double v=float(dt.cpu[b*H+h])+bias.cpu[h];
     double step=min(1.25,max(.05,log1p(exp(v)))),decay=exp(-step*exp(aa.cpu[h])),px=float(x.cpu[b*ld+j]);
     double acc=dd.cpu[h]*px;
     for(int i=0;i<128;++i){
       double z=float(init[s+i])*decay+step*px*float(x.cpu[b*ld+inner+g*128+i]);
       EQ(abs(z-float(state.cpu[s+i]))<=(type==0?.000003:type==1?.004:.0006)*(abs(z)+.0001)+.000003,i);
       acc+=z*float(x.cpu[b*ld+inner+g*128+G*128+i]);
     }
     EQ(abs(acc-float(ry[b*inner+j]))<.005*abs(acc)+.0005,j);
   }
 },copies,2);
 CK(cudaFree(bank));
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int B:{1,2,4,8})for(int H:{32,48,64,96,128})for(int P:{64,128}){
   if(B*H*P>65536)continue;

   run<bf>(H,P,B,1);
   run<__half>(H,P,B,2);
 }
}
