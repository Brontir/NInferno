#include "tim.cuh"
constexpr int kQwen4PleConvHistory=9,kQwen4PleMaxNgram=3;
__device__ __forceinline__ int ancestor(const std::int32_t* parents, int t, int d) {
    if (parents == nullptr) { return t >= d ? t - d : -(d - t); }
    int cur = t;
    for (int i = 1; i <= d; ++i) {
        const int p = parents[cur];
        if (p < 0) { return -(d - i + 1); }
        cur = p;
    }
    return cur;
}

__global__ void ple_chain_commit_kernel(float* state, std::int64_t slot_stride,
                                        const std::int32_t* slots, const float* normalized,
                                        int channels, const std::int32_t* /*parents*/,
                                        const std::int32_t* tips, int T, const std::int32_t* tokens,
                                        std::int32_t* history, int entries) {
    static_assert(kQwen4PleConvHistory == 9);
    const int b   = blockIdx.y;
    const int tip = tips[b];
    if (tip < 0) return;
    const int slot     = slots ? slots[b] : b;
    const int distance = threadIdx.x / 32;
    const int c        = (blockIdx.x * 32 + threadIdx.x % 32) * 4;
    float* st          = state + slot * slot_stride + c;
    const float* end   = normalized + (std::int64_t(b) * T + tip) * channels + c;
    const float4 next =
        tip >= distance
            ? *reinterpret_cast<const float4*>(end - std::int64_t(distance) * channels)
            : *reinterpret_cast<const float4*>(st + std::int64_t(9 + tip - distance) * channels);
    __syncthreads();
    *reinterpret_cast<float4*>(st + std::int64_t(8 - distance) * channels) = next;
    if (history && blockIdx.x == 0 && threadIdx.x == 0) {
        static_assert(kQwen4PleMaxNgram == 3);
        auto* h   = history + std::int64_t(slot) * entries;
        auto* tok = tokens + std::int64_t(b) * T;
        if (entries == 2) h[1] = tip ? tok[tip - 1] : h[0];
        h[0] = tok[tip];
    }
}

__global__ void ple_commit_kernel(float* state, std::int64_t slot_stride, const std::int32_t* slots,
                                  const float* normalized, int channels,
                                  const std::int32_t* parents, const std::int32_t* tips, int T,
                                  const std::int32_t* tokens, std::int32_t* history, int entries) {
    const int b = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tip = tips[b];
    if (tip < 0) { return; }
    const int slot          = slots != nullptr ? slots[b] : b;
    const std::int32_t* par = parents != nullptr ? parents + std::int64_t(b) * T : nullptr;
    if (c < channels) {
        float* st = state + std::int64_t(slot) * slot_stride + c;
        // A negative cursor counts positions before the root. Walk backwards once,
        // reading the entire window before overwriting any of this channel's state.
        float next[kQwen4PleConvHistory];
        int row = tip;
#pragma unroll
        for (int m = kQwen4PleConvHistory - 1; m >= 0; --m) {
            next[m] = row >= 0 ? normalized[(std::int64_t(b) * T + row) * channels + c]
                               : st[std::int64_t(kQwen4PleConvHistory + row) * channels];
            row     = par != nullptr && row >= 0 ? par[row] : row - 1;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) { st[std::int64_t(m) * channels] = next[m]; }
    }
    if (history != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        std::int32_t* h = history + std::int64_t(slot) * entries;
        std::int32_t old[kQwen4PleMaxNgram - 1], next[kQwen4PleMaxNgram - 1];
        for (int e = 0; e < entries; ++e) { old[e] = h[e]; }
        for (int e = 0; e < entries; ++e) {
            const int an = ancestor(par, tip, e);
            next[e]      = an >= 0 ? tokens[std::int64_t(b) * T + an] : old[-an - 1];
        }
        for (int e = 0; e < entries; ++e) { h[e] = next[e]; }
    }
}
template<int Warps>
__global__ void ple_chain_tile_kernel(float* state, std::int64_t slot_stride,
                                        const std::int32_t* slots, const float* normalized,
                                        int channels, const std::int32_t* /*parents*/,
                                        const std::int32_t* tips, int T, const std::int32_t* tokens,
                                        std::int32_t* history, int entries) {
    static_assert(kQwen4PleConvHistory == 9);
    const int b   = blockIdx.y;
    const int tip = tips[b];
    if (tip < 0) return;
    const int slot     = slots ? slots[b] : b;
    static_assert(kQwen4PleConvHistory % Warps == 0);
    constexpr int groups = kQwen4PleConvHistory / Warps;
    const int c = (blockIdx.x * 32 + threadIdx.x % 32) * 4;
    float* st = state + slot * slot_stride + c;
    const float* end = normalized + (std::int64_t(b) * T + tip) * channels + c;

    // The token pair is independent of every plane. Issue it alongside the
    // window loads rather than waiting for the read-before-write barrier.
    const bool update = history && blockIdx.x == 0 && threadIdx.x == 0;
    int first = 0, second = 0;
    if (update) {
        const auto* tok = tokens + std::int64_t(b) * T;
        first = tok[tip];
        if (entries == 2) second = tip ? tok[tip-1] : history[std::int64_t(slot)*entries];
    }
    float4 next[groups];
#pragma unroll
    for(int i=0;i<groups;++i) {
        const int distance = threadIdx.x / 32 + Warps * i;
        next[i] = tip >= distance
              ? *reinterpret_cast<const float4*>(end - std::int64_t(distance) * channels)
              : *reinterpret_cast<const float4*>(st + std::int64_t(9 + tip - distance) * channels);
    }
    if constexpr(Warps > 1) __syncthreads();
#pragma unroll
    for(int i=0;i<groups;++i) {
        const int distance = threadIdx.x / 32 + Warps * i;
        *reinterpret_cast<float4*>(st + std::int64_t(8 - distance) * channels) = next[i];
    }
    if (update) {
        auto* h = history + std::int64_t(slot) * entries;
        if (entries == 2) h[1]=second;
        h[0]=first;
    }
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

void chain(int n,int B,int T,int entries,int mode){
 int S=B+2,A=n*10;
 Buf<float> state(S*A+16),u(B*T*n);
 Buf<int> tokens(B*T),tip(B),history(2*S+8),slots(B);
 state.randomize();u.randomize();tokens.randomize();history.randomize();
 auto pp=state.cpu,fr=pp;auto old=history.cpu,fh=old;
 for(int b=0;b<B;++b){
   int r=mode==0?0:mode==1?T-1:(b%5==1?-1:int(rng()%T));
   tip.cpu[b]=r;slots.cpu[b]=S-1-b;int slot=slots.cpu[b];
   if(r<0)continue;
   for(int a=0;a<9;a++){
     int row=r-8+a;
     auto src=row>=0?u.cpu.data()+(b*T+row)*n:pp.data()+slot*A+(9+row)*n;
     memcpy(fr.data()+slot*A+a*n,src,4*n);
   }
   for(int e=0;e<entries;e++)fh[slot*entries+e]=r>=e?tokens.cpu[b*T+r-e]:old[slot*entries+e-r-1];
 }
 slots.put();tip.put();Jobs fs;
 auto add=[&](string name,int width,int block,auto f){fs.push_back({name,[&,f,width,block]{
  f<<<dim3(n/width,B),block,0,ST>>>(state.d,A,slots.d,u.d,n,nullptr,tip.d,T,tokens.d,entries?history.d:nullptr,entries);
 }});};
 if(n*B<=32768)add("stock",128,288,ple_chain_commit_kernel);
 else add("stock",256,256,ple_commit_kernel);
 int l2;CK(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0));
 bool active = n*B>32768 && 80LL*n*B<=l2;
 if(active){
  add("t9",128,288,ple_chain_tile_kernel<9>);
  add("existing",128,288,ple_chain_commit_kernel);
 }else if(n*B<=32768)add("same",128,288,ple_chain_commit_kernel);
 else add("same",256,256,ple_commit_kernel);
 bench("chain",to_string(B)+"-"+to_string(n)+"-"+to_string(T)+"-"+to_string(entries)+"-"+to_string(mode),fs,[&]{
  state.cpu=pp;state.put();history.cpu=old;history.put();
 },[&]{compare(state,fr);compare(history,fh);},B<=4?12:4,3);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int b:{2,3,4,5,7,8,12,16,24})for(int n:{8192,10240,12288})for(int t:{5,11})for(int e:{0,1,2})for(int m:{0,1,2})chain(n,b,t,e,m);
 finish();
}
