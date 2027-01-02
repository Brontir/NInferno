#include "tim.cuh"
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


// Head and token are independent launch coordinates.
__global__ void gdn_gating_strip(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g,float* beta,int heads,int tokens){
    const int h=threadIdx.x;
    const float scale=-expf(a_log[h]),bias=dt_bias[h];

        const int t=blockIdx.x*blockDim.y+threadIdx.y;
        if(t>=tokens)return;
        const auto i=std::int64_t(t)*heads+h;
        const float b=__bfloat162float(ba[i*2-h]);
        const float a=__bfloat162float(ba[i*2-h+heads])+bias;
        const float sp=a>20.0F?a:log1pf(expf(a));
        g[i]=scale*sp;
        beta[i]=1.0F/(1.0F+expf(-b));
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}
int sm;
void ggtest(int h,int t){
 int n=h*t;
 Buf<bf> x(2*n);Buf<float>w(2*h),o(2*n+64);x.fillbf();
 for(float&v:w.cpu)v=(int(rng()%2049)-1024)/512.f;w.put();
 for(int i=0;i<2*n;i+=71)x.cpu[i]=__float2bfloat16((int(rng()%401)-200)/2.f);x.put();
 Jobs jobs;
 auto add=[&](string name,int b,int steps,auto f){int rows=b/h;jobs.push_back({name,[&,steps,rows,f]{
 const auto dim=steps?dim3(h,rows):dim3(256);
 int grid=steps?(t+rows*steps-1)/(rows*steps):(n+255)/256;
 f<<<grid,dim,0,ST>>>(x.d,w.d,w.d+h,o.d,o.d+n,h,t);
 }});};
 if(n<=4096&&h>=16&&h<=64&&h%16==0)add("stock",128,1,gdn_gating_kernel<true>);
 else add("stock",256,0,gdn_gating_kernel<false>);

 if(h>=16&&h<=128&&h%8==0&&n>4096&&n>=512*sm){
     add("strip",256,1,gdn_gating_strip);add("reuse",256,1,gdn_gating_kernel<true>);
 }else jobs.push_back({"same",jobs[0].second});
 vector<float>ref;bench("gdn",to_string(h)+"-"+to_string(t)+"-"+to_string(sm),jobs,[&]{o.clear();},[&]{compare(o,ref);},t<512?24:8,3);
}


int main(int argc,char** argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
 for(int h:{8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136}){
  int b=(sm*512+h-1)/h;
  vector<int> ts{1,4096/h,4096/h+1,b-1,b,b+1,256,512,1024,1536,2048,3072,4096,6144,8192,12288};
  sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
  for(int t:ts)ggtest(h,t);
 }
 finish();
}
