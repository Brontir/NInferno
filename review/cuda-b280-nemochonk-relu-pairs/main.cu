#include "tim.cuh"
__global__ void relu2_kernel(__nv_bfloat16* __restrict__ x, std::size_t n, float clamp) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        float v = __bfloat162float(x[i]);
        if (clamp > 0.0F) { v = clamp * tanhf(v / clamp); }
        v    = fmaxf(v, 0.0F);
        x[i] = __float2bfloat16(v * v);
    }
}

template<int Pairs, bool Clamp>
__global__ void relu_packets(__nv_bfloat162* x,std::size_t n,float clamp) {
    for(std::size_t i=(blockIdx.x*std::size_t(blockDim.x)+threadIdx.x)*Pairs;i<n;i+=std::size_t(gridDim.x)*blockDim.x*Pairs) {
        struct alignas(4*Pairs) Block {__nv_bfloat162 p[Pairs];};
        auto v=*reinterpret_cast<const Block*>(x+i);
#pragma unroll
        for(int p=0;p<Pairs;p++){
            if constexpr(Clamp) {
                float2 z=__bfloat1622float2(v.p[p]);
                const float a=fmaxf(clamp*tanhf(z.x/clamp),0.f);
                const float b=fmaxf(clamp*tanhf(z.y/clamp),0.f);
                v.p[p]=__floats2bfloat162_rn(a*a,b*b);
            } else {
                const auto z=__hmax2(v.p[p],__float2bfloat162_rn(0.f));
                v.p[p]=__hmul2(z,z);
            }
        }
        *reinterpret_cast<Block*>(x+i)=v;
    }
}

void rbench(string which,string use,Jobs fs,fn reset,fn verify,int steps,int iters,fn reload){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();gs.push_back(new Graph(p.second,steps));}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(gs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   CK(cudaGraphLaunch(gs[i]->exe,ST));
   reload();CK(cudaEventRecord(a,ST));
   for(int j=0;j<iters;j++)CK(cudaGraphLaunch(gs[i]->exe,ST));
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/(steps*iters);
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",which.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);for(auto g:gs)delete g;CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}

void run(int width,int T,int cap){
 int N=width*T;
 int steps=min(32, max(2, (16<<20)/N));
 Buf<bf> x(N*steps+8),src(N*steps+8);
 for(int i=0;i<N;i++){
   src.cpu[i]=bf(float(int(rng()%2049)-1024)/512.f);
   if(width==65536){uint16_t u=uint16_t(i);memcpy(&src.cpu[i],&u,2);}
 }
 for(int i=1;i<steps;i++)copy_n(src.cpu.begin(),N,src.cpu.begin()+i*N);
 src.put();
 auto reload=[&]{CK(cudaMemcpyAsync(x.d,src.d,src.cpu.size()*2,cudaMemcpyDeviceToDevice,ST));};
 auto blocks=[](int n){return min(4096,(n+255)/256);};
 int pos=0;Jobs jobs;
 jobs.emplace_back("stock",[&]{relu2_kernel<<<blocks(N),256,0,ST>>>(x.d+N*pos++,N,float(cap));});
 jobs.emplace_back("p2",[&]{constexpr int P=2;auto* t=reinterpret_cast<b2*>(x.d+N*pos++);if(cap)relu_packets<P,true><<<blocks(N/(2*P)),256,0,ST>>>(t,N/2,float(cap));else relu_packets<P,false><<<blocks(N/(2*P)),256,0,ST>>>(t,N/2,0.f);});

 vector<bf> ref;
 auto key=to_string(width)+"-"+to_string(T)+"-"+to_string(cap);
 rbench("relu",key,jobs,[&]{pos=0;reload();},[&]{
 x.get();pos=0;
 if(ref.empty())ref=x.cpu;
 EQ(!memcmp(ref.data(),x.cpu.data(),x.cpu.size()*2),N);
 EQ(!memcmp(ref.data()+N,src.cpu.data()+N,(x.cpu.size()-N)*2),N);
 if(width!=65536)for(int i=0;i<N;i++){
   double a=float(src.cpu[i]);
   double z=max(0.,cap?cap*tanh(a/cap):a);
   EQ(abs(z*z-double(float(x.cpu[i])))<.004*z*z+1.e-6,i);
 }
 },steps,1,reload);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int c:{0,6})for(int H:{65536,768,1024,1536,2048,3072,4096,6144})for(int T:{1,8,16,32,64,127,256,512,1024,2048}){
 if(H==65536&&T!=1)continue;
 run(H,T,c);
 }
}
