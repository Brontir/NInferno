#include "tim.cuh"
#define CUDA_CHECK CK
struct PromptColumns {
 struct Pair {
    const void* src;
    void* dst;
 };
 Pair columns[32];
};
__global__ void land_columns(const __grid_constant__ PromptColumns list,unsigned vectors){
  const auto item=list.columns[blockIdx.y];
  const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<vectors)static_cast<uint4*>(item.dst)[i]=static_cast<const uint4*>(item.src)[i];
}
void submit_prompt_columns(const PromptColumns& list,int count,std::size_t bytes,cudaStream_t stream){
  bool vectorize=count>=2&&bytes<=65536&&bytes%16==0;
  for(int i=0;vectorize&&i<count;++i){
    const auto& p=list.columns[i];
    vectorize=(reinterpret_cast<std::uintptr_t>(p.src)|reinterpret_cast<std::uintptr_t>(p.dst))%16==0;
  }
  if(!vectorize){
    for(int i=0;i<count;++i){
      const auto& p=list.columns[i];
      CUDA_CHECK(cudaMemcpyAsync(p.dst,p.src,bytes,cudaMemcpyDeviceToDevice,stream));
    }
    return;
  }
  const unsigned vectors=static_cast<unsigned>(bytes/16);
  land_columns<<<dim3((vectors+127)/128,count),128,0,stream>>>(list,vectors);
  CUDA_CHECK(cudaGetLastError());
}
void eager(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<iters;j++)fs[i].second();
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/iters;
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

void test(int H,int count,bool scatter,int stride){
  size_t width=2u*H,n=width*(count*stride+3);
  Buf<unsigned char> data(2*n);
  vector<int> ends;
  for(int i=0;i<count;i++)ends.push_back((i+1)*stride-1-int(rng()%stride));
  for(size_t j=0;j<data.cpu.size();++j)data.cpu[j]=(j*73)^(j>>4)^(j>>10)^(j>>17)^seed;
  auto reset=[&]{data.put();};
  auto validate=[&]{
    auto want=data.cpu;
    for(int i=0;i<count;i++)memcpy(want.data()+n+width*(scatter?ends[i]:i),data.cpu.data()+width*(scatter?i:ends[i]),width);
    auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,got.size(),cudaMemcpyDeviceToHost));EQ(got==want,H);
  };
  auto source=[&](int i){return data.d+width*(scatter?i:ends[i]);};
  auto dest=[&](int i){return data.d+n+width*(scatter?ends[i]:i);};
  fn stock=[&]{
    for(int i=0;i<count;i++)CK(cudaMemcpyAsync(dest(i),source(i),width,cudaMemcpyDeviceToDevice,ST));
  };
  fn candidate=[&]{
    PromptColumns list{};
    for(int begin=0;begin<count;begin+=32){
      int len=min(32,count-begin);
      for(int i=0;i<len;i++)list.columns[i]={source(begin+i),dest(begin+i)};
      submit_prompt_columns(list,len,width,ST);
    }
  };
  Jobs a={{"stock",stock},{"batch",candidate}};
  string k=to_string(H)+"-"+to_string(count)+"-"+to_string(scatter)+"-"+to_string(stride);
  eager("eager",k,a,reset,validate,1,29);
  bench("graph",k,a,reset,validate,1,21);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int h:{1536,2560,3072,4096,5376,8192})for(int b:{1,2,3,4,5,8,12,16,24,33})for(int s:{0,1})for(int p:{1,32})test(h,b,s,p);for(int b:{3,8})test(257,b,1,7);
}
