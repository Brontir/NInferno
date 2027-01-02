#include "tim.cuh"
#include <chrono>
#define CUDA_CHECK CK
__global__ void expand_ple(const int* tokens,int length,int ngram,int previous,int older,
                          int slot,int* context,int* home,int* committed){
 const int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t==0){*home=slot;*committed=length;}
 if(t>=length)return;
 int* row=context+static_cast<std::size_t>(t)*ngram;
 row[0]=tokens[t];
 row[1]=t?tokens[t-1]:previous;
 if(ngram==3)row[2]=t>=2?tokens[t-2]:t?previous:older;
}
void launch_ple_inputs(const int* tokens,int length,int ngram,int previous,int older,
                        int slot,int* context,int* home,int* committed,cudaStream_t stream){
 expand_ple<<<(static_cast<unsigned>(length)+255)/256,256,0,stream>>>(tokens,length,ngram,previous,older,slot,context,home,committed);
 CUDA_CHECK(cudaGetLastError());
}
void wall(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();
   finish();
   auto begin=chrono::steady_clock::now();
   for(int j=0;j<iters;j++)fs[i].second();
   finish();
   return chrono::duration<double,micro>(chrono::steady_clock::now()-begin).count()/iters;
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

__global__ void scalar(int* place,int value){*place=value;}
void test(int len,int base,int ng){
 vector<int> all(base+len);
 for(int& x:all)x=rng()%250000;
 Buf<int> tokens(len);
 copy_n(all.data()+base,len,tokens.cpu.data());tokens.put();
 Buf<int> data(ng*len+16);fill(data.cpu.begin(),data.cpu.end(),-151);
 int* context=data.d+1,* home=context+ng*len+2,* committed=home+4;
 vector<int> host;
 int slot=13;
 auto reset=[&]{data.put();};
 auto validate=[&]{
   auto want=data.cpu;
   for(int j=0;j<len;++j)for(int b=0;b<ng;++b)want[1+j*ng+b]=base+j>=b?all[base+j-b]:-1;
   want[home-data.d]=slot;want[committed-data.d]=len;
   auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,got.size()*sizeof(int),cudaMemcpyDeviceToHost));EQ(got==want,base);
 };
 auto prepare=[&]{
   host.assign((size_t)len*ng,-1);
   for(int j=0;j<len;++j)for(int back=0;back<ng;++back){
     long long at=(long long)base+j-back;
     if(at>=0&&at<(long long)all.size())host[size_t(ng)*j+back]=all[at];
   }
 };
 prepare();
 fn upload=[&]{
   CK(cudaMemcpyAsync(context,host.data(),host.size()*4,cudaMemcpyHostToDevice,ST));
   scalar<<<1,1,0,ST>>>(home,slot);CK(cudaGetLastError());
   CK(cudaMemcpyAsync(committed,&len,4,cudaMemcpyHostToDevice,ST));
 };
 fn stock=[&]{prepare();upload();};
 fn gpu=[&]{
   int prev=base?all[base-1]:-1,old=base>1?all[base-2]:-1;
   launch_ple_inputs(tokens.d,len,ng,prev,old,slot,context,home,committed,ST);
 };
 string k=to_string(len)+"-"+to_string(base)+"-"+to_string(ng);
 wall("build",k,{{"stock",stock},{"local",gpu}},reset,validate,1,15);
 wall("prepared",k,{{"stock",upload},{"local",gpu}},reset,validate,1,15);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{1,3,33,255,257,511,512,769,1024,2048,4096,8191,16384})for(int b:{0,1,7,21375})for(int ng:{2,3})test(n,b,ng);
}
