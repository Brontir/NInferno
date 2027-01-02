#include "tim.cuh"
#define CUDA_CHECK CK
struct NarrowColumns {
    struct Plane {void* address; unsigned words;};
    Plane plane[5];
    int source[8];
};
__global__ void keep_outputs(const __grid_constant__ NarrowColumns plan,int n){
 const auto& p=plan.plane[blockIdx.y];
 const unsigned word=blockIdx.x*blockDim.x+threadIdx.x;
 if(word>=p.words)return;
 auto* at=static_cast<unsigned char*>(p.address)+word*4;
 const std::size_t stride=static_cast<std::size_t>(p.words)*4;
 // For every column this thread is the sole reader and writer of its word.
 // Ascending destinations cannot overwrite the source of a later move.
 for(int i=0;i<n;++i){
   const int from=plan.source[i];
   if(from==i)continue;
   unsigned v;
   memcpy(&v,at+stride*from,4);
   memcpy(at+stride*i,&v,4);
 }
}
bool narrow_columns(const NarrowColumns& plan,int planes,int count,int tokens,cudaStream_t stream){
 if((planes!=4&&planes!=5)||count<2||count>8||tokens<count)return false;
 int last=-1;
 for(int i=0;i<count;++i){
    if(plan.source[i]<=last||plan.source[i]>=tokens)return false;
    last=plan.source[i];
 }
 if(last==count-1)return true;
 unsigned width=0;
 for(int j=0;j<planes;++j){
    if(!plan.plane[j].words||!plan.plane[j].address)return false;
    width=std::max(width,plan.plane[j].words);
 }
 keep_outputs<<<dim3((width+255)/256,planes),256,0,stream>>>(plan,count);
 CUDA_CHECK(cudaGetLastError());
 return true;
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

void test(int h,int q,int ple,int count,int mode){
 int t=0;
 vector<int> source;
 for(int i=0;i<count;i++){
    int len=mode==0?1:mode==1?1+(i==count-1)*3:mode==2?1+(i==0):mode==3?1+rng()%17:64;
    t+=len;source.push_back(t-1);
 }
 vector<int> widths{q/2,h/2,h/2,1};
 if(ple)widths.push_back(ple/2);
 vector<int> base;
 int words=16;
 for(int w:widths){base.push_back(words);words+=t*w+16;}
 Buf<unsigned> data(words);for(auto& x:data.cpu)x=rng();
 auto want=data.cpu;
 for(int j=0;j<widths.size();++j)for(int i=0;i<count;i++){
   auto from=data.cpu.data()+base[j]+source[i]*widths[j];
   auto out=want.data()+base[j]+i*widths[j];
   copy_n(from,widths[j],out);
 }
 auto reset=[&]{data.put();};
 auto validate=[&]{auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,got.size()*4,cudaMemcpyDeviceToHost));EQ(want==got,t);};
 fn stock=[&]{
   for(int j=0;j<widths.size();++j)for(int i=0;i<count;i++)if(i!=source[i])
     CK(cudaMemcpyAsync(data.d+base[j]+i*widths[j],data.d+base[j]+source[i]*widths[j],widths[j]*4,cudaMemcpyDeviceToDevice,ST));
 };
 fn packed=[&]{
   NarrowColumns p{};
   for(int j=0;j<widths.size();++j)p.plane[j]={data.d+base[j],unsigned(widths[j])};
   copy(source.begin(),source.end(),p.source);
   if(!narrow_columns(p,widths.size(),count,t,ST))stock();
 };
 if(mode==0){reset();packed();finish();validate();return;}
 string key=to_string(h)+"-"+to_string(q)+"-"+to_string(ple)+"-"+to_string(count)+"-"+to_string(mode);
 eager("owner",key,{{"stock",stock},{"compact",packed}},reset,validate,1,9);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{2,3,4,5,6,7,8})for(int m=0;m<=4;++m){test(1536,2048,8960,n,m);test(2560,4096,0,n,m);test(2560,4096,10752,n,m);test(4096,8192,0,n,m);test(5376,8192,0,n,m);}
}
