#include "tim.cuh"
#include <chrono>
#define CUDA_CHECK CK
struct PagePeriod{
  int page[256];
};
__global__ void repeat_pages(const __grid_constant__ PagePeriod p,unsigned period,unsigned begin,
                             unsigned length,unsigned blocks,int* out){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<blocks){
    unsigned at=i-begin;
    out[i]=p.page[at<length?period+at:i%period];
 }
}
bool write_periodic_table(const int* own,unsigned period,const int* loan,unsigned length,
                          unsigned begin,int last,unsigned blocks,int* out,cudaStream_t stream){
 PagePeriod p{};
 if(blocks<512||!period||period>256||length>256-period|| (last>=0&&length==256-period))return false;
 std::copy_n(own,period,p.page);
 if(length)std::copy_n(loan,length,p.page+period);
 if(last>=0){p.page[period+length]=own[last];++length;}
 repeat_pages<<<(blocks+255)/256,256,0,stream>>>(p,period,begin,length,blocks,out);
 CUDA_CHECK(cudaGetLastError());
 return true;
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

void test(unsigned blocks,unsigned period,unsigned length,int mode){
 if(blocks<=period+length+1)return;
 unsigned first=length?period+rng()%(blocks-period-length):0;
 int last=mode?first%period:-1;
 vector<int> pool(1024);
 iota(pool.begin(),pool.end(),0);shuffle(pool.begin(),pool.end(),rng);
 vector<int> own(pool.begin(),pool.begin()+period),loan(pool.end()-length,pool.end());
 Buf<int> d(3*blocks); fill(d.cpu.begin(),d.cpu.end(),-1);
 auto want=d.cpu;
 unsigned next=0;
 for(unsigned i=0;i<blocks;i++){
    int page=own[next];if(++next==period)next=0;
    if(i>=first&&i<first+length)page=loan[i-first];
    if(mode&&i==first+length)page=own[last];
    want[blocks+i]=page;
 }
 auto reset=[&]{d.put();};
 auto validate=[&]{auto got=d.cpu;CK(cudaMemcpy(got.data(),d.d,got.size()*sizeof(int),cudaMemcpyDeviceToHost));EQ(want==got,period);};
 fn stock=[&]{
    vector<int> row(blocks);
    for(size_t i=0;i<row.size();i++)row[i]=own[i%own.size()];
    if(length||mode){
       auto after=copy(loan.begin(),loan.end(),row.begin()+first);
       if(last>=0)*after=own[last];
    }
    CK(cudaMemcpyAsync(d.d+blocks,row.data(),row.size()*sizeof(int),cudaMemcpyHostToDevice,ST));
 };
 fn repeat=[&]{if(!write_periodic_table(own.data(),own.size(),loan.data(),loan.size(),first,last,blocks,d.d+blocks,ST))stock();};
 wall("map",to_string(blocks)+"-"+to_string(period)+"-"+to_string(length)+"-"+to_string(mode),{{"stock",stock},{"repeat",repeat}},reset,validate,1,13);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{128,256,512,1024,2048,3072,4096,8192})for(int p:{1,8,17,33,65,129,247,256,257}){test(n,p,0,0);if(p>=17){test(n,p,9,0);test(n,p,9,1);}}
}
