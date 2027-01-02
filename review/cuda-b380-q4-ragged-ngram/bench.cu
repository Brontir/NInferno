#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <span>
#include <array>
#include <functional>
#include <stdexcept>
#define CUDA_CHECK(call) do{auto e_=(call);if(e_!=cudaSuccess){fprintf(stderr,"%s line %d %s\n",#call,__LINE__,cudaGetErrorString(e_));exit(2);}}while(0)
#define EXPECT(expr) do{if(!(expr)){fprintf(stderr,"%s line %d\n",#expr,__LINE__);exit(3);}}while(0)
using fn=std::function<void()>;
cudaStream_t stream{};
std::mt19937 rng;
int pairs=11;
int seed;
void start(){
 seed=getenv("PAIR_SEED")?std::atoi(getenv("PAIR_SEED")):3919;
 pairs=getenv("PAIR_ROUNDS")?std::atoi(getenv("PAIR_ROUNDS")):11;
 EXPECT(pairs>=3);
 rng.seed(seed);
 cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,0));
 fprintf(stderr,"%s, %d SMs, cuda runtime %d, seed %d, rounds %d\n",p.name,p.multiProcessorCount,CUDART_VERSION,seed,pairs);
 CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 puts("mode,seed,rows,columns,case_id,pair,base_us,new_us,speedup");
}
void finish(){CUDA_CHECK(cudaStreamSynchronize(stream));}
void stop(){finish();CUDA_CHECK(cudaStreamDestroy(stream));}
void run(const char* label,int rows,int columns,int case_id,fn base,fn alt,int iters,bool graph=false){
 fn arms[2]={base,alt};
 cudaGraphExec_t exec[2]{};
 for(int i:{0,1}){
    for(int k=0;k<4;k++)arms[i]();
    finish();
    if(graph){
      cudaGraph_t g{};
      CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));arms[i]();
      CUDA_CHECK(cudaStreamEndCapture(stream,&g));
      CUDA_CHECK(cudaGraphInstantiate(exec+i,g,nullptr,nullptr,0));
      CUDA_CHECK(cudaGraphDestroy(g));
      arms[i]=[&,i]{CUDA_CHECK(cudaGraphLaunch(exec[i],stream));};
    }
 }
 for(int i:{0,1,1,0})for(int j=0;j<4;j++)arms[i]();
 finish();
 auto measure=[&](int i){
   using namespace std::chrono;
   const auto t=steady_clock::now();
   for(int k=0;k<iters;k++)arms[i]();
   finish();
   return duration<double,std::micro>(steady_clock::now()-t).count()/iters;
 };
 for(int k=0;k<pairs;k++){
   double duration[2]{};
   const int a=rng()%2;
   for(int i:{a,1-a,1-a,a})duration[i]+=measure(i)*0.5;
   printf("%s,%d,%d,%d,%d,%d,%.8f,%.8f,%.8f\n",label,seed,rows,columns,case_id,k,duration[0],duration[1],duration[0]/duration[1]);
 }
 if(graph)for(auto x:exec)CUDA_CHECK(cudaGraphExecDestroy(x));
 fflush(stdout);
}
template<typename T>struct Mem{
 T* d{};
 std::vector<T> host;
 Mem(int size):host(size){CUDA_CHECK(cudaMalloc(&d,bytes()));}
 std::size_t bytes()const{return host.size()*sizeof(T);}
 void put(){CUDA_CHECK(cudaMemcpyAsync(d,host.data(),bytes(),cudaMemcpyHostToDevice,stream));finish();}
 auto get(){std::vector<T> x(host.size());CUDA_CHECK(cudaMemcpyAsync(x.data(),d,bytes(),cudaMemcpyDeviceToHost,stream));finish();return x;}
 ~Mem(){CUDA_CHECK(cudaFree(d));}
};
// A Qwen4 joint prompt is already packed on the device. Only the two
// predecessors of each row need to come from its original host span.
struct Qwen4PromptBorders {
    struct Border {
        int begin, end, previous, older, slot;
    };

    Border rows[8];
};

void qwen4_prompt_windows(const Qwen4PromptBorders& borders, int count, int columns, const int* ids,
                          int* context, int* slots, cudaStream_t stream);
namespace {
__global__ void prompt_windows(const __grid_constant__ Qwen4PromptBorders borders, int count,
                               int columns, const int* ids, int* context, int* slots) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) slots[i] = borders.rows[i].slot;
    if (i >= columns) return;
    int b = 0;
    while (b + 1 < count && i >= borders.rows[b].end) ++b;
    const auto row = borders.rows[b];
    const int n    = i - row.begin;
    auto* out      = context + std::size_t(i) * 3;
    out[0]         = ids[i];
    out[1]         = n ? ids[i - 1] : row.previous;
    out[2]         = n >= 2 ? ids[i - 2] : n ? row.previous : row.older;
}
} // namespace

void qwen4_prompt_windows(const Qwen4PromptBorders& borders, int count, int columns, const int* ids,
                          int* context, int* slots, cudaStream_t stream) {
    if (count < 1 || count > 8 || columns < count)
        throw std::invalid_argument("Qwen4: invalid prompt shape");
    prompt_windows<<<(columns + 255) / 256, 256, 0, stream>>>(borders, count, columns, ids, context,
                                                              slots);
    CUDA_CHECK(cudaGetLastError());
}

struct Row{std::vector<int> ids;int begin,tokens,dest;};
struct Tail{int seq,stop;};
void test_case(int count,int len,int mode){
 std::vector<Row> rows(count);
 std::vector<Tail> tails;
 Mem<int> ids(len),mem(3*len+count+72);
 std::fill(mem.host.begin(),mem.host.end(),-7);
 auto want=mem.host;
 int col=0;
 for(int i=0;i<count;++i){
    auto& row=rows[i];
    row.begin=mode==0?0:mode==1?1:int(rng()%2048);
    int left=len-col-(count-i-1);
    row.tokens=i==count-1?left:mode==2?1:mode==3?1+int(rng()%left):(len-col)/(count-i);
    row.dest=31-3*i;
    row.ids.resize(row.tokens+row.begin);
    for(int& id:row.ids)id=rng()%250000;
    for(int j=0;j<row.tokens;j++){
       int z=j+row.begin;
       ids.host[col+j]=row.ids[z];
       for(int l=0;l<3;l++)want[4+3*(col+j)+l]=l>z?-1:row.ids[z-l];
    }
    if(mode==3 && row.tokens>1)tails.push_back({i,1});
    tails.push_back({i,row.tokens});
    want[3*len+40+i]=row.dest;
    col+=row.tokens;
 }
 ids.put();
 int* ctx=mem.d+4;
 int* slots=mem.d+3*len+40;
 std::vector<int> offsets;
 for(int x=0,i=0;i<count;i++){offsets.push_back(x);x+=rows[i].tokens;}
 std::vector<int> before_tails(tails.size()*2,-1),after_tails=before_tails,expected_tails=before_tails;
 for(int i=0;i<int(tails.size());i++)for(int j=0;j<2;j++){
   auto t=tails[i];expected_tails[2*i+j]=want[4+3*(offsets[t.seq]+t.stop-1)+j];
 }
 const int ng=3;
 auto make=[&](std::vector<int>& tokens,std::vector<int>& homes){
   tokens.reserve(ng*len);
   for(auto& row:rows){
     for (int at=row.begin;at<row.begin+row.tokens;++at)
       for(int back=0;back<ng;++back)
           tokens.push_back(at>=back?row.ids[at-back]:-1);
     homes.push_back(row.dest);
   }
 };
 auto publish=[&](const std::vector<int>& tokens,const std::vector<int>& homes){
   CUDA_CHECK(cudaMemcpyAsync(ctx,tokens.data(),ng*len*4,cudaMemcpyHostToDevice,stream));
   CUDA_CHECK(cudaMemcpyAsync(slots,homes.data(),count*4,cudaMemcpyHostToDevice,stream));
   for(int i=0;i<int(tails.size());++i){
     auto t=tails[i]; int z=ng*(offsets[t.seq]+t.stop-1);
     before_tails[2*i]=tokens[z];before_tails[2*i+1]=tokens[z+1];
   }
 };
 auto before=[&]{std::vector<int> tokens,homes;make(tokens,homes);publish(tokens,homes);};
 std::vector<int> ready,homes;make(ready,homes);
 auto control=[&]{publish(ready,homes);};
 auto after=[&]{
    Qwen4PromptBorders b{};int begin=0;
    for(int i=0;i<count;i++){
      const auto& row=rows[i];int end=begin+row.tokens;
      b.rows[i]={begin,end,row.begin?row.ids[row.begin-1]:-1,row.begin>1?row.ids[row.begin-2]:-1,row.dest};
      begin=end;
    }
    qwen4_prompt_windows(b,count,len,ids.d,ctx,slots,stream);
    for(int i=0;i<int(tails.size());i++){
       auto t=tails[i];int x=offsets[t.seq]+t.stop;
       auto& row=rows[t.seq];int end=row.begin+x-offsets[t.seq];
       after_tails[2*i]=row.ids[end-1];after_tails[2*i+1]=end>1?row.ids[end-2]:-1;
    }
 };
 mem.put();before();finish();EXPECT(mem.get()==want && expected_tails==before_tails);
 mem.put();after();finish();EXPECT(mem.get()==want && expected_tails==after_tails);
 run("joint",count,len,mode,before,after,32);
 run("prebuilt",count,len,mode,control,after,32);
 EXPECT(expected_tails==before_tails && expected_tails==after_tails);
}
int main(){
 start();
 for(int n:{2,3,4,6,8})for(int len:{8,33,127,255,512,769,1024,2048,4096})for(int mode=0;mode<4;mode++)test_case(n,len,mode);
 stop();
}
