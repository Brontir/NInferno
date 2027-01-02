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
// The state, history and column-count selectors for up to eight pieces.
// Each pointed-to scalar is a separate I32 allocated in the prompt's workspace.
struct Qwen4PieceWords {
    struct Word {
        std::int32_t* address;
        std::int32_t value;
    };

    Word words[24];
};

void qwen4_write_piece_words(const Qwen4PieceWords& pack, int count, cudaStream_t stream);
namespace {
__global__ void piece_words_kernel(const __grid_constant__ Qwen4PieceWords pack, int count) {
    const int i = threadIdx.x;
    if (i < count) *pack.words[i].address = pack.words[i].value;
}
} // namespace

void qwen4_write_piece_words(const Qwen4PieceWords& pack, int count, cudaStream_t stream) {
    if (count < 1 || count > 24) throw std::invalid_argument("Qwen4: invalid piece metadata count");
    piece_words_kernel<<<1, 32, 0, stream>>>(pack, count);
    CUDA_CHECK(cudaGetLastError());
}
__global__ void set_i32_scalar_kernel(std::int32_t* destination, std::int32_t value) {
    destination[0] = value;
}


void test_case(int pieces,int step,int offset){
 int count=3*pieces;
 Mem<int> mem(step*count+100);
 std::fill(mem.host.begin(),mem.host.end(),-151);
 std::vector<int> words(count);
 auto expected=mem.host;
 for(int i=0;i<count;++i){
   words[i]=int(rng()%(i%3==2?8192:64))+(i%3==2);
   expected[i*step+offset]=words[i];
 }
 auto before=[&]{
    for(int i=0;i<count;++i){
      set_i32_scalar_kernel<<<1,1,0,stream>>>(mem.d+i*step+offset,words[i]);
      CUDA_CHECK(cudaGetLastError());
    }
 };
 auto after=[&]{
    Qwen4PieceWords pack{};
    int pending=0;
    for(int i=0;i<count;++i){
       pack.words[pending++]={mem.d+i*step+offset,words[i]};
       if(pending==24){
         qwen4_write_piece_words(pack,pending,stream);
         pending=0;
       }
    }
    if(pending)qwen4_write_piece_words(pack,pending,stream);
 };
 mem.put();before();finish();EXPECT(mem.get()==expected);
 mem.put();after();finish();EXPECT(mem.get()==expected);
 run("eager",pieces,step,offset,before,after,48);
 run("graph",pieces,step,offset,before,after,96,true);
}
int main(){
 start();
 for(int n:{1,2,3,4,5,6,7,8,9,13,16,17,24})for(int offset:{1,16,32})test_case(n,64,offset);
 stop();
}
