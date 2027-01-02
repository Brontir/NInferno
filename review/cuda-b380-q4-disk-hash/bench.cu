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
#include <fstream>
constexpr int kQwen4PleMaxNgram=3, kQwen4PleMaxHeads=16;
struct Qwen4PleHash {
    std::int32_t ngram           = 3;
    std::int32_t heads_per_ngram = 8;
    std::int32_t eos             = 0; // ple.eos_token_id
    std::uint64_t multipliers[kQwen4PleMaxNgram]{};
    std::uint32_t head_offsets[kQwen4PleMaxHeads]{};
    std::uint32_t head_vocab[kQwen4PleMaxHeads]{};

    [[nodiscard]] constexpr std::int32_t heads() const { return (ngram - 1) * heads_per_ngram; }
};

void need(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

void check_hash(const Qwen4PleHash& h, const char* op) {
    need(h.ngram >= 2 && h.ngram <= kQwen4PleMaxNgram, op,
         "ngram must be 2.." + std::to_string(kQwen4PleMaxNgram));
    need(h.heads_per_ngram >= 1 && h.heads() <= kQwen4PleMaxHeads, op,
         "heads must be 1.." + std::to_string(kQwen4PleMaxHeads));
    for (int i = 0; i < h.heads(); ++i) {
        need(h.head_vocab[i] > 0 &&
                 std::uint64_t(h.head_offsets[i]) + h.head_vocab[i] <= 0x80000000ULL,
             op, "head ranges must be non-empty and fit int32");
    }
}

// ---------------------------------------------------------------------------------------------
// hash

// The rows of one n-gram size n of a column whose window has already been cut (ctx: ngram tokens).
__host__ __device__ inline std::uint64_t ngram_mix(const Qwen4PleHash& h, const long long* ctx,
                                                   int n) {
    std::uint64_t mixed = std::uint64_t(ctx[0]) * h.multipliers[0];
    for (int j = 1; j < n; ++j) { mixed ^= std::uint64_t(ctx[j]) * h.multipliers[j]; }
    return mixed;
}

// set_input's window: an EOS (or a missing token) at or before s cuts everything from s on.
template <int N = 0>
__host__ __device__ inline void cut_window(const Qwen4PleHash& h, const std::int32_t* in,
                                           long long* ctx) {
    ctx[0]   = in[0];
    bool cut = false;
    for (int s = 1; s < (N ? N : h.ngram); ++s) {
        const std::int32_t t = cut ? -1 : in[s];
        cut                  = cut || t < 0 || t == h.eos;
        ctx[s]               = cut ? h.eos : t;
    }
}

__host__ __device__ inline std::int32_t head_row(const Qwen4PleHash& h, const long long* ctx,
                                                 int head) {
    const int n = head / h.heads_per_ngram + 2;
    return std::int32_t(ngram_mix(h, ctx, n) % h.head_vocab[head] + h.head_offsets[head]);
}

struct RefHparams {
    std::int64_t ngram = 3, per_gram = 8, eos = 248044, image = 248056;
    std::vector<std::uint64_t> multipliers{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::vector<std::uint32_t> offsets{
        0,        10000019, 20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    std::vector<std::uint32_t> vocab{10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                     10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                     10000261, 10000271, 10000303, 10000339};

    std::int64_t heads() const { return (ngram - 1) * per_gram; }

    // ple_embd_token: the image token id, or EOS where the file has none
    std::int64_t embd_token() const { return image != 0 ? image : eos; }
};

Qwen4PleHash op_hash(const RefHparams& hp) {
    Qwen4PleHash h;
    h.ngram           = std::int32_t(hp.ngram);
    h.heads_per_ngram = std::int32_t(hp.per_gram);
    h.eos             = std::int32_t(hp.eos);
    for (std::size_t i = 0; i < hp.multipliers.size(); ++i) {
        h.multipliers[i] = hp.multipliers[i];
    }
    for (std::size_t i = 0; i < hp.offsets.size(); ++i) {
        h.head_offsets[i] = hp.offsets[i];
        h.head_vocab[i]   = hp.vocab[i];
    }
    return h;
}
void one_column(const Qwen4PleHash& hash, const std::int32_t* context,
                         std::int32_t* rows) {
    check_hash(hash, "qwen4_ple_hash_rows");
    long long ctx[kQwen4PleMaxNgram];
    cut_window(hash, context, ctx);
    for (int head = 0; head < hash.heads(); ++head) { rows[head] = head_row(hash, ctx, head); }
}

void qwen4_ple_hash_rows(const Qwen4PleHash& hash, const std::int32_t* context, std::int32_t* rows,
                         std::int32_t columns) {
    check_hash(hash, "qwen4_ple_hash_rows");
    if (columns < 0) throw std::invalid_argument("qwen4_ple_hash_rows: negative column count");
    for (int j = 0; j < columns; j++) {
        long long ctx[kQwen4PleMaxNgram];
        cut_window(hash, context, ctx);
        // All heads of a given order use the same mixed window.
        std::uint64_t mixed = std::uint64_t(ctx[0]) * hash.multipliers[0];
        int head            = 0;
        for (int i = 1; i < hash.ngram; i++) {
            mixed ^= std::uint64_t(ctx[i]) * hash.multipliers[i];
            for (int h = 0; h < hash.heads_per_ngram; ++h, ++head)
                rows[head] = std::int32_t(mixed % hash.head_vocab[head] + hash.head_offsets[head]);
        }
        context += hash.ngram;
        rows += hash.heads();
    }
}

void test_case(int n,int mode){
 auto h=op_hash(RefHparams{});
 if(mode==2)for(int j=0;j<16;j++){h.head_offsets[j]=0;h.head_vocab[j]=1u<<((2*j+1)%32);}
 if(mode==3)for(int j=0;j<16;j++){h.head_offsets[j]=j;h.head_vocab[j]=0x80000000u-j;}
 if(mode==4){h.ngram=2;h.heads_per_ngram=16;}
 std::vector<std::int32_t> contexts(h.ngram*n),want(h.heads()*n),out(want.size());
 for(auto& x:contexts)x=(mode&&rng()%8==0)?-1:(mode&&rng()%4==0)?h.eos:int(rng()%248320);
 for(int j=0;j<n;j++){
   for(int a=0;a<h.heads();a++){
     std::uint64_t sum=0;
     bool stop=false;
     for(int b=0;b<=1+a/h.heads_per_ngram;b++){
       int z=contexts[h.ngram*j+b];
       if(b>0&&(z<0||z==h.eos))stop=true;
       sum^=std::uint64_t(stop?h.eos:z)*h.multipliers[b];
     }
     want[j*h.heads()+a]=std::int32_t(sum%h.head_vocab[a]+h.head_offsets[a]);
   }
 }
 auto before=[&]{for(int j=0;j<n;j++)one_column(h,contexts.data()+j*h.ngram,out.data()+h.heads()*j);};
 auto after=[&]{qwen4_ple_hash_rows(h,contexts.data(),out.data(),n);};
 before();EXPECT(out==want);std::fill(out.begin(),out.end(),-1);after();EXPECT(out==want);
 run(mode==0?"hash":"corner",h.heads(),n,mode,before,after,std::max(3,256/n));
 EXPECT(out==want);
}
int main(){
 start();
 std::ifstream cpu("/proc/cpuinfo");std::string line;
 while(std::getline(cpu,line))if(line.find("model name")==0){fprintf(stderr,"Host %s\n",line.c_str());break;}
 for(int mode=0;mode<5;mode++)for(int n:{1,2,4,8,16,24,32,64,96,128,256,512,1024,2048,4096})test_case(n,mode);
 stop();
}
