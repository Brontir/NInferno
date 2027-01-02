
#include "tim.cuh"
#include <stdexcept>
#define CUDA_CHECK CK
void measure(string key,string use,Jobs fs,int loops){
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();finish();
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<loops;j++)fs[i].second();
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/loops;
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",key.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}

// MTP consumes the next token in each independent prompt. Only the last
// token of a span can come from the host or a compact sampling result.
struct Qwen4Shift {
    struct Boundary {
        int last, sample, next, backend;
    };
    Boundary ends[8];
};

void qwen4_prepare_backend(const Qwen4Shift& shift, int rows, int tokens, const int* ids,
                           const int* sampled, int* shifted, int* backend, cudaStream_t stream);

namespace {

__global__ void prepare_backend(const __grid_constant__ Qwen4Shift shift, int rows, int tokens,
                                const int* ids, const int* sampled, int* shifted, int* backend) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) backend[i] = shift.ends[i].backend;
    if (i >= tokens) return;
    for (int j = 0; j < rows; ++j) {
        const auto e = shift.ends[j];
        if (e.last == i) {
            shifted[i] = e.sample < 0 ? e.next : sampled[e.sample];
            return;
        }
    }
    shifted[i] = ids[i + 1];
}

} // namespace

void qwen4_prepare_backend(const Qwen4Shift& shift, int rows, int tokens, const int* ids,
                           const int* sampled, int* shifted, int* backend, cudaStream_t stream) {
    if (rows < 1 || rows > 8 || tokens < rows || shift.ends[rows-1].last != tokens - 1) {
        throw std::invalid_argument("Qwen4 MTP prompt boundaries");
    }
    prepare_backend<<<(static_cast<unsigned>(tokens)+255)/256,256,0,stream>>>(
        shift, rows, tokens, ids, sampled, shifted, backend);
    CUDA_CHECK(cudaGetLastError());
}

void trial(int B,int m,int pattern,bool pinned) {
 vector<int> sizes(B),ends(B),idx(B),backend(B);
 vector<int*> hs(B),hb(B);
 vector<int> expect,raw,draw(B);int take=0;
 for(int j=0;j<B;j++){
  int n=sizes[j]=m==1?1:1+rng()%m;
  if(pinned){CK(cudaMallocHost(&hs[j],4*(n+1)));CK(cudaMallocHost(&hb[j],4));}
  else {hs[j]=new int[n+1];hb[j]=new int;}
  *hb[j]=backend[j]=503-17*j;
  for(int i=0;i<=n;++i)hs[j][i]=rng()%245000;
  raw.insert(raw.end(),hs[j],hs[j]+n);ends[j]=int(raw.size())-1;
  bool done=pattern==0||(pattern==2&&j%2);
  idx[j]=done?take++:-1;
  expect.insert(expect.end(),hs[j]+1,hs[j]+n);
  expect.push_back(done?(draw[idx[j]]=rng()%245000):hs[j][n]);
 }
 const int T=raw.size();
 Buf<int> ids(T),results(B),out(T+B+16);
 ids.cpu=raw;ids.put();results.cpu=draw;results.put();
 expect.insert(expect.end(),backend.begin(),backend.end());expect.resize(T+B+16,int(0xc1c1c1c1));
 Jobs jobs={{"stock",[&]{
  int from=0;
  for(int j=0;j<B;++j){
   int known=sizes[j]-(idx[j]>=0);
   if(known)CK(cudaMemcpyAsync(out.d+from,hs[j]+1,4*known,cudaMemcpyHostToDevice,ST));
   if(idx[j]>=0)CK(cudaMemcpyAsync(out.d+ends[j],results.d+idx[j],4,cudaMemcpyDeviceToDevice,ST));
   CK(cudaMemcpyAsync(out.d+T+j,hb[j],4,cudaMemcpyHostToDevice,ST));
   from+=sizes[j];
  }
 }},{"shift",[&]{
  Qwen4Shift shift{};
  for(int j=0;j<B;++j)shift.ends[j]={ends[j],idx[j],idx[j]<0?hs[j][sizes[j]]:0,*hb[j]};
  qwen4_prepare_backend(shift,B,T,ids.d,results.d,out.d,out.d+T,ST);
 }}};
 for(auto&job:jobs){out.clear();job.second();finish();out.get();EQ(expect==out.cpu,T);}
 measure(pinned?"pinned":"host",to_string(B)+"_"+to_string(m)+"_"+to_string(pattern)+"_"+to_string(T),jobs,36);
 for(int j=0;j<B;j++){
  if(pinned){CK(cudaFreeHost(hs[j]));CK(cudaFreeHost(hb[j]));}
  else {delete[] hs[j];delete hb[j];}
 }
}
int main(int argc,char**argv){
 start(argc,argv);
 for(bool pin:{false,true})for(int b:{2,3,4,5,6,7,8})for(int m:{1,8,32,128,256,512})for(int pattern=0;pattern<3;pattern++)trial(b,m,pattern,pin);
}
