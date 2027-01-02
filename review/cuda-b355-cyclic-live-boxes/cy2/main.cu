#include "tim.cuh"
#include <span>
#define CUDA_CHECK CK
struct Tensor { void* data; int dtype; int ne[4]; int64_t nb[4]; };
struct CyclicKVCache {struct Box {size_t offset,pitch,width,height;};};
struct CyclicMove {
 const unsigned char* src;
 unsigned char* dst;
};
struct LivePlanes {
 CyclicMove moves[32];
 size_t pitch,scale_offset,scale_pitch;
 int vectors,scales;
};
__global__ void cyclic_frontier(const __grid_constant__ LivePlanes args) {
 const auto move=args.moves[blockIdx.z];
 const int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<args.vectors) {
   const size_t start=size_t(blockIdx.y)*args.pitch;
   reinterpret_cast<uint4*>(move.dst+start)[i]=reinterpret_cast<const uint4*>(move.src+start)[i];
 }
 if(i<args.scales){
   const size_t start=args.scale_offset+size_t(blockIdx.y)*args.scale_pitch;
   reinterpret_cast<unsigned short*>(move.dst+start)[i]=reinterpret_cast<const unsigned short*>(move.src+start)[i];
 }
}
bool try_copy_cyclic_prefix(std::span<const Tensor> keys,std::span<const Tensor> values,
    std::span<const Tensor> from_keys, std::span<const Tensor> from_values,
    int source,int destination,std::span<const CyclicKVCache::Box> boxes,cudaStream_t stream) {
  if(keys.size()<2||keys.size()>16||boxes.empty()||boxes.size()>2)return false;
  const auto& codes=boxes.front();
  if(codes.height<=1||codes.height>65535||codes.offset!=0||
     codes.width==0||codes.width>32768||(codes.width|codes.pitch)%16!=0)return false;
  LivePlanes args{};
  args.pitch=codes.pitch;
  args.vectors=static_cast<int>(codes.width/16);
  if(boxes.size()==2){
    const auto& scales=boxes[1];
    if(scales.height!=codes.height||scales.width/2>codes.width/16||
       (scales.width|scales.pitch|scales.offset)%2!=0)return false;
    args.scale_pitch=scales.pitch;
    args.scale_offset=scales.offset;
    args.scales=static_cast<int>(scales.width/2);
  }
  // The cache constructor and copy_slot_from already checked all tensor shapes and slot bounds.
  const int count=static_cast<int>(keys.size())*2;
  for(int i=0;i<count;++i){
    const auto& a=(i%2==0?from_keys:from_values)[i/2];
    const auto& b=(i%2==0?keys:values)[i/2];
    auto& m=args.moves[i];
    m={static_cast<const unsigned char*>(a.data)+source*a.nb[3],
       static_cast<unsigned char*>(b.data)+destination*b.nb[3]};
    if((reinterpret_cast<std::uintptr_t>(m.src)|reinterpret_cast<std::uintptr_t>(m.dst))%16!=0)return false;
  }
  cyclic_frontier<<<dim3((args.vectors+127)/128,static_cast<unsigned>(codes.height),count),128,0,stream>>>(args);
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

void test(int L,int H,int d,int live,bool i8,int cap){
 const size_t row=d*(i8?1:2),tail=i8?d/32:0;
 const size_t pitch=cap*row,sep=cap*tail,offset=pitch*H;
 const size_t plane=offset+H*sep;
 const size_t layer=3*plane+256;
 Buf<unsigned char> data(2*L*layer);
 auto pat=[&](size_t i){return (unsigned char)((i*21)^(i>>6)^(i>>15)^(i>>23)^seed);};
 for(size_t j=0;j<data.cpu.size();++j)data.cpu[j]=pat(j);
 int a=1,b=seed%2?0:2;
 auto reset=[&]{data.put();};
 auto validate=[&]{
   vector<unsigned char> got(data.cpu.size());
   CK(cudaMemcpy(got.data(),data.d,got.size(),cudaMemcpyDeviceToHost));
   auto gold=data.cpu;
   for(int l=0;l<L*2;++l)for(int h=0;h<H;++h){
    auto p=gold.data()+l*layer;
    memcpy(p+b*plane+h*pitch,p+a*plane+h*pitch,row*live);
    if(i8)memcpy(p+b*plane+offset+h*sep,p+a*plane+offset+h*sep,tail*live);
   }
   EQ(got==gold,live);
 };
 fn stock=[&]{
  for(int kv=0;kv<2;kv++)for(int l=kv;l<2*L;l+=2){
    auto p=data.d+layer*l;
    CK(cudaMemcpy2DAsync(p+b*plane,pitch,p+a*plane,pitch,row*live,H,cudaMemcpyDeviceToDevice,ST));
    if(i8)CK(cudaMemcpy2DAsync(p+b*plane+offset,sep,p+a*plane+offset,sep,tail*live,H,cudaMemcpyDeviceToDevice,ST));
  }
 };
 vector<Tensor> ks(L),vs(L);
 for(int l=0;l<L;l++){
    ks[l].data=data.d+layer*(2*l);vs[l].data=data.d+layer*(2*l+1);
    ks[l].nb[3]=plane;vs[l].nb[3]=plane;
 }
 vector<CyclicKVCache::Box> boxes{{0,pitch,row*live,size_t(H)}};
 if(i8)boxes.push_back({offset,sep,tail*live,size_t(H)});
 fn together=[&]{
    if(live>64||!try_copy_cyclic_prefix(ks,vs,ks,vs,a,b,boxes,ST))stock();
 };
 Jobs j={{"stock",stock},{"batch",together}};
 string key=to_string(L)+"-"+to_string(H)+"-"+to_string(d)+"-"+to_string(live)+"-"+to_string(i8)+"-"+to_string(cap);
 eager("eager",key,j,reset,validate,1,13);
 bench("graph",key,j,reset,validate,1,11);
}
int main(int argc,char** argv){
 start(argc,argv);
 for(int l:{2,5,8})for(int h:{3,4,8})for(int live:{1,3,7,32,63,64,65})for(int q:{0,1})test(l,h,128,live,q,256);
 for(int q:{0,1})for(int live:{1,19,64})test(5,8,128,live,q,2048);
 for(int d:{64,256})for(int q:{0,1})for(int l:{2,16})test(l,4,d,17,q,512);
}
