#include "tim.cuh"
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
 fn together=[&]{
  LivePlanes args{};
  for(int l=0;l<L*2;l++){
    auto p=data.d+layer*l;args.moves[l]={p+a*plane,p+b*plane};
  }
  args.pitch=pitch;args.scale_offset=offset;args.scale_pitch=sep;
  args.vectors=row*live/16;args.scales=tail*live/2;
  cyclic_frontier<<<dim3((args.vectors+127)/128,H,2*L),128,0,ST>>>(args);CK(cudaGetLastError());
 };
 Jobs j={{"stock",stock},{"batch",together}};
 string key=to_string(L)+"-"+to_string(H)+"-"+to_string(d)+"-"+to_string(live)+"-"+to_string(i8)+"-"+to_string(cap);
 eager("eager",key,j,reset,validate,1,13);
 bench("graph",key,j,reset,validate,1,11);
}
int main(int argc,char** argv){
 start(argc,argv);
 for(int l:{2,5,8})for(int h:{4,8})for(int live:{1,4,16,32,64,96,192})for(int q:{0,1})test(l,h,128,live,q,256);
}
