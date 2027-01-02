#include "tim.cuh"
struct PagePlane {
 uint4* base;
 unsigned long long pitch;
 unsigned vectors;
 int rows;
};
constexpr int kPagePlanes=96;
struct PageBatch { PagePlane planes[kPagePlanes]; };
__global__ void page_fork(const __grid_constant__ PageBatch batch,int source,int destination){
 const auto p=batch.planes[blockIdx.z];
 if(blockIdx.y>=p.rows)return;
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=p.vectors)return;
 auto* base=p.base+blockIdx.y*p.pitch+i;
 base[static_cast<unsigned long long>(destination)*p.vectors]=base[static_cast<unsigned long long>(source)*p.vectors];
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

struct Plane { uint8_t* p; size_t width,pitch; int heads; };
void test(int L, int H, int dim,int layout,int fmt) {
 vector<Plane> planes;
 size_t size=0;
 int pages=6;
 for(int l=0;l<L;l++){
  for(int z=0;z<(fmt==0?2:4);z++){
    int bytes=fmt==0?dim*2:z<2?(fmt==2&&z==1?dim/2:dim):2;
    size_t width=bytes*64u*(layout?1:H);
    planes.push_back({nullptr,width,width*pages,layout?H:1});
    size+=width*pages*(layout?H:1)+256;
  }
 }
 Buf<uint8_t> bytes(size);size_t start=0;
 for(auto& a:planes){
    a.p=bytes.d+start;start+=a.pitch*a.heads+256;
 }
 for(size_t i=0;i<bytes.cpu.size();i++)bytes.cpu[i]=((i*71u)^(i>>8)^(i>>15)^seed)&255;
 auto init=bytes.cpu;
 int src=4,dst=1;
 for(const auto& a:planes)
  for(int y=0;y<a.heads;++y){
    auto* p=bytes.cpu.data()+(a.p-bytes.d)+y*a.pitch;
    memcpy(p+dst*a.width,p+src*a.width,a.width);
  }
 auto want=bytes.cpu;
 auto reset=[&]{bytes.cpu=init;bytes.put();};
 auto validate=[&]{bytes.get();EQ(want==bytes.cpu,L);};
 fn stock=[&]{
    for(auto a:planes){
       if(layout)CK(cudaMemcpy2DAsync(a.p+dst*a.width,a.pitch,a.p+src*a.width,a.pitch,a.width,a.heads,cudaMemcpyDeviceToDevice,ST));
       else CK(cudaMemcpyAsync(a.p+dst*a.width,a.p+src*a.width,a.width,cudaMemcpyDeviceToDevice,ST));
    }
 };
 fn batched=[&]{
    PageBatch batch{};
    for(int base=0;base<planes.size();base+=kPagePlanes){
      int n=min(int(planes.size())-base,kPagePlanes);
      unsigned most=0;int heads=0;
      for(int i=0;i<n;++i){
        auto a=planes[base+i];
        unsigned v=unsigned(a.width/16);
        batch.planes[i]={reinterpret_cast<uint4*>(a.p),a.pitch/16,v,a.heads};
        most=max(most,v);heads=max(heads,a.heads);
      }
      page_fork<<<dim3((most+255)/256,heads,n),256,0,ST>>>(batch,src,dst);CK(cudaGetLastError());
    }
 };
 Jobs methods={{"stock",stock},{"batch",batched}};
 string key=to_string(L)+"-"+to_string(H)+"-"+to_string(dim)+"-"+to_string(layout)+"-"+to_string(fmt);
 eager("eager",key,methods,reset,validate,1,7);
 bench("graph",key,methods,reset,validate,1,8);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int l:{8,16,40})for(int h:{2,4,8})for(int o:{0,1})for(int f:{0,1,2})test(l,h,128,o,f);
}
