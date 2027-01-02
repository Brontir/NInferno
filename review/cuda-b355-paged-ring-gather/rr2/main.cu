#include "tim.cuh"
#define CUDA_CHECK CK
constexpr unsigned kPagedKVPageSize=64;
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

struct Rows { unsigned char* data; size_t row,rows,heads,layers,stride;size_t head_bytes()const{return row*rows;} cudaPitchedPtr box()const{return make_cudaPitchedPtr(data,row*rows,row*rows,heads);} };
struct RingPart {size_t plane,layer;Rows rows;};
struct RowCopy {size_t to,from,count;};
struct RingPage {
 std::size_t to, from;
};
struct RingTiles {
 unsigned char* plane[4];
 std::size_t head[4];
 RingPage pages[96];
 unsigned code,scale;
};
template<bool Clear>
__global__ void ring_pages_kernel(const __grid_constant__ RingTiles tiles,unsigned fill){
 const auto page=tiles.pages[blockIdx.z];
 const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
 const unsigned n=tiles.code+tiles.scale;
 if(i>=2*n)return;
 const unsigned j=i>=n?i-n:i;
 const int p=(i>=n)+2*(j>=tiles.code);
 const unsigned width=j>=tiles.code?tiles.scale:tiles.code;
 const unsigned off=j>=tiles.code?j-tiles.code:j;
 auto* ptr=reinterpret_cast<uint4*>(tiles.plane[p]+blockIdx.y*tiles.head[p])+off;
 auto& dst=ptr[page.to*width];
 if constexpr(Clear)dst=make_uint4(fill,fill,fill,fill);
 else dst=ptr[page.from*width];
}
void submit_ring_pages(const RingTiles& tiles,unsigned rows,unsigned pages,bool clear,unsigned char value,cudaStream_t stream){
 const dim3 grid(((tiles.code+tiles.scale)*2+127)/128,rows,pages);
 if(clear)ring_pages_kernel<true><<<grid,128,0,stream>>>(tiles,value*0x01010101u);
 else ring_pages_kernel<false><<<grid,128,0,stream>>>(tiles,0);
 CUDA_CHECK(cudaGetLastError());
}
// The page lists of two distinct slots are disjoint. Both name the same physical pool.
bool batch_ring_pages(const std::vector<RingPart>& parts, const std::vector<RowCopy>& copies,
                      bool clear,unsigned char value,cudaStream_t stream){
    constexpr auto page=static_cast<std::size_t>(kPagedKVPageSize);
    static_assert(page==64);
    if(copies.size()<4||(parts.size()!=4&&parts.size()!=2))return false;
    const auto& base=parts.front().rows;
    if(base.row>512||base.row==0||base.heads==0||base.layers>65535/base.heads)return false;
    const auto rows=static_cast<unsigned>(base.layers*base.heads);
    const auto row_bytes=2*(base.row+(parts.size()==4?4:0));
    // Keep long, bandwidth-limited runs on the runtime's pitched transfer path.
    const std::size_t max_rows=1048576/(rows*row_bytes);
    RingTiles t{};
    for(std::size_t i=0;i<parts.size();++i){
        const auto& part=parts[i];const auto& a=part.rows;
        if(part.plane!=i||part.layer!=0||a.heads!=base.heads||a.layers!=base.layers||
           a.row!=(i<2?base.row:4)||a.rows%page!=0||
           (a.layers>1&&a.stride!=a.head_bytes()*a.heads)||
           reinterpret_cast<std::uintptr_t>(a.data)%16!=0)return false;
        t.plane[i]=reinterpret_cast<unsigned char*>(a.data);
        t.head[i]=a.head_bytes();
    }
    unsigned n=0;
    for(const auto& copy:copies){
        if(copy.count>max_rows||copy.count%page||copy.from%page||copy.to%page)return false;
        for(std::size_t j=0;j<copy.count;j+=page){
            if(n>=96)return false;
            t.pages[n++]={(copy.to+j)/page,(copy.from+j)/page};
        }
    }
    if(!n)return false;
    t.code=static_cast<unsigned>(base.row*page/16);
    t.scale=parts.size()==4?static_cast<unsigned>(4*page/16):0;
    submit_ring_pages(t,rows,n,clear,value,stream);
    return true;
}

void test(int L,int H,int dim,int P,int fp8,int run){
 vector<Rows> parts;
 vector<RowCopy> moves;
 size_t count=P*3u+3;
 for(int k=0;k<P;k+=run){
    int len=min(run,P-k);
    moves.push_back({size_t(P*3-k-len+1)*64,size_t(k)*64,size_t(len)*64});
 }
 size_t total=0;
 for(int i=0;i<(fp8?4:2);i++){
   size_t row=i<2?dim*(fp8?1:2):4;
   size_t stride=row*count*64*H;
   parts.push_back({nullptr,row,count*64,size_t(H),size_t(L),stride});
   total+=stride*L+256;
 }
 Buf<unsigned char> data(total);size_t pos=0;
 for(auto& p:parts){p.data=data.d+pos;pos+=p.stride*L+256;}
 for(size_t j=0;j<data.cpu.size();++j)data.cpu[j]=(j*79)^(j>>5)^(j>>13)^(j>>19)^(j>>23)^seed;
 for(int zero=0;zero<2;zero++){
   unsigned char value=seed%2?175:0;
   auto reset=[&]{data.put();};
   auto validate=[&]{
    vector<unsigned char> got(total);
    CK(cudaMemcpy(got.data(),data.d,total,cudaMemcpyDeviceToHost));
    auto gold=data.cpu;
    for(auto& p:parts)for(int y=0;y<L*H;++y){
     auto base=gold.data()+(p.data-data.d)+y*p.row*p.rows;
     for(auto m:moves){
      if(zero)memset(base+p.row*m.to,value,p.row*m.count);
      else memcpy(base+p.row*m.to,base+p.row*m.from,p.row*m.count);
     }
    }
    EQ(gold==got,P);
   };
   fn stock=[&]{
    for(auto& p:parts)for(auto m:moves){
     auto ext=make_cudaExtent(p.row*m.count,H,L);
     if(zero){
      auto box=p.box();box.ptr=p.data+m.to*p.row;
      CK(cudaMemset3DAsync(box,value,ext,ST));
     }else{
      cudaMemcpy3DParms box{};
      box.srcPtr=box.dstPtr=p.box();box.srcPos=make_cudaPos(m.from*p.row,0,0);box.dstPos=make_cudaPos(m.to*p.row,0,0);
      box.extent=ext;box.kind=cudaMemcpyDeviceToDevice;CK(cudaMemcpy3DAsync(&box,ST));
     }
    }
   };
   vector<RingPart> parts2;
   for(auto p:parts)parts2.push_back({parts2.size(),0,p});
   fn candidate=[&]{if(!batch_ring_pages(parts2,moves,zero,value,ST))stock();};
   Jobs arms={{"stock",stock},{"batch",candidate}};
   string key=to_string(L)+"-"+to_string(H)+"-"+to_string(dim)+"-"+to_string(P)+"-"+to_string(fp8)+"-"+to_string(run);
   eager(zero?"fill":"copy",key,arms,reset,validate,1,6);
 }
}
int main(int argc,char** argv){
 start(argc,argv);
 for(int q:{0,1})for(int p:{4,7,17})for(int l:{12,16,24,40})for(int h:{1,2})test(l,h,128,p,q,1);
 for(int r:{1,2,4,8})for(int h:{1,2,4})test(12,h,256,8,1,r);
 for(int q:{0,1})for(int l:{16,40})test(l,4,128,7,q,1);
 for(int q:{0,1})test(2,2,128,96,q,1);
}
