#include "tim.cuh"
struct RingPage {
 std::size_t to, from;
};
struct RingTiles {
 unsigned char* plane[4];
 std::size_t head[4];
 RingPage pages[96];
 unsigned code,scale;
};
__global__ void gather_ring(const __grid_constant__ RingTiles tiles){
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
 dst=ptr[page.from*width];
}
__global__ void clear_ring(const __grid_constant__ RingTiles tiles,unsigned fill){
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
 dst=make_uint4(fill,fill,fill,fill);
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

struct Rows { unsigned char* data; size_t row,rows,heads,layers,stride; cudaPitchedPtr box()const{return make_cudaPitchedPtr(data,row*rows,row*rows,heads);} };
struct Move {size_t to,from,count;};
void test(int L,int H,int dim,int P,int fp8,int run){
 vector<Rows> parts;
 vector<Move> moves;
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
   fn candidate=[&]{
    RingTiles t{};
    for(int i=0;i<parts.size();i++){auto a=parts[i];t.plane[i]=a.data;t.head[i]=a.row*a.rows;}
    for(auto m:moves)for(size_t row=0;row<m.count;row+=64)t.pages[m.from/64+row/64]={(m.to+row)/64,(m.from+row)/64};
    t.code=parts[0].row*4;t.scale=fp8?16:0;
    dim3 grid(((t.code+t.scale)*2+127)/128,L*H,P);
    if(zero)clear_ring<<<grid,128,0,ST>>>(t,value*0x01010101u);
    else gather_ring<<<grid,128,0,ST>>>(t);
    CK(cudaGetLastError());
   };
   Jobs arms={{"stock",stock},{"batch",candidate}};
   string key=to_string(L)+"-"+to_string(H)+"-"+to_string(dim)+"-"+to_string(P)+"-"+to_string(fp8)+"-"+to_string(run);
   eager(zero?"fill":"copy",key,arms,reset,validate,1,6);
 }
}
int main(int argc,char** argv){
 start(argc,argv);
 for(int q:{0,1})for(int p:{4,9,17})for(int l:{12,24,40})for(int h:{2,4})test(l,h,128,p,q,1);
 for(int r:{1,2,4,8})for(int h:{1,4,8})test(16,h,256,8,1,r);
}
