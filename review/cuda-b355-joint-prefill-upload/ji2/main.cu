#include "tim.cuh"
#include <chrono>
#include <span>
#define CUDA_CHECK CK
struct PromptStart {
 int begin,end,position,delta,table,slot;
};
struct PromptPack {
 int ids[768];
 PromptStart rows[8];
};
__global__ void publish_prompt(const __grid_constant__ PromptPack pack,int length,int count,int* ids,int* positions,int* rotary,int* tables,int* slots){
 const int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<count){
   if(tables)tables[i]=pack.rows[i].table;
   if(slots)slots[i]=pack.rows[i].slot;
 }
 if(i>=length)return;
 int row=0;
 while(row<count-1&&i>=pack.rows[row].end)++row;
 const auto r=pack.rows[row];
 const int pos=r.position+(i-r.begin);
 ids[i]=pack.ids[i];
 positions[i]=pos;
 if(rotary)rotary[i]=pos+r.delta;
}
bool try_publish_prompt(const int* tokens,int length,std::span<const PromptStart> rows,int* ids,int* positions,int* rotary,int* tables,int* slots,cudaStream_t stream){
 if(length<1||length>768||rows.empty()||rows.size()>8)return false;
 PromptPack pack{};
 std::copy_n(tokens,length,pack.ids);
 std::copy(rows.begin(),rows.end(),pack.rows);
 publish_prompt<<<(length+127)/128,128,0,stream>>>(pack,length,static_cast<int>(rows.size()),ids,positions,rotary,tables,slots);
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

__global__ void fillpos(int* pos,int n,int start){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n)pos[i]=start+i;
}
void test(int L,int B,int mode){
 int span=L+64;
 Buf<int> data(5*span);
 fill(data.cpu.begin(),data.cpu.end(),-101);
 int* ids=data.d;int* positions=ids+span;int* rotary=positions+span;int* tables=rotary+span;int* slots=tables+span;
 vector<int> ts,ps,rs,table,slot;
 vector<PromptStart> rows;
 for(int b=0;b<B;b++){
   int end=b==B-1?L:int(ts.size()+1+rng()%(L-(int)ts.size()-(B-b)+1));
   int start=int(rng()%32000);
   int off=b%2?127:-17;
   rows.push_back({int(ts.size()),end,start,off,19-b,b*5});
   table.push_back(19-b);slot.push_back(b*5);
   for(int i=0;ts.size()<end;++i){ts.push_back(rng()%240000);ps.push_back(start+i);rs.push_back(start+i+off);}
 }
 auto reset=[&]{data.put();};
 auto validate=[&]{
   auto want=data.cpu;
   copy(ts.begin(),ts.end(),want.begin());
   copy(ps.begin(),ps.end(),want.begin()+span);
   if(mode==2)copy(rs.begin(),rs.end(),want.begin()+2*span);
   if(mode)copy(table.begin(),table.end(),want.begin()+3*span);
   if(mode==3)copy(slot.begin(),slot.end(),want.begin()+4*span);
   auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,data.cpu.size()*4,cudaMemcpyDeviceToHost));EQ(want==got,B);
 };
 auto upload=[&](int* p,const vector<int>& a){CK(cudaMemcpyAsync(p,a.data(),a.size()*4,cudaMemcpyHostToDevice,ST));};
 fn stock=[&]{
   upload(ids,ts);
   if(!mode){
      fillpos<<<(L+255)/256,256,0,ST>>>(positions,L,ps[0]);CK(cudaGetLastError());return;
   }
   upload(positions,ps);
   if(mode==2)upload(rotary,rs);
   upload(tables,table);
   if(mode==3)upload(slots,slot);
 };
 fn candidate=[&]{
   if(!try_publish_prompt(ts.data(),L,rows,ids,positions,mode==2?rotary:nullptr,mode?tables:nullptr,mode==3?slots:nullptr,ST))stock();
 };
 string k=to_string(L)+"-"+to_string(B)+"-"+to_string(mode);
 wall("upload",k,{{"stock",stock},{"packed",candidate}},reset,validate,1,17);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{8,19,64,129,256,512,767,768,769}){test(n,1,0);for(int b:{2,3,5,8})for(int m:{1,2,3})test(n,b,m);}
}
