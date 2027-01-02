#include "tim.cuh"
#include <chrono>
#include <stdexcept>
#define CUDA_CHECK CK
struct ShiftedPrompt {
 struct End {int at,draw,continuation;};
 End ends[8];
};
__global__ void assemble_next(const __grid_constant__ ShiftedPrompt rows,int count,int tokens,
                              const int* ids,const int* sampled,int* output,int* table_row){
 const int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i==0)*table_row=0;
 if(i>=tokens)return;
 for(int r=0;r<count;++r){
   const auto e=rows.ends[r];
   if(e.at==i){output[i]=e.draw>=0?sampled[e.draw]:e.continuation;return;}
 }
 output[i]=ids[i+1];
}
void assemble_mtp_prompt(const ShiftedPrompt& rows,int count,int tokens,const int* ids,
                         const int* sampled,int* output,int* table_row,cudaStream_t stream){
 if(count<=0||count>8||rows.ends[count-1].at!=tokens-1||tokens<=0)
   throw std::invalid_argument("invalid joint MTP extent");
 assemble_next<<<(static_cast<unsigned>(tokens)+255)/256,256,0,stream>>>(rows,count,tokens,ids,sampled,output,table_row);
 CUDA_CHECK(cudaGetLastError());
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

__global__ void scalar(int* place){*place=0;}
void test(int L,int B,int mode){
 Buf<int> tokens(L),samples(B),result(L+16);
 fill(result.cpu.begin(),result.cpu.end(),-219);
 vector<vector<int>> original;
 vector<int> want=result.cpu;
 vector<bool> ends;
 int t=0,take=0;
 for(int b=0;b<B;++b){
   int n=b==B-1?L-t:1+rng()%(L-t-(B-b)+1);
   bool end=mode==0|| (mode==1&&b%2==0)||(mode==2&&b==B-1);
   ends.push_back(end);
   vector<int> row(n+(!end));
   for(auto& x:row)x=rng()%245700;
   original.push_back(row);
   for(int j=0;j<n;++j){
     tokens.cpu[t]=row[j];
     want[t+1]=j+1<n||!end?row[j+1]:(samples.cpu[take++]=rng()%245700);
     ++t;
   }
 }
 want[L+8]=0;
 tokens.put();samples.put();
 int* out=result.d+1,*binding=result.d+L+8;
 auto reset=[&]{result.put();};
 auto validate=[&]{
    auto got=result.cpu;CK(cudaMemcpy(got.data(),result.d,got.size()*4,cudaMemcpyDeviceToHost));EQ(want==got,B);
 };
 fn stock=[&]{
   scalar<<<1,1,0,ST>>>(binding);CK(cudaGetLastError());
   vector<int> next,indices;
   for(int b=0;b<B;b++){
     auto& row=original[b];
     next.insert(next.end(),row.begin()+1,row.end());
     if(ends[b]){indices.push_back(next.size());next.push_back(0);}
   }
   CK(cudaMemcpyAsync(out,next.data(),next.size()*4,cudaMemcpyHostToDevice,ST));
   for(int i=0;i<indices.size();++i)CK(cudaMemcpyAsync(out+indices[i],samples.d+i,4,cudaMemcpyDeviceToDevice,ST));
 };
 fn direct=[&]{
   ShiftedPrompt plan{};
   int offset=0;
   vector<int> indices;
   for(int b=0;b<B;b++){
     auto& row=original[b];offset+=int(row.size())-(!ends[b]);
     plan.ends[b]={offset-1,ends[b]?int(indices.size()):-1,ends[b]?0:row.back()};
     if(ends[b])indices.push_back(offset-1);
   }
   assemble_mtp_prompt(plan,B,L,tokens.d,samples.d,out,binding,ST);
 };
 wall("shift",to_string(L)+"-"+to_string(B)+"-"+to_string(mode),{{"stock",stock},{"direct",direct}},reset,validate,1,13);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{8,19,256,512,1024,4096,8191,16384})for(int b:{2,3,4,6,8})for(int m:{0,1,2,3})test(n,b,m);
}
