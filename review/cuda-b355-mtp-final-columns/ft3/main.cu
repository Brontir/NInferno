#include "tim.cuh"
#define CUDA_CHECK CK
__global__ void gather_tail(const unsigned short* x,const unsigned short* ah,int width,
 const int* rope,int tokens,unsigned short* x_tail,unsigned short* ah_tail,int* pos){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<width){
      x_tail[i]=x[i];
      ah_tail[i]=ah[i];
    }
    if(i<3)pos[i]=rope[static_cast<std::size_t>(i+1)*tokens-1];
}
void gather_mtp_tail(const void* x,const void* ah,int width,const int* rope,int tokens,
                     void* x_tail,void* ah_tail,int* pos,cudaStream_t stream){
    gather_tail<<<(width+255)/256,256,0,stream>>>(static_cast<const unsigned short*>(x),
         static_cast<const unsigned short*>(ah),width,rope,tokens,
         static_cast<unsigned short*>(x_tail),static_cast<unsigned short*>(ah_tail),pos);
    CUDA_CHECK(cudaGetLastError());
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

void test(int H,int T){
 Buf<unsigned short> data(2*(H+16)),out(2*(H+16));
 for(auto& a:data.cpu)a=rng();
 fill(out.cpu.begin(),out.cpu.end(),0x7777);
 Buf<int> pos(T*3),result(10);
 for(int& a:pos.cpu)a=rng();
 fill(result.cpu.begin(),result.cpu.end(),-45);
 auto want=out.cpu;
 for(int k=0;k<2;k++)copy_n(data.cpu.data()+k*(H+16),H,want.data()+k*(H+16));
 auto expectedPos=result.cpu;
 for(int i=0;i<3;i++)expectedPos[i+1]=pos.cpu[T*(i+1)-1];
 data.put();pos.put();
 auto reset=[&]{out.put();result.put();};
 auto validate=[&]{
    auto got=result.cpu;CK(cudaMemcpy(got.data(),result.d,got.size()*sizeof(int),cudaMemcpyDeviceToHost));EQ(got==expectedPos,T);
    auto got2=out.cpu;CK(cudaMemcpy(got2.data(),out.d,got2.size()*2,cudaMemcpyDeviceToHost));EQ(got2==want,H);
 };
 fn stock=[&]{
  for(int j:{0,H+16})CK(cudaMemcpyAsync(out.d+j,data.d+j,H*2,cudaMemcpyDeviceToDevice,ST));
  for(int i=0;i<3;i++)CK(cudaMemcpyAsync(result.d+i+1,pos.d+T*(i+1)-1,4,cudaMemcpyDeviceToDevice,ST));
 };
 fn packed=[&]{gather_mtp_tail(data.d,data.d+H+16,H,pos.d,T,out.d,out.d+H+16,result.d+1,ST);};
 Jobs js={{"stock",stock},{"gather",packed}};
 string key=to_string(H)+"-"+to_string(T);
 eager("columns",key,js,reset,validate,1,29);
 bench("graph",key,js,reset,validate,8,7);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int h:{1024,1536,2048,2560,3072,3584,4096,5120,6144,8192})for(int t:{1,8,27,52,256,512,1024,2049,4096,8191})test(h,t);
}
