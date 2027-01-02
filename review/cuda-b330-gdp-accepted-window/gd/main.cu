#include "tim.cuh"
__device__ __forceinline__ float sigmoidf_(float x){return 1.0F/(1.0F+expf(-x));}
template <bool Record>
using GdpInput = std::conditional_t<Record, __nv_bfloat16, const __nv_bfloat16>;

template <bool Split, bool Record>
__global__ void gdp_expand_kernel(GdpInput<Record>* __restrict__ conv, std::int64_t conv_ld,
                                  const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld,
                                  int beta_row, int decay_row, int heads, int nh, int dv,
                                  int tokens, bool step_major, const float* __restrict__ a_log,
                                  const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ qe,
                                  __nv_bfloat16* __restrict__ ke, __nv_bfloat16* __restrict__ ve,
                                  float* __restrict__ ge, float* __restrict__ be) {
    const int t            = blockIdx.x / heads;
    const int hh           = blockIdx.x % heads;
    auto* c                = conv + static_cast<std::int64_t>(t) * conv_ld;
    const int q_rows       = heads * 128;
    const int k_rows       = heads * nh * 128;
    for (int j = Split ? int(blockIdx.y) : 0; j < nh; j += Split ? nh : 1) {
        const std::int64_t col = step_major ? static_cast<std::int64_t>(j) * tokens + t
                                            : static_cast<std::int64_t>(t) * nh + j;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            const std::int64_t o = (col * heads + hh) * 128 + d;
            qe[o]                = j == nh - 1 ? c[hh * 128 + d] : __float2bfloat16(0.0F);
            if constexpr (Record) {
                // Only this lane reads this q, on the last step. Its slot can
                // then hold a replay logit, without a barrier across blocks.
                const int row = hh * 128 + d;
                if (j == nh - 1 && row < heads * (nh + 1)) {
                    c[row] = proj[static_cast<std::int64_t>(t) * proj_ld + beta_row + row];
                }
            }
            ke[o]                = c[q_rows + (hh * nh + j) * 128 + d];
            ve[o] = d < dv ? c[q_rows + k_rows + (hh * nh + j) * dv + d] : __float2bfloat16(0.0F);
        }
        if (threadIdx.x == 0) {
            const __nv_bfloat16* p = proj + static_cast<std::int64_t>(t) * proj_ld;
            be[col * heads + hh]   = sigmoidf_(__bfloat162float(p[beta_row + hh * nh + j]));
            float g                = 0.0F;
            if (j == 0) {
                const float a  = __bfloat162float(p[decay_row + hh]) + dt_bias[hh];
                const float sp = a > 20.0F ? a : log1pf(expf(a));
                g              = -expf(a_log[hh]) * sp;
            }
            ge[col * heads + hh] = g;
        }
    }
}
__global__ void gdp_conv_commit_kernel(const __nv_bfloat16* source, __nv_bfloat16* dest,
                                       const __nv_bfloat16* __restrict__ inputs, int channels,
                                       int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    __nv_bfloat16 out[3];
    for (int i = 0; i < 3; ++i) {
        const int at = n + i; // in {window[0..3), u[0..n)}
        out[i]       = at < 3 ? source[at * channels + c]
                              : inputs[static_cast<std::int64_t>(at - 3) * channels + c];
    }
    for (int i = 0; i < 3; ++i) { dest[i * channels + c] = out[i]; }
}
template <bool Split, bool Record>
__device__ __forceinline__ void expand_steps(GdpInput<Record>* __restrict__ conv, std::int64_t conv_ld,
                                  const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld,
                                  int beta_row, int decay_row, int heads, int nh, int dv,
                                  int tokens, bool step_major, const float* __restrict__ a_log,
                                  const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ qe,
                                  __nv_bfloat16* __restrict__ ke, __nv_bfloat16* __restrict__ ve,
                                  float* __restrict__ ge, float* __restrict__ be,int row,int step) {
    const int t            = row / heads;
    const int hh           = row % heads;
    auto* c                = conv + static_cast<std::int64_t>(t) * conv_ld;
    const int q_rows       = heads * 128;
    const int k_rows       = heads * nh * 128;
    for (int j = Split ? int(step) : 0; j < nh; j += Split ? nh : 1) {
        const std::int64_t col = step_major ? static_cast<std::int64_t>(j) * tokens + t
                                            : static_cast<std::int64_t>(t) * nh + j;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            const std::int64_t o = (col * heads + hh) * 128 + d;
            qe[o]                = j == nh - 1 ? c[hh * 128 + d] : __float2bfloat16(0.0F);
            if constexpr (Record) {
                // Only this lane reads this q, on the last step. Its slot can
                // then hold a replay logit, without a barrier across blocks.
                const int row = hh * 128 + d;
                if (j == nh - 1 && row < heads * (nh + 1)) {
                    c[row] = proj[static_cast<std::int64_t>(t) * proj_ld + beta_row + row];
                }
            }
            ke[o]                = c[q_rows + (hh * nh + j) * 128 + d];
            ve[o] = d < dv ? c[q_rows + k_rows + (hh * nh + j) * dv + d] : __float2bfloat16(0.0F);
        }
        if (threadIdx.x == 0) {
            const __nv_bfloat16* p = proj + static_cast<std::int64_t>(t) * proj_ld;
            be[col * heads + hh]   = sigmoidf_(__bfloat162float(p[beta_row + hh * nh + j]));
            float g                = 0.0F;
            if (j == 0) {
                const float a  = __bfloat162float(p[decay_row + hh]) + dt_bias[hh];
                const float sp = a > 20.0F ? a : log1pf(expf(a));
                g              = -expf(a_log[hh]) * sp;
            }
            ge[col * heads + hh] = g;
        }
    }
}
__global__ void fold_scalar(const __nv_bfloat16* source,__nv_bfloat16* dest,const __nv_bfloat16* inputs,const __nv_bfloat16* outs,
 int C,int n,int H,int nh,int dv,const float* a_log,const float* dt_bias,__nv_bfloat16* qe,__nv_bfloat16* ke,__nv_bfloat16* ve,float* ge,float* be){
    const int blocks=H*n*nh;
    if(blockIdx.x>=blocks){
        using Packet=__nv_bfloat16;
        constexpr int per=sizeof(Packet)/sizeof(__nv_bfloat16);
        const int c=(blockIdx.x-blocks)*blockDim.x+threadIdx.x;
        const int stride=C/per;
        if(c>=stride)return;
        auto get=[&](int i){
            const auto at=std::int64_t(n)+i;
            return at<3?reinterpret_cast<const Packet*>(source)[at*stride+c]:
                reinterpret_cast<const Packet*>(inputs)[(at-3)*stride+c];
        };
        // Finish reading all taps before an in-place shift overwrites them.
        const auto x=get(0),y=get(1),z=get(2);
        auto* to=reinterpret_cast<Packet*>(dest)+c;
        to[0]=x;to[stride]=y;to[2*stride]=z;
        return;
    }
    const int j=int(blockIdx.x)/ (n*H);
    expand_steps<true,false>(outs,C,outs,C,0,H*nh,H,nh,dv,n,false,a_log,dt_bias,qe,ke,ve,ge,be,int(blockIdx.x)-j*n*H,j);
}
__global__ void fold_p2(const __nv_bfloat16* source,__nv_bfloat16* dest,const __nv_bfloat16* inputs,const __nv_bfloat16* outs,
 int C,int n,int H,int nh,int dv,const float* a_log,const float* dt_bias,__nv_bfloat16* qe,__nv_bfloat16* ke,__nv_bfloat16* ve,float* ge,float* be){
    const int blocks=H*n*nh;
    if(blockIdx.x>=blocks){
        using Packet=__nv_bfloat162;
        constexpr int per=sizeof(Packet)/sizeof(__nv_bfloat16);
        const int c=(blockIdx.x-blocks)*blockDim.x+threadIdx.x;
        const int stride=C/per;
        if(c>=stride)return;
        auto get=[&](int i){
            const auto at=std::int64_t(n)+i;
            return at<3?reinterpret_cast<const Packet*>(source)[at*stride+c]:
                reinterpret_cast<const Packet*>(inputs)[(at-3)*stride+c];
        };
        // Finish reading all taps before an in-place shift overwrites them.
        const auto x=get(0),y=get(1),z=get(2);
        auto* to=reinterpret_cast<Packet*>(dest)+c;
        to[0]=x;to[stride]=y;to[2*stride]=z;
        return;
    }
    const int j=int(blockIdx.x)/ (n*H);
    expand_steps<true,false>(outs,C,outs,C,0,H*nh,H,nh,dv,n,false,a_log,dt_bias,qe,ke,ve,ge,be,int(blockIdx.x)-j*n*H,j);
}
__global__ void fold_p4(const __nv_bfloat16* source,__nv_bfloat16* dest,const __nv_bfloat16* inputs,const __nv_bfloat16* outs,
 int C,int n,int H,int nh,int dv,const float* a_log,const float* dt_bias,__nv_bfloat16* qe,__nv_bfloat16* ke,__nv_bfloat16* ve,float* ge,float* be){
    const int blocks=H*n*nh;
    if(blockIdx.x>=blocks){
        using Packet=uint2;
        constexpr int per=sizeof(Packet)/sizeof(__nv_bfloat16);
        const int c=(blockIdx.x-blocks)*blockDim.x+threadIdx.x;
        const int stride=C/per;
        if(c>=stride)return;
        auto get=[&](int i){
            const auto at=std::int64_t(n)+i;
            return at<3?reinterpret_cast<const Packet*>(source)[at*stride+c]:
                reinterpret_cast<const Packet*>(inputs)[(at-3)*stride+c];
        };
        // Finish reading all taps before an in-place shift overwrites them.
        const auto x=get(0),y=get(1),z=get(2);
        auto* to=reinterpret_cast<Packet*>(dest)+c;
        to[0]=x;to[stride]=y;to[2*stride]=z;
        return;
    }
    const int j=int(blockIdx.x)/ (n*H);
    expand_steps<true,false>(outs,C,outs,C,0,H*nh,H,nh,dv,n,false,a_log,dt_bias,qe,ke,ve,ge,be,int(blockIdx.x)-j*n*H,j);
}
__global__ void fold_p8(const __nv_bfloat16* source,__nv_bfloat16* dest,const __nv_bfloat16* inputs,const __nv_bfloat16* outs,
 int C,int n,int H,int nh,int dv,const float* a_log,const float* dt_bias,__nv_bfloat16* qe,__nv_bfloat16* ke,__nv_bfloat16* ve,float* ge,float* be){
    const int blocks=H*n*nh;
    if(blockIdx.x>=blocks){
        using Packet=uint4;
        constexpr int per=sizeof(Packet)/sizeof(__nv_bfloat16);
        const int c=(blockIdx.x-blocks)*blockDim.x+threadIdx.x;
        const int stride=C/per;
        if(c>=stride)return;
        auto get=[&](int i){
            const auto at=std::int64_t(n)+i;
            return at<3?reinterpret_cast<const Packet*>(source)[at*stride+c]:
                reinterpret_cast<const Packet*>(inputs)[(at-3)*stride+c];
        };
        // Finish reading all taps before an in-place shift overwrites them.
        const auto x=get(0),y=get(1),z=get(2);
        auto* to=reinterpret_cast<Packet*>(dest)+c;
        to[0]=x;to[stride]=y;to[2*stride]=z;
        return;
    }
    const int j=int(blockIdx.x)/ (n*H);
    expand_steps<true,false>(outs,C,outs,C,0,H*nh,H,nh,dv,n,false,a_log,dt_bias,qe,ke,ve,ge,be,int(blockIdx.x)-j*n*H,j);
}
void run(int H,int nh,int dv,int T,int major){
 int C=H*(128+nh*(128+dv)),N=T*H*nh,L=C+H*(nh+1);
 Buf<bf> x(C*T),y(L*T),q(N*128+8),r(N*128+8),v(N*128+8);
 x.fillbf();y.fillbf();
 Buf<float> a(H),b(H),g(N+4),z(N+4);
 for(auto t:{&a,&b}){for(auto&f:t->cpu)f=(int(rng()%2049)-1024)/512.f;t->put();}
 Jobs jobs;
 Buf<bf> win(6*C+16),raw(T*C+16);
 win.fillbf();raw.fillbf();
 auto origin=win.cpu,correct=origin;
 int off=major?3*C:0;
 for(int k=0;k<3;++k)for(int c=0;c<C;c++)
   correct[off+k*C+c]=T+k<3?origin[(T+k)*C+c]:raw.cpu[(T+k-3)*C+c];
 jobs.emplace_back("stock",[&]{
 gdp_conv_commit_kernel<<<(C+255)/256,256,0,ST>>>(win.d,win.d+off,raw.d,C,T);
 gdp_expand_kernel<true,false><<<dim3(T*H,nh),128,0,ST>>>(x.d,C,x.d,C,0,H*nh,H,nh,dv,T,false,a.d,b.d,q.d,r.d,v.d,g.d,z.d);
 });
 jobs.emplace_back("scalar",[&]{fold_scalar<<<H*T*nh+(C/1+127)/128,128,0,ST>>>(win.d,win.d+off,raw.d,x.d,C,T,H,nh,dv,a.d,b.d,q.d,r.d,v.d,g.d,z.d);});
 jobs.emplace_back("p2",[&]{fold_p2<<<H*T*nh+(C/2+127)/128,128,0,ST>>>(win.d,win.d+off,raw.d,x.d,C,T,H,nh,dv,a.d,b.d,q.d,r.d,v.d,g.d,z.d);});
 jobs.emplace_back("p4",[&]{fold_p4<<<H*T*nh+(C/4+127)/128,128,0,ST>>>(win.d,win.d+off,raw.d,x.d,C,T,H,nh,dv,a.d,b.d,q.d,r.d,v.d,g.d,z.d);});
 jobs.emplace_back("p8",[&]{fold_p8<<<H*T*nh+(C/8+127)/128,128,0,ST>>>(win.d,win.d+off,raw.d,x.d,C,T,H,nh,dv,a.d,b.d,q.d,r.d,v.d,g.d,z.d);});
 auto key=to_string(H)+"-"+to_string(nh)+"-"+to_string(dv)+"-"+to_string(T)+"-"+to_string(major);
 vector<bf> qq,rr,vv;vector<float> gg,zz;
 bench("expand",key,jobs,[&]{win.cpu=origin;win.put();q.clear();r.clear();v.clear();g.clear();z.clear();},[&]{
 win.get();EQ(!memcmp(win.cpu.data(),correct.data(),2*correct.size()),T);
 q.get();r.get();v.get();g.get();z.get();
 if(qq.empty()){qq=q.cpu;rr=r.cpu;vv=v.cpu;gg=g.cpu;zz=z.cpu;}
 for(auto p:{make_pair(&q,&qq),make_pair(&r,&rr),make_pair(&v,&vv)}){
 EQ(!memcmp(p.first->cpu.data(),p.second->data(),(128*N+8)*2),1);
 for(int i=128*N;i<128*N+8;i++)EQ(!memcmp(&(*p.second)[i],"\301\301",2),i);
 }
 for(auto p:{make_pair(&g,&gg),make_pair(&z,&zz)}){
 EQ(!memcmp(p.first->cpu.data(),p.second->data(),(N+4)*4),2);
 for(int i=N;i<N+4;i++)EQ(!memcmp(&(*p.second)[i],"\301\301\301\301",4),i);
 }
 for(int t=0;t<T;t++)for(int j=0;j<nh;++j)for(int w=0;w<H;w++){
 int row=(t*nh+j)*H+w;
 double d=double(float(x.cpu[t*C+nh*H+w]))+b.cpu[w];
 double gate=j==0?-exp(double(a.cpu[w]))*log1p(exp(d)):0.;
 EQ(abs(gate-gg[row])<.000003*(1.+abs(gate)),row);
 EQ(abs(1./(1.+exp(-double(float(x.cpu[t*C+w*nh+j]))))-zz[row])<.000002,row);
 for(int u=0;u<128;++u){
  EQ(float(qq[128*row+u])==(j==nh-1?float(x.cpu[t*C+w*128+u]):0.f),u);
  EQ(float(rr[128*row+u])==float(x.cpu[t*C+H*128+(w*nh+j)*128+u]),u);
  EQ(float(vv[128*row+u])==(u<dv?float(x.cpu[t*C+H*(1+nh)*128+(w*nh+j)*dv+u]):0.f),u);
 }
 }
 },12,3);
}
int main(int argc,char**argv){start(argc,argv);for(int t:{1,2,3,4,6,8,10,12,16})for(int H:{12,16,24,32,48})if(H*t<256)for(int j:{2,3,4})for(int d:{64,128})for(int m:{0,1})run(H,j,d,t,m);}
