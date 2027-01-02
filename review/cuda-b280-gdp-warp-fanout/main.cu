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

template <int Warps>
__global__ void gdp_warp_kernel(const __nv_bfloat16* __restrict__ conv, std::int64_t conv_ld,
                                  const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld,
                                  int beta_row, int decay_row, int heads, int nh, int dv,
                                  int tokens, bool step_major, const float* __restrict__ a_log,
                                  const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ qe,
                                  __nv_bfloat16* __restrict__ ke, __nv_bfloat16* __restrict__ ve,
                                  float* __restrict__ ge, float* __restrict__ be) {
    const int t = blockIdx.z, j=blockIdx.y;
    const int hh=blockIdx.x*Warps+threadIdx.x/32;
    if(hh>=heads) return;
    const int lane=threadIdx.x%32;
    auto* c                = conv + static_cast<std::int64_t>(t) * conv_ld;
    const int q_rows       = heads * 128;
    const int k_rows       = heads * nh * 128;
    {
        const std::int64_t col = step_major ? static_cast<std::int64_t>(j) * tokens + t
                                            : static_cast<std::int64_t>(t) * nh + j;
        const int d=4*lane;
        const auto o=(col*heads+hh)*128+d;
        const int key=(hh*nh+j)*128+d;
        const int value=(hh*nh+j)*dv+d;
        const uint2 zero={0,0};
        *reinterpret_cast<uint2*>(qe+o) = j==nh-1 ? *reinterpret_cast<const uint2*>(c+hh*128+d):zero;
        *reinterpret_cast<uint2*>(ke+o) = *reinterpret_cast<const uint2*>(c+q_rows+key);
        *reinterpret_cast<uint2*>(ve+o) = d<dv ? *reinterpret_cast<const uint2*>(c+q_rows+k_rows+value):zero;
        if (lane == 0) {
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


void run(int H,int nh,int dv,int T,int major){
 int C=H*(128+nh*(128+dv)),N=T*H*nh,L=C+H*(nh+1);
 Buf<bf> x(C*T),y(L*T),q(N*128+8),r(N*128+8),v(N*128+8);
 x.fillbf();y.fillbf();
 Buf<float> a(H),b(H),g(N+4),z(N+4);
 for(auto t:{&a,&b}){for(auto&f:t->cpu)f=(int(rng()%2049)-1024)/512.f;t->put();}
 Jobs jobs;
#define ARGS x.d,C,y.d,L,C,C+H*nh,H,nh,dv,T,major!=0,a.d,b.d,q.d,r.d,v.d,g.d,z.d
 jobs.emplace_back("stock",[&]{if(H*T<256)gdp_expand_kernel<true,false><<<dim3(T*H,nh),128,0,ST>>>(ARGS);else gdp_expand_kernel<false,false><<<T*H,128,0,ST>>>(ARGS);});
 jobs.emplace_back("w4",[&]{constexpr int W=4;gdp_warp_kernel<W><<<dim3((H+W-1)/W,nh,T),W*32,0,ST>>>(ARGS);});

 auto key=to_string(H)+"-"+to_string(nh)+"-"+to_string(dv)+"-"+to_string(T)+"-"+to_string(major);
 vector<bf> qq,rr,vv;vector<float> gg,zz;
 bench("expand",key,jobs,[&]{q.clear();r.clear();v.clear();g.clear();z.clear();},[&]{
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
 int row=(major?j*T+t:t*nh+j)*H+w;
 double d=double(float(y.cpu[t*L+C+nh*H+w]))+b.cpu[w];
 double gate=j==0?-exp(double(a.cpu[w]))*log1p(exp(d)):0.;
 EQ(abs(gate-gg[row])<.000003*(1.+abs(gate)),row);
 EQ(abs(1./(1.+exp(-double(float(y.cpu[t*L+C+w*nh+j]))))-zz[row])<.000002,row);
 for(int u=0;u<128;++u){
  EQ(float(qq[128*row+u])==(j==nh-1?float(x.cpu[t*C+w*128+u]):0.f),u);
  EQ(float(rr[128*row+u])==float(x.cpu[t*C+H*128+(w*nh+j)*128+u]),u);
  EQ(float(vv[128*row+u])==(u<dv?float(x.cpu[t*C+H*(1+nh)*128+(w*nh+j)*dv+u]):0.f),u);
 }
 }
 },12,3);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int T:{1,4,8,11,16,24,32,64,127,256,512})for(int H:{12,16,24,32,48})for(int nh:{2,3,4})for(int dv:{64,128}){
 if(T*H*nh>44000)continue;
 run(H,nh,dv,T,T<=8);
 }
}
