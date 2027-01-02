#include "tim.cuh"
namespace op {




enum class EmbeddingCodec { Q6, Q8, Fp8, Bf16 };

struct alignas(8) EmbeddingQuartet {
    __nv_bfloat162 lo, hi;
};

template <EmbeddingCodec Codec>
__device__ __forceinline__ EmbeddingQuartet decode_embedding_quartet(int id, int k, int stride,
                                                                     const std::uint8_t* codes,
                                                                     const std::uint8_t* high,
                                                                     const std::uint8_t* scales) {
    static_assert(Codec != EmbeddingCodec::Bf16);
    const auto offset = static_cast<std::int64_t>(id) * stride + k;
    if constexpr (Codec == EmbeddingCodec::Fp8) {
        const auto scale    = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[id]);
        const unsigned word = reinterpret_cast<const unsigned*>(codes)[offset / 4];
        __nv_fp8x2_e4m3 a, b;
        a.__x           = static_cast<std::uint16_t>(word);
        b.__x           = static_cast<std::uint16_t>(word >> 16);
        const float2 lo = static_cast<float2>(a), hi = static_cast<float2>(b);
        return {__floats2bfloat162_rn(lo.x * scale, lo.y * scale),
                __floats2bfloat162_rn(hi.x * scale, hi.y * scale)};
    } else {
        constexpr bool six = Codec == EmbeddingCodec::Q6;
        const auto group   = offset / (six ? 64 : 32);
        const auto bits =
            static_cast<std::uint16_t>(scales[2 * group] | (scales[2 * group + 1] << 8));
        const float scale = __half2float(__ushort_as_half(bits));
        int q[4];
        if constexpr (six) {
            const unsigned lo = reinterpret_cast<const std::uint16_t*>(codes)[offset / 4];
            const unsigned hi = high[offset / 4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = ((lo >> (4 * j)) & 15u) | (((hi >> (2 * j)) & 3u) << 4);
                q[j]             = static_cast<int>(v ^ 32u) - 32;
            }
        } else {
            const char4 v = reinterpret_cast<const char4*>(codes)[offset / 4];
            q[0]          = v.x;
            q[1]          = v.y;
            q[2]          = v.z;
            q[3]          = v.w;
        }
        return {__floats2bfloat162_rn(float(q[0]) * scale, float(q[1]) * scale),
                __floats2bfloat162_rn(float(q[2]) * scale, float(q[3]) * scale)};
    }
}





__global__ void prepare_masked_block_kernel(const std::int32_t* anchors,
                                            const std::int32_t* lengths,
                                            const std::int32_t* valid_columns, std::int32_t mask_id,
                                            std::int32_t* ids, std::int32_t* positions,
                                            std::int32_t block_size) {
    const int i = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    if (i >= block_size) return;
    const int offset  = i + block_size * b;
    const int valid   = valid_columns[b];
    ids[offset]       = i == 0 ? anchors[b] : mask_id;
    positions[offset] = lengths[b] + min(i, valid - 1);
}

// A feature tile is independent of every other tile. Only the first tile
// writes the ID and position consumed by the rest of the draft round.
struct MaskedBlockRows {
    const std::int32_t* anchors;
    const std::int32_t* lengths;
    std::int32_t* valid;
    std::int32_t* ids;
    std::int32_t* positions;
    int mask;
    int width;

    template <bool Full>
    __device__ __forceinline__ void emit(int b, int column, int id) const {
        const int offset = b * width + column;
        ids[offset]      = id;
        if constexpr (Full) {
            // Column zero has one writer. No other lane reads this output.
            if (column == 0) valid[b] = width;
            positions[offset] = lengths[b] + column;
        } else {
            positions[offset] = lengths[b] + min(column, valid[b] - 1);
        }
    }
};

template <bool Full>
__global__ void prepare_masked_dense_kernel(MaskedBlockRows rows, const uint4* table, uint4* out,
                                            int vectors) {
    const int batch = blockIdx.z, column = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const int id             = column == 0 ? rows.anchors[batch] : rows.mask;
    const std::int64_t token = batch * rows.width + column;
    out[token * vectors + j] = table[static_cast<std::int64_t>(id) * vectors + j];
    if (j == 0) rows.emit<Full>(batch, column, id);
}

// Group zero reads the request's anchor. Each subsequent group decodes
// one mask quartet and writes it into up to four adjacent proposal columns.
inline constexpr int kMasksPerGroup = 4;

template <EmbeddingCodec Codec, bool Full>
__global__ void prepare_masked_quant_kernel(MaskedBlockRows rows, const std::uint8_t* codes,
                                            const std::uint8_t* high, const std::uint8_t* scales,
                                            EmbeddingQuartet* out, int dim, int stride) {
    const int batch = blockIdx.z, group = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim / 4) return;
    const int id      = group == 0 ? rows.anchors[batch] : rows.mask;
    const auto values = decode_embedding_quartet<Codec>(id, j * 4, stride, codes, high, scales);
    const int start   = group == 0 ? 0 : 1 + (group - 1) * kMasksPerGroup;
    const int count   = group == 0 ? 1 : min(kMasksPerGroup, rows.width - start);
    for (int i = 0; i < count; ++i) {
        const std::int64_t token   = batch * rows.width + start + i;
        out[token * (dim / 4) + j] = values;
    }
    if (blockIdx.x == 0 && threadIdx.x < count) rows.emit<Full>(batch, start + threadIdx.x, id);
}


namespace after {
// The first x block in each group is reserved. Only group zero
// publishes a row. Its 16 ids and positions fit in half a warp.
template <bool Full>
__device__ __forceinline__ void emit_masked_row(MaskedBlockRows rows, int batch, int group) {
    if (group == 0 && threadIdx.x < rows.width) {
        rows.emit<Full>(batch, threadIdx.x, threadIdx.x == 0 ? rows.anchors[batch] : rows.mask);
    }
}

// One group reads the anchor. Each of the others scatters one mask
// vector to at most four consecutive columns of the same request.
inline constexpr int kMasksPerGroup = 4;

template <class Value>
__device__ __forceinline__ void scatter_masked_row(int batch, int group, int width, int vectors,
                                                    int j, Value value, Value* out) {
    const int start = group == 0 ? 0 : 1 + (group - 1) * kMasksPerGroup;
    const int count = group == 0 ? 1 : min(kMasksPerGroup, width - start);
#pragma unroll
    for (int i = 0; i < kMasksPerGroup; ++i) {
        const std::int64_t token = batch * width + start + i;
        if (i < count) out[token * vectors + j] = value;
    }
}

template <bool Full>
__global__ void prepare_masked_dense_kernel(MaskedBlockRows rows, const uint4* table, uint4* out,
                                            int vectors) {
    const int batch = blockIdx.z, group = blockIdx.y;
    if (blockIdx.x == 0) return emit_masked_row<Full>(rows, batch, group);
    const int j = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const int id = group == 0 ? rows.anchors[batch] : rows.mask;
    const uint4 value = table[static_cast<std::int64_t>(id) * vectors + j];
    scatter_masked_row(batch, group, rows.width, vectors, j, value, out);
}

template <EmbeddingCodec Codec, bool Full>
__global__ void prepare_masked_quant_kernel(MaskedBlockRows rows, const std::uint8_t* codes,
                                            const std::uint8_t* high, const std::uint8_t* scales,
                                            EmbeddingQuartet* out, int dim, int stride) {
    const int batch = blockIdx.z, group = blockIdx.y;
    if (blockIdx.x == 0) return emit_masked_row<Full>(rows, batch, group);
    const int j = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (j >= dim / 4) return;
    const int id = group == 0 ? rows.anchors[batch] : rows.mask;
    const auto value = decode_embedding_quartet<Codec>(id, j * 4, stride, codes, high, scales);
    scatter_masked_row(batch, group, rows.width, dim / 4, j, value, out);
}


}
}
using namespace op;
void mask(int H,int W,int B,int kind,bool full,int rot){
 const int V=131;
 int stride=kind==1||kind==2?(H+127)/128*128:H;
 Buf<int> anchors(B),lengths(B),valid(B),ids(B*W+2),pos(B*W+2);Buf<unsigned char> data(rot*V*stride*2),hi(rot*V*stride/4+2),scales(rot*V*stride/16+64);
 Buf<uint16_t> out(H*W*B+16);
 auto rotate=[&](auto& buf){const auto step=buf.cpu.size()/rot;for(size_t i=0;i<step;i++)buf.cpu[i]=rng()&255;};
 rotate(data);rotate(hi);
 for(int i=0;i<V*stride;i++)if(kind==3&&(data.cpu[i]&127)==127)data.cpu[i]=1;
 for(int i=0;i<int(scales.cpu.size())/2;i++){int v=(kind==3?0x3c80:0x2400)+int(rng()%512);scales.cpu[2*i]=v;scales.cpu[2*i+1]=v>>8;}
 for(int j=1;j<rot;j++){
  const auto n=size_t(V)*stride;
  memcpy(data.cpu.data()+2*j*n,data.cpu.data(),2*n);
  memcpy(hi.cpu.data()+j*n/4,hi.cpu.data(),n/4);
  memcpy(scales.cpu.data()+j*(n/16),scales.cpu.data(),n/16);
 }
 data.put();hi.put();scales.put();
 for(int i=0;i<B;i++){anchors.cpu[i]=int(rng()%(V-1));lengths.cpu[i]=int(rng()%1024);valid.cpu[i]=1+rng()%W;}anchors.put();lengths.put();valid.put();
 MaskedBlockRows meta{anchors.d,lengths.d,valid.d,ids.d,pos.d,V-1,W};
 Jobs fs;
 auto apply=[&]<bool Full,EmbeddingCodec K>(){
  auto build=[&]<int N>(int t){
   dim3 g((H/(K==EmbeddingCodec::Bf16?8:4)+t-1)/t,N==0?(K==EmbeddingCodec::Bf16?W:1+(W+2)/4):1+(W+max(N,1)-2)/max(N,1),B);
   if constexpr(N>0)g.x++;
   fs.push_back({N==0?"stock":"p"+to_string(N)+"b"+to_string(t),[&,g,t,z=0]() mutable {
    const size_t ix=(z++%rot)*size_t(V)*stride;auto dc=data.d+ix*2;auto hh=hi.d+ix/4;auto sc=scales.d+ix/16;
    if constexpr(K==EmbeddingCodec::Bf16){
     if constexpr(N==0)prepare_masked_dense_kernel<Full><<<g,t,0,ST>>>(meta,(uint4*)dc,(uint4*)out.d,H/8);
     else after::prepare_masked_dense_kernel<Full><<<g,t,0,ST>>>(meta,(uint4*)dc,(uint4*)out.d,H/8);
    }else{
     if constexpr(N==0)prepare_masked_quant_kernel<K,Full><<<g,t,0,ST>>>(meta,dc,hh,sc,(EmbeddingQuartet*)out.d,H,stride);
     else after::prepare_masked_quant_kernel<K,Full><<<g,t,0,ST>>>(meta,dc,hh,sc,(EmbeddingQuartet*)out.d,H,stride);
    }
   }});
  };
  build.template operator()<0>(128);
  build.template operator()<4>(128);
 };
 auto choose=[&]<bool F>(){
 if(!kind)apply.template operator()<F,EmbeddingCodec::Bf16>();
 if(kind==1)apply.template operator()<F,EmbeddingCodec::Q6>();
 if(kind==2)apply.template operator()<F,EmbeddingCodec::Q8>();
 if(kind==3)apply.template operator()<F,EmbeddingCodec::Fp8>();
 };
 if(full)choose.template operator()<true>();else choose.template operator()<false>();
 auto valid0=valid.cpu;
 auto verify=[&]{
 out.get();ids.get();pos.get();valid.get();
 for(int b=0;b<B;++b)for(int w=0;w<W;w++){
 int row=b*W+w,id=w?V-1:anchors.cpu[b];
 EQ(ids.cpu[row]==id&&valid.cpu[b]==(full?W:valid0[b])&&pos.cpu[row]==lengths.cpu[b]+min(w,valid.cpu[b]-1),row);
 for(int d=0;d<H;d++){
 size_t u=row*H+d,a=id*stride+d;
 if(!kind){EQ(!memcmp(out.cpu.data()+u,data.cpu.data()+2*a,2),u);continue;}
 float m=0,q=0;
 if(kind==3){int x=data.cpu[a];q=ldexpf(float((x&7)+((x&120)?8:0)),max(1,((x>>3)&15))-10)*(x&128?-1:1);bf z;memcpy(&z,scales.cpu.data()+2*id,2);m=float(z);}
 else{__half z; memcpy(&z,scales.cpu.data()+2*(a/(kind==1?64:32)),2);m=float(z);
 if(kind==2)q=(signed char)data.cpu[a];
 else{int x=((data.cpu[a/2]>>((a%2)*4))&15)+16*((hi.cpu[a/4]>>((a%4)*2))&3);q=x>=32?x-64:x;}}
 bf z=__float2bfloat16(q*m);EQ(!memcmp(&z,out.cpu.data()+u,2),u);
 }}
 EQ(out.cpu[H*W*B]==0xc1c1&&unsigned(pos.cpu[W*B])==0xc1c1c1c1u&&unsigned(ids.cpu[W*B])==0xc1c1c1c1u,-1);
 };
 bench(kind?"quant":"dense",to_string(kind)+"-"+to_string(H)+"-"+to_string(W)+"-"+to_string(B)+"-"+to_string(full)+"-"+to_string(rot),fs,[&]{out.clear();pos.clear();ids.clear();if(full)valid.clear();},verify,32,5);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int k=0;k<4;k++)for(int b:{1,4,8})for(int h:{2048,3072,5120})for(int w:{1,4,5,9,12,16})for(int f:{0,1})for(int rot:{1,16})mask(h,w,b,k,f,rot);
 for(int k=0;k<4;k++)for(int w:{2,3,6,7,8,10,11,13,14,15})mask(k?2052:8,w,3,k,0,1);
 finish();
}
