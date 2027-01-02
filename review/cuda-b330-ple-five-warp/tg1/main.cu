#include "tim.cuh"
constexpr std::int32_t kQwen4PleMaxNgram = 3;
/// The most table rows a column gathers: (ngram - 1) * heads_per_ngram (Qwen4: 2 * 8).
inline constexpr std::int32_t kQwen4PleMaxHeads = 16;
/// The most values a table row holds (embedding_length_per_layer_input: Qwen4-35B-A3B 128,
/// Qwen3.8-Flash-Next 160; a multiple of 32).
inline constexpr std::int32_t kQwen4PleMaxDim = 512;
/// The hyper-connection streams of the residual the layer adds into (its hidden width H: 2048 in
/// Qwen4-35B-A3B, 2560 in Qwen3.8-Flash-Next, a multiple of 256, read from the value's rows).
inline constexpr std::int32_t kQwen4PleStreams = 4;
/// The conv: kernel 4, dilation = ngram = 3, so each sequence keeps the last 9 conv inputs.
inline constexpr std::int32_t kQwen4PleConvKernel   = 4;
inline constexpr std::int32_t kQwen4PleConvDilation = 3;
inline constexpr std::int32_t kQwen4PleConvHistory  = 9;
/// The most rows of one sequence a call with parent indices (a speculative round) takes.
inline constexpr std::int32_t kQwen4PleMaxRoundRows = 64;

/**
 * The hash constants (GGUF qwen4exp.ple.*). heads() = (ngram - 1) * heads_per_ngram <=
 * kQwen4PleMaxHeads; 2 <= ngram <= kQwen4PleMaxNgram; head_offsets[h] + head_vocab[h] < 2^31.
 */
struct Qwen4PleHash {
    std::int32_t ngram           = 3;
    std::int32_t heads_per_ngram = 8;
    std::int32_t eos             = 0; // ple.eos_token_id
    std::uint64_t multipliers[kQwen4PleMaxNgram]{};
    std::uint32_t head_offsets[kQwen4PleMaxHeads]{};
    std::uint32_t head_vocab[kQwen4PleMaxHeads]{};

    [[nodiscard]] constexpr std::int32_t heads() const { return (ngram - 1) * heads_per_ngram; }
};

/**
 * The rows of one column (llama.cpp set_input, verbatim). With context[0] the column's own token
 * and context[s] the token s positions back (s = 1 .. ngram-1; any negative value: no token, as
 * before the sequence start or a cell the cache no longer holds):
 *
 *   ctx[0] = context[0]
 *   ctx[s] = eos                      once context[s'] < 0 or context[s'] == eos for some s' <= s
 *          = context[s]               otherwise
 *   mixed_n = XOR_{i<n} (uint64(ctx[i]) * multipliers[i])          (uint64 wrap), n = 2..ngram
 *   rows[(n-2) * heads_per_ngram + g] = mixed_n % head_vocab[h] + head_offsets[h]
 *
 * The column's own EOS does not cut its context. The caller maps a position whose input is an
 * embedding (an image) to the image token id (ple.image_token_id, or eos where the file has none),
 * as the reference stores ple_embd_token in the cell; that holds for the predecessors too.
 * Host form: the reference of the device Ops and the rows of a host-side gather.
 */
void qwen4_ple_hash_rows(const Qwen4PleHash& hash, const std::int32_t* context, std::int32_t* rows);

/**
 * Where a call finds its columns' n-gram contexts. Exactly one form is set.
 *
 * Context form (`context` non-null): device I32 [ngram, N], the host-built context of each column
 * (context[s + ngram * j], s as in qwen4_ple_hash_rows).
 *
 * Chain form (`tokens` non-null), for rows whose tokens exist only on the device (an in-graph
 * draft chain or tree): tokens device I32 [T, B], the rows' own tokens; parents device I32 [T, B]
 * or null, row t's predecessor within its sequence (null: t - 1; -1: the round's root, before row
 * 0); history device I32 [ngram - 1, Slots], history[e - 1 + (ngram - 1) * slot] the token e
 * positions before the root (-1: none); slots device I32 [B] or null (b). The predecessor s steps
 * back walks the parents; a walk that leaves the round after i steps reads history at e = s - i.
 * A parent index is < its row.
 */
struct Qwen4PleTokens {
    const std::int32_t* context    = nullptr;
    const std::int32_t* tokens     = nullptr;
    const std::int32_t* parents    = nullptr;
    const std::int32_t* history    = nullptr;
    const std::int32_t* slots      = nullptr;
    std::int32_t rows_per_sequence = 0; // T (chain form)
    std::int32_t sequences         = 0; // B (chain form)
};

__host__ __device__ inline std::uint64_t ngram_mix(const Qwen4PleHash& h, const long long* ctx,
                                                   int n) {
    std::uint64_t mixed = std::uint64_t(ctx[0]) * h.multipliers[0];
    for (int j = 1; j < n; ++j) { mixed ^= std::uint64_t(ctx[j]) * h.multipliers[j]; }
    return mixed;
}

// set_input's window: an EOS (or a missing token) at or before s cuts everything from s on.
template <int N = 0>
__host__ __device__ inline void cut_window(const Qwen4PleHash& h, const std::int32_t* in,
                                           long long* ctx) {
    ctx[0]   = in[0];
    bool cut = false;
    for (int s = 1; s < (N ? N : h.ngram); ++s) {
        const std::int32_t t = cut ? -1 : in[s];
        cut                  = cut || t < 0 || t == h.eos;
        ctx[s]               = cut ? h.eos : t;
    }
}

__host__ __device__ inline std::int32_t head_row(const Qwen4PleHash& h, const long long* ctx,
                                                 int head) {
    const int n = head / h.heads_per_ngram + 2;
    return std::int32_t(ngram_mix(h, ctx, n) % h.head_vocab[head] + h.head_offsets[head]);
}

// The row d steps back from row t of one sequence: >= 0 a row of the call, else -e, the walk left
// the call's rows e (>= 1) positions before the root. parents: this sequence's [T] or null (t - 1).
__device__ __forceinline__ int ancestor(const std::int32_t* parents, int t, int d) {
    if (parents == nullptr) { return t >= d ? t - d : -(d - t); }
    int cur = t;
    for (int i = 1; i <= d; ++i) {
        const int p = parents[cur];
        if (p < 0) { return -(d - i + 1); }
        cur = p;
    }
    return cur;
}

// The context (own token first, then 1 .. ngram-1 back) of column j.
template <int N = 0>
__device__ __forceinline__ void column_context(const Qwen4PleHash& h, const Qwen4PleTokens& tk,
                                               int j, std::int32_t* in) {
    const int size = N ? N : h.ngram;
    if (tk.context != nullptr) {
        for (int s = 0; s < size; ++s) { in[s] = tk.context[s + size * j]; }
        return;
    }
    const int T = tk.rows_per_sequence, b = j / T, t = j - b * T;
    const std::int32_t* tok  = tk.tokens + std::int64_t(b) * T;
    const std::int32_t* par  = tk.parents != nullptr ? tk.parents + std::int64_t(b) * T : nullptr;
    const int slot           = tk.slots != nullptr ? tk.slots[b] : b;
    const std::int32_t* hist = tk.history + std::int64_t(slot) * (size - 1);
    in[0]                    = tok[t];
    for (int s = 1; s < size; ++s) {
        const int a = ancestor(par, t, s);
        in[s]       = a >= 0 ? tok[a] : hist[-a - 1];
    }
}

enum class TableFormat { Iq4Nl, Q5_1, Q8, Bf16 };

struct TableView {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr;
    const std::uint8_t* scales = nullptr;
    std::int64_t q8_row_bytes  = 0; // Q8 RowSplit: padded K bytes a row
    std::int64_t rows          = 0;
    int dim                    = 0; // values a row (a multiple of 32)
};

// kvalues_iq4nl[q] by byte selection from four packed words (no table in memory).
__device__ __forceinline__ float iq4nl_value(unsigned q) {
    constexpr unsigned kW0 = 0xBFAD9881u; // -127 -104 -83 -65
    constexpr unsigned kW1 = 0xF6EADDCFu; // -49 -35 -22 -10
    constexpr unsigned kW2 = 0x26190D01u; // 1 13 25 38
    constexpr unsigned kW3 = 0x71594535u; // 53 69 89 113
    const unsigned lo      = __byte_perm(kW0, kW1, q & 7u);
    const unsigned hi      = __byte_perm(kW2, kW3, q & 7u);
    const unsigned b       = (q & 8u) ? hi : lo;
    return float(static_cast<signed char>(b & 0xffu));
}

__device__ __forceinline__ float half_at(const std::uint8_t* p, std::int64_t index) {
    return __half2float(__ushort_as_half(reinterpret_cast<const unsigned short*>(p)[index]));
}

// The four values pos .. pos + 3 of table row `row` (pos % 4 == 0), times scale.
template <TableFormat F>
__device__ __forceinline__ float4 decode4(const TableView& t, std::int64_t row, int pos,
                                          float scale) {
    float v[4];
    if constexpr (F == TableFormat::Bf16) {
        const uint2 w = *reinterpret_cast<const uint2*>(t.codes + (row * t.dim + pos) * 2);
        v[0]          = __uint_as_float(w.x << 16);
        v[1]          = __uint_as_float(w.x & 0xffff0000u);
        v[2]          = __uint_as_float(w.y << 16);
        v[3]          = __uint_as_float(w.y & 0xffff0000u);
    } else if constexpr (F == TableFormat::Q8) {
        const std::int64_t blk = row * (t.q8_row_bytes / 32) + (pos >> 5);
        const unsigned w = *reinterpret_cast<const unsigned*>(t.codes + row * t.q8_row_bytes + pos);
        const float d = half_at(t.scales, blk);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __fmul_rn(float(static_cast<signed char>((w >> (8 * i)) & 0xffu)), d);
        }
    } else {
        const std::int64_t blk = row * (t.dim / 32) + (pos >> 5);
        const int p            = pos & 31; // first value within the 32-value block
        const unsigned w       = *reinterpret_cast<const unsigned*>(t.codes + blk * 16 + (p & 15));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned byte = (w >> (8 * i)) & 0xffu;
            unsigned q          = p < 16 ? (byte & 0xfu) : (byte >> 4);
            if constexpr (F == TableFormat::Iq4Nl) {
                v[i] = __fmul_rn(half_at(t.scales, blk), iq4nl_value(q));
            } else {
                const unsigned qh = reinterpret_cast<const unsigned*>(t.high)[blk];
                q |= ((qh >> (p + i)) & 1u) << 4;
                v[i] = __fadd_rn(__fmul_rn(float(q), half_at(t.scales, 2 * blk)),
                                 half_at(t.scales, 2 * blk + 1));
            }
        }
    }
    return make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
}

// Row source: rows (I32 [heads, N]) or the hash of a token form.
struct RowSource {
    const std::int32_t* rows = nullptr;
    Qwen4PleHash hash{};
    Qwen4PleTokens tokens{};
    int heads = 0;
};

// Sixteen rows from a three-token window. Supplying the reciprocals at
// launch keeps dynamic 64-bit remainders out of the embedding kernel.
struct TrigramSource : RowSource {
    std::uint64_t reciprocal[16];
};
template <TableFormat F, bool Bf16Out, class Source = RowSource>
__global__ void __launch_bounds__(256)
    ple_gather_kernel(Source src, TableView table, float scale, void* out, int columns) {
    const int item = int((blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (item >= columns * src.heads) { return; }
    std::int64_t row;
    if constexpr (std::is_same_v<Source, TrigramSource>) {
        const int j = item / 16, head = item % 16;
        std::int32_t in[3];
        long long ctx[3];
        column_context<3>(src.hash, src.tokens, j, in);
        cut_window<3>(src.hash, in, ctx);
        const auto* m   = src.hash.multipliers;
        std::uint64_t x = std::uint64_t(ctx[0]) * m[0] ^ std::uint64_t(ctx[1]) * m[1];
        if (head >= 8) x ^= std::uint64_t(ctx[2]) * m[2];

        // floor((2^64 - 1) / v) underestimates 2^64 / v by at most one.
        // For x < 2^64 the high product is at most one below floor(x/v).
        // The uncorrected remainder is < 2v <= 2^32, so low words suffice.
        const unsigned q = unsigned(__umul64hi(x, src.reciprocal[head]));
        const unsigned v = src.hash.head_vocab[head];
        const unsigned r = unsigned(x) - q * v;
        row              = std::int64_t(src.hash.head_offsets[head]) + (r >= v ? r - v : r);
    } else if (src.rows != nullptr) {
        row = src.rows[item];
    } else {
        const int j = item / src.heads, head = item - j * src.heads;
        std::int32_t in[kQwen4PleMaxNgram];
        long long ctx[kQwen4PleMaxNgram];
        column_context(src.hash, src.tokens, j, in);
        cut_window(src.hash, in, ctx);
        row = head_row(src.hash, ctx, head);
    }
    // Four values a lane a pass of 128 (Qwen4's 128-value rows: one pass; Flash-Next's 160: a
    // second pass of 8 lanes).
    for (int pos = 4 * lane; pos < table.dim; pos += 128) {
        const float4 v        = decode4<F>(table, row, pos, scale);
        const std::int64_t at = std::int64_t(item) * table.dim + pos;
        if constexpr (Bf16Out) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 w;
            w.x = *reinterpret_cast<const unsigned*>(&a);
            w.y = *reinterpret_cast<const unsigned*>(&b);
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
        } else {
            *reinterpret_cast<float4*>(static_cast<float*>(out) + at) = v;
        }
    }
}

template <TableFormat F>
__global__ void pack_kernel(TrigramSource src, TableView table,float scale,void* out){
    const int item=int(blockIdx.x)*4+int(threadIdx.x)/40, packet=int(threadIdx.x)%40;
    const int pos = 4*packet;
    table.dim = 160;
    const int j=item/16,head=item%16;
        std::int32_t in[3];
        long long ctx[3];
        column_context<3>(src.hash, src.tokens, j, in);
        cut_window<3>(src.hash, in, ctx);
        const auto* m   = src.hash.multipliers;
        std::uint64_t x = std::uint64_t(ctx[0]) * m[0] ^ std::uint64_t(ctx[1]) * m[1];
        if (head >= 8) x ^= std::uint64_t(ctx[2]) * m[2];

        // floor((2^64 - 1) / v) underestimates 2^64 / v by at most one.
        // For x < 2^64 the high product is at most one below floor(x/v).
        // The uncorrected remainder is < 2v <= 2^32, so low words suffice.
        const unsigned q = unsigned(__umul64hi(x, src.reciprocal[head]));
        const unsigned vocab = src.hash.head_vocab[head];
        const unsigned r = unsigned(x) - q * vocab;
        const auto row = std::int64_t(src.hash.head_offsets[head]) + (r >= vocab ? r - vocab : r);
        const float4 v        = decode4<F>(table, row, pos, scale);
        const std::int64_t at = std::int64_t(item) * table.dim + pos;
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 w;
            w.x = *reinterpret_cast<const unsigned*>(&a);
            w.y = *reinterpret_cast<const unsigned*>(&b);
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
}
template <TableFormat F>
__global__ void tail_kernel(TrigramSource src, TableView table,float scale,void* out){
    const int item=int(blockIdx.x)*4+(threadIdx.x<128 ? threadIdx.x/32 : (threadIdx.x-128)/8), packet=threadIdx.x<128?threadIdx.x%32:32+threadIdx.x%8;
    const int pos = 4*packet;
    table.dim = 160;
    const int j=item/16,head=item%16;
        std::int32_t in[3];
        long long ctx[3];
        column_context<3>(src.hash, src.tokens, j, in);
        cut_window<3>(src.hash, in, ctx);
        const auto* m   = src.hash.multipliers;
        std::uint64_t x = std::uint64_t(ctx[0]) * m[0] ^ std::uint64_t(ctx[1]) * m[1];
        if (head >= 8) x ^= std::uint64_t(ctx[2]) * m[2];

        // floor((2^64 - 1) / v) underestimates 2^64 / v by at most one.
        // For x < 2^64 the high product is at most one below floor(x/v).
        // The uncorrected remainder is < 2v <= 2^32, so low words suffice.
        const unsigned q = unsigned(__umul64hi(x, src.reciprocal[head]));
        const unsigned vocab = src.hash.head_vocab[head];
        const unsigned r = unsigned(x) - q * vocab;
        const auto row = std::int64_t(src.hash.head_offsets[head]) + (r >= vocab ? r - vocab : r);
        const float4 v        = decode4<F>(table, row, pos, scale);
        const std::int64_t at = std::int64_t(item) * table.dim + pos;
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 w;
            w.x = *reinterpret_cast<const unsigned*>(&a);
            w.y = *reinterpret_cast<const unsigned*>(&b);
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
}
template <TableFormat F>
__global__ void single_kernel(TrigramSource src, TableView table,float scale,void* out){
    const int item=int(blockIdx.x),packet=int(threadIdx.x);
    if(packet>=40)return;
    const int pos = 4*packet;
    table.dim = 160;
    const int j=item/16,head=item%16;
        std::int32_t in[3];
        long long ctx[3];
        column_context<3>(src.hash, src.tokens, j, in);
        cut_window<3>(src.hash, in, ctx);
        const auto* m   = src.hash.multipliers;
        std::uint64_t x = std::uint64_t(ctx[0]) * m[0] ^ std::uint64_t(ctx[1]) * m[1];
        if (head >= 8) x ^= std::uint64_t(ctx[2]) * m[2];

        // floor((2^64 - 1) / v) underestimates 2^64 / v by at most one.
        // For x < 2^64 the high product is at most one below floor(x/v).
        // The uncorrected remainder is < 2v <= 2^32, so low words suffice.
        const unsigned q = unsigned(__umul64hi(x, src.reciprocal[head]));
        const unsigned vocab = src.hash.head_vocab[head];
        const unsigned r = unsigned(x) - q * vocab;
        const auto row = std::int64_t(src.hash.head_offsets[head]) + (r >= vocab ? r - vocab : r);
        const float4 v        = decode4<F>(table, row, pos, scale);
        const std::int64_t at = std::int64_t(item) * table.dim + pos;
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 w;
            w.x = *reinterpret_cast<const unsigned*>(&a);
            w.y = *reinterpret_cast<const unsigned*>(&b);
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
}

template<TableFormat F>
void run(int T,int mode){
 int D=160,N=1024*16,B=N*5;
 TrigramSource tri{};
 tri.heads=16;
 auto &p=tri.hash;
 p.eos=42;
 for(auto &m:p.multipliers)m=(uint64_t(rng())<<32)|rng();
 for(int h=0;h<16;++h){p.head_offsets[h]=1024*h;p.head_vocab[h]=1021-h*2;tri.reciprocal[h]=~uint64_t(0)/p.head_vocab[h];}
 Buf<int> tokens(T),par(T),hist(2),ctx(3*T);
 for(int i=0;i<T;i++){tokens.cpu[i]=i%17==3?p.eos:rng()%200000;par.cpu[i]=i?(i-1)/2:-1;}
 hist.cpu={-1,345};
 for(int i=0;i<T;i++){
  int x=i;
  for(int l=0;l<3;++l){ctx.cpu[3*i+l]=x<0?hist.cpu[-x-1]:tokens.cpu[x];x=mode==2&&x>=0?par.cpu[x]:x-1;}
 }
 hist.put();tokens.put();par.put();ctx.put();
 tri.tokens={mode?nullptr:ctx.d,tokens.d,mode==2?par.d:nullptr,hist.d,nullptr,T,1};
 int pitch=192;
 Buf<bf> tv(N*D);
 Buf<unsigned char> codes(N*pitch);Buf<unsigned> high(B);Buf<__half> scale(B*2);
 tv.fillbf();codes.randomize();high.randomize();
 for(auto &x:scale.cpu)x=__float2half(((int)(rng()%2048)-1024)/512.f);
 scale.put();
 TableView view{F==TableFormat::Bf16?(unsigned char*)tv.d:codes.d,(unsigned char*)high.d,(unsigned char*)scale.d,pitch,N,D};
 float gain=0.7123f;
 Buf<bf> out(T*16*D);
 vector<bf> ref(out.cpu.size());
 constexpr int vals[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
 for(int j=0;j<T;j++)for(int h=0;h<16;h++){
   uint64_t mix=0;bool end=false;
   for(int l=0;l<2+(h>=8);l++){int x=ctx.cpu[3*j+l];end|=l>0&&(x<0||x==p.eos);mix^=p.multipliers[l]*(end?p.eos:x);}
   int r=1024*h+mix%p.head_vocab[h];
   for(int i=0;i<D;i++){
    int b=5*r+i/32;
    float v;
    if constexpr(F==TableFormat::Bf16)v=__bfloat162float(tv.cpu[D*r+i]);
    else if constexpr(F==TableFormat::Q8)v=(signed char)codes.cpu[pitch*r+i]*__half2float(scale.cpu[(pitch*r+i)/32]);
    else{
     int z=(codes.cpu[16*b+i%16]>>(i%32>=16?4:0))&15;
     if constexpr(F==TableFormat::Iq4Nl)v=vals[z]*__half2float(scale.cpu[b]);
     else{z|=((high.cpu[b]>>(i%32))&1)*16;volatile float w=z*__half2float(scale.cpu[2*b]);v=w+__half2float(scale.cpu[2*b+1]);}
    }
    ref[(j*16+h)*D+i]=__float2bfloat16_rn(v*gain);
   }
 }
 Jobs jobs={{"stock",[&]{ple_gather_kernel<F,true,TrigramSource><<<2*T,256,0,ST>>>(tri,view,gain,out.d,T);}}};
 jobs.push_back({"pack",[&]{pack_kernel<F><<<4*T,160,0,ST>>>(tri,view,gain,out.d);}});
 jobs.push_back({"tail",[&]{tail_kernel<F><<<4*T,160,0,ST>>>(tri,view,gain,out.d);}});
 jobs.push_back({"single",[&]{single_kernel<F><<<16*T,64,0,ST>>>(tri,view,gain,out.d);}});

 bench("gather",to_string(T)+"-"+to_string(mode)+"-"+to_string(int(F)),jobs,[&]{out.clear();},[&]{out.get();EQ(!memcmp(out.cpu.data(),ref.data(),2*ref.size()),T);},T>256?3:12,3);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int T:{1,2,4,8,16,32,64,128,512,2048})for(int mode:{0,1,2}){
run<TableFormat::Bf16>(T,mode);
run<TableFormat::Q8>(T,mode);
run<TableFormat::Q5_1>(T,mode);
run<TableFormat::Iq4Nl>(T,mode);
}}
