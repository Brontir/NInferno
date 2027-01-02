#include "bench.h"
namespace gcopy {
inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

namespace master {
constexpr int kCopyBlock = 256;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    const auto offset = [&](const CopySide& side) {
        const Gemma4KvAddress& at = side.address;
        const int binding         = gemma4_kv_binding(at, 0);
        const std::int64_t image =
            at.tables ? 0 : static_cast<std::int64_t>(binding) * args.heads * at.capacity;
        return image + static_cast<std::int64_t>(head) * at.capacity +
               gemma4_kv_slot(at, binding, newest - row);
    };
    const auto from = offset(args.from), to = offset(args.to);
    reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
        reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
    if (chunk == 0 && args.from.scales[plane]) {
        args.to.scales[plane][to] = args.from.scales[plane][from];
    }
}

}
namespace u14 {
constexpr int kCopyBlock = 256;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
    unsigned reciprocal;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    const auto offset = [&](const CopySide& side) {
        const Gemma4KvAddress& at = side.address;
        const int binding         = gemma4_kv_binding(at, 0);
        const std::int64_t image =
            at.tables ? 0 : static_cast<std::int64_t>(binding) * args.heads * at.capacity;
        const int position = newest - row;
        if (at.tables)
            return static_cast<std::int64_t>(head) * at.capacity +
                   gemma4_kv_slot(at, binding, position);
        // floor((2^32-1)/capacity) underestimates the reciprocal.
        // For a valid position the quotient needs at most one correction.
        const unsigned q = __umulhi(static_cast<unsigned>(position), side.reciprocal);
        const unsigned n = static_cast<unsigned>(at.capacity);
        const unsigned r = static_cast<unsigned>(position) - q * n;
        return image + static_cast<std::int64_t>(head) * at.capacity + (r >= n ? r - n : r);
    };
    const auto from = offset(args.from), to = offset(args.to);
    reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
        reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
    if (chunk == 0 && args.from.scales[plane]) {
        args.to.scales[plane][to] = args.from.scales[plane][from];
    }
}

}
namespace u15 {
constexpr int kCopyBlock = 256;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

template <bool Paged>
__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    // The source is always slot storage (gemma4_kv_copy).
    const auto slot = [&](const Gemma4KvAddress& at) {
        const int binding = gemma4_kv_binding(at, 0);
        return (static_cast<std::int64_t>(binding) * args.heads + head) * at.capacity +
               (newest - row) % at.capacity;
    };
    const auto from = slot(args.from.address);
    const auto& at  = args.to.address;
    const auto to =
        Paged ? static_cast<std::int64_t>(head) * at.capacity +
                    gemma4_kv_page_slot(gemma4_kv_table(at, gemma4_kv_binding(at, 0)), newest - row)
              : slot(at);
    reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
        reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
    if (chunk == 0 && args.from.scales[plane]) {
        args.to.scales[plane][to] = args.from.scales[plane][from];
    }
}

}
namespace u16 {
constexpr int kCopyBlock = 128;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head   = blockIdx.y;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    const auto offset = [&](const CopySide& side) {
        const Gemma4KvAddress& at = side.address;
        const int binding         = gemma4_kv_binding(at, 0);
        const std::int64_t image =
            at.tables ? 0 : static_cast<std::int64_t>(binding) * args.heads * at.capacity;
        return image + static_cast<std::int64_t>(head) * at.capacity +
               gemma4_kv_slot(at, binding, newest - row);
    };
    const auto from = offset(args.from), to = offset(args.to);
    const auto src = from * chunks + chunk, dst = to * chunks + chunk;
    const uint4 k = reinterpret_cast<const uint4*>(args.from.planes[0])[src];
    const uint4 v = reinterpret_cast<const uint4*>(args.from.planes[1])[src];
    if (chunk == 0 && args.from.scales[0]) {
        args.to.scales[0][to] = args.from.scales[0][from];
        args.to.scales[1][to] = args.from.scales[1][from];
    }
    reinterpret_cast<uint4*>(args.to.planes[0])[dst] = k;
    reinterpret_cast<uint4*>(args.to.planes[1])[dst] = v;
}

}
void trial(int d,int h,int tokens,int rows,int offset,bool paged,bool scale){
 const int row=d*(scale?1:2);
 const int newest=tokens-1+offset;
 const int tableN=paged?1+newest/64:1;
 const int blocks=(rows+63)/64;
 const int cap=paged?(blocks+2)*64:rows;
 const int src=tokens*h,dst=cap*h*(paged?1:2);
 Buf<char> x(src*row*2),y(dst*row*2);
 Buf<float> sw(2*src),dw(2*dst);
 Buf<int> pos(tokens),table(tableN*2),binding(1);
 std::vector<int> pp(tokens),tt(table.n);
 for(int i=0;i<tokens;++i)pp[i]=offset+i;
 for(int i=0;i<tableN;++i)tt[tableN+i]=blocks+1-(i%(blocks+1));
 pos.up(pp);table.up(tt);binding.up({1});
 std::vector<char> input(x.n);
 const auto start=rng();
 for(size_t i=0;i<x.n;++i)input[i]=char(((i*214013u+start)*0x9e3779b9u)>>23);
 x.up(input);
 auto weight=vals<float>(sw.n,1.f); sw.up(weight);
 auto gold=blank<char>(y.n);
 auto gs=blank<float>(dw.n);
 for(int j=0;j<rows;++j){
  const int at=newest-j;
  for(int z=0;z<2;++z)for(int head=0;head<h;++head){
    int a=at%tokens+tokens*head+src*z;
    int b=paged?tt[tableN+at/64]*64+at%64:h*cap+at%cap;
    b+=head*cap+z*dst;
    memcpy(gold.data()+b*row,input.data()+a*row,row);
    if(scale)gs[b]=weight[a];
  }
 }
 auto init=[&](auto& p){
  p.rows=rows;p.heads=h;p.row_bytes=row;p.positions=pos.p;p.tokens=tokens;
  p.from.address={tokens,int64_t(src)*d,nullptr,0,nullptr,nullptr};
  p.to.address={cap,int64_t(cap)*h*d,paged?table.p:nullptr,tableN,binding.p,nullptr};
  for(int z=0;z<2;++z){
    p.from.planes[z]=x.p+z*src*row;p.to.planes[z]=y.p+z*dst*row;
    if(scale){p.from.scales[z]=sw.p+z*src;p.to.scales[z]=dw.p+z*dst;}
  }
 };
 master::CopyArgs a{};init(a);
 u14::CopyArgs b{};init(b);
 b.from.reciprocal=0xffffffffu/tokens;b.to.reciprocal=0xffffffffu/cap;
 u15::CopyArgs c{};init(c);
 u16::CopyArgs e{};init(e);
 for(int mode:{14,15,16}){
  auto launch=[&](bool cand){
   dim3 g((rows-1)/(4096/row)+1,h,2);
   if(!cand)master::gemma4_kv_copy_kernel<<<g,256,0,s>>>(a);
   else if(mode==14)u14::gemma4_kv_copy_kernel<<<g,256,0,s>>>(b);
   else if(mode==15){
    auto fn=paged?u15::gemma4_kv_copy_kernel<true>:u15::gemma4_kv_copy_kernel<false>;
    fn<<<g,256,0,s>>>(c);
   }else u16::gemma4_kv_copy_kernel<<<dim3((rows-1)/(2048/row)+1,h),128,0,s>>>(e);
  };
  check(launch,[&](bool cand){compare(y.get(),gold);compare(dw.get(),gs);y.reset();dw.reset();});
  auto tag="u"+std::to_string(mode);
  bench(tag.c_str(),tokens,rows,h,d,int(paged)+2*int(scale)+4*int(offset>10000000),y.n>2000000?10:43,launch);
 }
}
void run(){
 for(int d:{128,256,512})for(int h:{1,4,8})for(int mode=0;mode<4;++mode){
  bool paged=mode&1,scale=mode&2;
  for(int n:{33,129,256,511,576,1024,2048}){
    if(n*h*d>4000000)continue;
    int gap=1+int(rng()%2048);
    int offset=paged?700:((n&1)?1073741731:3123);
    trial(d,h,n+gap,n,offset,paged,scale);
  }
 }
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");gcopy::run();CK(cudaStreamDestroy(s));return 0;}
