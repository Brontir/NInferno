#include "bench.h"
namespace ac5 {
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
__launch_bounds__(kCopyBlock) void old_copy(const __grid_constant__ CopyArgs args) {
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

__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y;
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
    // Resolve the two addresses once and let both planes' reads overlap.
    const auto src = from * chunks + chunk, dst = to * chunks + chunk;
    const auto k = reinterpret_cast<const uint4*>(args.from.planes[0])[src];
    const auto v = reinterpret_cast<const uint4*>(args.from.planes[1])[src];
    if (chunk == 0 && args.from.scales[0]) {
        const float k_scale = args.from.scales[0][from];
        const float v_scale = args.from.scales[1][from];
        args.to.scales[0][to] = k_scale;
        args.to.scales[1][to] = v_scale;
    }
    reinterpret_cast<uint4*>(args.to.planes[0])[dst] = k;
    reinterpret_cast<uint4*>(args.to.planes[1])[dst] = v;
}


void run() {
    for(int H:{4,8,16})for(int W:{67,256,512,1024,1088,1537,2048,4096})for(bool byte:{false,true})for(bool paged:{false,true}){
        if(W==67 && H!=4)continue;
        int ring=paged?1088:1089,C=paged?ring+64:ring,rows=std::min(W,ring),D=256,P=D*(byte?1:2);
        int newest=3073+W-1, pages=newest/64+1;
        Buf<int> pos(W),tab(2*pages),binding(1);std::vector<int> t(tab.n),p(W);
        for(int i=0;i<pages;i++)t[pages+i]=1+(i*7%(ring/64));
        for(int i=0;i<W;i++)p[i]=newest-W+1+i;
        pos.up(p);tab.up(t);binding.up({1});
        size_t inrows=size_t(H)*W,outrows=size_t(H)*C*(paged?1:2);
        Buf<char> input(inrows*P*2),dst(outrows*P*2);
        Buf<float> scales(inrows*2),outscales(outrows*2);
        std::vector<char> src(input.n);
        auto scl=vals<float>(scales.n);
        // Fill distinct packet words without spending GPU time on host random generation.
        for(size_t i=0;i<src.size();i+=8){
            std::uint64_t w=(i+seed)*0x9e3779b97f4a7c15ULL;memcpy(src.data()+i,&w,8);
        }
        input.up(src);scales.up(scl);
        auto gold=blank<char>(dst.n);auto sg=blank<float>(outscales.n);
        for(int side=0;side<2;side++)for(int h=0;h<H;h++)for(int j=0;j<rows;j++){
            int a=newest-j;
            int x=(side*H+h)*W+(a%W),y=side*outrows+h*C+(paged?(t[pages+a/64]*64+(a%64)):H*C+(a%C));
            memcpy(gold.data()+y*P,src.data()+x*P,P);if(byte)sg[y]=scl[x];
        }
        CopyArgs ca{};
        for(int j=0;j<2;j++){
            ca.from.planes[j]=input.p+j*inrows*P;ca.to.planes[j]=dst.p+j*outrows*P;
            if(byte){ca.from.scales[j]=scales.p+j*inrows;ca.to.scales[j]=outscales.p+j*outrows;}
        }
        ca.from.address.capacity=W;ca.to.address.capacity=C;ca.to.address.bindings=binding.p;
        if(paged){ca.to.address.tables=tab.p;ca.to.address.pages_per_row=pages;}
        ca.positions=pos.p;ca.tokens=W;ca.rows=rows;ca.row_bytes=P;ca.heads=H;
        auto launch=[&](bool cand){
            int n=(rows*P+4095)/4096;
            if(cand)gemma4_kv_copy_kernel<<<dim3(n,H),256,0,s>>>(ca);
            else old_copy<<<dim3(n,H,2),256,0,s>>>(ca);
        };
        check(launch,[&](bool){compare(gold,dst.get());compare(sg,outscales.get());dst.reset();outscales.reset();});
        bench("ac5",W,1,H,P,paged,16,launch);
    }
}

}
namespace ac6 {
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

constexpr int kMoveBlock = 256;

// A layer's binding, packed: the 62 layers of a launch and its other parameters stay within the
// 4 KiB every architecture takes.
struct MoveLayer {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    const std::int32_t* tables;
    const std::int32_t* bindings;
    std::int32_t capacity;
    std::int32_t pages_per_row;
    std::int32_t row_bytes;
    std::uint16_t head_dim;
    std::uint16_t heads;
};

static_assert(sizeof(MoveLayer) == 64);

constexpr int kLayersPerLaunch = 62;

struct MoveArgs {
    MoveLayer layers[kLayersPerLaunch];
    const std::int32_t* from;
    const std::int32_t* to;
    std::int32_t batch;
};

static_assert(sizeof(MoveArgs) <= 4096);

__global__
__launch_bounds__(kMoveBlock) void old_move(const __grid_constant__ MoveArgs args) {
    const MoveLayer& layer = args.layers[blockIdx.x];
    Gemma4KvAddress address;
    address.capacity      = layer.capacity;
    address.tables        = layer.tables;
    address.pages_per_row = layer.pages_per_row;
    address.bindings      = layer.bindings;
    const int chunks      = layer.row_bytes / static_cast<int>(sizeof(uint4)); // of one row
    const int plane_words = layer.heads * chunks;
    // Row packets are powers of two. Head counts need not be.
    const int shift = __ffs(chunks) - 1;
    for (unsigned row = blockIdx.y; row < static_cast<unsigned>(args.batch); row += gridDim.y) {
        if (args.from[row] < 0) { continue; }
        const int binding = gemma4_kv_binding(address, row);
        const int from    = gemma4_kv_slot(address, binding, args.from[row]);
        const int to      = gemma4_kv_slot(address, binding, args.to[row]);
        // Rows of the planes, as the scale planes count them.
        const std::int64_t first =
            layer.tables ? 0 : static_cast<std::int64_t>(binding) * layer.heads * layer.capacity;
        for (int i = threadIdx.x; i < 2 * plane_words; i += blockDim.x) {
            const int plane         = i >= plane_words;
            const int head          = (i - plane * plane_words) >> shift;
            const int chunk         = i & (chunks - 1);
            const std::int64_t rows = first + static_cast<std::int64_t>(head) * layer.capacity;
            char* const base        = layer.planes[plane];
            reinterpret_cast<uint4*>(base + (rows + to) * layer.row_bytes)[chunk] =
                reinterpret_cast<const uint4*>(base + (rows + from) * layer.row_bytes)[chunk];
            if (chunk == 0 && layer.scales[plane] != nullptr) {
                layer.scales[plane][rows + to] = layer.scales[plane][rows + from];
            }
        }
    }
}

__global__
__launch_bounds__(128) void gemma4_kv_move_kernel(const __grid_constant__ MoveArgs args) {
    const MoveLayer& layer = args.layers[blockIdx.x];
    Gemma4KvAddress address;
    address.capacity      = layer.capacity;
    address.tables        = layer.tables;
    address.pages_per_row = layer.pages_per_row;
    address.bindings      = layer.bindings;
    const int chunks      = layer.row_bytes / static_cast<int>(sizeof(uint4)); // of one row
    const int plane_words = layer.heads * chunks;
    // Row packets are powers of two. Head counts need not be.
    const int shift = __ffs(chunks) - 1;
    for (unsigned row = blockIdx.y; row < static_cast<unsigned>(args.batch); row += gridDim.y) {
        if (args.from[row] < 0) { continue; }
        const int binding = gemma4_kv_binding(address, row);
        const int from    = gemma4_kv_slot(address, binding, args.from[row]);
        const int to      = gemma4_kv_slot(address, binding, args.to[row]);
        // Rows of the planes, as the scale planes count them.
        const std::int64_t first =
            layer.tables ? 0 : static_cast<std::int64_t>(binding) * layer.heads * layer.capacity;
        for (int i = threadIdx.x; i < plane_words; i += blockDim.x) {
            const int head = i >> shift;
            const int chunk = i & (chunks - 1);
            const auto rows = first + static_cast<std::int64_t>(head) * layer.capacity;
            auto* const k = reinterpret_cast<uint4*>(layer.planes[0]);
            auto* const v = reinterpret_cast<uint4*>(layer.planes[1]);
            const auto src = (rows + from) * chunks + chunk;
            const auto dst = (rows + to) * chunks + chunk;
            const uint4 k_packet = k[src], v_packet = v[src];
            if (chunk == 0 && layer.scales[0] != nullptr) {
                const float sk = layer.scales[0][rows + from], sv = layer.scales[1][rows + from];
                layer.scales[0][rows + to] = sk;
                layer.scales[1][rows + to] = sv;
            }
            k[dst] = k_packet;
            v[dst] = v_packet;
        }
    }
}


void run(){
    for(int H:{4,8,16})for(int L:{28,48})for(int batch:{1,4,8})for(int idle:{0,1,2})for(bool byte:{false,true}){
        if(idle==1 && batch==1)continue;
        constexpr int per=2;
        int bytes=byte?256:512,capacity=per*64;
        Buf<int> indices(batch),tab(batch*per),from(batch),to(batch);
        std::vector<int> row(batch),t(tab.n),u(batch),v(batch);
        for(int i=0;i<batch;i++){
            row[i]=batch-1-i;
            for(int j=0;j<per;j++)t[per*i+j]=i*per+1-j;
            u[i]=idle==2 || (idle==1&&i%2)?-1:65+i;
            v[i]=16+i;
        }
        indices.up(row);tab.up(t);from.up(u);to.up(v);
        size_t stride=size_t(capacity)*H*batch;
        size_t n=size_t(L)*2*stride;
        Buf<char> image(n*bytes);
        Buf<float> scale(n);
        auto init=blank<char>(image.n);auto sc=blank<float>(scale.n);
        MoveArgs args{};
        for(int l=0;l<L;l++){
            MoveLayer& a=args.layers[l];
            bool paged=l%5==4;
            a.capacity=paged?capacity*batch:capacity;a.pages_per_row=per;
            a.heads=H;a.head_dim=256;a.row_bytes=bytes;a.tables=paged?tab.p:nullptr;a.bindings=indices.p;
            for(int j=0;j<2;j++){
                a.planes[j]=image.p+(l*2+j)*stride*bytes;
                a.scales[j]=byte?scale.p+(l*2+j)*stride:nullptr;
                for(int h=0;h<H;h++)for(int b=0;b<batch;b++){
                    int p=65+b;
                    size_t x=(l*2+j)*stride+(paged?h*capacity*batch+t[row[b]*per+p/64]*64+p%64:(row[b]*H+h)*capacity+p);
                    for(int i=0;i<bytes;i+=4){auto w=rng();memcpy(init.data()+x*bytes+i,&w,4);}
                    if(byte)sc[x]=float(rng()%2048);
                }
            }
        }
        args.from=from.p;args.to=to.p;args.batch=batch;
        image.up(init);scale.up(sc);
        auto launch=[&](bool cand){
            dim3 grid(L,std::min(batch,std::max(1,2*sms/L)));
            if(cand)gemma4_kv_move_kernel<<<grid,128,0,s>>>(args);
            else old_move<<<grid,256,0,s>>>(args);
        };
        auto valid=[&](bool cand){
            auto gpu=image.get();auto gs=scale.get();
            for(int l=0;l<L;l++)for(int j=0;j<2;j++)for(int h=0;h<H;h++)for(int b=0;b<batch;b++)if(u[b]>=0){
                auto where=[&](int p)->size_t{
                    return (l*2+j)*stride+(l%5==4?h*capacity*batch+t[row[b]*per+p/64]*64+p%64:(row[b]*H+h)*capacity+p);
                };
                size_t x=where(u[b]),y=where(v[b]);
                VALID(!memcmp(gpu.data()+y*bytes,init.data()+x*bytes,bytes));if(byte)VALID(gs[y]==sc[x]);
                memset(gpu.data()+y*bytes,0x5a,bytes);gs[y]=sc[y];
            }
            compare(gpu,init);compare(gs,sc);
            if(!cand){image.up(init);scale.up(sc);}
        };
        check(launch,valid);
        bench("ac6",L,batch,H,bytes,idle,64,launch);
    }
}

}
namespace ac7 {
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const auto in_range = [](float v) { return isfinite(v) ? fminf(fmaxf(v, -65504.0F), 65504.0F) : v; };
    const __half2 converted = __floats2half2_rn(in_range(__uint_as_float(bits << 16)),
                                                in_range(__uint_as_float(bits & 0xffff0000U)));
    return load_vec<std::uint32_t>(&converted);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

constexpr int kPagedKVPageSize=64;
inline constexpr int kPagedKVPageShift = 6;
inline constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;

static_assert(kPagedKVPageSize == (1 << kPagedKVPageShift));

struct PagedKVDirectMetadata {
    const std::int32_t* table;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const { return width; }

    __device__ __forceinline__ const std::int32_t* block_table() const { return table; }
};

template <bool Masked>
struct PagedKVBatchMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        if constexpr (Masked) {
            const std::int32_t valid = valid_columns[0];
            return valid <= 0 ? 0 : (valid < width ? valid : width);
        }
        return width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
    }
};

__device__ __forceinline__ std::int32_t paged_kv_physical_page(const std::int32_t* block_table,
                                                               std::int32_t position) {
    return block_table[position >> kPagedKVPageShift];
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_page_head_offset(std::int32_t physical_page,
                                                                  std::int32_t head) {
    return static_cast<std::int64_t>(LeadingExtent) * kPagedKVPageSize *
           (static_cast<std::int64_t>(head) +
            static_cast<std::int64_t>(HeadExtent) * physical_page);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(std::int32_t physical_page, std::int32_t head, std::int32_t page_offset,
                        std::int32_t leading) {
    return paged_kv_page_head_offset<LeadingExtent, HeadExtent>(physical_page, head) +
           static_cast<std::int64_t>(LeadingExtent) * page_offset + leading;
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(const std::int32_t* block_table, std::int32_t head, std::int32_t position,
                        std::int32_t leading) {
    return paged_kv_element_offset<LeadingExtent, HeadExtent>(
        paged_kv_physical_page(block_table, position), head, position & kPagedKVPageMask, leading);
}

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// Both rotated formats use two or four heads, so each two-warp CTA
// covers whole row pairs. Splitting K and V costs one CTA per input row.
// Bound the split grid to one such CTA per SM warp scheduler.
inline constexpr int kKVRotatedSplitWarps = 2;

constexpr bool kv_split_rotated_planes(std::int64_t rows, int sms) { return rows <= 4LL * sms; }

template <int KVHeadsValue>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2);
    static_assert(KVHeadsValue % kKVRotatedSplitWarps == 0);
    static constexpr int KVHeads = KVHeadsValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__global__ void old_bf16(const __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const std::int32_t* __restrict__ positions,
                                                 Metadata metadata,
                                                 __nv_bfloat16* __restrict__ cache_k,
                                                 __half* __restrict__ cache_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * kKVCacheAppendFullHeadDim *
                            Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int VecElems = 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                           (kKVCacheAppendFullHeadDim / VecElems);
    if (idx >= n) return;

    const int vec      = static_cast<int>(idx % (kKVCacheAppendFullHeadDim / VecElems));
    const int tmp      = static_cast<int>(idx / (kKVCacheAppendFullHeadDim / VecElems));
    const int kv_head  = tmp % Geometry::KVHeads;
    const int token    = tmp / Geometry::KVHeads;
    const int d        = vec * VecElems;
    const int position = positions[0] + token;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendFullHeadDim) *
                                           (kv_head + Geometry::KVHeads * token);
    const int4 k_value = load_vec<int4>(&k[src_off]);
    const int4 v_value = bf16x8_bits_to_f16x8_bits(load_vec<int4>(&v[src_off]));
    physical_page      = __shfl_sync(0xffffffffu, physical_page, 0);
    const std::int64_t cache_off =
        paged_kv_element_offset<kKVCacheAppendFullHeadDim, Geometry::KVHeads>(
            physical_page, kv_head, position & kPagedKVPageMask, d);
    store_vec(&cache_k[cache_off], k_value);
    store_vec(&cache_v[cache_off], v_value);
}

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__global__ void kv_cache_append_full_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const std::int32_t* __restrict__ positions,
                                                 Metadata metadata,
                                                 __nv_bfloat16* __restrict__ cache_k,
                                                 __half* __restrict__ cache_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * kKVCacheAppendFullHeadDim *
                            Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int VecElems = 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                           (kKVCacheAppendFullHeadDim / VecElems);
    if (idx >= n) return;

    const int vec      = static_cast<int>(idx % (kKVCacheAppendFullHeadDim / VecElems));
    const int tmp      = static_cast<int>(idx / (kKVCacheAppendFullHeadDim / VecElems));
    const int kv_head  = tmp % Geometry::KVHeads;
    const int token    = tmp / Geometry::KVHeads;
    const int d        = vec * VecElems;
    const int position = positions[0] + token;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = MultiBatch || lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendFullHeadDim) *
                                           (kv_head + Geometry::KVHeads * token);
    const int4 k_value = load_vec<int4>(&k[src_off]);
    const int4 v_value = bf16x8_bits_to_f16x8_bits(load_vec<int4>(&v[src_off]));
    if constexpr (!MultiBatch) physical_page = __shfl_sync(0xffffffffu, physical_page, 0);
    const std::int64_t cache_off =
        paged_kv_element_offset<kKVCacheAppendFullHeadDim, Geometry::KVHeads>(
            physical_page, kv_head, position & kPagedKVPageMask, d);
    store_vec(&cache_k[cache_off], k_value);
    store_vec(&cache_v[cache_off], v_value);
}


template<int H,bool masked> void cases(){
    for(int W:{1,2,4,6,8,12,16,24,32,64})for(int batch:{2,4,8}){
        constexpr int pages=3;
        int n=batch*W*H*256;
        Buf<B> k(n),v(n),ok(batch*pages*64*H*256);
        Buf<__half> ov(ok.n);
        Buf<int> table(batch*pages),rows(batch),valid(batch),pos(W*batch);
        auto x=vals<B>(n),y=vals<B>(n);auto gk=blank<B>(ok.n);auto gv=blank<__half>(ov.n);
        std::vector<int> t(table.n),r(batch),u(batch),p(pos.n);
        for(int i=0;i<batch*pages;i++)t[i]=batch*pages-1-i;
        for(int b=0;b<batch;b++){
            r[b]=(b+1)%batch;u[b]=masked?(b==0?W:b==1?0:W/2):W;
            for(int j=0;j<W;j++){
                int a=62+b+j;p[W*b+j]=a;
                if(j>=u[b])continue;
                int page=t[r[b]*pages+a/64];
                for(int h=0;h<H;h++)for(int d=0;d<256;d++){
                    int src=((b*W+j)*H+h)*256+d;
                    int dst=((page*H+h)*64+(a%64))*256+d;
                    if(!d)y[src]=B(b%2?-1.e8f:1.e8f);
                    gk[dst]=x[src];gv[dst]=__float2half_rn(std::min(std::max(float(y[src]),-65504.f),65504.f));
                }
            }
        }
        k.up(x);v.up(y);table.up(t);rows.up(r);valid.up(u);pos.up(p);
        using G=KVCacheAppendFullGeometry<H>;using Meta=PagedKVBatchMetadata<masked>;
        Meta meta{table.p,masked?valid.p:nullptr,rows.p,pages};
        auto launch=[&](bool cand){
            int warps=cand && W*H>=8 && W*H*batch<=2*sms?2:8;
            dim3 grid((W*H+warps-1)/warps,1,batch);
            if(cand)kv_cache_append_full_bf16_kernel<G,Meta,true><<<grid,warps*32,0,s>>>(k.p,v.p,pos.p,meta,ok.p,ov.p,W);
            else old_bf16<G,Meta,true><<<grid,256,0,s>>>(k.p,v.p,pos.p,meta,ok.p,ov.p,W);
        };
        check(launch,[&](bool){compare(ok.get(),gk);compare(ov.get(),gv);ok.reset();ov.reset();});
        bench("ac7",W,batch,H,(W*H>=8 && W*H*batch<=2*sms?2:8),masked,72,launch);
    }
}
void run(){cases<2,false>();cases<2,true>();cases<4,false>();cases<4,true>();}

}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");if(!only || !strcmp(only,"ac5")) ac5::run();if(!only || !strcmp(only,"ac6")) ac6::run();if(!only || !strcmp(only,"ac7")) ac7::run();CK(cudaStreamDestroy(s));return 0;}
