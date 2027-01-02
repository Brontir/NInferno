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


constexpr int kDim=128;
__device__ __forceinline__ const __nv_bfloat16*
row_at(const __nv_bfloat16* base, const Gemma4KvAddress& a, int binding, int p, int dim) {
    return base + gemma4_kv_plane_offset(a, binding) +
           static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * dim;
}

constexpr int kMmaRows     = 64;
constexpr int kMmaKeys     = 64;
constexpr int kMmaKeyTiles = 8;
constexpr int kMmaStride   = kDim + 8; // BF16 values a staged row: 68 words, conflict-free reads

template <int FixedHeads, int RowTiles, int Tiles = kMmaKeyTiles, bool StagePair = false>
__global__ __launch_bounds__(128) void score_mma_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* head_weights, float weight_scale, int head_count,
    const std::int32_t* positions, int width, int column0, int row_columns, int groups,
    Gemma4KvAddress a, const __nv_bfloat16* keys, int top_k, float* scores, int stride) {
    const int heads    = FixedHeads ? FixedHeads : head_count;
    constexpr int Rows = 16 * RowTiles;
    constexpr int Keys = kMmaKeys * RowTiles / 4; // of a warp
    // A partitioned query panel is shorter than a key page. Use
    // a full page here when the panel becomes the other key buffer.
    constexpr bool Pipeline = NINFERNO_HAS_CP_ASYNC && (FixedHeads == 4 || FixedHeads == 8) &&
                              (RowTiles == 4 || StagePair);
    __shared__ __align__(16) __nv_bfloat16 sa[(Pipeline ? kMmaKeys : Rows) * kMmaStride];
    __shared__ __align__(16) __nv_bfloat16 sb[kMmaKeys * kMmaStride];
    __shared__ float sw[kMmaRows];
    __shared__ int s_n[kMmaRows];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int per_group = Rows / heads; // columns a block
    const int r = blockIdx.y / groups, grp = blockIdx.y % groups;
    const int first = column0 + r * width + grp * per_group;
    const int cols  = min(per_group, row_columns - grp * per_group);
    // All four warps can check the complete panel before any block barrier.
    if constexpr (RowTiles < 4 && Tiles == 2) {
        const int end = lane < cols ? positions[first + lane] + 1 : 0;
        if (!__any_sync(0xffffffffU,
                        end > top_k && end > static_cast<int>(blockIdx.x) * (Tiles * kMmaKeys)))
            return;
    }
    if (tid < per_group) {
        int n = 0;
        if (tid < cols) {
            n = positions[first + tid] + 1;
            if (n <= top_k) n = 0;
        }
        s_n[tid] = n;
    }
    __syncthreads();
    int reach = 0;
    for (int c = 0; c < per_group; ++c) reach = max(reach, s_n[c]);
    const int s_begin = blockIdx.x * kMmaKeys * Tiles;
    if (s_begin >= reach) return;
    const int b       = first / width;
    const int binding = gemma4_kv_binding(a, b);
    // The queries (rows c * H + h) and their weights; rows of absent columns are zero.
    for (int i = tid; i < Rows * (kDim / 8); i += blockDim.x) {
        const int row = i / (kDim / 8), part = i % (kDim / 8);
        const int c = row / heads;
        uint4 v     = make_uint4(0, 0, 0, 0);
        if (c < cols) {
            v = *reinterpret_cast<const uint4*>(q +
                                                static_cast<std::int64_t>(first) * heads * kDim +
                                                static_cast<std::int64_t>(row) * kDim + part * 8);
        }
        *reinterpret_cast<uint4*>(sa + row * kMmaStride + part * 8) = v;
    }
    if (tid < Rows) {
        const int c = tid / heads;
        sw[tid] =
            c < cols
                ? weight_scale *
                      __bfloat162float(head_weights[static_cast<std::int64_t>(first) * heads + tid])
                : 0.0F;
    }
    const int row0 = warp % RowTiles * 16;
    const int key0 = warp / RowTiles * Keys;
    // The widened storage holds 64 rows, exactly the size of one key page.
    // Once each warp has read its query fragments, use that storage as the
    // other side of a two-page key pipeline.
    static_assert(kMmaKeys == (1 << kGemma4PageTokensLog2));
    const auto issue = [&](int s0, __nv_bfloat16* dst) {
        const auto* start = row_at(keys, a, binding, s0, kDim);
        const int valid   = min(kMmaKeys, reach - s0);
        // With flat storage a wrapped row still needs its own slot.
        const bool ring = a.tables == nullptr && reach > a.capacity;
#pragma unroll
        for (int i = tid; i < kMmaKeys * (kDim / 8); i += 128) {
            const int row = i / (kDim / 8), part = i % (kDim / 8);
            const auto* ptr = row >= valid ? start
                              : ring       ? row_at(keys, a, binding, s0 + row, kDim)
                                           : start + row * kDim;
            cp_async_zfill<16, Cache::cg>(dst + row * kMmaStride + part * 8, ptr + part * 8,
                                          row < valid ? 16 : 0);
        }
        cp_commit();
    };
    unsigned af[kDim / 16][4];
    if constexpr (Pipeline) {
        issue(s_begin, sb);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim; k += 16) {
            auto* frag = af[k / 16];
            ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                        smem_addr(sa + (row0 + (lane & 15)) * kMmaStride + k + (lane >> 4) * 8));
        }
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        const int s0 = s_begin + tile * kMmaKeys;
        if (s0 >= reach) break;
        if constexpr (Pipeline) {
            cp_wait<0>();
            __syncthreads(); // current keys are ready and previous reads are complete
            if (tile + 1 < Tiles && reach - s0 > kMmaKeys) {
                issue(s0 + kMmaKeys, (tile & 1) ? sb : sa);
            }
        } else {
            __syncthreads(); // the previous tile's keys are read
            for (int i = tid; i < kMmaKeys * (kDim / 8); i += blockDim.x) {
                const int row = i / (kDim / 8), part = i % (kDim / 8);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (s0 + row < reach) {
                    v = *reinterpret_cast<const uint4*>(row_at(keys, a, binding, s0 + row, kDim) +
                                                        part * 8);
                }
                *reinterpret_cast<uint4*>(sb + row * kMmaStride + part * 8) = v;
            }
            __syncthreads();
        }
        float acc[Keys / 8][4];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
        if constexpr (Pipeline) {
            const auto* current = (tile & 1) ? sa : sb;
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto* qfrag = af[k / 16];
#pragma unroll
                for (int n = 0; n < Keys / 8; n += 2) {
                    unsigned bf[4];
                    const auto* ptr = current +
                                      (key0 + n * 8 + (lane & 7) + 8 * (lane >> 4)) * kMmaStride +
                                      k + (lane & 8);
                    ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], smem_addr(ptr));
#pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        auto* z = acc[n + pair];
                        mma_bf16(z[0], z[1], z[2], z[3], qfrag[0], qfrag[1], qfrag[2], qfrag[3],
                                 bf[2 * pair], bf[2 * pair + 1]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto ld = [&](const __nv_bfloat16* base, int row, int col) {
                    return *reinterpret_cast<const unsigned*>(base + row * kMmaStride + col);
                };
                const unsigned a0 = ld(sa, row0 + g, k + 2 * t4);
                const unsigned a1 = ld(sa, row0 + g + 8, k + 2 * t4);
                const unsigned a2 = ld(sa, row0 + g, k + 2 * t4 + 8);
                const unsigned a3 = ld(sa, row0 + g + 8, k + 2 * t4 + 8);
#pragma unroll
                for (int n = 0; n < Keys / 8; ++n) {
                    const unsigned b0 = ld(sb, key0 + n * 8 + g, k + 2 * t4);
                    const unsigned b1 = ld(sb, key0 + n * 8 + g, k + 2 * t4 + 8);
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        // Rows row0 + g and row0 + g + 8: weight times ReLU, summed over each column's H rows
        // (lanes whose g differ in the low log2(H) bits).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row0 + g + half * 8;
            const float w = sw[row];
            const int c   = row / heads;
#pragma unroll
            for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = w * fmaxf(acc[n][half * 2 + j], 0.0F);
                    for (int o = 4; o < 4 * heads && o < 32; o <<= 1) {
                        v += __shfl_xor_sync(0xFFFFFFFFU, v, o);
                    }
                    const int s = s0 + key0 + n * 8 + 2 * t4 + j;
                    if (row % heads == 0 && c < cols && s < s_n[c]) {
                        scores[static_cast<std::int64_t>(first + c - column0) * stride + s] = v;
                    }
                }
            }
        }
    }
}

