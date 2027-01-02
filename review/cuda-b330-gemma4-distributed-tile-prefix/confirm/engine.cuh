#include "ops/gemma4_moe/gemma4_moe_common.cuh"
namespace ninferno::ops::detail::gemma4 {
__device__ __forceinline__ int warp_inclusive_scan(int value) {
    const int lane = threadIdx.x & 31;
    int inclusive  = value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int carried = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += carried; }
    }
    return inclusive;
}

// ---- grouping -----------------------------------------------------------------------------------
// Selection writes a rank local to its eight-token tile; the scan turns the
// tile counts into bases, then the scatter publishes where every assignment
// landed. The order inside an expert's run carries no numerics: every packed
// column is computed on its own and read back through packed_index in rank
// order.
__device__ __forceinline__ int block128_exclusive_scan(int value, int* totals) {
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = (tid % kExperts) >> 5;
    const int inclusive = warp_inclusive_scan(value);
    if (lane == 31) { totals[warp] = inclusive; }
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; ++w) { base += totals[w]; }
    return base + inclusive - value;
}

template <int stripes>
__global__ __launch_bounds__(kExperts* stripes) void scan_kernel(
    const int* __restrict__ tile_counts, int route_tiles, int* __restrict__ tile_bases,
    int* __restrict__ offsets, int* __restrict__ job_experts, int* __restrict__ job_columns,
    int* __restrict__ job_count) {
    static_assert(stripes == 1 || stripes == 8);
    __shared__ int warp_totals[stripes][kExperts / 32];

    const int stripe = stripes == 1 ? 0 : threadIdx.x / kExperts;
    const int expert = stripes == 1 ? threadIdx.x : threadIdx.x % kExperts;
    const int lo     = route_tiles * stripe / stripes;
    const int hi     = route_tiles * (stripe + 1) / stripes;
    int count        = 0;
    int before       = 0;
    if constexpr (stripes == 1) {
        for (int tile = 0; tile < route_tiles; ++tile) {
            count += tile_counts[static_cast<std::int64_t>(tile) * kExperts + expert];
        }
    } else {
        // Each stripe handles a contiguous interval of tiles. Its cursor starts after
        // all preceding stripes of this expert, so the resulting tile order is unchanged.
        __shared__ int sums[stripes][kExperts];
        int subtotal = 0;
#pragma unroll 4
        for (int tile = lo; tile < hi; ++tile) {
            subtotal += tile_counts[static_cast<std::int64_t>(tile) * kExperts + expert];
        }
        sums[stripe][expert] = subtotal;
        __syncthreads();
#pragma unroll
        for (int s = 0; s < stripes; ++s) {
            const int n = sums[s][expert];
            count += n;
            if (s < stripe) before += n;
        }
    }
    int* totals    = warp_totals[stripe];
    const int jobs = (count + kJobColumns - 1) / kJobColumns;
    // Pack assignment and job prefixes in one scan. No cross-field carry, even
    // when the slice is full and every expert needs a partial job.
    static_assert(kSliceMax * kTopK < (1 << 16));
    static_assert(kSliceMax * kTopK / kJobColumns + kExperts < (1 << 15));
    const int packed    = block128_exclusive_scan((jobs << 16) | count, totals);
    const int base      = packed & 0xFFFF;
    const int job_begin = packed >> 16;
    if (stripe == 0) {
        offsets[expert] = base;
        if (expert == kExperts - 1) offsets[kExperts] = base + count;
    }
    int cursor = base + before;

    for (int tile = lo; tile < hi; ++tile) {
        const std::int64_t index = static_cast<std::int64_t>(tile) * kExperts + expert;
        tile_bases[index]        = cursor;
        cursor += tile_counts[index];
    }
    for (int job = stripe; job < jobs; job += stripes) {
        job_experts[job_begin + job] = expert;
        job_columns[job_begin + job] = job * kJobColumns;
    }
    const int touched = __syncthreads_count(stripe == 0 && count > 0);
    if (stripe == 0 && expert == kExperts - 1) {
        job_count[0] = job_begin + jobs;
        job_count[1] = touched;
    }
}

__global__ void index_kernel(const int* __restrict__ ids, const int* __restrict__ local_rank,
                             const int* __restrict__ tile_bases, int assignments,
                             int* __restrict__ packed_index, int* __restrict__ packed_token,
                             int* __restrict__ packed_expert) {
    const int assignment =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (assignment >= assignments) { return; }
    const int token  = assignment / kTopK;
    const int expert = ids[assignment];
    const int tile   = token / kRouteTile;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    packed_index[assignment] = packed;
    packed_token[packed]     = token;
    packed_expert[packed]    = expert;
}

// Up to four jobs per expert, a single CTA can keep the complete tile map in shared
// memory. Let the scatter threads fetch ids and ranks while the first four warps scan.
// Larger maps use the separate scan and index kernels above.
template <int Tiles, int Threads>
__global__ __launch_bounds__(Threads) void scan_scatter_kernel(
    const int* __restrict__ tile_counts, int route_tiles, int* __restrict__ offsets,
    int* __restrict__ job_experts, int* __restrict__ job_columns, int* __restrict__ job_count,
    const int* __restrict__ ids, const int* __restrict__ local_rank, int assignments,
    int* __restrict__ packed_index, int* __restrict__ packed_token,
    int* __restrict__ packed_expert) {
    static_assert(kExperts == 128 && kRouteTile == 8 && kTopK == 8 && kJobColumns == 64);
    static_assert(Tiles == 8 || Tiles == 16 || Tiles == 32);
    static_assert(Threads % kExperts == 0);
    // Each token selects distinct experts, so an expert can receive at most one
    // assignment per token. For a single job, scatter directly to the short outputs.
    constexpr int kMaxJobs = Tiles * kRouteTile / kJobColumns;
    constexpr int kColumns = Tiles * kRouteTile * kTopK;
    constexpr int kWidth   = kMaxJobs == 4 ? 2 : 1;
    constexpr int kItems   = kColumns / (Threads * kWidth);
    static_assert(kItems * Threads * kWidth == kColumns);
    __shared__ int warp_totals[kExperts / 32];
    __shared__ int bases[Tiles][kExperts];
    __shared__ int ordered[kMaxJobs > 1 ? kColumns : 1];

    const int tid = static_cast<int>(threadIdx.x);
    // Both streams are independent of tile_counts. Keep them separate until
    // scatter so packing a rank cannot stall the count loads.
    int2 pair[kItems][kWidth];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int a = (tid + i * Threads) * kWidth;
        if (a < assignments) {
            if constexpr (kWidth == 2) {
                // Both arrays start at a 256-byte boundary. The last token, too,
                // contributes eight assignments, so no pair straddles the end.
                const int2 id   = load_vec<int2>(ids + a);
                const int2 rank = load_vec<int2>(local_rank + a);
                pair[i][0]      = make_int2(id.x, rank.x);
                pair[i][1]      = make_int2(id.y, rank.y);
            } else {
                pair[i][0] = make_int2(ids[a], local_rank[a]);
            }
        }
    }

    int counts[Tiles];
    int count = 0;
    if (tid < kExperts) {
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            counts[t] = t < route_tiles ? tile_counts[t * kExperts + tid] : 0;
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) count += counts[t];
    }
    const int jobs =
        kMaxJobs == 1 ? static_cast<int>(count != 0) : (count + kJobColumns - 1) / kJobColumns;
    // Only the first four warps scan. Keep the barrier outside the branch so
    // the scatter-only warps also arrive before any tile base can be consumed.
    const int warp  = tid >> 5;
    const int local = (jobs << 16) | count;
    int prefix      = 0;
    if (tid < kExperts) {
        prefix = warp_inclusive_scan(local);
        if ((tid & 31) == 31) warp_totals[warp] = prefix;
    }
    __syncthreads();
    int job_end = 0;
    if (tid < kExperts) {
        prefix -= local;
#pragma unroll
        for (int w = 0; w < kExperts / 32 - 1; ++w) {
            if (w < warp) prefix += warp_totals[w];
        }
        const int job_begin = prefix >> 16;
        int cursor          = prefix & 0xFFFF;
        offsets[tid]        = cursor;
        if (tid == kExperts - 1) offsets[kExperts] = cursor + count;
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            if (t < route_tiles) {
                bases[t][tid] = cursor;
                cursor += counts[t];
            }
        }
#pragma unroll
        for (int j = 0; j < kMaxJobs; ++j) {
            if (j < jobs) {
                job_experts[job_begin + j] = tid;
                job_columns[job_begin + j] = j * kJobColumns;
            }
        }
        job_end = job_begin + jobs;
    }
    // Publishes all tile bases. The other CTA threads contribute zero to touched.
    const int touched = __syncthreads_count(count > 0);
    if (tid == kExperts - 1) {
        job_count[0] = job_end;
        job_count[1] = touched;
    }

#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int a = (tid + i * Threads) * kWidth;
        if (a < assignments) {
#pragma unroll
            for (int j = 0; j < kWidth; ++j) {
                const int expert    = pair[i][j].x;
                const int rank      = pair[i][j].y;
                const int token     = (a + j) / kTopK;
                const int packed    = bases[token / kRouteTile][expert] + rank;
                packed_index[a + j] = packed;
                if constexpr (kMaxJobs > 1) {
                    ordered[packed] = (token << 8) | expert;
                } else {
                    packed_token[packed]  = token;
                    packed_expert[packed] = expert;
                }
            }
        }
    }
    if constexpr (kMaxJobs > 1) {
        // The atomic local ranks enumerate each tile's expert run exactly once.
        // Consume that permutation in packed order for two coalesced outputs.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kColumns / Threads; ++i) {
            const int a = tid + i * Threads;
            if (a < assignments) {
                const int value  = ordered[a];
                packed_token[a]  = value >> 8;
                packed_expert[a] = value & 255;
            }
        }
    }
}

// One CTA owns a contiguous interval of tiles. The selector
// supplied local ranks, so a CTA only needs the total and the
// number of slots before its interval for each expert.
template <int Tiles, int Threads>
__global__ __launch_bounds__(Threads) void tile_prefix(
    const int* __restrict__ counts, int tiles, int* __restrict__ offsets, int* __restrict__ experts,
    int* __restrict__ columns, int* __restrict__ jobs, const int* __restrict__ ids,
    const int* __restrict__ local_rank, int assignments, int* __restrict__ index,
    int* __restrict__ token, int* __restrict__ expert) {
    static_assert(kExperts == 128 && kRouteTile == 8 && kTopK == 8);
    static_assert(Tiles == 8 || Tiles == 16);
    static_assert(Threads == 512);
    // Each token selects an expert at most once. Both packed
    // sums below therefore fit without carry or signed overflow.
    static_assert(kSliceMax < (1 << 15) && kSliceMax * kTopK < (1 << 16));
    static_assert(kSliceMax * kTopK / kJobColumns + kExperts < (1 << 15));
    constexpr int stripes = Threads / kExperts;
    constexpr int items   = Tiles * kRouteTile * kTopK / Threads;
    __shared__ int sums[stripes][kExperts], totals[stripes][kExperts / 32];
    __shared__ int bases[Tiles][kExperts];
    const int tid = threadIdx.x, stripe = tid / kExperts, e = tid % kExperts;
    const int tile  = blockIdx.x * Tiles;
    const int start = tile * kRouteTile * kTopK;
    int id[items], position[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int a = start + tid + i * Threads;
        if (a < assignments) {
            id[i]       = ids[a];
            position[i] = local_rank[a];
        }
    }
    // Low half counts the entire slice. High half counts the
    // preceding tiles. Read the local counts alongside this sweep.
    int sum = 0;
#pragma unroll 8
    for (int t = stripe; t < tiles; t += stripes) {
        int n = counts[t * kExperts + e];
        sum += n + (t < tile ? n << 16 : 0);
    }
    sums[stripe][e] = sum;
    int local[Tiles / stripes];
#pragma unroll
    for (int t = 0; t < Tiles / stripes; ++t) {
        const int k = tile + stripe * (Tiles / stripes) + t;
        local[t]    = k < tiles ? counts[k * kExperts + e] : 0;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int s = 0; s < stripes; ++s) total += sums[s][e];
    const int count  = total & 65535;
    const int size   = (count + kJobColumns - 1) / kJobColumns;
    const int packed = block128_exclusive_scan((size << 16) | count, totals[stripe]);
    const int offset = packed & 65535, job = packed >> 16;
    int cursor = offset + (total >> 16);
    int own    = 0;
#pragma unroll
    for (int n : local) own += n;
    // The scan barrier retired the previous sums. Reuse them
    // to start each stripe after the preceding local stripes.
    sums[stripe][e] = own;
    __syncthreads();
#pragma unroll
    for (int s = 0; s < stripes - 1; ++s)
        if (s < stripe) cursor += sums[s][e];
#pragma unroll
    for (int t = 0; t < Tiles / stripes; ++t) {
        bases[stripe * (Tiles / stripes) + t][e] = cursor;
        cursor += local[t];
    }
    // Only the first block publishes offsets and jobs. All
    // blocks exchange their own tile bases before scattering.
    if (!blockIdx.x) {
        if (!stripe) {
            offsets[e] = offset;
            if (e == kExperts - 1) offsets[kExperts] = offset + count;
        }
        for (int j = stripe; j < size; j += stripes) {
            experts[job + j] = e;
            columns[job + j] = j * kJobColumns;
        }
        int touched = __syncthreads_count(stripe == 0 && count > 0);
        if (tid == kExperts - 1) {
            jobs[0] = job + size;
            jobs[1] = touched;
        }
    } else {
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int a = start + tid + i * Threads;
        if (a < assignments) {
            const int p = bases[(tid + i * Threads) / (kRouteTile * kTopK)][id[i]] + position[i];
            index[a]    = p;
            token[p]    = a / kTopK;
            expert[p]   = id[i];
        }
    }
}

}
