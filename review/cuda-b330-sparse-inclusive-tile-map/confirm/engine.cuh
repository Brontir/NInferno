#include "ops/common/math.cuh"
namespace ninferno::ops::detail::sparse {
constexpr int kTopK=8,kExperts=256,kSparseMoeRouteTileTokens=8;
// Partition each expert's history into Segments contiguous ranges. Each
// segment has a full expert row, so loads from adjacent threads are contiguous.
template <int Segments>
__global__ __launch_bounds__(Segments* kExperts) void sparse_moe_prefill_scan_kernel(
    const int* __restrict__ tile_counts, int* __restrict__ tile_bases,
    int* __restrict__ expert_offsets, int* __restrict__ route_job_experts,
    int* __restrict__ route_job_columns, int* __restrict__ route_job_count, int route_tiles,
    int job_bn, int tokens, bool adaptive) {
    static_assert(kExperts == 256 && Segments * kExperts <= 1024);
    constexpr int warps = kExperts / 32;
    __shared__ int prefix[Segments][kExperts];
    __shared__ int slots[warps], work[warps];
    const int tid     = static_cast<int>(threadIdx.x);
    const int segment = tid / kExperts;
    const int expert  = tid % kExperts;
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int span    = (route_tiles + Segments - 1) / Segments;
    const int lo      = span * segment;
    const int hi      = min(lo + span, route_tiles);
    int own           = 0;
    for (int t = lo; t < hi; ++t) own += tile_counts[t * kExperts + expert];
    if constexpr (Segments > 1) {
        prefix[segment][expert] = own;
        __syncthreads();
    }
    int count = 0, jobs = 0, start = 0, job = 0;
    if (segment == 0) {
        if constexpr (Segments > 1) {
#pragma unroll
            for (int i = 0; i < Segments; ++i) count += prefix[i][expert];
        } else
            count = own;
        jobs  = (count + job_bn - 1) / job_bn;
        start = count;
        job   = jobs;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a = __shfl_up_sync(0xffffffffU, start, d);
            const int b = __shfl_up_sync(0xffffffffU, job, d);
            if (lane >= d) {
                start += a;
                job += b;
            }
        }
        if (lane == 31) {
            slots[warp] = start;
            work[warp]  = job;
        }
    }
    const int touched = __syncthreads_count(count > 0);
    if (segment == 0) {
        int x = lane < warp ? slots[lane] : 0;
        int y = lane < warp ? work[lane] : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        x = __reduce_add_sync(0xffffffffU, x);
        y = __reduce_add_sync(0xffffffffU, y);
#else
#    pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            x += __shfl_xor_sync(0xffffffffU, x, d);
            y += __shfl_xor_sync(0xffffffffU, y, d);
        }
#endif
        start += x - count;
        job += y - jobs;
        expert_offsets[expert] = start;
        if (expert == kExperts - 1) {
            const int total          = job + jobs;
            expert_offsets[kExperts] = start + count;
            route_job_count[0]       = adaptive && total * 2 > 7 * tokens ? -total : total;
            route_job_count[1]       = touched;
        }
        if constexpr (Segments > 1) {
            int cursor = start;
#pragma unroll
            for (int i = 0; i < Segments; ++i) {
                const int n       = prefix[i][expert];
                prefix[i][expert] = cursor;
                cursor += n;
            }
        }
    }
    if constexpr (Segments > 1) {
        __syncthreads();
        start = prefix[segment][expert];
    }
    for (int t = lo; t < hi; ++t) {
        const int at   = t * kExperts + expert;
        tile_bases[at] = start;
        start += tile_counts[at];
    }
    if (segment == 0) {
        for (int j = 0; j < jobs; ++j) {
            route_job_experts[job + j] = expert;
            route_job_columns[job + j] = j * job_bn;
        }
    }
}

// Publishes the packed-column map without moving activations. One thread per assignment, so
// unlike the gather it reads the tile-local rank and writes the inverse map from the same
// thread and never has the two live in one buffer.
template <bool Adaptive>
__global__ void
sparse_moe_prefill_index_kernel(const int* __restrict__ ids, const int* __restrict__ local_rank,
                                int* __restrict__ packed_index, const int* __restrict__ tile_bases,
                                int* __restrict__ packed_token, int assignments,
                                const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (assignment >= assignments) { return; }
    const int token  = assignment / kTopK;
    const int expert = ids[assignment];
    const int tile   = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    packed_index[assignment] = packed;
    packed_token[packed]     = token;
}

constexpr int kSparseMoePrefillSliceMax=4096;
// Inclusive counts end each column with its expert's total.
// Adjacent threads handle neighboring experts and 32 independent
// segments cover the full tile history. Transpose the segment
// totals for a warp scan without requiring another global pass.
constexpr int kRouteColumns = 8;

template <int Rows>
__global__ __launch_bounds__(kRouteColumns *
                             32) void sparse_tile_totals(const int* __restrict__ counts,
                                                         int* __restrict__ inclusive, int tiles) {
    static_assert(kExperts % kRouteColumns == 0);
    __shared__ int boundary[32][kRouteColumns + 1];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int seg = tid / kRouteColumns, column = tid % kRouteColumns;
    const int e     = blockIdx.x * kRouteColumns + column;
    const int first = seg * Rows;
    int packet[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++)
        packet[r] = first + r < tiles ? counts[(first + r) * kExperts + e] : 0;
#pragma unroll
    for (int r = 1; r < Rows; r++) packet[r] += packet[r - 1];
    boundary[seg][column] = packet[Rows - 1];
    __syncthreads();
    const int own = boundary[lane][warp];
    int sum       = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += x;
    }
    __syncwarp();
    boundary[lane][warp] = sum - own;
    __syncthreads();
    const int origin = boundary[seg][column];
#pragma unroll
    for (int r = 0; r < Rows; r++)
        if (first + r < tiles) inclusive[(first + r) * kExperts + e] = origin + packet[r];
}

// Each CTA needs just the final row to locate all its experts.
// One emits the job list. A map entry adds its expert's offset
// to the count through the previous tile and its local rank.
constexpr int kMapItems = 2;

__global__ __launch_bounds__(kExperts) void sparse_tile_index(
    const int* __restrict__ ids, const int* __restrict__ local_rank,
    const int* __restrict__ inclusive, int tiles, int assignments, int job_bn,
    int* __restrict__ offsets, int* __restrict__ experts, int* __restrict__ columns,
    int* __restrict__ job_count, int* __restrict__ inverse, int* __restrict__ packed) {
    constexpr int stride = 32;
    static_assert(kExperts == 256 && kTopK == 8 && kSparseMoeRouteTileTokens == 8);
    __shared__ int starts[kExperts], totals[8];
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    const int n    = inclusive[(tiles - 1) * kExperts + e];
    const int jobs = job_bn == 64 ? (n + 63) / 64 : (n + 31) / 32;
    // At most 32768 assignments and at most one tail job per expert.
    static_assert(kSparseMoePrefillSliceMax == 4096);
    const int both = n + (jobs << 16);
    int prefix     = both;
#pragma unroll
    for (int d = 1; d < stride; d *= 2) {
        int prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    if (lane == 31) totals[warp] = prefix;
    const int live = __syncthreads_count(n != 0);
    prefix -= both;
#pragma unroll
    for (int w = 0; w < 7; ++w)
        if (w < warp) prefix += totals[w];
    const int start = prefix & 0xffff, job = prefix >> 16;
    starts[e] = start;
    __syncthreads();
    if (!blockIdx.x) {
        offsets[e] = start;
        if (e == kExperts - 1) {
            offsets[kExperts] = start + n;
            job_count[0]      = job + jobs;
            job_count[1]      = live;
        }
        for (int i = 0; i < jobs; ++i) {
            experts[job + i] = e;
            columns[job + i] = i * job_bn;
        }
    }
#pragma unroll
    for (int i = 0; i < kMapItems; ++i) {
        const int j = (blockIdx.x * kMapItems + i) * kExperts + e;
        if (j >= assignments) break;
        const int id = ids[j], t = j / kTopK, tile = t / kSparseMoeRouteTileTokens;
        const int at =
            starts[id] + (tile ? inclusive[(tile - 1) * kExperts + id] : 0) + local_rank[j];
        inverse[j] = at;
        packed[at] = t;
    }
}

}
