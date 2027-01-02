#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
namespace ninferno::ops::detail::sparse {
constexpr int kHidden=2048,kTopK=8,kExperts=256,kSparseMoeRouteTileTokens=8;
template <bool Adaptive>
__global__ void
sparse_moe_prefill_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                 const int* __restrict__ local_rank, int* __restrict__ packed_index,
                                 const int* __restrict__ tile_bases,
                                 __nv_bfloat16* __restrict__ gathered,
                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment = static_cast<int>(blockIdx.x);
    const int token      = assignment / kTopK;
    const int expert     = ids[assignment];
    const int tile       = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    const int k       = static_cast<int>(threadIdx.x) * 8;
    const uint4 value = load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
    store_vec(gathered + static_cast<std::int64_t>(packed) * kHidden + k, value);
    if (threadIdx.x == 0) { packed_index[assignment] = packed; }
}

// Every token has eight assignments, with 256-byte alignment
// for the id and rank planes. One warp scatters the same packet
// to eight slots. Its first strip also writes the inverse map.
constexpr int kGatherThreads = 32;

__global__ __launch_bounds__(kGatherThreads) void gather_token_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
    const int* __restrict__ local_rank, int* __restrict__ packed_index,
    const int* __restrict__ tile_bases, __nv_bfloat16* __restrict__ gathered) {
    static_assert(kTopK == 8 && kHidden % (kGatherThreads * 8) == 0);
    const int token   = blockIdx.x;
    const int first   = blockIdx.x * kTopK;
    const int tile    = token / kSparseMoeRouteTileTokens;
    const int k       = (threadIdx.x + blockIdx.y * kGatherThreads) * 8;
    const uint4 value = load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
    int slots[kTopK];
    static_assert(kTopK % 4 == 0);
#pragma unroll
    for (int j = 0; j < kTopK; j += 4) {
        const int4 e = load_vec<int4>(ids + first + j);
        const int4 l = load_vec<int4>(local_rank + first + j);
        slots[j]     = tile_bases[tile * kExperts + e.x] + l.x;
        slots[j + 1] = tile_bases[tile * kExperts + e.y] + l.y;
        slots[j + 2] = tile_bases[tile * kExperts + e.z] + l.z;
        slots[j + 3] = tile_bases[tile * kExperts + e.w] + l.w;
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        store_vec(gathered + static_cast<std::int64_t>(slots[j]) * kHidden + k, value);
    }
    if (k == 0) {
#pragma unroll
        for (int j = 0; j < kTopK; ++j) packed_index[first + j] = slots[j];
    }
}

bool gather_by_token(int tokens, const DeviceClass& d) {
    // Each token spans eight CTAs. Leave space for neighbouring
    // stages of the route, including the tile and index arrays.
    constexpr auto bytes = (kTopK + 1) * kHidden * sizeof(__nv_bfloat16);
    return tokens >= 2LL * d.sms && tokens * bytes <= class_l2_bytes(d) / 2;
}
}
