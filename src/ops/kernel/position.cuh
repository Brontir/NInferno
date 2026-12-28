#pragma once

#include <cstdint>

namespace ninferno::ops {

__global__ void fill_i32_positions_kernel(std::int32_t* positions, std::int32_t count,
                                          std::int32_t start) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { positions[i] = start + i; }
}

__global__ void offset_i32_positions_kernel(const std::int32_t* source, const std::int32_t* delta,
                                            std::int32_t* destination, std::int32_t count) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { destination[i] = source[i] + delta[0]; }
}

__global__ void feed_sampled_tokens_kernel(const std::int32_t* sampled, std::int32_t* record,
                                           std::int32_t* tokens, std::int32_t* cache_positions,
                                           std::int32_t* rope_positions, std::int32_t count) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        const std::int32_t token = sampled[i];
        record[i]                = token;
        tokens[i]                = token;
        cache_positions[i] += 1;
        rope_positions[i] += 1;
    }
}

__global__ void mtp_seed_positions_kernel(int first, const int* delta, int* positions, int* rope,
                                          int* frontier, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        positions[i] = first + i;
        rope[i]      = first + i + delta[0];
    }
    if (i == 0) frontier[0] = first + count;
}

__global__ void prefill_positions_kernel(int* positions, int* rope, int* next, int* next_rope,
                                         int first, int delta, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        positions[i] = first + i;
        if (rope) rope[i] = first + i + delta;
    }
    if (i == 0 && next) {
        next[0]      = first + count;
        next_rope[0] = first + count + delta;
    }
}

__global__ void offset_i32_immediate_kernel(const int* source, int delta, int* destination,
                                            int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) destination[i] = source[i] + delta;
}

__global__ void mtp_final_ids_kernel(const int* current, const int* bonus, int* shifted,
                                     int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) shifted[i] = i + 1 < count ? current[i + 1] : bonus[0];
}

__global__ void prime_session_kernel(int* position, int* step, int first, const int* pending,
                                     int* emitted) {
    position[0] = first;
    step[0]     = pending ? 1 : 0;
    if (pending) emitted[0] = pending[0];
}

} // namespace ninferno::ops
