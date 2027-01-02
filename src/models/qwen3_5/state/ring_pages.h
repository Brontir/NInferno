#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace ninferno::models::qwen3_5 {

struct RingPage {
    std::size_t to, from;
};

struct RingTiles {
    unsigned char* plane[4];
    std::size_t head[4];
    RingPage pages[96];
    unsigned code, scale;
};

void submit_ring_pages(const RingTiles& tiles, unsigned rows, unsigned pages, bool clear,
                       unsigned char value, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
