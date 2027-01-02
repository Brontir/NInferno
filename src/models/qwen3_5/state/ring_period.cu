#include "models/qwen3_5/state/ring_period.h"

#include "core/device.h"

#include <algorithm>

namespace ninferno::models::qwen3_5 {
namespace {

struct PagePeriod {
    int page[256];
};

__global__ void repeat_pages(const __grid_constant__ PagePeriod p, unsigned period, unsigned begin,
                             unsigned length, unsigned blocks, int* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < blocks) {
        unsigned at = i - begin;
        out[i]      = p.page[at < length ? period + at : i % period];
    }
}

} // namespace

bool write_periodic_table(const int* own, unsigned period, const int* loan, unsigned length,
                          unsigned begin, int last, unsigned blocks, int* out,
                          cudaStream_t stream) {
    PagePeriod p{};
    if (blocks < 512 || !period || period > 256 || length > 256 - period ||
        (last >= 0 && length == 256 - period))
        return false;
    std::copy_n(own, period, p.page);
    if (length) std::copy_n(loan, length, p.page + period);
    if (last >= 0) {
        p.page[period + length] = own[last];
        ++length;
    }
    repeat_pages<<<(blocks + 255) / 256, 256, 0, stream>>>(p, period, begin, length, blocks, out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::models::qwen3_5
