#pragma once

#include <cuda_runtime.h>

namespace ninferno::models::qwen3_5 {

// False leaves out untouched. Publish one full period, overlaid with the
// borrowed pages and the optional alias at the end of the loan.
bool write_periodic_table(const int* own, unsigned period, const int* loan, unsigned length,
                          unsigned begin, int last, unsigned blocks, int* out, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
