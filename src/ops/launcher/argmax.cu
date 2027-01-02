// Implements: include/ninferno/ops/argmax.h
// Match: validated contiguous BF16 logits and I32 output.
// One tile uses a direct reduction. Larger domains share a winner cell per column.
#include "ops/launcher/argmax.h"
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cstdint>

namespace ninferno::ops::detail {

bool argmax_mapped_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                          const std::int32_t* id_map, cudaStream_t stream) {
    if (valid_rows > 8192 || valid_rows % 8 != 0 || logits.ne[0] % 8 != 0 ||
        reinterpret_cast<std::uintptr_t>(logits.data) % 16 != 0)
        return false;
    const auto run = [&]<int Threads>() {
        argmax_mapped_kernel<Threads><<<static_cast<unsigned>(logits.ne[1]), Threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            id_map, valid_rows, logits.ne[0]);
    };
    if (valid_rows <= 1024)
        run.template operator()<128>();
    else if (valid_rows <= 4096)
        run.template operator()<512>();
    else
        run.template operator()<1024>();
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    const int tiled_blocks = div_up(valid_rows, kArgmaxBlock);
    if (tiled_blocks < 2) {
        argmax_kernel<<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        // No node clears the cells: the kernel takes what a cell holds for a row or for none
        // (ops/kernel/argmax.cuh), and a memset of four bytes ahead of it was 2.9 us of a draft
        // step's graph with nothing running.
        const dim3 grid(static_cast<unsigned int>(tiled_blocks),
                        static_cast<unsigned int>(token_count));
        const auto* src = static_cast<const __nv_bfloat16*>(logits_slice.data);
        auto* dst       = static_cast<std::int32_t*>(out_slice.data);
        // Fewer warps per tile improve throughput but lengthen a single tile's
        // critical path. Keep the scalar reduction below 1,024 four-wide warps.
        const bool wide    = static_cast<std::int64_t>(tiled_blocks) * token_count >= 256;
        const auto address = reinterpret_cast<std::uintptr_t>(src);
        // A single column has no next column to misalign.
        const int stride = token_count == 1 ? 0 : physical_rows;
        // A larger tile amortizes the contention on dst. Keep at least
        // 1,024 original tiles to avoid starving a small decode grid.
        if (static_cast<std::int64_t>(tiled_blocks) * token_count >= 1024 && stride % 8 == 0 &&
            address % 16 == 0) {
            constexpr int tile  = 2048;
            constexpr int items = 8;
            const dim3 coarse(div_up(valid_rows, tile), token_count);
            argmax_tiled_atomic_kernel<items, false, tile>
                <<<coarse, tile / items, 0, stream>>>(src, dst, valid_rows, physical_rows);
        } else if (wide && stride % 4 == 0 && address % 8 == 0) {
            argmax_tiled_atomic_kernel<4>
                <<<grid, kArgmaxBlock / 4, 0, stream>>>(src, dst, valid_rows, physical_rows);
        } else if (wide && stride % 2 == 0 && address % 4 == 0) {
            argmax_tiled_atomic_kernel<2>
                <<<grid, kArgmaxBlock / 2, 0, stream>>>(src, dst, valid_rows, physical_rows);
        } else if (wide) {
            argmax_tiled_atomic_kernel<4, true>
                <<<grid, kArgmaxBlock / 4, 0, stream>>>(src, dst, valid_rows, physical_rows);
        } else {
            argmax_tiled_atomic_kernel<1, true>
                <<<grid, kArgmaxBlock, 0, stream>>>(src, dst, valid_rows, physical_rows);
        }
        CUDA_CHECK(cudaGetLastError());
    });
}

void argmax_verification_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int width, const SamplingConfig* configs, cudaStream_t stream,
                                const std::int32_t* raw_columns) {
    const int n = logits.ne[1], batch = n / width;
    // Preserve at least 256 full blocks after doubling the coarse tile.
    const auto tiles = static_cast<std::int64_t>(valid_rows / 4096) * n;
    if (tiles < 256 || width > 65535 || batch > 65535 || logits.ne[0] % 8 ||
        reinterpret_cast<std::uintptr_t>(logits.data) % 16 != 0) {
        argmax_launch(logits, out, valid_rows, stream);
        return;
    }
    const dim3 grid(div_up(valid_rows, 4096), width, batch);
    auto submit = [&](const auto* requests) {
        argmax_tiled_atomic_kernel<16, false, 4096, true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, logits.ne[0], requests);
    };
    if (raw_columns)
        submit(raw_columns);
    else
        submit(configs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
