#include "ops/launcher/mtp_pack.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/mtp_pack.cuh"
#include "core/device.h"

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {

void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              cudaStream_t stream) {
    constexpr int kBlock = 256;
    for_each_token_slice(embedding_norm.ne[1], 1, [&](int token_offset, int token_count) {
        const Tensor embedding_slice = embedding_norm.slice(1, token_offset, token_count);
        const Tensor hidden_slice    = hidden_norm.slice(1, token_offset, token_count);
        Tensor out_slice             = out.slice(1, token_offset, token_count);
        const dim3 grid(static_cast<unsigned int>(div_up(embedding_norm.ne[0], kBlock)),
                        static_cast<unsigned int>(token_count));
        mtp_pack_fc_input_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(embedding_slice.data),
            static_cast<const __nv_bfloat16*>(hidden_slice.data),
            static_cast<__nv_bfloat16*>(out_slice.data), embedding_norm.ne[0]);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <int Block>
void mtp_split_tile_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                           cudaStream_t stream) {
    const int qp  = q.ne[0] * q.ne[1] / 4;
    const int kvp = k.ne[0] * k.ne[1] / 4;
    const dim3 grid((qp + kvp) / Block, 2, attn_in.ne[1]);
    mtp_split_tile_kernel<Block><<<grid, Block, 0, stream>>>(
        static_cast<const uint2*>(attn_in.data), static_cast<uint2*>(q.data),
        static_cast<uint2*>(k.data), static_cast<uint2*>(gate.data), static_cast<uint2*>(v.data),
        qp, kvp);
    CUDA_CHECK(cudaGetLastError());
}


void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              cudaStream_t stream) {
    const auto query_width = std::int64_t(q.ne[0]) * q.ne[1];
    const auto key_width   = std::int64_t(k.ne[0]) * k.ne[1];
    // Bound the row offsets and working set together. The original
    // scalar stream catches up above the tested cache-sized grids.
    if (query_width % 512 == 0 && key_width % 512 == 0 && attn_in.ne[1] <= 1024 &&
        attn_in.numel() <= 12LL * 1024 * 1024 && aligned_to(attn_in.data, 8) &&
        aligned_to(q.data, 8) && aligned_to(k.data, 8) && aligned_to(gate.data, 8) &&
        aligned_to(v.data, 8)) {
        mtp_split_tile_launch<128>(attn_in, q, k, gate, v, stream);
        return;
    }
    constexpr int kBlock = 256;
    const std::int64_t n = static_cast<std::int64_t>(attn_in.ne[0]) * attn_in.ne[1];
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));
    mtp_split_attn_in_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attn_in.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data), attn_in.ne[1], q.ne[0] * q.ne[1],
        k.ne[0] * k.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
