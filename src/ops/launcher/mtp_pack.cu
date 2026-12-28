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

void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              cudaStream_t stream) {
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

template <class Pack>
void launch_tail(const Tensor& residual, const Tensor& hidden, const Tensor& positions,
                 Tensor& last_residual, Tensor& last_hidden, Tensor* last_positions,
                 cudaStream_t stream) {
    constexpr int block = 128;
    const int t         = residual.ne[1];
    const int count     = residual.ne[0] / int(sizeof(Pack) / 2);
    const auto offset   = std::int64_t(t - 1) * count;
    const dim3 grid(1 + (count - 1) / block, 2);
    mtp_tail_kernel<Pack><<<grid, block, 0, stream>>>(
        static_cast<const Pack*>(residual.data) + offset,
        static_cast<const Pack*>(hidden.data) + offset, static_cast<Pack*>(last_residual.data),
        static_cast<Pack*>(last_hidden.data), count,
        static_cast<const std::int32_t*>(positions.data), t,
        last_positions ? static_cast<std::int32_t*>(last_positions->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_tail_launch(const Tensor& residual, const Tensor& hidden, const Tensor& positions,
                     Tensor& last_residual, Tensor& last_hidden, Tensor* last_positions,
                     cudaStream_t stream) {
    if (residual.ne[0] % 4 == 0 && aligned_to(residual.data, 8) && aligned_to(hidden.data, 8) &&
        aligned_to(last_residual.data, 8) && aligned_to(last_hidden.data, 8)) {
        launch_tail<uint2>(residual, hidden, positions, last_residual, last_hidden, last_positions,
                           stream);
    } else {
        launch_tail<__nv_bfloat16>(residual, hidden, positions, last_residual, last_hidden,
                                   last_positions, stream);
    }
}

} // namespace ninferno::ops::detail
