#include "ops/launcher/prepare_masked_block.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/prepare_masked_block.cuh"

namespace ninferno::ops::detail {

void prepare_masked_block_launch(const Tensor& anchors, const Tensor& lengths,
                                 const Tensor& valid_columns, std::int32_t mask_id, Tensor& ids,
                                 Tensor& positions, std::int32_t block_size, cudaStream_t stream) {
    prepare_masked_block_kernel<<<ids.ne[1], 32, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(lengths.data),
        static_cast<const std::int32_t*>(valid_columns.data), mask_id,
        static_cast<std::int32_t*>(ids.data), static_cast<std::int32_t*>(positions.data),
        block_size);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

MaskedBlockRows masked_rows(const Tensor& anchors, const Tensor& lengths,
                            const Tensor& valid_columns, std::int32_t mask_id, Tensor& ids,
                            Tensor& positions) {
    return {static_cast<const std::int32_t*>(anchors.data),
            static_cast<const std::int32_t*>(lengths.data),
            static_cast<std::int32_t*>(valid_columns.data),
            static_cast<std::int32_t*>(ids.data),
            static_cast<std::int32_t*>(positions.data),
            mask_id,
            ids.ne[0]};
}

} // namespace

void masked_embedding_dense_launch(const Tensor& anchors, const Tensor& lengths,
                                   const Tensor& valid_columns, std::int32_t mask_id,
                                   const Weight& table, Tensor& ids, Tensor& positions, Tensor& out,
                                   bool full, cudaStream_t stream) {
    constexpr int block = 128;
    const int vectors   = out.ne[0] / 8;
    const int groups    = 1 + div_up(ids.ne[0] - 1, kMasksPerGroup);
    const dim3 grid(1 + div_up(vectors, block), groups, ids.ne[1]);
    const auto kernel =
        full ? prepare_masked_dense_kernel<true> : prepare_masked_dense_kernel<false>;
    kernel<<<grid, block, 0, stream>>>(
        masked_rows(anchors, lengths, valid_columns, mask_id, ids, positions),
        static_cast<const uint4*>(table.qdata), static_cast<uint4*>(out.data), vectors);
    CUDA_CHECK(cudaGetLastError());
}

void masked_embedding_quant_launch(const Tensor& anchors, const Tensor& lengths,
                                   const Tensor& valid_columns, std::int32_t mask_id,
                                   const Weight& table, Tensor& ids, Tensor& positions, Tensor& out,
                                   bool full, cudaStream_t stream) {
    constexpr int block = 128;
    const auto rows     = masked_rows(anchors, lengths, valid_columns, mask_id, ids, positions);
    const int groups    = 1 + div_up(rows.width - 1, kMasksPerGroup);
    const dim3 grid(1 + div_up(out.ne[0] / 4, block), groups, ids.ne[1]);
    const auto launch = [&]<EmbeddingCodec codec>() {
        const int stride  = codec == EmbeddingCodec::Fp8 ? out.ne[0] : table.padded_shape[1];
        const auto kernel = full ? prepare_masked_quant_kernel<codec, true>
                                 : prepare_masked_quant_kernel<codec, false>;
        kernel<<<grid, block, 0, stream>>>(rows, static_cast<const std::uint8_t*>(table.qdata),
                                           static_cast<const std::uint8_t*>(table.qhigh),
                                           static_cast<const std::uint8_t*>(table.scales),
                                           static_cast<EmbeddingQuartet*>(out.data), out.ne[0],
                                           stride);
    };
    if (table.qtype == QType::Q6_G64_FP16)
        launch.template operator()<EmbeddingCodec::Q6>();
    else if (table.qtype == QType::Q8_G32_FP16)
        launch.template operator()<EmbeddingCodec::Q8>();
    else
        launch.template operator()<EmbeddingCodec::Fp8>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
