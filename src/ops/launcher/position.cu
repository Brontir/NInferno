#include "ops/launcher/position.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/position.cuh"

namespace ninferno::ops::detail {

void fill_i32_positions_launch(Tensor& positions, std::int32_t start, cudaStream_t stream) {
    constexpr int block = 256;
    const int grid      = div_up(positions.ne[0], block);
    fill_i32_positions_kernel<<<grid, block, 0, stream>>>(
        static_cast<std::int32_t*>(positions.data), positions.ne[0], start);
    CUDA_CHECK(cudaGetLastError());
}

void offset_i32_positions_launch(const Tensor& source, const Tensor& delta, Tensor& destination,
                                 cudaStream_t stream) {
    offset_i32_positions_block_launch(source, delta, destination, 256, stream);
}

void offset_i32_positions_block_launch(const Tensor& source, const Tensor& delta,
                                       Tensor& destination, int block, cudaStream_t stream) {
    const int grid = div_up(source.ne[0], block);
    offset_i32_positions_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::int32_t*>(source.data), static_cast<const std::int32_t*>(delta.data),
        static_cast<std::int32_t*>(destination.data), source.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void feed_sampled_tokens_launch(const Tensor& sampled, Tensor& record, Tensor& tokens,
                                Tensor& cache_positions, Tensor& rope_positions,
                                cudaStream_t stream) {
    constexpr int block = 256;
    const int grid      = div_up(sampled.ne[0], block);
    feed_sampled_tokens_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::int32_t*>(sampled.data), static_cast<std::int32_t*>(record.data),
        static_cast<std::int32_t*>(tokens.data), static_cast<std::int32_t*>(cache_positions.data),
        static_cast<std::int32_t*>(rope_positions.data), sampled.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_seed_positions_launch(int first, const Tensor& delta, Tensor& positions, Tensor& rope,
                               Tensor& frontier, cudaStream_t stream) {
    const int n = positions.ne[0];
    mtp_seed_positions_kernel<<<div_up(n, 32), 32, 0, stream>>>(
        first, static_cast<const int*>(delta.data), static_cast<int*>(positions.data),
        static_cast<int*>(rope.data), static_cast<int*>(frontier.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void prefill_positions_launch(Tensor& positions, Tensor* rope, Tensor* next, Tensor* next_rope,
                              int start, int delta, cudaStream_t stream) {
    const int n     = positions.ne[0];
    const auto data = [](Tensor* x) { return x ? static_cast<int*>(x->data) : nullptr; };
    prefill_positions_kernel<<<div_up(n, 256), 256, 0, stream>>>(
        data(&positions), data(rope), data(next), data(next_rope), start, delta, n);
    CUDA_CHECK(cudaGetLastError());
}

void offset_i32_immediate_launch(const Tensor& source, int delta, Tensor& destination,
                                 cudaStream_t stream) {
    const int n = source.ne[0];
    offset_i32_immediate_kernel<<<div_up(n, 32), 32, 0, stream>>>(
        static_cast<const int*>(source.data), delta, static_cast<int*>(destination.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_final_ids_launch(const Tensor& current, const Tensor& bonus, Tensor& shifted,
                          cudaStream_t stream) {
    const int n = current.ne[0];
    mtp_final_ids_kernel<<<div_up(n, 256), 256, 0, stream>>>(static_cast<const int*>(current.data),
                                                             static_cast<const int*>(bonus.data),
                                                             static_cast<int*>(shifted.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void prime_session_launch(Tensor& position, Tensor& step, int first, const Tensor* pending,
                          Tensor* emitted, cudaStream_t stream) {
    prime_session_kernel<<<1, 1, 0, stream>>>(
        static_cast<int*>(position.data), static_cast<int*>(step.data), first,
        pending ? static_cast<const int*>(pending->data) : nullptr,
        emitted ? static_cast<int*>(emitted->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
