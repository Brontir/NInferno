// ninferno::ops - embedding launcher: variant grid/block/stream setup.
#include "ops/launcher/embed_gather.h"

#include "core/weight.h"

#include "ops/common/math.h"
#include "ops/common/arch_limits.h"
#include "ops/kernel/embed_gather.cuh"
#include "ops/kernel/embed_hidden.cuh"
#include "ops/kernel/embed_norm_concat.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kBlock          = 128;
constexpr int kQ6GroupedBlock = kEmbedGatherQ6Group * kEmbedGatherQ6GroupsPerBlock;
constexpr int kQ8GroupedBlock = 32;
constexpr int kQ8RowBlock     = 256;

template <int BlocksPerToken, int Threads>
void launch_fp8(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream) {
    const int grid = ids.ne[0] * BlocksPerToken;
    embed_gather_fp8_kernel<BlocksPerToken, Threads><<<grid, Threads, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::uint8_t*>(table.qdata),
        static_cast<const __nv_bfloat16*>(table.scales), static_cast<__nv_bfloat16*>(out.data));
}

template <int Blocks, int Threads>
void launch_q8_packed(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream) {
    const auto launch = [&]<bool PairStore>() {
        embed_gather_q8_packed_5120_kernel<Blocks, Threads, PairStore>
            <<<ids.ne[0] * Blocks, Threads, 0, stream>>>(
                static_cast<const std::int32_t*>(ids.data),
                static_cast<const std::uint8_t*>(table.qdata),
                static_cast<const std::uint8_t*>(table.scales),
                static_cast<__nv_bfloat16*>(out.data));
    };
    if (reinterpret_cast<std::uintptr_t>(out.data) % 4 == 0)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

template <bool Six>
bool launch_quartets(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream) {
    const int d = out.ne[0], T = ids.ne[0];
    const int padded = table.padded_shape[1];
    // One quartet consumes a halfword of Q6 nibbles or a full Q8 word.
    // The high plane and scale are byte-addressed even for packed stores.
    constexpr int code_alignment = Six ? 2 : 4;
    // Below 2048 features, only pack when the prompt still supplies
    // at least 512 full blocks. Ignore partial blocks in that estimate.
    const bool narrow = d < 2048 && static_cast<std::int64_t>(d / (4 * kBlock)) * T < 512;
    if (T <= 0 || T > kMaxGridYZ || narrow || d % 4 != 0 ||
        reinterpret_cast<std::uintptr_t>(table.qdata) % code_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(out.data) % 8 != 0)
        return false;
    const dim3 grid(div_up(d / 4, kBlock), T);
    embed_gather_quartets<Six><<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::uint8_t*>(table.qdata),
        static_cast<const std::uint8_t*>(table.qhigh),
        static_cast<const std::uint8_t*>(table.scales), static_cast<__nv_bfloat16*>(out.data), d,
        padded);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int grid_for(std::int64_t n) {
    return static_cast<int>(
        std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));
}

int grid_for_q6_grouped(std::int32_t d, std::int32_t T) {
    const std::int32_t kg           = d / kEmbedGatherQ6Group;
    const std::int32_t group_blocks = div_up(kg, kEmbedGatherQ6GroupsPerBlock);
    return static_cast<int>(std::max<std::int64_t>(1, static_cast<std::int64_t>(T) *
                                                          static_cast<std::int64_t>(group_blocks)));
}

} // namespace

void embed_gather_q8_2048_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 Q8EmbedRoute route, cudaStream_t stream) {
    const std::int32_t T = ids.ne[0];
    const auto* codes    = static_cast<const std::uint8_t*>(table.qdata);
    const auto* scales   = static_cast<const std::uint8_t*>(table.scales);
    if (route == Q8EmbedRoute::Auto) { route = T <= 6 ? Q8EmbedRoute::Grouped : Q8EmbedRoute::Row; }
    if (route == Q8EmbedRoute::Grouped) {
        const int grid = T * kEmbedGatherQ8Groups;
        embed_gather_q8_grouped_2048_kernel<<<grid, kQ8GroupedBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), codes, scales,
            static_cast<__nv_bfloat16*>(out.data));
    } else {
        embed_gather_q8_row_2048_kernel<<<T, kQ8RowBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), codes, scales,
            static_cast<__nv_bfloat16*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void embed_with_hidden_launch(const Tensor& ids, const Weight& table, const Tensor& hidden,
                              float scale, Tensor& out, cudaStream_t stream) {
    const int dim = hidden.ne[0];
    const dim3 grid(div_up(dim / 4, kBlock), ids.ne[0]);
    const auto launch = [&]<EmbeddingCodec codec>() {
        const int stride = codec == EmbeddingCodec::Bf16 || codec == EmbeddingCodec::Fp8
                               ? dim
                               : table.padded_shape[1];
        embed_with_hidden_kernel<codec><<<grid, kBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data),
            static_cast<const std::uint8_t*>(table.qdata),
            static_cast<const std::uint8_t*>(table.qhigh),
            static_cast<const std::uint8_t*>(table.scales),
            static_cast<const EmbeddingQuartet*>(hidden.data),
            static_cast<EmbeddingQuartet*>(out.data), dim, stride, scale);
    };
    if (table.qtype == QType::BF16)
        launch.template operator()<EmbeddingCodec::Bf16>();
    else if (table.qtype == QType::Q6_G64_FP16)
        launch.template operator()<EmbeddingCodec::Q6>();
    else if (table.qtype == QType::Q8_G32_FP16)
        launch.template operator()<EmbeddingCodec::Q8>();
    else
        launch.template operator()<EmbeddingCodec::Fp8>();
    CUDA_CHECK(cudaGetLastError());
}

void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               cudaStream_t stream) {
    const std::int32_t d = out.ne[0];
    const std::int32_t T = ids.ne[0];
    const std::int64_t n = static_cast<std::int64_t>(d) * T;
    const auto address =
        reinterpret_cast<std::uintptr_t>(table.data) | reinterpret_cast<std::uintptr_t>(out.data);
    if (d % 8 == 0 && address % alignof(uint4) == 0 && T > 0 && T <= kMaxGridYZ) {
        const dim3 grid(div_up(d / 8, kBlock), T);
        embed_gather_dense_vectors<<<grid, kBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), static_cast<const uint4*>(table.data),
            static_cast<uint4*>(out.data), d / 8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    embed_gather_dense_kernel<<<grid_for(n), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const __nv_bfloat16*>(table.data),
        static_cast<__nv_bfloat16*>(out.data), d, T);
    CUDA_CHECK(cudaGetLastError());
}

void embed_gather_q6_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream) {
    const std::int32_t d = out.ne[0];
    const std::int32_t T = ids.ne[0];
    const std::int64_t n = static_cast<std::int64_t>(d) * T;
    const auto* codes    = static_cast<const std::uint8_t*>(table.qdata);
    const auto* high     = static_cast<const std::uint8_t*>(table.qhigh);
    const auto* scales   = static_cast<const std::uint8_t*>(table.scales);
    // A block writes at most 2 KiB. Keep at least 1024 blocks
    // of work for the eight-wide path, including repeated ids.
    if (n >= 1024 * 1024 && table.padded_shape[1] % 64 == 0 && T <= kMaxGridYZ && d >= 2048 &&
        d % 8 == 0 && reinterpret_cast<std::uintptr_t>(codes) % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(high) % 2 == 0 &&
        reinterpret_cast<std::uintptr_t>(out.data) % 16 == 0) {
        const dim3 grid(div_up(d / 8, kBlock), T);
        embed_gather_q6_octets<<<grid, kBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), codes, high, scales,
            static_cast<__nv_bfloat16*>(out.data), d, table.padded_shape[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (launch_quartets<true>(ids, table, out, stream)) return;
    if (d == table.padded_shape[1] && d % kEmbedGatherQ6Group == 0) {
        embed_gather_q6_grouped_kernel<<<grid_for_q6_grouped(d, T), kQ6GroupedBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), codes, high, scales,
            static_cast<__nv_bfloat16*>(out.data), d, T);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    embed_gather_q6_kernel<<<grid_for(n), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), codes, high, scales,
        static_cast<__nv_bfloat16*>(out.data), d, T, table.padded_shape[1]);
    CUDA_CHECK(cudaGetLastError());
}

void embed_gather_q8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream) {
    const std::int32_t d = out.ne[0];
    const std::int32_t T = ids.ne[0];
    const auto* codes    = static_cast<const std::uint8_t*>(table.qdata);
    const auto* scales   = static_cast<const std::uint8_t*>(table.scales);
    if (d == kEmbedGatherQ8D && table.padded_shape[1] == kEmbedGatherQ8D) {
        embed_gather_q8_2048_launch(ids, table, out, Q8EmbedRoute::Auto, stream);
        return;
    }

    // Four signed codes share their exact group scale. Keep byte-addressed tables on the
    // scalar reader and preserve two-byte output alignment through the packed kernel's stores.
    if (d == 5120 && table.padded_shape[1] == 5120 &&
        reinterpret_cast<std::uintptr_t>(table.qdata) % 4 == 0) {
        if (T <= 128)
            launch_q8_packed<10, 128>(ids, table, out, stream);
        else
            launch_q8_packed<5, 128>(ids, table, out, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Keep at least 4 MiB of output in complete 1024-value groups.
    if (d > 2048 && d % 8 == 0 && T <= kMaxGridYZ && table.padded_shape[1] % 32 == 0 &&
        static_cast<std::int64_t>(d / (8 * kBlock)) * T >= 2048 &&
        reinterpret_cast<std::uintptr_t>(codes) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(out.data) % 16 == 0) {
        const dim3 grid(div_up(d / 8, kBlock), T);
        embed_gather_q8_octets<<<grid, kBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), codes, scales,
            static_cast<__nv_bfloat16*>(out.data), d, table.padded_shape[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (launch_quartets<false>(ids, table, out, stream)) return;
    const std::int64_t n = static_cast<std::int64_t>(d) * T;
    embed_gather_q8_kernel<<<grid_for(n), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), codes, scales,
        static_cast<__nv_bfloat16*>(out.data), d, T, table.padded_shape[1]);
    CUDA_CHECK(cudaGetLastError());
}

void embed_gather_fp8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream) {
    const std::int32_t T = ids.ne[0];
    if (T <= 176)
        launch_fp8<10, 128>(ids, table, out, stream);
    else
        launch_fp8<5, 128>(ids, table, out, stream);
    CUDA_CHECK(cudaGetLastError());
}

void embed_norm_concat_launch(const Tensor& ids, const Weight& table, const Tensor& wa,
                              const Tensor& hidden, const Tensor& wb, float eps, Tensor& out,
                              bool offset, cudaStream_t stream) {
    const dim3 grid(ids.ne[0], 2);
    const auto run = [&]<EmbeddingCodec Codec, bool Offset, int Block, int Passes>() {
        embed_norm_concat_kernel<Codec, Offset, Block, Passes>
            <<<grid, Block, 0, stream>>>(static_cast<const std::int32_t*>(ids.data),
                                         static_cast<const std::uint8_t*>(table.qdata),
                                         static_cast<const std::uint8_t*>(table.qhigh),
                                         static_cast<const std::uint8_t*>(table.scales),
                                         static_cast<const __nv_bfloat162*>(wa.data),
                                         static_cast<const __nv_bfloat162*>(hidden.data),
                                         static_cast<const __nv_bfloat162*>(wb.data),
                                         static_cast<__nv_bfloat162*>(out.data), hidden.ne[0], eps);
    };
    const auto dispatch = [&]<EmbeddingCodec Codec>() {
        // Match the BF16 pair ownership and block reduction in mtp_norm_pack.
        const int d = hidden.ne[0];
        if (!offset)
            run.template operator()<Codec, false, 256, 6>();
        else if (d == 5120)
            run.template operator()<Codec, true, 256, 10>();
        else if (d <= 3072)
            run.template operator()<Codec, true, 256, 6>();
        else
            run.template operator()<Codec, true, 512, 8>();
    };
    if (table.qtype == QType::BF16)
        dispatch.template operator()<EmbeddingCodec::Bf16>();
    else if (table.qtype == QType::Q6_G64_FP16)
        dispatch.template operator()<EmbeddingCodec::Q6>();
    else
        dispatch.template operator()<EmbeddingCodec::Q8>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
