#include "ops/launcher/mtp_pack.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/mtp_pack.cuh"
#include "core/device.h"
#include "core/device_class.h"

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {

bool mtp_residual_norm_launch(Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                              Tensor& out, cudaStream_t stream) {
    // Limit the fused grid to one CTA per SM. Longer cold calls can lose
    // to the streaming residual add followed by a separate norm.
    if (x.ne[1] > device_class().wave()) return false;
    const auto run = [&]<int D>() {
        mtp_residual_norm_kernel<D><<<x.ne[1], D == 4096 ? 512 : 256, 0, stream>>>(
            static_cast<__nv_bfloat162*>(x.data), static_cast<const __nv_bfloat162*>(branch.data),
            static_cast<const __nv_bfloat162*>(weight.data), static_cast<__nv_bfloat162*>(out.data),
            eps);
        CUDA_CHECK(cudaGetLastError());
        return true;
    };
    switch (x.ne[0]) {
    case 2048:
        return run.template operator()<2048>();
    case 2560:
        return run.template operator()<2560>();
    case 3072:
        return run.template operator()<3072>();
    case 4096:
        return run.template operator()<4096>();
    case 5120:
        return run.template operator()<5120>();
    default:
        return false;
    }
}

void mtp_norm_pack_launch(const Tensor& embedding, const Tensor& hidden, const Tensor& e_gain,
                          const Tensor& h_gain, float eps, Tensor& out, cudaStream_t stream) {
    const int d    = embedding.ne[0];
    const auto run = [&]<int Block, int Passes, bool Full>() {
        mtp_norm_pack_kernel<Block, Passes, Full><<<2u * embedding.ne[1], Block, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(embedding.data),
            static_cast<const __nv_bfloat162*>(hidden.data),
            static_cast<const __nv_bfloat162*>(e_gain.data),
            static_cast<const __nv_bfloat162*>(h_gain.data), static_cast<__nv_bfloat162*>(out.data),
            d, eps);
    };
    // Two CTAs per column. Exchanging a barrier for redundant warp work
    // targets a single latency-bound wave. Keep long packs on the original reduction.
    const int width = 2 * embedding.ne[1] <= device_class().wave() ? d : 0;
    switch (width) {
    case 1024:
        run.template operator()<256, 2, true>();
        break;
    case 2048:
        run.template operator()<256, 4, true>();
        break;
    case 4096:
        run.template operator()<512, 4, true>();
        break;
    case 8192:
        run.template operator()<512, 8, true>();
        break;
    default:
        if (d == 5120)
            run.template operator()<256, 10, false>();
        else if (d <= 3072)
            run.template operator()<256, 6, false>();
        else
            run.template operator()<512, 8, false>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}


void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              cudaStream_t stream) {
    constexpr int kBlock = 256;
    for_each_token_slice(embedding_norm.ne[1], 1, [&](int token_offset, int token_count) {
        const Tensor embedding_slice = embedding_norm.slice(1, token_offset, token_count);
        const Tensor hidden_slice    = hidden_norm.slice(1, token_offset, token_count);
        Tensor out_slice             = out.slice(1, token_offset, token_count);
        const int rows               = embedding_norm.ne[0];
        const auto address           = reinterpret_cast<std::uintptr_t>(embedding_slice.data) |
                             reinterpret_cast<std::uintptr_t>(hidden_slice.data) |
                             reinterpret_cast<std::uintptr_t>(out_slice.data);
        if (rows % 8 == 0 && address % alignof(uint4) == 0) {
            const dim3 grid(div_up(rows / 8, 128), token_count);
            mtp_pack_vectors<<<grid, 128, 0, stream>>>(
                static_cast<const uint4*>(embedding_slice.data),
                static_cast<const uint4*>(hidden_slice.data), static_cast<uint4*>(out_slice.data),
                rows / 8);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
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
    const int nq         = q.ne[0] * q.ne[1];
    const int nk         = k.ne[0] * k.ne[1];
    const auto address =
        reinterpret_cast<std::uintptr_t>(attn_in.data) | reinterpret_cast<std::uintptr_t>(q.data) |
        reinterpret_cast<std::uintptr_t>(k.data) | reinterpret_cast<std::uintptr_t>(gate.data) |
        reinterpret_cast<std::uintptr_t>(v.data);
    if ((nq | nk) % 8 == 0 && address % alignof(uint4) == 0 && attn_in.ne[1] <= kCudaGridYLimit) {
        const dim3 launch(div_up(attn_in.ne[0] / 8, 128), attn_in.ne[1]);
        mtp_split_vectors<<<launch, 128, 0, stream>>>(
            static_cast<const uint4*>(attn_in.data), static_cast<uint4*>(q.data),
            static_cast<uint4*>(k.data), static_cast<uint4*>(gate.data),
            static_cast<uint4*>(v.data), nq / 8, nk / 8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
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
