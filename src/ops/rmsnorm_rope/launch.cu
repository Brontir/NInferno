#include "ops/rmsnorm_rope/launch.h"

#include "core/device.h"
#include "ops/rmsnorm_rope/kernel.cuh"

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

template <int QHeads, int KHeads>
void launch_fixed(const Tensor& positions, const Tensor* q_norm_weight, const Tensor& k_norm_weight,
                  Tensor* q, Tensor& k, std::int32_t tokens, cudaStream_t stream) {
    const dim3 grid(tokens, QHeads / 8 + (KHeads + 7) / 8);
    rmsnorm_rope_d128_kernel<QHeads, KHeads><<<grid, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        q_norm_weight == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(q_norm_weight->data),
        static_cast<const __nv_bfloat16*>(k_norm_weight.data),
        q == nullptr ? nullptr : static_cast<__nv_bfloat16*>(q->data),
        static_cast<__nv_bfloat16*>(k.data));
}

// One warp per head, three heads per block (kTextHeadsPerBlock, launch.h). Measured optimum on
// sm_120a; the plateau is flat from two to nine heads per block, and both ends are worse - one warp
// per block does not hide the load latency, all eighteen heads in one block leaves four blocks for
// the whole card.

template <int QHeads, int KHeads>
void launch_text(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                 const Tensor& q_in, const Tensor& k_in, Tensor& q_out, Tensor& k_out,
                 std::int32_t tokens, cudaStream_t stream) {
    constexpr int kGroups = (QHeads + KHeads + kTextHeadsPerBlock - 1) / kTextHeadsPerBlock;
    rmsnorm_rope_d256_text_kernel<QHeads, KHeads, kTextHeadsPerBlock>
        <<<static_cast<unsigned>(tokens * kGroups), kTextHeadsPerBlock * 32, 0, stream>>>(
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const __nv_bfloat162*>(q_norm_weight.data),
            static_cast<const __nv_bfloat162*>(k_norm_weight.data),
            static_cast<const __nv_bfloat162*>(q_in.data),
            static_cast<const __nv_bfloat162*>(k_in.data), static_cast<__nv_bfloat162*>(q_out.data),
            static_cast<__nv_bfloat162*>(k_out.data), tokens);
}

} // namespace

// A function template, not a lambda with template parameters: nvcc warns (#445) that those
// appear in no parameter type.
template <int QHeads, int KHeads>
static int text_resident_ctas() {
    return kernel_resident_ctas_per_sm(
        reinterpret_cast<const void*>(
            rmsnorm_rope_d256_text_kernel<QHeads, KHeads, kTextHeadsPerBlock>),
        kTextHeadsPerBlock * 32, 0);
}

int text_kernel_resident_ctas(std::int32_t query_heads, std::int32_t key_heads) {
    // The geometries of rmsnorm_rope_text_launch's dispatch.
    if (query_heads == 8 && key_heads == 2) return text_resident_ctas<8, 2>();
    if (query_heads == 16 && key_heads == 2) return text_resident_ctas<16, 2>();
    if (query_heads == 16 && key_heads == 4) return text_resident_ctas<16, 4>();
    if (query_heads == 24 && key_heads == 4) return text_resident_ctas<24, 4>();
    if (query_heads == 32 && key_heads == 2) return text_resident_ctas<32, 2>();
    return 0; // not instantiated
}

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k,
                              std::int32_t tokens, cudaStream_t stream) {
    // Independent head groups per token expose parallelism even at short block widths: five for
    // 32/8, three for 16/2. The Op has validated the geometry.
    if (q.ne[1] == 16) {
        launch_fixed<16, 2>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream);
    } else {
        launch_fixed<32, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                std::int32_t tokens, cudaStream_t stream) {
    // One warp owns each K head while the CTA shares one coefficient table.
    launch_fixed<0, 8>(positions, nullptr, norm_weight, nullptr, x, tokens, stream);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_text_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, const Tensor& q_in, const Tensor& k_in,
                              Tensor& q_out, Tensor& k_out, std::int32_t tokens,
                              cudaStream_t stream) {
    const auto run = [&]<int QHeads, int KHeads>() {
        launch_text<QHeads, KHeads>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out,
                                    k_out, tokens, stream);
    };
    // The pairs of rmsnorm_rope_text_heads; the Op has validated the geometry.
    const std::int32_t q = q_in.ne[1], k = k_in.ne[1];
    if (q == 8) {
        run.template operator()<8, 2>();
    } else if (q == 16 && k == 2) {
        run.template operator()<16, 2>();
    } else if (q == 16) {
        run.template operator()<16, 4>();
    } else if (q == 24) {
        run.template operator()<24, 4>();
    } else {
        run.template operator()<32, 2>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void mtp_unpack_rope_launch(const Tensor& positions, const Tensor& q_norm, const Tensor& k_norm,
                            const Tensor& packed, Tensor& q, Tensor& k, Tensor& gate, Tensor& value,
                            cudaStream_t stream) {
    constexpr int Heads = 2;
    const int t         = positions.ne[0];
    const auto run      = [&]<int Q, int K>() {
        constexpr int groups = (Q + K + Heads - 1) / Heads;
        mtp_unpack_rope_kernel<Q, K, Heads><<<t * groups, 32 * Heads, 0, stream>>>(
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const __nv_bfloat162*>(q_norm.data),
            static_cast<const __nv_bfloat162*>(k_norm.data),
            static_cast<const __nv_bfloat162*>(packed.data), static_cast<__nv_bfloat162*>(q.data),
            static_cast<__nv_bfloat162*>(k.data), static_cast<uint2*>(gate.data),
            static_cast<uint2*>(value.data), t);
    };
    if (q.ne[1] == 8)
        run.template operator()<8, 2>();
    else if (q.ne[1] == 16 && k.ne[1] == 2)
        run.template operator()<16, 2>();
    else if (q.ne[1] == 16)
        run.template operator()<16, 4>();
    else if (q.ne[1] == 24)
        run.template operator()<24, 4>();
    else
        run.template operator()<32, 2>();
    CUDA_CHECK(cudaGetLastError());
}

void mtp_plane_rope_launch(const Tensor& positions, const Tensor& gain, const Tensor& input,
                           Tensor& out, cudaStream_t stream) {
    const int t        = positions.ne[0];
    const auto h       = input.ne[1];
    const bool generic = h != 2 && h != 4 && h != 16 && h != 24;
    const auto kernel  = positions.ne[1] == 1
                             ? (generic ? mtp_plane_rope_kernel<RopeKernelMode::Text1D, true>
                                        : mtp_plane_rope_kernel<RopeKernelMode::Text1D, false>)
                             : (generic ? mtp_plane_rope_kernel<RopeKernelMode::TextMrope, true>
                                        : mtp_plane_rope_kernel<RopeKernelMode::TextMrope, false>);
    kernel<<<dim3(input.ne[1] / 2, t), 64, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat162*>(gain.data),
        static_cast<const __nv_bfloat162*>(input.data), static_cast<__nv_bfloat162*>(out.data), t,
        1.0e7f);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_unpack_kv_launch(const Tensor& positions, const Tensor& gain, const Tensor& packed,
                          Tensor& key, Tensor& value, cudaStream_t stream) {
    const int t       = positions.ne[0];
    const auto kernel = positions.ne[1] == 1 ? mtp_unpack_kv_kernel<RopeKernelMode::Text1D>
                                             : mtp_unpack_kv_kernel<RopeKernelMode::TextMrope>;
    kernel<<<dim3(key.ne[1] / 2, t), 64, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat162*>(gain.data),
        static_cast<const __nv_bfloat162*>(packed.data), static_cast<__nv_bfloat162*>(key.data),
        static_cast<uint2*>(value.data), packed.ne[0] / 4, t);
    CUDA_CHECK(cudaGetLastError());
}


} // namespace ninferno::ops::detail
