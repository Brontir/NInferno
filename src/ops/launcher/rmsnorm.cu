// ninferno::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"
#include "ninferno/ops/rmsnorm.h"

#include "core/device_class.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/kernel/rmsnorm.cuh"
#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

// Past this many blocks the gated epilogue gives up its hoisted loads. Below one block per SM the
// prefetch is the only source of overlap and those kernels run at 0.83x to 0.96x; above it a
// second resident block already supplies that overlap and only the register cost is left (35 -> 50
// on the warp kernel), which measures 1.02x to 1.14x. Swept over grid size on both gated shapes
// the crossing sits between 176 and 192 blocks on the RTX 5090 (170 SMs). The crossing does not
// follow the SM count: on an RTX 5080 (84 SMs) the prefetch stays 1.5-4.8 % faster from 88
// through 168 blocks (graphs of 64 calls), so a one-block-per-SM bound (84) loses there. The
// bound is a block count fitted on both boards, the same on every board, not an SM count.
constexpr std::int64_t kRmsPrefetchBlocks = 170;

template <RmsEpilogue Epilogue>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    std::int32_t multiprocessor_count, std::int32_t heads, std::int32_t groups,
                    cudaStream_t stream) {
    // A head regroup is the warp route's output index (D 64..256); no other route writes one.
    const bool warp_route = aligned2 && d >= 64 && d <= 256 && d % 64 == 0;
    if (groups > 0 && !warp_route) {
        throw std::invalid_argument("rmsnorm: a head regroup needs aligned rows of D 64..256");
    }
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);

    // The hoisted weight and gate cost registers. Measured at 512-thread blocks, only the
    // gated epilogue loses a block per SM for them: warp 35 -> 50 and the wide row 38 -> 48, both
    // three blocks to two, while every other instantiation stays at three. So only that epilogue
    // consults the grid, and the un-prefetched instantiation is compiled only where it is reached.
    constexpr bool kGateOnGrid = rms_gated(Epilogue);

    if constexpr (!rms_gated(Epilogue)) {
        if (aligned2 && d == 5120) {
            if constexpr (Epilogue == RmsEpilogue::Offset) {
                // With at most one CTA per SM, extra registers for the FP32 pairs do
                // not displace another row. Keep the compact BF16 loop on longer grids.
                if (rows <= device_class().wave()) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream},
                        rmsnorm_offset_short_kernel<5120>,
                        reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                        reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                        reinterpret_cast<__nv_bfloat162*>(out_bf16), eps));
                    return;
                }
            }
            // Fixed width removes the dynamic pair-count predicates. Ten pairs per thread
            // with hoisted gains wins the hidden-row sweep through prefill.
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream},
                rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 10, true, 5120>,
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                static_cast<const __nv_bfloat162*>(nullptr),
                reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
            return;
        }
    }
    if constexpr (Epilogue == RmsEpilogue::Offset) {
        if (aligned2 && d == 256) {
            // One warp per row, four rows per CTA across both query and key projections.
            constexpr int block = 128;
            rmsnorm_warp_bf16x2_kernel<Epilogue, block, true, 256>
                <<<static_cast<unsigned>((rows + 3) / 4), block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16), nullptr,
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, heads, groups);
            return;
        }
    }
    if (aligned2 && d == 128 && Epilogue == RmsEpilogue::Plain && groups == 0) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_d128_bf16x2_kernel<Epilogue, kBlock>
            <<<blocks, kBlock, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        if constexpr (kGateOnGrid) {
            // One warp per group, with no partial blocks. D128 has two pairs per lane.
            // Prefetch at all lengths, preserving the dependent launch cutoff in units of 16 rows.
            constexpr int block = 128;
            constexpr int warps = block / kWarpSize;
            if (d == 128 && groups > 0 && groups % warps == 0 && rows / heads <= kMaxGridYZ &&
                groups / warps <= kMaxGridYZ) {
                const dim3 grid(heads / groups, groups / warps,
                                static_cast<unsigned>(rows / heads));
                const bool dependent = blocks <= kRmsPrefetchBlocks;
                CUDA_CHECK(pdl::launch({grid, dim3(block), 0, stream}, dependent, false,
                                       rmsnorm_warp_bf16x2_kernel<Epilogue, block, true, 128, true>,
                                       reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                       reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                       reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                       reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps,
                                       heads, groups));
                return;
            }
            if (blocks > kRmsPrefetchBlocks) {
                rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, false><<<blocks, kBlock, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, heads, groups);
                return;
            }
        }
        CUDA_CHECK(pdl::launch_dependent({dim3(blocks), dim3(kBlock), 0, stream},
                                         rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, true>,
                                         reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                         reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                         reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                         reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows,
                                         eps, heads, groups));
    } else if (aligned2 && d == 2048 && Epilogue == RmsEpilogue::Plain) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        rmsnorm_d2048_bf16x2_kernel<Epilogue><<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 512 && d <= 3072 && d % 512 == 0) {
        // 30 -> 34 registers at Block=256, which is 6 blocks per SM either way under the
        // 1536-thread cap, so this route pays no occupancy for the prefetch and is not gated.
        // A programmatic dependent, as ninfer-all launches its CTA norms (the kernel triggers and
        // waits first thing): the 35B's D=2048 hidden row, ~51 a token. RTX 5090, 35B plain,
        // greedy A B B A: C1 420.1 -> 422.9 tok/s, C4 253.6 -> 255.0.
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream},
            rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 6, true>,
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
    } else if (aligned2 && d > 3072 && d <= 8192 && d % 1024 == 0) {
        if constexpr (kGateOnGrid) {
            if (rows > kRmsPrefetchBlocks) {
                rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, false>
                    <<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                        reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                        reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                        reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps);
                return;
            }
        }
        rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, true>
            <<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps);
    } else if (aligned2 && d >= 512 && d <= 8192 && d % 2 == 0) {
        // Even widths off the CTA span (Gemma 4 26B 2816, gpt-oss 2880, Nemotron 2688, Glimmer
        // 6656): the same CTA geometry with a bounds-checked last pass, in place of the strided
        // scalar loop below.
        const auto* xv  = reinterpret_cast<const __nv_bfloat162*>(x_bf16);
        const auto* wv  = reinterpret_cast<const __nv_bfloat162*>(w_bf16);
        const auto* zv  = reinterpret_cast<const __nv_bfloat162*>(z_bf16);
        auto* ov        = reinterpret_cast<__nv_bfloat162*>(out_bf16);
        const auto grid = static_cast<unsigned int>(rows);
        if (d <= 3072) {
            if constexpr (Epilogue == RmsEpilogue::Plain) {
                // A short grid can afford the two logical accumulators per lane.
                // Four scalar elements per pack keep all later rows aligned.
                const auto addresses = reinterpret_cast<std::uintptr_t>(xv) |
                                       reinterpret_cast<std::uintptr_t>(wv) |
                                       reinterpret_cast<std::uintptr_t>(ov);
                if (d > 2048 && d % 4 == 0 && rows <= 16 && addresses % alignof(uint2) == 0) {
                    const auto kernel =
                        d <= 2560 ? rmsnorm_ragged_short_kernel<5> : rmsnorm_ragged_short_kernel<6>;
                    kernel<<<grid, 128, 0, stream>>>(reinterpret_cast<const uint2*>(xv),
                                                     reinterpret_cast<const uint2*>(wv),
                                                     reinterpret_cast<uint2*>(ov), d, eps);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 6, true, 0, true>
                <<<grid, 256, 0, stream>>>(xv, wv, zv, ov, d, rows, eps);
        } else if (kGateOnGrid && rows > kRmsPrefetchBlocks) {
            rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, false, 0, true>
                <<<grid, 512, 0, stream>>>(xv, wv, zv, ov, d, rows, eps);
        } else {
            rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, true, 0, true>
                <<<grid, 512, 0, stream>>>(xv, wv, zv, ov, d, rows, eps);
        }
    } else if (d <= 512) {
        rmsnorm_narrow_kernel<Epilogue><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps);
    } else {
        // Odd widths, narrow widths off the warp route, rows wider than 8192 and unaligned rows.
        rmsnorm_generic_kernel<Epilogue><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps);
    }
}

// A sliced batch of contiguous [D, K] planes. Keep the same reduction
// order as a packed call, including both fixed-width specializations.
template <bool Add>
void launch_pitched(const Tensor& x, const Tensor& weight, float eps, Tensor& out, bool aligned,
                    cudaStream_t stream, const Tensor* branch = nullptr) {
    constexpr auto plain = RmsEpilogue::Plain;
    const int d          = x.ne[0];
    if (!aligned || d < 512 || d > (Add ? kRmsnormSumMaxWidth : 8192) || d % 2 || x.nb[2] % 4 ||
        x.ne[2] > kMaxGridYZ) {
        if constexpr (Add) {
            throw std::invalid_argument("rmsnorm_sum: expected pair-aligned wide planes");
        } else {
            for (int b = 0; b < x.ne[2]; ++b) {
                Tensor dest = out.slice(2, b, 1);
                rmsnorm_launch(x.slice(2, b, 1), weight, eps, false, nullptr, dest, 0, x.ne[1], 0,
                               stream);
            }
            return;
        }
    }
    const auto* add          = Add ? static_cast<const __nv_bfloat162*>(branch->data) : nullptr;
    const auto* src          = static_cast<const __nv_bfloat162*>(x.data);
    const auto* gains        = static_cast<const __nv_bfloat162*>(weight.data);
    auto* dst                = static_cast<__nv_bfloat162*>(out.data);
    const std::int64_t pitch = x.nb[2] / sizeof(__nv_bfloat162);
    const dim3 grid(x.ne[1], x.ne[2]);
    if constexpr (Add) {
        if (d > 5120) {
            // The public op bounds the sum at seven passes. Only the
            // final pass needs a per-thread check.
            const auto wide = [&]<int Passes>() {
                rmsnorm_cta_bf16x2_kernel<plain, 512, Passes, true, 0, true, true, true, true>
                    <<<grid, 512, 0, stream>>>(src, gains, add, dst, d, pitch, eps);
            };
            const int passes = (d + 1023) / 1024;
            if (passes == 6)
                wide.template operator()<6>();
            else
                wide.template operator()<7>();
            return;
        }
    }
    if (d == 2048) {
        rmsnorm_d2048_bf16x2_kernel<plain, true, Add>
            <<<grid, 512, 0, stream>>>(src, gains, add, dst, pitch, eps);
    } else if (d == 5120) {
        rmsnorm_cta_bf16x2_kernel<plain, 256, 10, true, 5120, false, true, Add>
            <<<grid, 256, 0, stream>>>(src, gains, add, dst, d, pitch, eps);
    } else if (d <= 3072) {
        rmsnorm_cta_bf16x2_kernel<plain, 256, 6, true, 0, true, true, Add>
            <<<grid, 256, 0, stream>>>(src, gains, add, dst, d, pitch, eps);
    } else {
        rmsnorm_cta_bf16x2_kernel<plain, 512, 8, true, 0, true, true, Add>
            <<<grid, 512, 0, stream>>>(src, gains, add, dst, d, pitch, eps);
    }
}

} // namespace

void rmsnorm_sum_launch(const Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                        Tensor& out, cudaStream_t stream) {
    launch_pitched<true>(x, weight, eps, out, true, stream, &branch);
}

void rmsnorm_offset_store_launch(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                                 const Tensor& destinations, Tensor& store, cudaStream_t stream) {
    const RmsContinuation target{static_cast<__nv_bfloat162*>(out.data),
                                 static_cast<__nv_bfloat162*>(store.data),
                                 static_cast<const std::int32_t*>(destinations.data)};
    const int d       = x.ne[0];
    const auto rows   = static_cast<std::int64_t>(x.ne[1]);
    const auto launch = [&]<int Block, int Pairs>() {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(rows)), dim3(Block), 0, stream},
            rmsnorm_cta_bf16x2_kernel<RmsEpilogue::Offset, Block, Pairs, true, 0, true, false,
                                      false, false, RmsContinuation>,
            static_cast<const __nv_bfloat162*>(x.data),
            static_cast<const __nv_bfloat162*>(weight.data),
            static_cast<const __nv_bfloat162*>(nullptr), target, d, rows, eps));
    };
    // Match the ordinary offset epilogue's reduction tree, including
    // the eight partial sums at width 5120.
    if (d == 5120)
        launch.template operator()<256, 10>();
    else if (d <= 3072)
        launch.template operator()<256, 6>();
    else
        launch.template operator()<512, 8>();
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, std::int32_t multiprocessor_count,
                    std::int32_t heads, std::int32_t groups, cudaStream_t stream,
                    bool sigmoid_gate) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    if (!x.is_contiguous()) {
        launch_pitched<false>(x, weight, eps, out, aligned2, stream);
    } else if (z != nullptr && sigmoid_gate) {
        launch_rmsnorm<RmsEpilogue::GatedSigmoid>(x, weight, z, out, d, rows, eps, aligned2,
                                                  multiprocessor_count, heads, groups, stream);
    } else if (z != nullptr) {
        launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2,
                                           multiprocessor_count, heads, groups, stream);
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            multiprocessor_count, heads, groups, stream);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                           multiprocessor_count, heads, groups, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
template <class F>
void dispatch_transform(int d, F run) {
    if (d == 2048)
        run.template operator()<512, 2, true>();
    else if (d <= 3072)
        run.template operator()<256, 6, false>();
    else if (d == 5120)
        run.template operator()<256, 10, false>();
    else
        run.template operator()<512, 8, false>();
}
} // namespace

void rmsnorm_three_launch(const Tensor (&x)[3], const Tensor (&weight)[3], float eps,
                          Tensor (&out)[3], cudaStream_t stream) {
    const int d = x[0].ne[0];
    // On long shared inputs the three independent grids reuse the same
    // cache lines. Interleaving planes occasionally evicts them too early.
    if (x[0].ne[1] > kRmsPrefetchBlocks && x[0].data == x[1].data && x[0].data == x[2].data) {
        for (int i = 0; i < 3; ++i)
            rmsnorm_launch(x[i], weight[i], eps, false, nullptr, out[i], 0, x[i].ne[1], 0, stream,
                           false);
        return;
    }
    const dim3 grid(x[0].ne[1], 3);
    const auto plane = [&](int i) {
        return RmsPlane{static_cast<const __nv_bfloat162*>(x[i].data),
                        static_cast<const __nv_bfloat162*>(weight[i].data),
                        static_cast<__nv_bfloat162*>(out[i].data)};
    };
    dispatch_transform(d, [&]<int Block, int Passes, bool FourTerms>() {
        const auto kernel = rmsnorm_three_kernel<Block, Passes, FourTerms>;
        kernel<<<grid, Block, 0, stream>>>(plane(0), plane(1), plane(2), d, eps);
    });
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_transform_launch(RmsTransform mode, const Tensor& x, const Tensor& weight,
                              const Tensor* other, const Tensor* gain, Tensor& out, Tensor* second,
                              float eps, cudaStream_t stream) {
    const dim3 grid(x.ne[1], mode == RmsTransform::Concat ? 2 : 1);
    const int d      = x.ne[0];
    const auto pairs = [](const Tensor* t) {
        return t == nullptr ? nullptr : static_cast<const __nv_bfloat162*>(t->data);
    };
    const auto run = [&](auto kernel, int threads) {
        kernel<<<grid, threads, 0, stream>>>(
            pairs(&x), pairs(&weight), pairs(other), pairs(gain),
            static_cast<__nv_bfloat162*>(out.data),
            second == nullptr ? nullptr : static_cast<__nv_bfloat162*>(second->data), d, eps);
    };
    const auto dispatch = [&]<RmsTransform Kind, bool Prefetch = true>() {
        dispatch_transform(d, [&]<int Block, int Passes, bool FourTerms>() {
            run(rmsnorm_transform_kernel<Kind, Block, Passes, FourTerms, Prefetch>, Block);
        });
    };
    switch (mode) {
    case RmsTransform::Concat:
        dispatch.template operator()<RmsTransform::Concat>();
        break;
    case RmsTransform::Dual: // On wider grids, defer the second gain instead of holding both across
                             // the reduction.
        if (x.ne[1] > kRmsPrefetchBlocks) {
            dispatch.template operator()<RmsTransform::Dual, false>();
        } else {
            dispatch.template operator()<RmsTransform::Dual>();
        }
        break;
    case RmsTransform::Add:
        dispatch.template operator()<RmsTransform::Add>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
