#pragma once

// The T1..4 Q4_K / Q5_K Store. An MMA with ones normally uses only half its
// output columns here. Use the other four to sum the next scale group in
// exactly the same order. Only publish live halves of the output tile.
#include "ops/generic/generic_gemm_launch.cuh"

namespace ninferno::ops::detail::generic {

using Q45Store8  = RmmaSchedule<1, 8, 1, 1>;
using Q45Store16 = RmmaSchedule<1, 16, 1, 1>;

template <int Bits>
struct GgmlQ45KStoreDecoder : GgmlQ45KQuadDecoder<Bits> {
    using Base                       = GgmlQ45KQuadDecoder<Bits>;
    using Run                        = typename Base::Run;
    static constexpr bool kStageActs = false;

    // One header word per lane. Each pair of lanes reads two adjacent
    // 16-byte sectors of the nibbles, then trades the middle two 8-byte
    // spans. The extra 5th-bit plane remains an 8-byte load per lane.
    __device__ __forceinline__ static Run packet(const std::uint8_t* b, int h, int q) {
        Run r{};
        r.dd          = reinterpret_cast<const unsigned*>(b)[q];
        const auto* c = b + Base::kNibbleStart + 64 * h;
        r.nib         = reinterpret_cast<const uint4*>(c)[(q >> 1) + 2 * (q & 1)];
        if constexpr (Bits == 5) r.hbits = reinterpret_cast<const uint2*>(b + 16)[q];
        return r;
    }

    __device__ __forceinline__ static void stitch(Run& r, int h, int q) {
        auto& a          = r.nib;
        const bool odd   = q & 1;
        const auto c     = __shfl_xor_sync(0xffffffffU, odd ? a.x : a.z, 1);
        const auto d     = __shfl_xor_sync(0xffffffffU, odd ? a.y : a.w, 1);
        a                = odd ? make_uint4(c, d, a.z, a.w) : make_uint4(a.x, a.y, c, d);
        const unsigned v = r.dd;
        r.dd             = __shfl_sync(0xffffffffU, v, 0, 4);
        r.sc             = __shfl_sync(0xffffffffU, v, 1, 4);
        r.mn             = __shfl_sync(0xffffffffU, v, 2, 4);
        r.hi             = __shfl_sync(0xffffffffU, v, 3, 4);
        Base::unpack(r, h * 128);
    }
};

#if NINFERNO_BUILD_ARCH == 86 || NINFERNO_BUILD_ARCH == 120
template <class D>
__device__ __forceinline__ void q45_sums(float (&acc)[4], const typename D::Run& a,
                                         const typename D::Run& b, const unsigned* ahead) {
    constexpr bool Half    = D::kF16;
    constexpr unsigned one = Half ? 0x3c003c00U : 0x3f803f80U;
    float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
#    pragma unroll
    for (int g = 0; g < 4; ++g) {
        unsigned x[1][4];
#    pragma unroll
        for (int i = 0; i < 4; ++i) x[0][i] = ahead[4 * g + i];
        act_operands<D, 1, 2>(x);
        // Even g sums g in columns 0..3 and g+1 in columns 4..7.
        // For odd g, lanes 0,1 take that previous sum from lanes 2,3.
        // Their dot operands still come from the usual column.
        if ((g & 1) == 0) {
            sum0 = sum1 = sum2 = sum3 = 0;
#    pragma unroll
            for (int j = 0; j < 2; ++j)
                mma_operands<Half>(sum0, sum1, sum2, sum3, one, one, one, one, x[0][2 * j],
                                   x[0][2 * j + 1]);
        } else {
            sum0 = __shfl_xor_sync(0xffffffffU, sum0, 2);
            sum1 = __shfl_xor_sync(0xffffffffU, sum1, 2);
        }
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned u, v, w, y;
            D::pair(a, g * 2 + j, u, w);
            D::pair(b, g * 2 + j, v, y);
            mma_operands<Half>(p0, p1, p2, p3, u, v, w, y, x[0][2 * j], x[0][2 * j + 1]);
        }
        const float sc0 = D::sub_scale(a, g), sc1 = D::sub_scale(b, g);
        const float mn0 = D::sub_min(a, g), mn1 = D::sub_min(b, g);
        acc[0] = fmaf(-sum0, mn0, fmaf(p0, sc0, acc[0]));
        acc[1] = fmaf(-sum1, mn0, fmaf(p1, sc0, acc[1]));
        acc[2] = fmaf(-sum0, mn1, fmaf(p2, sc1, acc[2]));
        acc[3] = fmaf(-sum1, mn1, fmaf(p3, sc1, acc[3]));
    }
}

template <class D, int WK>
__device__ __forceinline__ void q45_store(const GemmArgs& a) {
    static_assert(WK == 8 || WK == 16);
    using Run = typename D::Run;

    struct Packet {
        Run weights[2];
        unsigned acts[16];
    };

    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int qd = lane & 3, group = lane >> 2;
    const int out    = int(blockIdx.x) * 16 + group;
    const int row    = a.row_begin + out;
    const int half   = w & 1;
    const int groups = a.groups_per_row;
    const int token  = min(group & 3, a.tokens - 1);
    const auto* x =
        static_cast<const __nv_bfloat16*>(a.x) + std::int64_t(token) * a.ldx + 8 * qd + w * 128;
    const int steps = a.k / (128 * WK);
    float acc[4]    = {};

    if (a.release_next != 0 && a.pdl_prefetch == 0 && threadIdx.x == 0) pdl::trigger_dependents();
    auto fetch_weights = [&](Packet& p, int i) {
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
            std::int64_t blk = std::int64_t(row + 8 * j) * groups + (w >> 1) + i * (WK / 2);
            p.weights[j]     = D::packet(a.codes + blk * D::kBlockBytes, half, qd);
        }
    };
    auto fetch_acts = [&](Packet& p, int i) {
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src     = j | (group >> 2);
            uint4 v           = load_vec<uint4>(x + 128 * WK * i + 32 * src);
            p.acts[4 * j]     = v.x;
            p.acts[4 * j + 1] = v.y;
            p.acts[4 * j + 2] = v.z;
            p.acts[4 * j + 3] = v.w;
        }
    };
    auto compute = [&](Packet p) {
#    pragma unroll
        for (int j = 0; j < 2; ++j) D::stitch(p.weights[j], half, qd);
        q45_sums<D>(acc, p.weights[0], p.weights[1], p.acts);
    };

    Packet head;
    fetch_weights(head, 0);
    // As in the generic loop, a joined producer can still own X and
    // the output until this CTA reaches the dependency wait.
    if (a.pdl_prefetch != 0) {
        pdl::wait_for_dependencies();
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
    fetch_acts(head, 0);
#    pragma unroll 1
    for (int i = 1; i < steps; ++i) {
        Packet next;
        fetch_weights(next, i);
        fetch_acts(next, i);
        compute(head);
        head = next;
    }
    compute(head);

    // Every warp publishes 16 rows by four columns, warp zero included.
    // Warps zero and one each reduce eight rows, reading one float per
    // lane in the same increasing order of K warps as rmma_kernel.
    __shared__ __align__(8) float partial[WK][2][32];
    static_assert(sizeof(partial) == geometry::rmma_q45_store_bytes(WK));
    if (qd < 2) {
        const int dst = 4 * group + 2 * qd;
#    pragma unroll
        for (int i = 0; i < 4; ++i) partial[w][i >> 1][dst + (i & 1)] = acc[i];
    }
    __syncthreads();
    if (w < 2) {
        float v = partial[0][w][lane];
#    pragma unroll
        for (int i = 1; i < WK; ++i) v += partial[i][w][lane];
        if (qd < a.tokens) store_output<Epilogue::Store>(a, out + w * 8, qd, v);
    }
    if (a.join_previous != 0) pdl::wait_for_dependencies();
}
#endif

template <int Bits, class Schedule>
void launch_q45_store(const GemmArgs& args, cudaStream_t stream) {
    using D = GgmlQ45KStoreDecoder<Bits>;
#if NINFERNO_BUILD_ARCH == 86 || NINFERNO_BUILD_ARCH == 120
    launch_rmma_kernel<D, Schedule, Epilogue::Store, false>(args, stream);
#else
    // A substituted card can refer to a different architecture's image.
    if (KernelResources* desc = kernel_describe_target()) {
        const auto& facts =
            rmma_kernel_facts<D, Schedule, Epilogue::Store, false, RmmaSums::OnesMma>();
        if (facts)
            describe_kernel(*desc, *facts, dim3(args.rows / Schedule::kRowsPerCta, 1, 1),
                            Schedule::kThreads, static_cast<std::size_t>(args.spread_smem), false);
    } else {
        throw std::logic_error("compact Q45 Store requires a matching image for execution");
    }
#endif
}
} // namespace ninferno::ops::detail::generic
