#include "ninferno/ops/gdn_gating_proj.h"

#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/weight_input.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_schedule_tables.h"
#include "ops/generic/route_authorities.h"

namespace ninferno::ops {
namespace {
namespace rm = detail::generic;
using H      = __nv_bfloat16;

struct ControlBanks {
    const H* x;
    const unsigned char* codes[2];
    const unsigned char* scales[2];
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
    int k, heads, tokens;
};

// The input is already mixed. There is no RMS normalization in this Op.
// The even and odd blocks of a row pair address independent beta and alpha
// banks. Every warp keeps the original Store schedule's K steps. Four
// owners each reduce one register of the MMA fragment in ascending warp
// and rank order, then round the projection once to BF16 before the gate.
template <class Decoder, int Warps, int Ranks>
__global__ __launch_bounds__(Warps * 32) void gdn_control_pair_kernel(ControlBanks a) {
    static_assert(Decoder::kRun == 8 && Warps >= 4);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int group = lane & 3, head = lane >> 2;
    const int bank = int(blockIdx.x) & 1, first = (int(blockIdx.x) >> 1) * 16;
    const int col0      = int(blockIdx.y) * 8;
    const int steps     = a.k / (32 * Ranks);
    const int base      = int(blockIdx.z) * steps;
    const H* columns[1] = {col0 + head < a.tokens ? a.x + std::int64_t(col0 + head) * a.k
                                                  : nullptr};
    rm::GemmArgs arg{};
    arg.k                 = a.k;
    arg.codes             = bank ? a.codes[1] : a.codes[0];
    arg.scales            = bank ? a.scales[1] : a.scales[0];
    arg.groups_per_row    = a.k / 32;
    float acc[1][1][1][4] = {};
    pdl::wait_for_dependencies();
#pragma unroll 1
    for (int s = 0; s < steps; s += Warps) {
        const int offset = (base + s + warp) * 32;
        typename Decoder::Run runs[1][1][2];
#pragma unroll
        for (int j = 0; j < 2; ++j)
            runs[0][0][j] = Decoder::load(arg, first + head + j * 8, offset + 8 * group);
        rm::mma_step<Decoder, 1, 2, 1, 1>(acc, runs, columns, offset, group, a.k);
    }
    __shared__ float part[Warps][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) part[warp][j][lane] = acc[0][0][0][j];
    __syncthreads();
    float sum = 0;
    if (warp < 4) {
        sum = part[0][warp][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += part[w][warp][lane];
    }
#ifndef NINFERNO_WITHOUT_NVFP4
    if constexpr (Ranks > 1) {
        const auto cluster = cooperative_groups::this_cluster();
        __shared__ float partial[4][32];
        if (warp < 4) partial[warp][lane] = sum;
        cluster.sync();
        if (cluster.block_rank() == 0 && warp < 4) {
#    pragma unroll
            for (int r = 1; r < Ranks; ++r) {
                const auto& other = *cluster.map_shared_rank(&partial, r);
                sum += other[warp][lane];
            }
        }
        // Keep all CTAs alive until rank zero has read their sums.
        cluster.sync();
        if (cluster.block_rank() != 0) return;
    }
#endif
    if (warp >= 4) return;
    const int col = col0 + 2 * group + (warp & 1);
    if (col >= a.tokens) return;
    const int row = first + head + 8 * (warp / 2), i = col * a.heads + row;
    const float z = __bfloat162float(__float2bfloat16_rn(sum));
    if (bank == 0)
        a.beta[i] = 1.0F / (1.0F + expf(-z));
    else {
        const float u        = z + a.dt_bias[row];
        const float softplus = u > 20.0F ? u : log1pf(expf(u));
        a.g[i]               = -expf(a.a_log[row]) * softplus;
    }
}

template <class Decoder, int Warps, int Ranks>
void launch_pair(ControlBanks a, cudaStream_t stream) {
    const dim3 grid(2 * (a.heads / 16), (a.tokens + 7) / 8, Ranks);
    cudaLaunchAttribute attrs[2]{};
    unsigned count = 0;
    if constexpr (Ranks > 1) {
        attrs[count].id               = cudaLaunchAttributeClusterDimension;
        attrs[count].val.clusterDim.x = 1;
        attrs[count].val.clusterDim.y = 1;
        attrs[count].val.clusterDim.z = Ranks;
        ++count;
    }
    if (pdl::supported()) {
        attrs[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim  = grid;
    cfg.blockDim = dim3(Warps * 32);
    cfg.stream   = stream;
    cfg.attrs    = attrs;
    cfg.numAttrs = count;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, gdn_control_pair_kernel<Decoder, Warps, Ranks>, a));
    CUDA_CHECK(cudaGetLastError());
}

template <class Decoder>
bool launch_pair(const rm::RmmaScheduleInfo& schedule, ControlBanks a, cudaStream_t stream) {
    if (schedule.warps_m != 1 || schedule.m_tiles != 1 || schedule.n_tiles != 1 ||
        a.k % (32 * schedule.warps_k * schedule.cluster) != 0)
        return false;
    if (schedule.warps_k == 16 && schedule.cluster == 1) {
        launch_pair<Decoder, 16, 1>(a, stream);
        return true;
    }
#ifndef NINFERNO_WITHOUT_NVFP4
    if (schedule.warps_k == 8 && schedule.cluster == 8 && device_class().features.clusters) {
        launch_pair<Decoder, 8, 8>(a, stream);
        return true;
    }
#endif
    return false;
}
} // namespace

bool try_gdn_control_pair(const Tensor& x, const SegmentedProjectionWeights& controls,
                          const Tensor& a_log, const Tensor& dt_bias, Tensor& ba, Tensor& g,
                          Tensor& beta, DeviceArena& workspace, cudaStream_t stream) {
    const int tokens = x.ne[1], k = x.ne[0], heads = g.ne[0];
    if (controls.slices.size() != 2 || heads < 16 || heads > 64 || heads % 16 != 0 || k <= 0 ||
        k % 512 != 0 || tokens <= 0 || tokens > 16 || !device_class().features.mma_bf16_native)
        return false;
    const auto plane = [](const Tensor& x, DType type, int rows, int columns) {
        return x.data && x.dtype == type && x.ne[0] == rows && x.ne[1] == columns && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.is_contiguous() && aligned_to(x.data, 16);
    };
    if (!plane(x, DType::BF16, k, tokens) || !plane(ba, DType::BF16, 2 * heads, tokens) ||
        !plane(g, DType::FP32, heads, tokens) || !plane(beta, DType::FP32, heads, tokens) ||
        !plane(a_log, DType::FP32, heads, 1) || !plane(dt_bias, DType::FP32, heads, 1) ||
        overlaps(g, beta) || overlaps(g, ba) || overlaps(beta, ba))
        return false;
    const auto aliases = [&](const void* data, std::size_t bytes) {
        return overlaps(data, bytes, g.data, g.bytes()) ||
               overlaps(data, bytes, beta.data, beta.bytes()) ||
               overlaps(data, bytes, ba.data, ba.bytes());
    };
    if (aliases(x.data, x.bytes()) || aliases(a_log.data, a_log.bytes()) ||
        aliases(dt_bias.data, dt_bias.bytes()))
        return false;

    const ProjectionSlice& b = controls.slices[0];
    const ProjectionSlice& a = controls.slices[1];
    const auto valid         = [&](const ProjectionSlice& s) {
        const auto& w = s.parent;
        if (s.rows != heads || s.row_begin != 0 || w.n != heads || w.k != k ||
            w.padded_shape[1] != k || !w.qdata || !aligned_to(w.qdata, 16) || w.k_order ||
            w.qhigh || !rm::supports(w))
            return false;
        const auto count = std::size_t(heads) * k;
        if (w.qtype == QType::BF16)
            return w.layout == QuantLayout::Contiguous && !w.scales && !aliases(w.qdata, count * 2);
        return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit &&
               w.group == 32 && w.scale_dtype == DType::FP16 && w.scales &&
               aligned_to(w.scales, 16) && !aliases(w.qdata, count) &&
               !aliases(w.scales, (count / 32) * 2);
    };
    if (b.parent.qtype != a.parent.qtype || b.policy != a.policy || !valid(b) || !valid(a))
        return false;

    // Ask about the two original segmented Store calls, including the BA stride,
    // free projection scratch and route policy. Never ask for a different N.
    const rm::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const rm::Problem problem{a.parent.qtype, a.policy, heads, k, rm::Epilogue::Store};
    auto first = rm::store_call(x, b.parent, ba), second = rm::store_call(x, a.parent, ba);
    second.out_row_offset[0] = heads;
    rm::tune_dense(problem, first, stream);
    rm::tune_dense(problem, second, stream);
    const auto free = workspace.capacity() - workspace.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(workspace.base()) + workspace.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const rm::CallLayout layout{
        .ldx = k, .tokens = tokens, .rows = heads, .workspace_free = free >= pad ? free - pad : 0};
    const auto p = rm::launch_answer(problem, b.parent, prefill_routes_active(), layout);
    const auto q = rm::launch_answer(problem, a.parent, prefill_routes_active(), layout);
    if (p.executed != q.executed || p.executed.family != rm::Family::RegisterMma ||
        p.executed.schedule >= rm::kRmmaSchedules.size())
        return false;
    const auto& schedule = rm::kRmmaSchedules[p.executed.schedule];
    const ControlBanks banks{static_cast<const H*>(x.data),
                             {static_cast<const unsigned char*>(b.parent.qdata),
                              static_cast<const unsigned char*>(a.parent.qdata)},
                             {static_cast<const unsigned char*>(b.parent.scales),
                              static_cast<const unsigned char*>(a.parent.scales)},
                             static_cast<const float*>(a_log.data),
                             static_cast<const float*>(dt_bias.data),
                             static_cast<float*>(g.data),
                             static_cast<float*>(beta.data),
                             k,
                             heads,
                             tokens};
    const bool launched = a.parent.qtype == QType::BF16
                              ? launch_pair<rm::Bf16Decoder>(schedule, banks, stream)
                              : launch_pair<rm::Q8Decoder>(schedule, banks, stream);
    if (!launched) return false;
    rm::stands_for(first, b.policy, p, ".gdn_control", stream);
    rm::stands_for(second, a.policy, q, ".gdn_control", stream);
    return true;
}
} // namespace ninferno::ops
