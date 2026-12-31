// The body of moe_volta_hmma_kernel (kRelocated false: the banks as stored) and relocated_moe_volta
// (true: expert planes from GemmArgs::expert_codes), included into both: the plain kernel compiles
// from the same text as before the offload (#1571).
#if NINFERNO_HMMA884
constexpr bool kGated  = St == Stage::GateUp;
constexpr bool kRouter = St == Stage::Router;
constexpr bool kFirst  = St == Stage::GateUp || St == Stage::Up || St == Stage::Half;
constexpr int kSets    = kGated ? 2 : 1;
constexpr int kGroups  = F::kGroups;
constexpr int kSteps   = 16 / kGroups; // MMAs a scale group
__shared__ __align__(16) __half act[2][4 * kQuadStride<kNTok>];
__shared__ float sums[2][F::kMin ? kNTok * 8 : 1];
__shared__ int rows_x[kNTok];

// The router: one dense call, 32 tokens a CTA column; the stages: one job's 32 slots.
int col0 = 0, count = 0, row_base = 0;
[[maybe_unused]] int bias_expert = 0; // a relocated job's (moe_bias_row)
// The relocated kernel's expert planes (moe_expert_planes); the plain one reads GemmArgs::w.
[[maybe_unused]] decltype(moe_expert_planes<kRelocated>(a, 0)) planes{};
if constexpr (kRouter) {
    col0  = static_cast<int>(blockIdx.y) * kNTok;
    count = min(kNTok, a.tokens - col0);
} else {
    const int job = static_cast<int>(blockIdx.y) / a.sub_tiles;
    const int sub = static_cast<int>(blockIdx.y) - job * a.sub_tiles;
    if (job >= *a.job_total) return;
    col0     = a.job_begin[job] + sub * kNTok;
    count    = min(kNTok, a.job_begin[job] + a.job_count[job] - col0);
    row_base = a.job_expert[job] * a.expert_rows;
    if constexpr (kRelocated) {
        bias_expert = a.job_expert[job];
        planes      = moe_expert_planes<true>(a, bias_expert);
        row_base = 0;
    }
}
if (count <= 0) return;
if (threadIdx.x < kNTok) {
    const int t = static_cast<int>(threadIdx.x);
    rows_x[t]   = t < count ? (kFirst ? a.packed_token[col0 + t] : col0 + t) : 0;
}

const generic::GemmArgs& w = a.w;
const int lane             = static_cast<int>(threadIdx.x) & 31;
const int warp             = static_cast<int>(threadIdx.x) >> 5;
const int q                = (lane >> 2) & 3;
const int f                = (lane & 3) + ((lane >> 4) << 2);
const int l                = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows + f;
const bool live            = l < a.rows;
const int sbs              = (w.k + 255) >> 8;
const int src_a            = 4 * q + (lane & 1) + ((lane >> 4) << 4);

float acc[kSets][kNG][8];
#    pragma unroll
for (int s = 0; s < kSets; ++s)
#    pragma unroll
    for (int g = 0; g < kNG; ++g)
#    pragma unroll
        for (int i = 0; i < 8; ++i) acc[s][g][i] = 0.0F;

// One superblock ahead (the CTAs of a prefill call are many: generic_volta_hmma.cu
// launch_format's two-an-SM case).
F cur[kSets], nx1[kSets];
int wrow[kSets];
#    pragma unroll
for (int s = 0; s < kSets; ++s) {
    wrow[s] = row_base + l * a.row_step + (s == 1 ? a.up_offset : 0);
    cur[s].clear();
    nx1[s].clear();
    if constexpr (kRelocated) {
        if (live) cur[s].load(planes, wrow[s], 0, q);
    } else {
        if (live) cur[s].load(w, wrow[s], 0, q);
    }
}
__syncthreads(); // rows_x
uint2 xv[kNTok / 2];
stage_load_rows<kNTok, Pre>(a, rows_x, count, 0, xv);
stage_store<F, kNTok, Pre>(act[0], sums[0], xv);
__syncthreads();

#    pragma unroll 1
for (int sb = 0; sb < sbs; ++sb) {
    const bool more = sb + 1 < sbs;
#    pragma unroll
    for (int s = 0; s < kSets; ++s) {
        if constexpr (kRelocated) {
            if (more && live) nx1[s].load(planes, wrow[s], sb + 1, q);
        } else {
            if (more && live) nx1[s].load(w, wrow[s], sb + 1, q);
        }
    }
    if (more) stage_load_rows<kNTok, Pre>(a, rows_x, count, sb + 1, xv);

    const __half* at = act[sb & 1] + q * kQuadStride<kNTok>;
#    pragma unroll
    for (int gr = 0; gr < kGroups; ++gr) {
        // The lane's own row's group scale goes into its A fragments (f16, as llama.cpp's
        // decode to f16 rounds it): the MMAs accumulate into acc directly, with no per-group
        // partial sums (gate/up held 64 more registers for them and spilled at 255).
        // K-quants (scale_parts): the integer sub-scale first (exact), then d: one rounding,
        // where ds = d sc in f16 rounded twice (Gemma 4 26B, KLD against the exact profile:
        // 0.407 with FP32 group scales, 0.438 with d sc folded).
        constexpr bool kSplit = requires(const F& f, float& v) { f.scale_parts(0, 0, v, v); };
        __half2 dsh[kSets], sch[kSets];
        float dmr[kSets][2];
#    pragma unroll
        for (int s = 0; s < kSets; ++s) {
            float ds, dm;
            cur[s].scale(q, gr, ds, dm);
            dsh[s] = __float2half2_rn(ds);
            if constexpr (kSplit) {
                float dd, sc;
                cur[s].scale_parts(q, gr, dd, sc);
                dsh[s] = __float2half2_rn(dd);
                sch[s] = __float2half2_rn(sc);
            }
            if constexpr (F::kMin) {
                dmr[s][0] = __shfl_sync(0xffffffffU, dm, src_a);
                dmr[s][1] = __shfl_sync(0xffffffffU, dm, src_a + 2);
            }
        }
#    pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            const int m = gr * kSteps + st;
            uint2 bf[kNG];
#    pragma unroll
            for (int g = 0; g < kNG; ++g) {
                bf[g] = *reinterpret_cast<const uint2*>(
                    at + (m * kNTok + token_slot<kNTok>(m, 8 * g + f)) * 4);
            }
#    pragma unroll
            for (int s = 0; s < kSets; ++s) {
                unsigned a0, a1;
                cur[s].fragment(m, q, a0, a1);
                if constexpr (requires { F::kBias; }) {
                    const __half2 bias = __float2half2_rn(F::kBias);
                    a0 = generic::volta::h2_bits(__hsub2(generic::volta::bits_h2(a0), bias));
                    a1 = generic::volta::h2_bits(__hsub2(generic::volta::bits_h2(a1), bias));
                }
                if constexpr (kSplit) {
                    a0 = generic::volta::h2_bits(__hmul2(generic::volta::bits_h2(a0), sch[s]));
                    a1 = generic::volta::h2_bits(__hmul2(generic::volta::bits_h2(a1), sch[s]));
                }
                a0 = generic::volta::h2_bits(__hmul2(generic::volta::bits_h2(a0), dsh[s]));
                a1 = generic::volta::h2_bits(__hmul2(generic::volta::bits_h2(a1), dsh[s]));
#    pragma unroll
                for (int g = 0; g < kNG; ++g) mma_m8n8k4_f16(acc[s][g], a0, a1, bf[g].x, bf[g].y);
            }
        }
        if constexpr (F::kMin) {
#    pragma unroll
            for (int s = 0; s < kSets; ++s)
#    pragma unroll
                for (int g = 0; g < kNG; ++g)
#    pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int slot = 8 * g + (i & 4) + (lane & 2) + (i & 1);
                        const float xs = sums[sb & 1][slot * 8 + 2 * q + gr];
                        acc[s][g][i]   = fmaf(-dmr[s][(i & 2) >> 1], xs, acc[s][g][i]);
                    }
        }
    }
    if (more) stage_store<F, kNTok, Pre>(act[(sb + 1) & 1], sums[(sb + 1) & 1], xv);
    __syncthreads();
#    pragma unroll
    for (int s = 0; s < kSets; ++s) cur[s] = nx1[s];
}

// The quad-pairs' partial sums: ((q0 + q1) + (q2 + q3)) in every lane of the four.
#    pragma unroll
for (int s = 0; s < kSets; ++s)
#    pragma unroll
    for (int g = 0; g < kNG; ++g)
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[s][g][i] += __shfl_xor_sync(0xffffffffU, acc[s][g][i], 4);
            acc[s][g][i] += __shfl_xor_sync(0xffffffffU, acc[s][g][i], 8);
        }
// Quad-pair q stores accumulators 2q and 2q + 1, with the expert row's bias and activation.
const int row0 = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows;
auto* out      = static_cast<__nv_bfloat16*>(a.out_bf16);
auto* out_h    = static_cast<__half*>(a.out_bf16);
#    pragma unroll
for (int i = 0; i < 8; ++i) {
    if ((i >> 1) != q) continue;
    const int lr = row0 + (lane & 1) + (i & 2) + ((lane >> 4) << 2);
    if (lr >= a.rows) continue;
    const std::int64_t r0 =
        static_cast<std::int64_t>(row_base) + static_cast<std::int64_t>(lr) * a.row_step;
    if constexpr (kRouter) {
        const float bias = moe_bias(a, lr);
#    pragma unroll
        for (int g = 0; g < kNG; ++g) {
            const int slot = 8 * g + (i & 4) + (lane & 2) + (i & 1);
            if (slot < count) {
                a.out_f32[static_cast<std::int64_t>(col0 + slot) * a.rows + lr] =
                    acc[0][g][i] + bias;
            }
        }
        continue;
    }
    const float bias0 = moe_bias(a, moe_bias_row<kRelocated>(a, bias_expert, r0));
    const float bias1 =
        kGated ? moe_bias(a, moe_bias_row<kRelocated>(a, bias_expert, r0 + a.up_offset)) : 0.0F;
#    pragma unroll
    for (int g = 0; g < kNG; ++g) {
        const int slot = 8 * g + (i & 4) + (lane & 2) + (i & 1);
        if (slot >= count) continue;
        const float v0 = acc[0][g][i] + bias0;
        float value    = v0;
        if constexpr (kGated) {
            value = moe_activation(a, v0, acc[kSets - 1][g][i] + bias1);
        } else if constexpr (St == Stage::Up) {
            value = moe_up_activation(a, v0);
        }
        if constexpr (kFirst) {
            // The down stage's f16 activation in the staged order (bf16-rounded, then
            // clamped to the f16 range, as stage_store converted it).
            const int sw = ((lr >> 1) ^ lr) & 1;
            if constexpr (St == Stage::Half) {
                const __nv_bfloat16 stored = __float2bfloat16_rn(__half2float(
                    out_h[static_cast<std::int64_t>(col0 + slot) * a.ldo + (lr ^ (sw * 3))]));
                value                      = __bfloat162float(moe_half(a, v0, &stored));
            }
            out_h[static_cast<std::int64_t>(col0 + slot) * a.ldo + (lr ^ (sw * 3))] =
                __float2half_rn(
                    bf16_value_in_f16_range(__bfloat162float(__float2bfloat16_rn(value))));
        } else {
            out[static_cast<std::int64_t>(col0 + slot) * a.ldo + lr] = __float2bfloat16_rn(value);
        }
    }
}
#else
__trap();
#endif
