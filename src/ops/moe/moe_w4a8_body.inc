// The body of moe_w4a8_kernel (kRelocated false: the banks as stored) and relocated_moe_w4a8 (true:
// expert planes from GemmArgs::expert_codes), included into both: the plain kernel compiles from
// the same text as before the offload (#1571).
static_assert(St != Stage::Router);
constexpr bool kGated = St == Stage::GateUp;
constexpr bool kFirst = St == Stage::GateUp || St == Stage::Up || St == Stage::Half;
extern __shared__ __align__(16) unsigned char moe_w4a8_shared[];
const int tid       = static_cast<int>(threadIdx.x);
const int block_row = static_cast<int>(blockIdx.x);

const int job = static_cast<int>(blockIdx.y) / a.sub_tiles;
const int sub = static_cast<int>(blockIdx.y) - job * a.sub_tiles;
if (job >= *a.job_total) return;
const int expert = a.job_expert[job];
const int col0   = a.job_begin[job] + sub * S::kBlockM;
const int count  = min(S::kBlockM, a.job_begin[job] + a.job_count[job] - col0);
if (count <= 0) return;
[[maybe_unused]] const auto planes = moe_expert_planes<kRelocated>(a, expert);
const std::int64_t row_base        = static_cast<std::int64_t>(expert) * a.expert_rows;
constexpr bool kFour               = kMoeFourDown<C>;
static_assert(!kFour || (!Ahead && !kRelocated && St == Stage::Down));
const int k_tiles = kFour ? 4 : act.ld / 128;

constexpr bool kHeld      = moe_w4a8_holds_activation<C, S>();
constexpr bool kHoldsRows = !kHeld && kFirst && moe_w4a8_holds_rows<C, S>();
std::conditional_t<kHeld, MoeW4a8HeldActivation<C, S, S::kThreads, kFirst>,
                   const MoeW4a8Rows<C, S, S::kThreads>>
    x(a, col0, kHeld || kHoldsRows ? count : 0, tid);
const auto load_activation = [&](int k_tile, const auto& buf) {
    if constexpr (kHeld) {
        x.load(act, tid, k_tile);
    } else if constexpr (kHoldsRows) {
        x.load(act, tid, k_tile, buf);
    } else {
        moe_w4a8_load_activation<C, S, S::kThreads, kFirst>(a, act, col0, count, tid, k_tile, buf);
    }
};
if constexpr (kHeld || kFour) load_activation(0, Buf::at(moe_w4a8_shared, 0));

MoeW4a8Weights<C, S, S::kThreads, kGated> w;
if constexpr (kRelocated) {
    w.load(a, planes, block_row, tid, 0);
} else {
    w.load(a, row_base, block_row, tid, 0);
}
if constexpr (requires { C::stage_grid(tid); }) {
    C::stage_grid(tid);
    __syncthreads();
}
w.store(a, Buf::at(moe_w4a8_shared, 0), tid);
if constexpr (kHeld) {
    x.store(tid, Buf::at(moe_w4a8_shared, 0));
} else if constexpr (!kFour) {
    load_activation(0, Buf::at(moe_w4a8_shared, 0));
}
cp_commit();

float acc[S::kMmaM][S::kMmaN][4] = {};
const int lane                   = tid & 31;
const int warp                   = tid >> 5;
const int warp_m                 = warp / S::kWarpsN;
const int warp_n                 = warp - warp_m * S::kWarpsN;

// The dense classic tile's schedule choices (w4a8_classic_flavor) for the same tile shape.
constexpr int kDecodeStep = (Flavor & generic::kW4a8DecodeMid) ? 1 : 3;
constexpr bool kLiveSlots = kMoeLiveSlots<C>;
static_assert(!kLiveSlots || (St == Stage::Down && S::kMmaM == 2 && !kRelocated));
const auto multiply = [&](const auto& cur, const auto& decode_next) {
    constexpr bool kScale4 = (Flavor & generic::kW4a8Scales4) != 0;
    if constexpr (kLiveSlots) {
        // Keep all cooperative loads, decode/store work and barriers. Only this warp's
        // products are private. Its last 16 slots (or both bands) may have no consumer.
        const int live = count - warp_m * S::kWarpM;
        if (live <= 0) {
            decode_next(kDecodeStep);
            return;
        }
        if (live <= 16) {
            struct FirstBand : S {
                enum { kMmaM = 1 };
            };
            float first[1][S::kMmaN][4];
#pragma unroll
            for (int n = 0; n < S::kMmaN; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) first[0][n][e] = acc[0][n][e];
            generic::w4a8_mma_tile<C, FirstBand, kScale4>(
                first, cur, warp_m, warp_n, lane, [](int) {}, decode_next);
#pragma unroll
            for (int n = 0; n < S::kMmaN; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[0][n][e] = first[0][n][e];
            return;
        }
    }
    generic::w4a8_mma_tile<C, S, kScale4>(acc, cur, warp_m, warp_n, lane, [](int) {}, decode_next);
};
if constexpr (!Ahead) {
    constexpr int kUnroll = kFour ? 4 : 1;
#pragma unroll(kUnroll)
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const auto cur  = Buf::at(moe_w4a8_shared, k_tile & 1);
        const auto next = Buf::at(moe_w4a8_shared, (k_tile + 1) & 1);
        const bool more = k_tile + 1 < k_tiles;
        if (more) {
            if constexpr (kRelocated) {
                w.load(a, planes, block_row, tid, k_tile + 1);
            } else {
                w.load(a, row_base, block_row, tid, k_tile + 1);
            }
            load_activation(k_tile + 1, next);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        const auto decode_next = [&](int kk) {
            if (kk != kDecodeStep || !more) return;
            if constexpr (kHeld) x.store(tid, next);
            w.store(a, next, tid);
        };
        if constexpr (generic::w4a8_block_scaled<C>()) {
#if NINFERNO_HAS_NVFP4_MMA
            generic::w4a8_mma_tile_mx<S>(acc, cur, warp_m, warp_n, lane, [](int) {}, decode_next);
#endif
        } else {
            multiply(cur, decode_next);
        }
        __syncthreads();
    }
} else {
    // The block-scaled tile is not wired here: its codecs (one block a load) never stream ahead.
    static_assert(!generic::w4a8_block_scaled<C>());
    // w holds tile 1 after the prologue's store of tile 0; w2 takes the odd-ahead tiles.
    MoeW4a8Weights<C, S, S::kThreads, kGated> w2;
    if constexpr (kRelocated) {
        if (k_tiles > 1) w.load(a, planes, block_row, tid, 1);
    } else {
        if (k_tiles > 1) w.load(a, row_base, block_row, tid, 1);
    }
    const auto step = [&](auto& held, auto& spare, int k_tile, auto parity) {
        constexpr int P = decltype(parity)::value;
        const auto cur  = Buf::at(moe_w4a8_shared, P);
        const auto next = Buf::at(moe_w4a8_shared, P ^ 1);
        const bool more = k_tile + 1 < k_tiles;
        // The activation first: the next tile waits for it, the weights are of the one after. But
        // copies that wait for their words would hold up the weights.
        constexpr bool kCopiesWait = !NINFERNO_HAS_CP_ASYNC && !kHeld;
        if (more && !kCopiesWait) { load_activation(k_tile + 1, next); }
        if constexpr (kRelocated) {
            if (k_tile + 2 < k_tiles) spare.load(a, planes, block_row, tid, k_tile + 2);
        } else {
            if (k_tile + 2 < k_tiles) spare.load(a, row_base, block_row, tid, k_tile + 2);
        }
        if (more && kCopiesWait) { load_activation(k_tile + 1, next); }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        multiply(cur, [&](int kk) {
            if (kk != kDecodeStep || !more) return;
            if constexpr (kHeld) x.store(tid, next);
            held.store(a, next, tid);
        });
        __syncthreads();
    };
#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; k_tile += 2) {
        step(w, w2, k_tile, std::integral_constant<int, 0>{});
        if (k_tile + 1 < k_tiles) step(w2, w, k_tile + 1, std::integral_constant<int, 1>{});
    }
}

// C fragment: slot rows g and g + 8 of each m16 tile, weight tile rows 2t and 2t + 1 of each
// n8 tile. A gated stage's n-tile pairs (n even: gate rows, n + 1: the same local rows' up).
const int g = lane >> 2;
const int t = lane & 3;
// A Down lane owns two adjacent expert rows in each slot. On aligned
// whole tiles, reuse both row biases across slots and write one 32-bit
// word. The launcher checks the base, slot stride and row step.
if constexpr (St == Stage::Down && kMoePairDown<C>) {
    static_assert(S::kBlockN % 2 == 0);
#pragma unroll
    for (int n = 0; n < S::kMmaN; ++n) {
        const int row  = block_row * S::kBlockN + warp_n * S::kWarpN + n * 8 + 2 * t;
        const float b0 = moe_bias(a, row_base + row);
        const float b1 = moe_bias(a, row_base + row + 1);
#pragma unroll
        for (int m = 0; m < S::kMmaM; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int slot = warp_m * S::kWarpM + m * 16 + g + h * 8;
                if (slot >= count) continue;
                const auto idx = static_cast<std::int64_t>(col0 + slot) * a.ldo + row;
                auto* dst      = static_cast<__nv_bfloat16*>(a.out_bf16) + idx;
                *reinterpret_cast<__nv_bfloat162*>(dst) =
                    __floats2bfloat162_rn(acc[m][n][h * 2] + b0, acc[m][n][h * 2 + 1] + b1);
            }
        }
    }
} else {
#pragma unroll
    for (int m = 0; m < S::kMmaM; ++m) {
#pragma unroll
        for (int n = 0; n < S::kMmaN; n += (kGated ? 2 : 1)) {
            const int tile_row = warp_n * S::kWarpN + n * 8 + 2 * t;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int l = generic::w4a4_local_row<kGated, S::kBlockN>(block_row, tile_row + c);
                if (l >= a.rows) continue;
                const std::int64_t row0 = row_base + static_cast<std::int64_t>(l) * a.row_step;
                const float bias0       = moe_bias(a, row0);
                const float bias1       = kGated ? moe_bias(a, row0 + a.up_offset) : 0.0F;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int slot = warp_m * S::kWarpM + m * 16 + g + h * 8;
                    if (slot >= count) continue;
                    const float v0 = acc[m][n][h * 2 + c] + bias0;
                    float value    = v0;
                    if constexpr (kGated) {
                        value = moe_activation(a, v0, acc[m][n + 1][h * 2 + c] + bias1);
                    } else if constexpr (St == Stage::Up) {
                        value = moe_activation(a, v0, v0);
                    } else if constexpr (St == Stage::Half) {
                        __nv_bfloat16* const cell = static_cast<__nv_bfloat16*>(a.out_bf16) +
                                                    static_cast<std::int64_t>(col0 + slot) * a.ldo +
                                                    l;
                        *cell = moe_half(a, v0, cell);
                        continue;
                    }
                    static_cast<__nv_bfloat16*>(
                        a.out_bf16)[static_cast<std::int64_t>(col0 + slot) * a.ldo + l] =
                        __float2bfloat16_rn(value);
                }
            }
        }
    }
}
