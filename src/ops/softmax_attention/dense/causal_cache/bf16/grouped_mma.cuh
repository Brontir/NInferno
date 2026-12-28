#pragma once

#include "ops/softmax_attention/dense/causal_cache/bf16/epilogue.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"
#include "ops/common/arch_limits.h"
#include "ops/softmax_attention/common/causal_row_keys.cuh"
#include "ops/softmax_attention/common/key_block_mask.h"

namespace ninferno::ops::detail {

template <class G, class S, bool CachedTiles, class Input>
__device__ __forceinline__ void
bf16_kv_load_grouped_tile(__nv_bfloat16* key_tile, __half* value_tile, const __nv_bfloat16* keys,
                          const __half* values, Input input, int page, int head, int begin, int end,
                          int first_position, int tid) {
    constexpr int D       = G::kHeadDim;
    const auto cache_base = bf16_kv_cache_index<G>(page, head, 0, begin & kPagedKVPageMask);
    // A tile wholly before the append frontier is homogeneous. Issue
    // adjacent packets with one address and no per-row source branch.
    if (CachedTiles && begin + S::kKeyRows <= end &&
        (!Input::writes_cache || begin + S::kKeyRows <= first_position)) {
#pragma unroll 2
        for (int i = tid; i < S::kKeyRows * (D / 8); i += S::kThreads) {
            const int row = i / (D / 8), d = i % (D / 8) * 8;
            const auto off = row * D + causal_swizzle(row, d);
            cp_async<16>(key_tile + off, keys + cache_base + i * 8);
            cp_async<16>(value_tile + off, values + cache_base + i * 8);
        }
        return;
    }
    // Small query tiles need enough outstanding loads to hide memory latency.
#pragma unroll 1
    for (int i = tid; i < S::kKeyRows * (D / 8); i += S::kThreads) {
        const int row = i / (D / 8), d = i % (D / 8) * 8, key = begin + row;
        const auto offset = row * D + causal_swizzle(row, d);
        auto* kd          = key_tile + offset;
        auto* vd          = value_tile + offset;
        if (key >= end) {
            store_vec(kd, make_int4(0, 0, 0, 0));
            store_vec(vd, make_int4(0, 0, 0, 0));
        } else {
            if constexpr (Input::writes_cache) {
                if (key >= first_position) {
                    const auto index = causal_new_index<G>(head, d, key - first_position);
                    cp_async<16>(kd, input.k + index);
                    store_vec(vd, bf16x8_bits_to_f16x8_bits(load_vec<int4>(input.v + index)));
                    continue;
                }
            }
            const auto index = cache_base + row * D + d;
            cp_async<16>(kd, keys + index);
            cp_async<16>(vd, values + index);
        }
    }
}

// Packed-query tiles and KV partitions are independent grid axes. Each KV row
// has one append owner; all query CTAs read new rows from the immutable inputs.
// KeyMask: key_mask (Qwen4 QSA's selection) restricts every row's keys further.
template <class G, class S, bool MultiBatch, bool Masked, class Input, bool Aligned = false,
          bool KeyMask = false, bool Sides = false>
__launch_bounds__(S::kLaunchBoundThreads, S::kMinBlocks) __global__
    void bf16_kv_grouped_mma_kernel(const __nv_bfloat16* q, Input input, const int* positions,
                                    typename Bf16KvCacheView<Input::writes_cache>::Key* cache_k,
                                    typename Bf16KvCacheView<Input::writes_cache>::Value* cache_v,
                                    const int* tables, const int* validity, const int* table_rows,
                                    int table_stride, int runtime_width, float scale,
                                    Bf16KvPartition partition, CausalPartialView partial,
                                    CausalKeyBlockMask key_mask, const int* places) {
    static_assert(!KeyMask || !Aligned);
    const int width = S::kFixedWidth ? S::kFixedWidth : runtime_width;
    constexpr int D = G::kHeadDim, M = S::kQueryRows, N = S::kKeyRows;
    constexpr int NK = N / S::kWarpsKV, QKNt = NK / 8, QKKs = D / 16;
    // PVNt: the 8-column blocks of the output this warp accumulates, from its first column d0.
    constexpr int PVNt = D / 8 / S::kWarpsD, PVKs = NK / 16;
    // Turing converts a K tile in place once when more than one query warp reads it; with one,
    // each K register reaches one MMA either way, and only Q (held in registers) is prepared.
    constexpr bool kStageK = kBf16KvStagedF16 && M / 16 > 1;
    // Width-1 decode: a lane's second MMA row (gid + 8: a1/a3 of the Q and P fragments, c2/c3 of
    // the scores and the output) never holds a query (kBf16KvLowRowsOnly). Those halves enter the
    // MMAs as the zeros the tile holds there and their sums are dropped (an MMA row's sums read
    // only that row of A, so the kept rows' bits are those of the full MMA), and Q stays in shared
    // memory, its fragments read per key tile. With S::kWarpsD = 2 a lane then keeps 64
    // accumulator registers across the key loop instead of Q's 64 and O's 128 at D=256, which
    // ptxas spilled on sm_75/80/86/89, reloading Q from local memory every tile (#856).
    constexpr bool kLowRowsOnly = kBf16KvLowRowsOnly<G, S>;
    // The D-split kernel keeps just the eight live Q rows in 32
    // registers per lane on native BF16. Turing's conversion and
    // emulated BF16 paths keep the shared staging above.
    constexpr bool RegisterDecode = kLowRowsOnly && S::kWarpsKV == 2 && NINFERNO_HAS_CP_ASYNC;
    // Ordinary 32-row verification CTAs use the page register during
    // query setup. Leave aligned, masked-key and side-column walks as
    // before, along with the wide prefill schedule.
    constexpr bool CachedTiles   = M == 32 && !Aligned && !KeyMask && !Sides;
    constexpr bool RegisterPages = RegisterDecode || CachedTiles;
    constexpr int kRowHalves    = kLowRowsOnly ? 1 : 2;
    // Aligned: one KV warp, and a row's split closes on a key tile boundary.
    static_assert(!Aligned || S::kWarpsKV == 1);
    static_assert(!Aligned || !kLowRowsOnly);
    static_assert((1 << CausalKvPartition::kAlignedMinKeyShift) % N == 0);
    using Storage = Bf16KvGroupedStorage<G, S>;
    static_assert(sizeof(Storage) <= kMaxSharedBytesPerBlock);
    Storage* storage;
    if constexpr (sizeof(Storage) <= kStaticSharedBytesPerBlock) {
        __shared__ Storage fixed;
        storage = &fixed;
    } else {
        extern __shared__ __align__(16) unsigned char dynamic[];
        storage = reinterpret_cast<Storage*>(dynamic);
    }
    auto* k_s     = reinterpret_cast<__nv_bfloat16*>(storage->qkv);
    auto* v_s     = reinterpret_cast<__half*>(storage->qkv + N * D);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // The warps of one query and key slice split the output columns (S::kWarpsD); each scores
    // the slice's keys itself, so its P equals its partners'.
    const int warp_q  = warp % S::kWarpsQ;
    const int warp_kv = S::kWarpsD > 1 ? warp / S::kWarpsQ % S::kWarpsKV : warp / S::kWarpsQ;
    const int warp_d  = S::kWarpsD > 1 ? warp / (S::kWarpsQ * S::kWarpsKV) : 0;
    const int d0      = warp_d * PVNt * 8;
    const int head  = S::kFixedWidth ? blockIdx.x : blockIdx.x % G::KVHeads;
    const int tile  = S::kFixedWidth ? 0 : blockIdx.x / G::KVHeads;
    const int split = blockIdx.y, batch = MultiBatch ? blockIdx.z : 0;
    const int row_begin = tile * M, packed_rows = width * G::GroupSize;
    const int live = Masked ? validity[batch] : width;
    q += static_cast<std::int64_t>(batch) * width * D * G::QHeads;
    positions += batch * width;
    if constexpr (Sides) places += batch * width;
    if constexpr (Input::writes_cache) {
        input.k += static_cast<std::int64_t>(batch) * width * D * G::KVHeads;
        input.v += static_cast<std::int64_t>(batch) * width * D * G::KVHeads;
    }
    {
        partial.acc +=
            static_cast<std::int64_t>(batch) * width * G::QHeads * D * partition.capacity;
        partial.maximum +=
            static_cast<std::int64_t>(batch) * width * G::QHeads * partition.capacity;
        partial.sum += static_cast<std::int64_t>(batch) * width * G::QHeads * partition.capacity;
    }
    [[maybe_unused]] unsigned low[QKKs][2];
    if constexpr (RegisterDecode) {
        const int row = lane >> 2;
        const int h   = head * G::GroupSize + row;
#pragma unroll
        for (int k = 0; k < QKKs; k++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const auto p = causal_q_index<G>(h, k * 16 + 8 * j + 2 * (lane & 3), 0);
                low[k][j]    = row < G::GroupSize && live > 0
                                   ? mma_a_bf16(__ldg(reinterpret_cast<const unsigned*>(q + p)))
                                   : 0u;
            }
        }
    }
    const auto neutral = [&]() {
        for (int i = tid; i < M * (D / 2); i += S::kThreads) {
            const int row = row_begin + i / (D / 2), d = i % (D / 2) * 2;
            if (row < packed_rows) {
                const int token = row / G::GroupSize;
                const int h     = head * G::GroupSize + row % G::GroupSize;
                bf16_kv_store_pair<G, true>(partial, nullptr, h, token, d, width, split, 0.0f, 0.0f,
                                            -CUDART_INF_F, 0.0f);
            }
        }
    };
    if (row_begin >= live * G::GroupSize) return;
    const int first = positions[0], window = positions[live - 1] + 1;
    const auto work = Aligned ? Bf16KvPartition::aligned_live(window) : partition.live(window);
    if (split >= work.splits) return;
    const int start     = split * work.keys_per_split;
    const int stop      = min(window, start + work.keys_per_split);
    const int table_row = table_rows ? table_rows[batch] : 0;
    const int* table    = tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (Input::writes_cache) {
        if (tile == 0) {
            for (int i = tid; i < live * (D / 8); i += S::kThreads) {
                const int token = i / (D / 8), d = i % (D / 8) * 8, key = positions[token];
                if (key >= start && key < stop) {
                    const auto src = causal_new_index<G>(head, d, token);
                    const auto dst = bf16_kv_cache_index<G>(table[key >> kPagedKVPageShift], head,
                                                            d, key & kPagedKVPageMask);
                    store_vec(cache_k + dst, load_vec<int4>(input.k + src));
                    store_vec(cache_v + dst,
                              bf16x8_bits_to_f16x8_bits(load_vec<int4>(input.v + src)));
                }
            }
        }
    }
    const int last_token = min(live, div_up(row_begin + M, G::GroupSize)) - 1;
    const int end        = min(stop, positions[last_token] + 1);
    if (start >= end) {
        // Aligned: no row of the tile reaches this split's keys, so none of its own splits lies
        // here (a row merges only the splits its own position runs, CausalAlignedRow).
        if constexpr (!Aligned) neutral();
        return;
    }
    int page_window                = -Storage::kPageWindow;
    [[maybe_unused]] int page_slot = 0;
    if constexpr (RegisterPages) {
        page_window = start >> kPagedKVPageShift;
        page_slot =
            lane < div_up(end, kPagedKVPageSize) - page_window ? table[page_window + lane] : 0;
    }
    // Shared fallback for kLowRowsOnly: Q's rows 0-7, prepared for the MMA (mma_a_bf16), after the
    // K and V tiles; the first key tile's barrier publishes them.
    [[maybe_unused]] auto* q_s = storage->qkv + 2 * N * D;
    [[maybe_unused]] unsigned q_frag[kLowRowsOnly ? 1 : QKKs][4];
    if constexpr (RegisterDecode) {
        // Loaded directly above.
    } else if constexpr (kLowRowsOnly) {
        for (int i = tid; i < 8 * (D / 8); i += S::kThreads) {
            const int row = i / (D / 8), d = i % (D / 8) * 8, packed = row_begin + row;
            const int token = packed / G::GroupSize,
                      h     = head * G::GroupSize + packed % G::GroupSize;
            uint4 v         = make_uint4(0, 0, 0, 0);
            if (token < live) {
                v   = load_vec<uint4>(q + causal_q_index<G>(h, d, token));
                v.x = mma_a_bf16(v.x);
                v.y = mma_a_bf16(v.y);
                v.z = mma_a_bf16(v.z);
                v.w = mma_a_bf16(v.w);
            }
            store_vec(q_s + row * D + causal_swizzle(row, d), v);
        }
    } else {
        for (int i = tid; i < M * (D / 8); i += S::kThreads) {
            const int row = i / (D / 8), d = i % (D / 8) * 8, packed = row_begin + row;
            const int token = packed / G::GroupSize,
                      h     = head * G::GroupSize + packed % G::GroupSize;
            auto* dst       = k_s + row * D + causal_swizzle(row, d);
            if (token < live)
                cp_async<16>(dst, q + causal_q_index<G>(h, d, token));
            else
                store_vec(dst, make_int4(0, 0, 0, 0));
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        const int a_row = warp_q * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int d = k * 16 + (lane >> 4) * 8;
            ldmatrix_x4(q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                        smem_addr(k_s + a_row * D + causal_swizzle(a_row, d)));
#pragma unroll
            for (int i = 0; i < 4; ++i) { q_frag[k][i] = mma_a_bf16(q_frag[k][i]); }
        }
        __syncthreads();
    }
    // Per 8-column block n: c0/c1 (row gid) and, unless kLowRowsOnly, c2/c3 (row gid + 8).
    float acc[PVNt][2 * kRowHalves] = {};
    Bf16KvSoftmaxRow state[2];
    const float scale_log2 = scale * kLog2E;
    const int gid = lane >> 2, lid = lane & 3;
    const int rows[2]   = {row_begin + warp_q * 16 + gid, row_begin + warp_q * 16 + gid + 8};
    const int tokens[2] = {rows[0] / G::GroupSize, rows[1] / G::GroupSize};
    const int qabs[2]   = {tokens[0] < live ? positions[tokens[0]] : -1,
                         tokens[1] < live ? positions[tokens[1]] : -1};
    const CausalRowKeys<Sides> sees[2] = {{qabs[0], places, tokens[0]},
                                          {qabs[1], places, tokens[1]}};
    // Aligned (the invariant route profile): a row runs its own splits, those of a decode of the
    // row alone (CausalKvPartition::aligned_row). This CTA's split spans 2^tile_shift keys; a row
    // whose own splits are finer stores one at each of their boundaries inside it and starts the
    // next from a fresh state, exactly as the CTA of that split alone would. The other instances
    // compile none of this.
    [[maybe_unused]] const int tile_shift =
        Aligned ? CausalKvPartition::aligned_key_shift(window) : 0;
    [[maybe_unused]] const CausalAlignedRow own[2] = {
        Aligned ? CausalKvPartition::aligned_row(qabs[0]) : CausalAlignedRow{},
        Aligned ? CausalKvPartition::aligned_row(qabs[1]) : CausalAlignedRow{}};

    for (int k0 = start; k0 < end; k0 += N) {
        if constexpr (Aligned) {
            // Every lane joins the sum reduction; a closing row is uniform over its four lanes.
            if (k0 > start && (k0 & ((1 << CausalKvPartition::kAlignedMinKeyShift) - 1)) == 0) {
                const float closed_sum[2] = {warp_sum<4>(state[0].sum, 0xffffffffu),
                                             warp_sum<4>(state[1].sum, 0xffffffffu)};
                // Per row at a compile-time index, so acc stays in registers.
                const auto close_row = [&]<int J>() {
                    if (!own[J].closes(k0, tile_shift)) return;
                    const int closed = own[J].split_of(k0) - 1;
                    if (own[J].stores(closed)) {
                        const int h = head * G::GroupSize + rows[J] % G::GroupSize;
#pragma unroll
                        for (int n = 0; n < PVNt; ++n)
                            bf16_kv_store_pair<G, true>(
                                partial, nullptr, h, tokens[J], d0 + n * 8 + 2 * lid, width, closed,
                                acc[n][2 * J], acc[n][2 * J + 1], state[J].maximum * scale_log2,
                                closed_sum[J]);
                    }
                    state[J] = Bf16KvSoftmaxRow();
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        acc[n][2 * J]     = 0.0f;
                        acc[n][2 * J + 1] = 0.0f;
                    }
                };
                close_row.template operator()<0>();
                close_row.template operator()<1>();
            }
        }
        const int logical_page = k0 >> kPagedKVPageShift;
        if (logical_page >= page_window + Storage::kPageWindow) {
            page_window = logical_page;
            const int page_count =
                min(Storage::kPageWindow, div_up(end, kPagedKVPageSize) - page_window);
            if constexpr (RegisterPages) {
                page_slot = lane < page_count ? table[page_window + lane] : 0;
            } else {
                for (int i = tid; i < page_count; i += S::kThreads)
                    storage->pages[i] = table[page_window + i];
                __syncthreads();
            }
        }
        bf16_kv_load_grouped_tile<G, S, CachedTiles>(
            k_s, v_s, cache_k, cache_v, input,
            RegisterPages ? __shfl_sync(0xffffffffu, page_slot, logical_page - page_window)
                          : storage->pages[logical_page - page_window],
            head, k0, end, first, tid);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        if constexpr (kStageK) {
            // Turing: the K tile into the MMA's f16 form (tile_io.cuh).
            bf16_tile_to_mma_form<N * D, S::kThreads>(k_s, tid);
            __syncthreads();
        }
        float score[QKNt][2 * kRowHalves] = {};
        if constexpr (kLowRowsOnly) {
            // Per K step, a0 and a2 of Q (the x4 form's matrices 0 and 2: rows 0-7 at d and
            // d + 8) once for every 8-key block; each score still sums its K steps in order.
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned qa[2];
                const int d = k * 16 + ((lane >> 3) & 1) * 8;
                if constexpr (RegisterDecode) {
                    qa[0] = low[k][0];
                    qa[1] = low[k][1];
                } else
                    ldmatrix_x2(qa[0], qa[1],
                                smem_addr(q_s + (lane & 7) * D + causal_swizzle(lane & 7, d)));
#pragma unroll
                for (int n = 0; n < QKNt; ++n) {
                    unsigned bf[2];
                    const int row = warp_kv * NK + n * 8 + (lane & 7);
                    ldmatrix_x2(bf[0], bf[1], smem_addr(k_s + row * D + causal_swizzle(row, d)));
                    static_assert(!kStageK);
                    float dropped[2] = {};
                    mma_bf16_prepared(score[n][0], score[n][1], dropped[0], dropped[1], qa[0], 0u,
                                      qa[1], 0u, bf[0], bf[1]);
                }
            }
        } else {
            // Q and O already occupy 192 registers per lane at D=256. Keep one
            // K fragment live at a time; double buffering all N fragments spills.
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
#pragma unroll
                for (int k = 0; k < QKKs; ++k) {
                    unsigned bf[2];
                    const int row = warp_kv * NK + n * 8 + (lane & 7);
                    const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(bf[0], bf[1], smem_addr(k_s + row * D + causal_swizzle(row, d)));
                    if constexpr (kStageK) {
                        mma_bf16_staged(score[n][0], score[n][1], score[n][2], score[n][3],
                                        q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                                        bf[0], bf[1]);
                    } else {
                        mma_bf16_prepared(score[n][0], score[n][1], score[n][2], score[n][3],
                                          q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                                          bf[0], bf[1]);
                    }
                }
            }
        }
        float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
#pragma unroll
            for (int j = 0; j < 2 * kRowHalves; ++j) {
                const int key = k0 + warp_kv * NK + n * 8 + 2 * lid + (j & 1);
                if (key >= end || !sees[j / 2](key)) score[n][j] = -CUDART_INF_F;
                if constexpr (KeyMask) {
                    if (key < end && key <= qabs[j / 2] &&
                        !key_mask.allows(static_cast<std::int64_t>(batch) * width + tokens[j / 2],
                                         key))
                        score[n][j] = -CUDART_INF_F;
                }
                maximum[j / 2] = fmaxf(maximum[j / 2], score[n][j]);
            }
        }
        unsigned pf[PVKs][4];
        if constexpr (kLowRowsOnly) {
            // Row gid only: pf[k][0] and pf[k][2] are written and read.
            const float alpha = state[0].update(warp_max<4>(maximum[0], 0xffffffffu), scale_log2);
            float tile_sum    = 0.0f;
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
                const float p0 = state[0].probability(score[n][0], scale_log2);
                const float p1 = state[0].probability(score[n][1], scale_log2);
                tile_sum += p0 + p1;
                pf[n / 2][(n % 2) * 2] = pack_f16x2(p0, p1);
            }
            state[0].accumulate(alpha, tile_sum);
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
            }
        } else {
            const float alpha[2] = {
                state[0].update(warp_max<4>(maximum[0], 0xffffffffu), scale_log2),
                state[1].update(warp_max<4>(maximum[1], 0xffffffffu), scale_log2)};
            float tile_sum[2] = {};
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
                const float p0 = state[0].probability(score[n][0], scale_log2);
                const float p1 = state[0].probability(score[n][1], scale_log2);
                const float p2 = state[1].probability(score[n][2], scale_log2);
                const float p3 = state[1].probability(score[n][3], scale_log2);
                tile_sum[0] += p0 + p1;
                tile_sum[1] += p2 + p3;
                pf[n / 2][(n % 2) * 2]     = pack_f16x2(p0, p1);
                pf[n / 2][(n % 2) * 2 + 1] = pack_f16x2(p2, p3);
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }
        // Batched and read-only wide tiles benefit from paired V loads. Single-row
        // fused append uses scalar fragments to leave room for its input state.
        if constexpr (S::kWarpsQ >= 4 && (MultiBatch || !Input::writes_cache)) {
            // Rows gid + 8 are read here: a low-rows instance cannot take this path.
            static_assert(!kLowRowsOnly);
            unsigned vf[2][4];
            const auto load_v = [&](int i, int slot) {
                const int k = i / (PVNt / 2), n = i % (PVNt / 2) * 2;
                const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int d   = d0 + n * 8 + (lane >> 4) * 8;
                ldmatrix_x4_t(vf[slot][0], vf[slot][1], vf[slot][2], vf[slot][3],
                              smem_addr(v_s + row * D + causal_swizzle(row, d)));
            };
            load_v(0, 0);
#pragma unroll
            for (int i = 0; i < PVKs * (PVNt / 2); ++i) {
                const int k = i / (PVNt / 2), n = i % (PVNt / 2) * 2, slot = i & 1;
                if (i + 1 < PVKs * (PVNt / 2)) load_v(i + 1, slot ^ 1);
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1], pf[k][2],
                        pf[k][3], vf[slot][0], vf[slot][1]);
                mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], pf[k][0],
                        pf[k][1], pf[k][2], pf[k][3], vf[slot][2], vf[slot][3]);
            }
        } else {
            // Limit live V fragments too; the grouped path is bandwidth-bound.
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
#pragma unroll
                for (int k = 0; k < PVKs; ++k) {
                    unsigned vf[2];
                    const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int d   = d0 + n * 8;
                    ldmatrix_x2_t(vf[0], vf[1], smem_addr(v_s + row * D + causal_swizzle(row, d)));
                    if constexpr (kLowRowsOnly) {
                        float dropped[2] = {};
                        mma_f16(acc[n][0], acc[n][1], dropped[0], dropped[1], pf[k][0], 0u,
                                pf[k][2], 0u, vf[0], vf[1]);
                    } else {
                        mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1],
                                pf[k][2], pf[k][3], vf[0], vf[1]);
                    }
                }
            }
        }
        __syncthreads();
    }
    // m and sums of the rows a lane keeps (row gid alone with kLowRowsOnly).
    float m[kRowHalves], sums[kRowHalves];
    if constexpr (kLowRowsOnly) {
        state[0].finish();
        m[0]    = state[0].maximum * scale_log2;
        sums[0] = state[0].sum;
    } else {
        state[0].finish();
        state[1].finish();
        m[0]    = state[0].maximum * scale_log2;
        m[1]    = state[1].maximum * scale_log2;
        sums[0] = state[0].sum;
        sums[1] = state[1].sum;
    }
    if constexpr (RegisterDecode) {
        // The loop's final barrier released the K/V tile. Each warp
        // now publishes just the columns its partner will own. Combine
        // the local half with that remote half in original KV order.
        const int half = PVNt / 2;
        const int at   = warp_kv * M + gid;
        if (lid == 0 && warp_d == 0) {
            storage->maximum[at] = m[0];
            storage->sum[at]     = sums[0];
        }
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            if ((n / half) != warp_kv) {
                const int d = d0 + n * 8 + 2 * lid;
                *reinterpret_cast<float2*>(storage->reduction + at * D + d) =
                    make_float2(acc[n][0], acc[n][1]);
            }
        }
        __syncthreads();
        if (gid >= G::GroupSize) return;
        const float peak = fmaxf(storage->maximum[gid], storage->maximum[M + gid]);
        const float w0   = bf16_kv_state_weight(storage->maximum[gid], storage->sum[gid], peak);
        const float w1 =
            bf16_kv_state_weight(storage->maximum[M + gid], storage->sum[M + gid], peak);
        float sum = 0.f;
        sum += w0 * storage->sum[gid];
        sum += w1 * storage->sum[M + gid];
#pragma unroll
        for (int n = 0; n < half; ++n) {
            const int d = d0 + (warp_kv * half + n) * 8 + 2 * lid;
            const auto v0 =
                warp_kv == 0 ? make_float2(acc[n][0], acc[n][1])
                             : *reinterpret_cast<const float2*>(storage->reduction + gid * D + d);
            const auto v1 =
                warp_kv == 1
                    ? make_float2(acc[n + half][0], acc[n + half][1])
                    : *reinterpret_cast<const float2*>(storage->reduction + (M + gid) * D + d);
            float a = 0, b = 0;
            a += w0 * v0.x;
            b += w0 * v0.y;
            a += w1 * v1.x;
            b += w1 * v1.y;
            bf16_kv_store_pair<G, true>(partial, nullptr, head * G::GroupSize + gid, 0, d, width,
                                        split, a, b, peak, sum);
        }
        return;
    } else if constexpr (S::kWarpsKV > 1) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kRowHalves; ++j) {
            const int row = warp_kv * M + warp_q * 16 + gid + j * 8;
            if (lid == 0 && warp_d == 0) {
                storage->maximum[row] = m[j];
                storage->sum[row]     = sums[j];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d = d0 + n * 8 + 2 * lid;
                *reinterpret_cast<float2*>(storage->reduction + row * D + d) =
                    make_float2(acc[n][j * 2], acc[n][j * 2 + 1]);
            }
        }
        __syncthreads();
        if (warp_kv != 0) return;
#pragma unroll
        for (int j = 0; j < kRowHalves; ++j) {
            const int row = warp_q * 16 + gid + j * 8;
            m[j]          = -CUDART_INF_F;
            sums[j]       = 0;
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) m[j] = fmaxf(m[j], storage->maximum[w * M + row]);
            float weights[S::kWarpsKV];
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) {
                weights[w] = bf16_kv_state_weight(storage->maximum[w * M + row],
                                                  storage->sum[w * M + row], m[j]);
                sums[j] += weights[w] * storage->sum[w * M + row];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                float a = 0, b = 0;
#pragma unroll
                for (int w = 0; w < S::kWarpsKV; ++w) {
                    const auto x = *reinterpret_cast<const float2*>(
                        storage->reduction + (w * M + row) * D + d0 + n * 8 + 2 * lid);
                    a += weights[w] * x.x;
                    b += weights[w] * x.y;
                }
                acc[n][2 * j]     = a;
                acc[n][2 * j + 1] = b;
            }
        }
    }
    if constexpr (Aligned) {
        // A row's split holding the last key tile: the CTA's split for a row as coarse as it.
        const int last_k0  = start + (end - start - 1) / N * N;
        const auto store_row = [&]<int J>() {
            const int row_split = own[J].split_of(last_k0);
            if (!own[J].stores(row_split)) return;
            const int h = head * G::GroupSize + rows[J] % G::GroupSize;
#pragma unroll
            for (int n = 0; n < PVNt; ++n)
                bf16_kv_store_pair<G, true>(partial, nullptr, h, tokens[J], d0 + n * 8 + 2 * lid,
                                            width, row_split, acc[n][2 * J], acc[n][2 * J + 1],
                                            m[J], sums[J]);
        };
        store_row.template operator()<0>();
        store_row.template operator()<1>();
    } else {
#pragma unroll
        for (int j = 0; j < kRowHalves; ++j) {
            if (tokens[j] < width) {
                const int h = head * G::GroupSize + rows[j] % G::GroupSize;
#pragma unroll
                for (int n = 0; n < PVNt; ++n)
                    bf16_kv_store_pair<G, true>(partial, nullptr, h, tokens[j],
                                                d0 + n * 8 + 2 * lid, width, split, acc[n][2 * j],
                                                acc[n][2 * j + 1], m[j], sums[j]);
            }
        }
    }
}

} // namespace ninferno::ops::detail
