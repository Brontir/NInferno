// Qwen4 sparse attention Ops (ninferno/ops/qwen4_qsa.h) against the FP64 oracle of
// docs/maintainer/qwen4-qsa.md (tests/ops/qwen4_qsa_oracle.h). Each case builds B sequences whose
// history is pooled by the Ops themselves (prefill chunks + commit), runs two rounds of W rows
// (the second after a partial commit, so it rewrites the rejected rows' ranks and pools) and
// checks: the indexer queries and pooled keys; the scores; the selection exactly against the tie
// rule applied to the kernel's scores and within score ties of the FP64 selection; the row masks;
// both attentions against FP64 attention over J(r); the committed tail. Before each round every
// sequence's last token gets another key, as an MTP block's does at a resume.
#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/softmax_attention.h"
#include "ops/op_tester.h"
#include "ops/qwen4_qsa_oracle.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace oq = ninferno::test::qsa;

namespace {

constexpr int kD = 256, kHq = 16, kHkv = 2, kPage = 64;
constexpr double kEps   = 1.0e-6;
constexpr double kTheta = 1.0e7;

constexpr ReductionCriterion kBf16Criterion{2.8e-3, 1.0e-3, 2.7e-3};
constexpr ReductionCriterion kInt8Criterion{2.0e-2, 1.1e-3, 4.0e-2};
constexpr ReductionCriterion kFp8Criterion{8.0e-2, 4.0e-3, 1.1e-1};

float half_bits_to_f32(std::uint16_t bits) {
    const int exp = (bits >> 10) & 0x1f, mant = bits & 0x3ff;
    float m = exp == 0    ? std::ldexp(float(mant), -24)
              : exp == 31 ? INFINITY
                          : std::ldexp(1.0F + mant / 1024.0F, exp - 15);
    return (bits & 0x8000) ? -m : m;
}

float e4m3_to_f32(std::uint8_t code) {
    const int e = (code >> 3) & 0xf, m = code & 7;
    const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0F + m / 8.0F, e - 7);
    return (code & 0x80) ? -v : v;
}

void hadamard(std::array<double, kD>& x) {
    for (int s = 1; s < kD; s <<= 1)
        for (int b = 0; b < kD; b += 2 * s)
            for (int o = 0; o < s; ++o) {
                const double lo = x[b + o], hi = x[b + o + s];
                x[b + o]     = lo + hi;
                x[b + o + s] = lo - hi;
            }
    for (double& v : x) v *= 0.0625;
}

std::vector<float> bf16_random(std::size_t n, std::mt19937& g, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = bf16_to_f32(f32_to_bf16(d(g)));
    return v;
}

DeviceBuffer upload_bf16(const float* data, std::size_t n) {
    std::vector<std::uint16_t> bits(n);
    for (std::size_t i = 0; i < n; ++i) bits[i] = f32_to_bf16(data[i]);
    return to_device(bits);
}

struct Case {
    std::string name;
    std::vector<int> contexts; // per sequence: r + 1 of the first round's last live row
    int width;
    std::vector<int> valid; // live rows per sequence (empty: all)
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    int axes               = 1;
    bool ties              = false;
    bool gate              = false;
    std::uint32_t seed     = 1;
    int heads              = kHq; // query heads: 16 (Qwen4-35B-A3B) or 24 (Qwen3.8-Flash-Next)
    bool exact             = false; // under the invariant route profile (--activations exact)
    bool poison_pages      = false;
    // The scratch of a call of so many rows on a board of so many SMs, and no more (0: its own).
    int planned = 0, sms = 0;
};

// Host copy of one sequence's inputs, by rank.
struct Sequence {
    std::vector<float> raw_k; // [rank][128]
    std::vector<float> k, v;  // [rank][2][256]
    int committed = 0;
};

struct Fixture {
    const Case& c;
    int batch, width, axes, logical_pages, physical_pages;
    std::vector<int> table; // [b][logical]
    std::vector<Sequence> seqs;
    std::vector<float> q_norm, k_norm;
    DeviceBuffer d_q_norm, d_k_norm, d_table, d_pooled, d_tail, d_tail_pos, d_table_rows;
    DeviceBuffer d_kpages, d_vpages, d_kscale, d_vscale;
    std::mt19937 rng;
    int errors = 0;

    explicit Fixture(const Case& c_) : c(c_), rng(c_.seed) {
        batch          = int(c.contexts.size());
        width          = c.width;
        axes           = c.axes;
        int max_ctx    = *std::max_element(c.contexts.begin(), c.contexts.end());
        logical_pages  = (max_ctx + 2 * width) / kPage + 2;
        physical_pages = batch * logical_pages;
        std::vector<int> perm(physical_pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        table.assign(perm.begin(), perm.end());
        d_table = to_device_i32(table);
        std::vector<int> rows(batch);
        std::iota(rows.begin(), rows.end(), 0);
        d_table_rows = to_device_i32(rows);
        q_norm       = bf16_random(128, rng, 0.5F, 1.5F);
        k_norm       = bf16_random(128, rng, 0.5F, 1.5F);
        if (c.ties)
            for (int d = 0; d < 64; ++d) k_norm[d] = 0.0F;
        d_q_norm   = to_device_f32(q_norm);
        d_k_norm   = to_device_f32(k_norm);
        d_pooled   = DeviceBuffer(std::size_t(128) * 16 * physical_pages * 2);
        d_tail     = DeviceBuffer(std::size_t(128) * 4 * batch * 2);
        d_tail_pos = DeviceBuffer(std::size_t(axes) * batch * 4);
        d_pooled.fill(0x7f); // poison
        const std::size_t vectors = std::size_t(kPage) * kHkv * physical_pages;
        switch (c.storage) {
        case KvCacheStorage::BFloat16:
            d_kpages = DeviceBuffer(vectors * kD * 2);
            d_vpages = DeviceBuffer(vectors * kD * 2);
            break;
        case KvCacheStorage::Fp8E4M3Row256:
            d_kpages = DeviceBuffer(vectors * kD);
            d_vpages = DeviceBuffer(vectors * kD);
            d_kscale = DeviceBuffer(vectors * 2);
            d_vscale = DeviceBuffer(vectors * 2);
            break;
        default:
            d_kpages = DeviceBuffer(vectors * kD);
            d_vpages = DeviceBuffer(vectors * kD);
            d_kscale = DeviceBuffer(vectors * 4 * 2);
            d_vscale = DeviceBuffer(vectors * 4 * 2);
            break;
        }
        if (c.poison_pages) {
            d_kpages.fill(0xff);
            d_vpages.fill(0xff);
            if (c.storage != KvCacheStorage::BFloat16) {
                d_kscale.fill(0xff);
                d_vscale.fill(0xff);
            }
        }
        seqs.resize(batch);
    }

    int rope_pos(int rank, int axis) const { return rank + 5 * axis; }

    // Inputs of ranks [from, to) of sequence b (fresh values; the second round rewrites ranks).
    void generate(int b, int from, int to) {
        auto& s = seqs[b];
        s.raw_k.resize(std::size_t(to) * 128);
        s.k.resize(std::size_t(to) * kHkv * kD);
        s.v.resize(std::size_t(to) * kHkv * kD);
        for (int r = from; r < to; ++r) {
            auto kr = bf16_random(128, rng, -1.0F, 1.0F);
            if (c.ties) {
                // Five distinct pools repeated, so many pools score exactly the same.
                std::mt19937 pg(1000 + (r / 4) % 5 * 4 + r % 4);
                kr = bf16_random(128, pg, -1.0F, 1.0F);
            }
            std::copy(kr.begin(), kr.end(), s.raw_k.begin() + std::size_t(r) * 128);
            auto kk = bf16_random(kHkv * kD, rng, -2.0F, 2.0F);
            auto vv = bf16_random(kHkv * kD, rng, -1.0F, 1.0F);
            std::copy(kk.begin(), kk.end(), s.k.begin() + std::size_t(r) * kHkv * kD);
            std::copy(vv.begin(), vv.end(), s.v.begin() + std::size_t(r) * kHkv * kD);
        }
    }

    ops::Qwen4QsaIndexCache index_cache() {
        ops::Qwen4QsaIndexCache cache;
        cache.pooled         = Tensor(d_pooled.p, DType::BF16, {128, 16, physical_pages});
        cache.block_tables   = Tensor(d_table.p, DType::I32, {logical_pages, batch});
        cache.tail_keys      = Tensor(d_tail.p, DType::BF16, {128, 4, batch});
        cache.tail_positions = Tensor(d_tail_pos.p, DType::I32, {axes, batch});
        return cache;
    }

    PagedKVBatchLayerView kv_view() {
        PagedKVBatchLayerView v;
        const bool bf16 = c.storage == KvCacheStorage::BFloat16;
        const bool fp8  = c.storage == KvCacheStorage::Fp8E4M3Row256;
        v.k_pages       = Tensor(d_kpages.p,
                           bf16  ? DType::BF16
                                 : fp8 ? DType::FP8_E4M3FN
                                       : DType::I8,
                                 {kD, kPage, kHkv, physical_pages});
        v.v_pages       = Tensor(d_vpages.p,
                           bf16  ? DType::FP16
                                 : fp8 ? DType::FP8_E4M3FN
                                       : DType::I8,
                                 {kD, kPage, kHkv, physical_pages});
        if (!bf16) {
            const int extent = fp8 ? 1 : 4;
            v.k_scale_pages =
                Tensor(d_kscale.p, DType::FP16, {extent, kPage, kHkv, physical_pages});
            v.v_scale_pages =
                Tensor(d_vscale.p, DType::FP16, {extent, kPage, kHkv, physical_pages});
        }
        v.block_tables = Tensor(d_table.p, DType::I32, {logical_pages, batch});
        v.head_dim     = kD;
        v.num_kv_heads = kHkv;
        v.storage      = c.storage;
        return v;
    }

    // History of ranks [0, L) of sequence b: K/V appended, indexer pooled in prefill chunks.
    void build_history(int b, int L, cudaStream_t stream) {
        auto& s = seqs[b];
        if (L > 0) {
            PagedKVLayerView view;
            auto batch_view    = kv_view();
            view.k_pages       = batch_view.k_pages;
            view.v_pages       = batch_view.v_pages;
            view.k_scale_pages = batch_view.k_scale_pages;
            view.v_scale_pages = batch_view.v_scale_pages;
            view.block_table  = Tensor(static_cast<int*>(d_table.p) + b * logical_pages, DType::I32,
                                       {logical_pages});
            view.head_dim     = kD;
            view.num_kv_heads = kHkv;
            view.storage      = c.storage;
            auto dk           = upload_bf16(s.k.data(), std::size_t(L) * kHkv * kD);
            auto dv           = upload_bf16(s.v.data(), std::size_t(L) * kHkv * kD);
            std::vector<int> pos(L);
            std::iota(pos.begin(), pos.end(), 0);
            auto dpos = to_device_i32(pos);
            ops::kv_cache_append(Tensor(dk.p, DType::BF16, {kD, kHkv, L}),
                                 Tensor(dv.p, DType::BF16, {kD, kHkv, L}),
                                 Tensor(dpos.p, DType::I32, {L}), view, stream);
            cuda_synchronize(stream);
        }
        constexpr int kChunk = 3000; // not a multiple of 4: chunks end inside pools
        std::vector<int> row{b};
        auto d_row = to_device_i32(row);
        for (int from = 0; from < L; from += kChunk) {
            const int w = std::min(kChunk, L - from);
            std::vector<float> zeros(std::size_t(w) * 512, 0.0F);
            auto dq = upload_bf16(zeros.data(), zeros.size());
            auto dk = upload_bf16(s.raw_k.data() + std::size_t(from) * 128, std::size_t(w) * 128);
            std::vector<int> pos(w), rope(std::size_t(w) * axes);
            for (int i = 0; i < w; ++i) {
                pos[i] = from + i;
                for (int a = 0; a < axes; ++a) rope[std::size_t(a) * w + i] = rope_pos(from + i, a);
            }
            auto dpos = to_device_i32(pos), drope = to_device_i32(rope);
            DeviceBuffer query(std::size_t(w) * 512 * 4);
            ops::Qwen4QsaRows rows{Tensor(dpos.p, DType::I32, {w, 1}),
                                   Tensor(drope.p, DType::I32, {w, 1, axes}), Tensor{},
                                   Tensor(d_row.p, DType::I32, {1})};
            Tensor qt(query.p, DType::FP32, {128, 4, w, 1});
            ops::qwen4_qsa_index_prepare(Tensor(dq.p, DType::BF16, {128, 4, w, 1}),
                                         Tensor(dk.p, DType::BF16, {128, w, 1}), norms(), rows,
                                         sub_cache(b), qt, stream);
            std::vector<int> committed{w};
            auto dc = to_device_i32(committed);
            const Tensor kt(dk.p, DType::BF16, {128, w, 1});
            const auto cache = sub_cache(b);
            ops::qwen4_qsa_commit({&kt, 1}, {&cache, 1}, rows, Tensor(dc.p, DType::I32, {1}),
                                  stream);
            cuda_synchronize(stream);
        }
        s.committed = L;
    }

    // The cache with the block table and tail of every row (the row picked by table_rows).
    ops::Qwen4QsaIndexCache sub_cache(int) { return index_cache(); }

    ops::Qwen4QsaIndexNorms norms() {
        return {Tensor(d_q_norm.p, DType::FP32, {128}), Tensor(d_k_norm.p, DType::FP32, {128}),
                float(kEps), float(kTheta)};
    }

    std::vector<double> oracle_pool(int b, int j) {
        const auto& s = seqs[b];
        const float* members[4];
        for (int m = 0; m < 4; ++m) members[m] = s.raw_k.data() + std::size_t(4 * j + m) * 128;
        int pos[3];
        for (int a = 0; a < axes; ++a) pos[a] = rope_pos(4 * j, a);
        return oq::pooled_key(members, k_norm.data(), kEps, pos, axes, kTheta);
    }

    double cache_value(const std::vector<std::uint8_t>& kpages,
                       const std::vector<std::uint8_t>& kscale, int b, int rank, int head,
                       int d) const {
        const int page = table[b * logical_pages + rank / kPage], o = rank % kPage;
        const std::size_t vec = (std::size_t(page) * kHkv + head) * kPage + o;
        if (c.storage == KvCacheStorage::BFloat16) {
            std::uint16_t bits;
            std::memcpy(&bits, kpages.data() + (vec * kD + d) * 2, 2);
            return double(bf16_to_f32(bits));
        }
        if (c.storage == KvCacheStorage::Fp8E4M3Row256) {
            std::uint16_t sb;
            std::memcpy(&sb, kscale.data() + vec * 2, 2);
            return double(e4m3_to_f32(kpages[vec * kD + d])) * double(half_bits_to_f32(sb));
        }
        std::uint16_t sb;
        std::memcpy(&sb, kscale.data() + (vec * 4 + d / 64) * 2, 2);
        return double(static_cast<std::int8_t>(kpages[vec * kD + d])) *
               double(half_bits_to_f32(sb));
    }

    double value_value(const std::vector<std::uint8_t>& vpages,
                       const std::vector<std::uint8_t>& vscale, int b, int rank, int head,
                       int d) const {
        if (c.storage == KvCacheStorage::BFloat16) {
            const int page = table[b * logical_pages + rank / kPage], o = rank % kPage;
            const std::size_t vec = (std::size_t(page) * kHkv + head) * kPage + o;
            std::uint16_t bits;
            std::memcpy(&bits, vpages.data() + (vec * kD + d) * 2, 2);
            return double(half_bits_to_f32(bits));
        }
        return cache_value(vpages, vscale, b, rank, head, d);
    }

    void check(bool ok, const std::string& what) {
        if (!ok) {
            ++errors;
            std::cerr << c.name << ": " << what << '\n';
        }
    }

    // The tail of row b's sequence: the members of its last token's pool and the first one's place.
    void check_tail(int b, const std::string& label) {
        const auto keys     = from_device<std::uint16_t>(d_tail.p, std::size_t(128) * 4 * batch);
        const auto position = from_device<std::int32_t>(d_tail_pos.p, std::size_t(axes) * batch);
        const int next = seqs[b].committed, head = std::max(next - 1, 0) / 4 * 4;
        for (int r = head; r < next; ++r)
            for (int d = 0; d < 128; ++d)
                check(bf16_to_f32(keys[(std::size_t(b) * 4 + r % 4) * 128 + d]) ==
                          seqs[b].raw_k[std::size_t(r) * 128 + d],
                      label + ": tail key");
        for (int a = 0; a < axes && next > 0; ++a)
            check(position[b * axes + a] == rope_pos(head, a), label + ": tail position");
    }

    // Every sequence's last committed token gets another raw key, in a call that begins at it, as
    // an MTP block's row does when the token after it turns out to be another one. The next round
    // checks the pools.
    void rewrite_last(const std::string& label, cudaStream_t stream) {
        std::vector<int> pos(batch), rope(std::size_t(batch) * axes);
        std::vector<float> index_k;
        for (int b = 0; b < batch; ++b) {
            pos[b] = seqs[b].committed - 1;
            generate(b, pos[b], pos[b] + 1);
            for (int a = 0; a < axes; ++a) rope[std::size_t(a) * batch + b] = rope_pos(pos[b], a);
            index_k.insert(index_k.end(), seqs[b].raw_k.end() - 128, seqs[b].raw_k.end());
        }
        const std::vector<float> zeros(std::size_t(batch) * 512, 0.0F);
        auto d_iq  = upload_bf16(zeros.data(), zeros.size()),
             d_ik  = upload_bf16(index_k.data(), index_k.size());
        auto d_pos = to_device_i32(pos), d_rope = to_device_i32(rope),
             d_one = to_device_i32(std::vector<int>(batch, 1));
        DeviceBuffer d_query(std::size_t(batch) * 512 * 4);
        const ops::Qwen4QsaRows rows{Tensor(d_pos.p, DType::I32, {1, batch}),
                                     Tensor(d_rope.p, DType::I32, {1, batch, axes}), Tensor{},
                                     Tensor(d_table_rows.p, DType::I32, {batch})};
        const Tensor keys(d_ik.p, DType::BF16, {128, 1, batch});
        const auto cache = index_cache();
        Tensor query(d_query.p, DType::FP32, {128, 4, 1, batch});
        ops::qwen4_qsa_index_prepare(Tensor(d_iq.p, DType::BF16, {128, 4, 1, batch}), keys, norms(),
                                     rows, cache, query, stream);
        ops::qwen4_qsa_commit({&keys, 1}, {&cache, 1}, rows, Tensor(d_one.p, DType::I32, {batch}),
                              stream);
        cuda_synchronize(stream);
        for (int b = 0; b < batch; ++b) check_tail(b, label);
    }

    // The rows the FP64 reference takes: all of a call of up to 128; of a wider one both ends and
    // every seventh between, so each place of a group of 8 or 16 rows.
    bool referenced(int row, int live) const {
        return width <= 128 || row < 32 || row >= live - 32 || row % 7 == 0;
    }

    void round(int round_index, std::vector<int> valid, DeviceExecutionView execution) {
        const cudaStream_t stream = execution.stream;
        const std::string label   = c.name + " round " + std::to_string(round_index);
        std::vector<int> first(batch);
        int max_keys = 1;
        for (int b = 0; b < batch; ++b) {
            first[b] = seqs[b].committed;
            generate(b, first[b], first[b] + width);
            max_keys = std::max(max_keys, first[b] + valid[b]);
        }
        // Round inputs.
        std::vector<float> index_q(std::size_t(batch) * width * 512),
            index_k(std::size_t(batch) * width * 128);
        std::vector<float> q(std::size_t(batch) * width * c.heads * kD),
            k(std::size_t(batch) * width * kHkv * kD), v(k.size()), gate(q.size());
        std::vector<int> pos(std::size_t(batch) * width), rope(std::size_t(batch) * width * axes);
        auto iq = bf16_random(index_q.size(), rng, -1.0F, 1.0F);
        index_q = iq;
        q       = bf16_random(q.size(), rng, -1.0F, 1.0F);
        gate    = bf16_random(gate.size(), rng, -3.0F, 3.0F);
        if (c.ties)
            for (int e = 0; e < 512; ++e) index_q[e] = 0.0F; // row 0 of sequence 0 scores all zero
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < width; ++i) {
                const int rank                  = first[b] + i;
                pos[std::size_t(b) * width + i] = rank;
                for (int a = 0; a < axes; ++a)
                    rope[(std::size_t(a) * batch + b) * width + i] = rope_pos(rank, a);
                std::copy_n(seqs[b].raw_k.begin() + std::size_t(rank) * 128, 128,
                            index_k.begin() + (std::size_t(b) * width + i) * 128);
                std::copy_n(seqs[b].k.begin() + std::size_t(rank) * kHkv * kD, kHkv * kD,
                            k.begin() + (std::size_t(b) * width + i) * kHkv * kD);
                std::copy_n(seqs[b].v.begin() + std::size_t(rank) * kHkv * kD, kHkv * kD,
                            v.begin() + (std::size_t(b) * width + i) * kHkv * kD);
            }
        const bool all_live =
            std::all_of(valid.begin(), valid.end(), [&](int x) { return x == width; });
        auto d_iq = upload_bf16(index_q.data(), index_q.size());
        auto d_ik = upload_bf16(index_k.data(), index_k.size());
        auto d_q = upload_bf16(q.data(), q.size()), d_k = upload_bf16(k.data(), k.size()),
             d_v = upload_bf16(v.data(), v.size()), d_g = upload_bf16(gate.data(), gate.size());
        auto d_pos = to_device_i32(pos), d_rope = to_device_i32(rope),
             d_valid = to_device_i32(valid);
        ops::Qwen4QsaRows rows{Tensor(d_pos.p, DType::I32, {width, batch}),
                               Tensor(d_rope.p, DType::I32, {width, batch, axes}),
                               all_live ? Tensor{} : Tensor(d_valid.p, DType::I32, {batch}),
                               Tensor(d_table_rows.p, DType::I32, {batch})};
        DeviceBuffer d_query(std::size_t(batch) * width * 512 * 4);
        Tensor query(d_query.p, DType::FP32, {128, 4, width, batch});
        const auto cache = index_cache();
        const std::size_t pool_values = std::size_t(128) * 16 * physical_pages;
        const auto pools_before       = from_device<std::uint16_t>(d_pooled.p, pool_values);
        ops::qwen4_qsa_index_prepare(Tensor(d_iq.p, DType::BF16, {128, 4, width, batch}),
                                     Tensor(d_ik.p, DType::BF16, {128, width, batch}), norms(),
                                     rows, cache, query, stream);
        if (batch == 1 && all_live && width >= 16) {
            // The suffix can start inside a pool. Its queries retain the original
            // ranks and the same call must still produce every completed pool.
            const int begin = width - 3;
            DeviceBuffer scratch(std::size_t(width) * 512 * sizeof(float));
            scratch.fill(0x55);
            Tensor suffix(scratch.p, DType::FP32, {128, 4, width, 1});
            cuda_synchronize(stream);
            auto expected = from_device<std::uint32_t>(query.data, std::size_t(width) * 512);
            std::fill_n(expected.begin(), std::size_t(begin) * 512, 0x55555555U);
            const auto full_pools = from_device<std::uint16_t>(d_pooled.p, pool_values);
            auto reset            = to_device(pools_before);
            auto copy             = cache;
            copy.pooled.data      = reset.p;
            ops::qwen4_qsa_index_prepare(Tensor(d_iq.p, DType::BF16, {128, 4, width, 1}),
                                         Tensor(d_ik.p, DType::BF16, {128, width, 1}), norms(),
                                         rows, copy, suffix, stream, nullptr, begin);
            cuda_synchronize(stream);
            check(from_device<std::uint32_t>(scratch.p, expected.size()) == expected,
                  label + ": partial query writes");
            check(from_device<std::uint16_t>(reset.p, pool_values) == full_pools,
                  label + ": every pool across a dense cut");
        }
        DeviceArena selected(ops::qwen4_qsa_selection_bytes(max_keys, width, batch) + (1 << 20));
        const auto masked_bytes = [&](int rows_planned) {
            return ops::qwen4_qsa_masked_attention_workspace_bytes(
                c.storage, {1, std::uint32_t(max_keys)}, rows_planned, batch, c.heads, execution);
        };
        DeviceArena arena(c.planned > 0
                              ? std::max<std::size_t>(masked_bytes(c.planned), 256)
                              : ops::qwen4_qsa_sparse_attention_workspace_bytes(
                                    c.storage, max_keys, width, batch, c.heads, execution) +
                                    masked_bytes(width) + (1 << 20));
        if (c.planned > 0) {
            check(masked_bytes(width) > arena.capacity(), label + ": wants more than was planned");
        }
        const auto selection = ops::qwen4_qsa_allocate_selection(selected, max_keys, width, batch);
        ops::qwen4_qsa_index_select(query, rows, cache, selection, stream);
        DeviceBuffer d_out_sparse(q.size() * 2), d_out_masked(q.size() * 2);
        d_out_sparse.fill(0x55);
        d_out_masked.fill(0x55);
        const Tensor qt(d_q.p, DType::BF16, {kD, c.heads, width, batch});
        const Tensor kt(d_k.p, DType::BF16, {kD, kHkv, width, batch});
        const Tensor vt(d_v.p, DType::BF16, {kD, kHkv, width, batch});
        const Tensor gt(d_g.p, DType::BF16, {kD, c.heads, width, batch});
        Tensor out_sparse(d_out_sparse.p, DType::BF16, {kD, c.heads, width, batch});
        Tensor out_masked(d_out_masked.p, DType::BF16, {kD, c.heads, width, batch});
        const bool run_sparse = width <= ops::kQwen4QsaMaxSparseRows;
        const bool run_masked = true;
        if (run_sparse)
            ops::qwen4_qsa_sparse_attention(qt, kt, vt, rows, selection, kv_view(), arena,
                                            out_sparse, execution, c.gate ? &gt : nullptr);
        if (run_masked)
            ops::qwen4_qsa_masked_attention(qt, kt, vt, rows, selection, kv_view(),
                                            {1, std::uint32_t(max_keys)}, arena, out_masked,
                                            execution, c.gate ? &gt : nullptr);
        cuda_synchronize(stream);
        if (c.storage == KvCacheStorage::BFloat16 && c.heads == kHq) {
            // Its BF16 kernels, whose cut may follow the scratch, never serve an exact call.
            const ops::ScopedInvariantRoutes routes(true);
            bool refused = false;
            try {
                ops::qwen4_qsa_masked_attention(qt, kt, vt, rows, selection, kv_view(),
                                                {1, std::uint32_t(max_keys)}, arena, out_masked,
                                                execution, nullptr);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, label + ": an exact call over BF16 keys");
        }

        // Device state back.
        const auto e = [&] {
            const int pools = max_keys / 4, blocks = pools + 1;
            return std::array<int, 3>{pools, blocks, (blocks + 31) / 32};
        }();
        const int pools = e[0], words = e[2];
        auto h_query = from_device<float>(d_query.p, std::size_t(batch) * width * 512);
        auto h_pooled = from_device<std::uint16_t>(d_pooled.p, pool_values);
        // Keys without queries (a prompt's columns no attention asks for) leave the same pools.
        CUDA_CHECK(cudaMemcpyAsync(d_pooled.p, pools_before.data(), 2 * pool_values,
                                   cudaMemcpyHostToDevice, stream));
        Tensor no_query;
        ops::qwen4_qsa_index_prepare(Tensor{}, Tensor(d_ik.p, DType::BF16, {128, width, batch}),
                                     norms(), rows, cache, no_query, stream);
        cuda_synchronize(stream);
        check(from_device<std::uint16_t>(d_pooled.p, pool_values) == h_pooled,
              label + ": the pools of a call without queries");
        if (selection.scores.ne[1] < width) {
            check(false, label + ": FP64 comparison needs the scores of every row in one tile");
            return;
        }
        auto h_scores                = from_device<float>(selection.scores.data,
                                                          std::size_t(std::max(pools, 1)) * width * batch);
        auto h_bits                  = from_device<std::uint32_t>(selection.row_blocks.data,
                                                                  std::size_t(words) * width * batch);
        // The same rows scored and selected in tiles of 3 (#1577: a tile's scores at a time) take
        // the same blocks, bit for bit.
        if (width > 1) {
            constexpr std::int32_t kTiledRows = 3;
            DeviceArena tiled_arena(
                ops::qwen4_qsa_selection_bytes(max_keys, width, batch, kTiledRows) + (1 << 20));
            const auto tiled =
                ops::qwen4_qsa_allocate_selection(tiled_arena, max_keys, width, batch, kTiledRows);
            ops::qwen4_qsa_index_select(query, rows, cache, tiled, stream);
            cuda_synchronize(stream);
            const auto tiled_bits = from_device<std::uint32_t>(tiled.row_blocks.data,
                                                               std::size_t(words) * width * batch);
            check(tiled_bits == h_bits, label + ": the selection in tiles of 3 rows");
        }
        const std::size_t vectors    = std::size_t(kPage) * kHkv * physical_pages;
        const std::size_t code_bytes = c.storage == KvCacheStorage::BFloat16 ? 2 : 1;
        auto h_k = from_device<std::uint8_t>(d_kpages.p, vectors * kD * code_bytes);
        auto h_v = from_device<std::uint8_t>(d_vpages.p, vectors * kD * code_bytes);
        std::vector<std::uint8_t> h_ks, h_vs;
        if (d_kscale.p) {
            h_ks = from_device<std::uint8_t>(d_kscale.p, d_kscale.bytes);
            h_vs = from_device<std::uint8_t>(d_vscale.p, d_vscale.bytes);
        }

        std::vector<double> query_got, query_ref, pool_got, pool_ref, score_got, score_ref;
        std::vector<double> sparse_got, masked_got, att_ref;
        int near_tie_swaps = 0, selections = 0;
        for (int b = 0; b < batch; ++b) {
            const int L = first[b], V = valid[b];
            const int* tb = table.data() + b * logical_pages;
            // Check the append independently of the attention reference, which decodes
            // the device cache and would otherwise agree with a missed write.
            if (c.storage == KvCacheStorage::BFloat16) {
                bool written = true;
                for (int i = 0; i < V; ++i)
                    for (int head = 0; head < kHkv; ++head)
                        for (int d = 0; d < kD; ++d) {
                            const int rank = L + i;
                            const auto src = (std::size_t(rank) * kHkv + head) * kD + d;
                            written &= cache_value(h_k, h_ks, b, rank, head, d) == seqs[b].k[src];
                            written &= std::abs(value_value(h_v, h_vs, b, rank, head, d) -
                                                seqs[b].v[src]) <= 0x1p-25;
                        }
                check(written, label + ": BF16 cache append of sequence " + std::to_string(b));
            }
            // Pooled keys of every complete pool of the live prefix.
            const int n_pools = (L + V) / 4;
            std::vector<std::vector<double>> kernel_pool(n_pools), oracle_pools(n_pools);
            for (int j = 0; j < n_pools; ++j) {
                oracle_pools[j] = oracle_pool(b, j);
                const auto& ref = oracle_pools[j];
                kernel_pool[j].resize(128);
                const std::size_t row = (std::size_t(tb[j / 16]) * 16 + j % 16) * 128;
                for (int d = 0; d < 128; ++d) {
                    kernel_pool[j][d] = bf16_to_f32(h_pooled[row + d]);
                    pool_got.push_back(kernel_pool[j][d]);
                    pool_ref.push_back(ref[d]);
                }
            }
            for (int i = 0; i < width; ++i) {
                const std::size_t col = std::size_t(b) * width + i;
                if (i >= V) {
                    for (int w = 0; w < words; ++w)
                        check(h_bits[col * words + w] == 0, label + ": inert row bits");
                    continue;
                }
                if (!referenced(i, V)) continue;
                const int rank = L + i;
                int p3[3];
                for (int a = 0; a < axes; ++a) p3[a] = rope_pos(rank, a);
                const auto qref = oq::index_query(index_q.data() + col * 512, q_norm.data(), kEps,
                                                  p3, axes, kTheta);
                for (int e2 = 0; e2 < 512; ++e2) {
                    query_got.push_back(h_query[col * 512 + e2]);
                    query_ref.push_back(qref[e2]);
                }
                const int nv = oq::visible_pools(rank);
                // Scores against the kernel's own pooled keys and, from sm_80 on, its query in BF16
                // (the sums alone).
                auto kernel_query = qref;
#if NINFERNO_BUILD_ARCH >= 80
                for (int e2 = 0; e2 < 512; ++e2)
                    kernel_query[e2] = bf16_to_f32(f32_to_bf16(h_query[col * 512 + e2]));
#endif
                std::vector<float> kscores(nv);
                std::vector<double> oscores(nv);
                for (int j = 0; j < nv; ++j) {
                    oscores[j] = oq::score(qref, oracle_pools[j].data());
                    if (nv > oq::kTopPools) {
                        kscores[j] = h_scores[col * std::max(pools, 1) + j];
                        score_got.push_back(kscores[j]);
                        score_ref.push_back(oq::score(kernel_query, kernel_pool[j].data()));
                    }
                }
                // Exact selection by the tie rule on the kernel's scores.
                const auto sel_k =
                    nv > oq::kTopPools ? oq::select_pools(kscores) : oq::select_pools(oscores);
                const auto blocks_k = oq::attended_blocks(rank, sel_k);
                std::set<int> expect(blocks_k.begin(), blocks_k.end()), got;
                for (int w = 0; w < words; ++w)
                    for (int bit = 0; bit < 32; ++bit)
                        if ((h_bits[col * words + w] >> bit) & 1U) got.insert(w * 32 + bit);
                check(got == expect, label + ": selection of row " + std::to_string(i) + " seq " +
                                         std::to_string(b) + " differs from the tie rule");
                // Against the FP64 selection: differences only between near-equal scores.
                const auto sel_o = oq::select_pools(oscores);
                if (nv > oq::kTopPools) {
                    ++selections;
                    const double t = oq::threshold_score(oscores);
                    // BF16 rounds a key and its query by 2^-9 each, so a score is up to 1/256 off,
                    // and a swap has that twice: its pool's and the threshold's.
                    const double near = std::max(2e-2, t / 128);
                    std::set<int> so(sel_o.begin(), sel_o.end()), sk(sel_k.begin(), sel_k.end());
                    for (int j : so)
                        if (!sk.count(j)) {
                            ++near_tie_swaps;
                            check(std::abs(oscores[j] - t) <= near,
                                  label + ": oracle pool dropped far from the threshold");
                        }
                    for (int j : sk)
                        if (!so.count(j))
                            check(std::abs(oscores[j] - t) <= near,
                                  label + ": pool taken far from the threshold");
                }
                // FP64 attention over J(r) of the kernel's selection.
                const auto keys = oq::visible_keys(rank, std::vector<int>(got.begin(), got.end()));
                const bool rotate = c.storage != KvCacheStorage::BFloat16;
                std::vector<double> kdec(std::size_t(kHkv) * keys.size() * kD), vdec(kdec.size());
                for (int kvh = 0; kvh < kHkv; ++kvh)
                    for (std::size_t x = 0; x < keys.size(); ++x)
                        for (int d = 0; d < kD; ++d) {
                            const std::size_t at = (kvh * keys.size() + x) * kD + d;
                            kdec[at]             = cache_value(h_k, h_ks, b, int(keys[x]), kvh, d);
                            vdec[at]             = value_value(h_v, h_vs, b, int(keys[x]), kvh, d);
                        }
                for (int h = 0; h < c.heads; ++h) {
                    const int kvh = h / (c.heads / kHkv);
                    std::array<double, kD> qr{};
                    for (int d = 0; d < kD; ++d) qr[d] = q[(col * c.heads + h) * kD + d];
                    if (rotate) hadamard(qr);
                    std::vector<double> sc(keys.size());
                    double mx = -INFINITY;
                    for (std::size_t x = 0; x < keys.size(); ++x) {
                        double dot = 0;
                        for (int d = 0; d < kD; ++d)
                            dot += qr[d] * kdec[(kvh * keys.size() + x) * kD + d];
                        sc[x] = dot * 0.0625;
                        mx    = std::max(mx, sc[x]);
                    }
                    double den = 0;
                    for (double& s : sc) den += (s = std::exp(s - mx));
                    std::vector<double> o(kD, 0.0);
                    for (std::size_t x = 0; x < keys.size(); ++x)
                        for (int d = 0; d < kD; ++d)
                            o[d] += sc[x] / den * vdec[(kvh * keys.size() + x) * kD + d];
                    for (int d = 0; d < kD; ++d) {
                        double y = o[d];
                        if (c.gate)
                            y /= 1.0 + std::exp(-double(gate[(col * c.heads + h) * kD + d]));
                        att_ref.push_back(y);
                    }
                }
            }
        }
        // Outputs of live rows (in the order att_ref was built), zeros of inert rows.
        auto h_sparse = from_device<std::uint16_t>(d_out_sparse.p, q.size());
        auto h_masked = from_device<std::uint16_t>(d_out_masked.p, q.size());
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < width; ++i) {
                if (i < valid[b] && !referenced(i, valid[b])) continue;
                const std::size_t base = (std::size_t(b) * width + i) * c.heads * kD;
                for (int e2 = 0; e2 < c.heads * kD; ++e2) {
                    if (i < valid[b]) {
                        sparse_got.push_back(bf16_to_f32(h_sparse[base + e2]));
                        masked_got.push_back(bf16_to_f32(h_masked[base + e2]));
                    } else {
                        if (run_sparse)
                            check(h_sparse[base + e2] == 0, label + ": sparse inert row not zero");
                        if (run_masked)
                            check(h_masked[base + e2] == 0, label + ": masked inert row not zero");
                    }
                }
            }
        errors += verify_pointwise(label + " query", query_got, query_ref, {1.0e-4, 1.0e-4});
        if (!pool_got.empty())
            errors +=
                verify_pointwise(label + " pooled keys", pool_got, pool_ref, {1.0e-3, 8.0e-3});
        if (!score_got.empty())
            errors += verify_pointwise(label + " scores", score_got, score_ref, {1.0e-4, 1.0e-4});
        const auto criterion = c.storage == KvCacheStorage::BFloat16        ? kBf16Criterion
                               : c.storage == KvCacheStorage::Fp8E4M3Row256 ? kFp8Criterion
                                                                            : kInt8Criterion;
        if (run_sparse)
            errors += verify_reduction(label + " sparse attention", sparse_got, att_ref, criterion);
        if (run_masked)
            errors += verify_reduction(label + " masked attention", masked_got, att_ref, criterion);
        if (selections)
            std::cout << label << ": " << selections << " selecting rows, " << near_tie_swaps
                      << " near-tie swaps against FP64\n";

        // Commit a random prefix of each sequence's live rows; check the tail.
        std::vector<int> committed(batch);
        for (int b = 0; b < batch; ++b)
            committed[b] = std::uniform_int_distribution<int>(0, valid[b])(rng);
        auto d_committed = to_device_i32(committed);
        const Tensor ik(d_ik.p, DType::BF16, {128, width, batch});
        ops::qwen4_qsa_commit({&ik, 1}, {&cache, 1}, rows,
                              Tensor(d_committed.p, DType::I32, {batch}), stream);
        cuda_synchronize(stream);
        for (int b = 0; b < batch; ++b) {
            seqs[b].committed = first[b] + committed[b];
            check_tail(b, label);
        }
    }
};

// Complete the first pool from one, two or three retained keys. A fourth, inactive
// request must neither write the poisoned cache nor leave a nonzero query.
int check_prepare_tails(cudaStream_t stream, int width = 3) {
    constexpr int batch = 4, axes = 3;
    Case c;
    c.width    = width;
    c.axes     = axes;
    c.contexts = {4, 4, 4, 4};
    c.seed     = 4445;
    Fixture f(c);
    std::vector<int> valid{width, width - 1, width - 2, 0}, pos(batch * width),
        rope(batch * width * axes);
    std::vector<float> in(batch * width * 128);
    for (int b = 0; b < batch; ++b) {
        const int first = b == 3 ? 1 : b + 1;
        f.generate(b, 0, first + width);
        f.build_history(b, first, stream);
        for (int i = 0; i < width; ++i) {
            const int col = b * width + i;
            pos[col]      = first + i;
            for (int a = 0; a < axes; ++a) rope[a * batch * width + col] = f.rope_pos(first + i, a);
            std::copy_n(f.seqs[b].raw_k.data() + (first + i) * 128, 128, in.data() + col * 128);
        }
    }
    const auto iq = bf16_random(batch * width * 512, f.rng, -1.0F, 1.0F);
    const auto dq = upload_bf16(iq.data(), iq.size()), dk = upload_bf16(in.data(), in.size());
    const auto dp = to_device_i32(pos), dr = to_device_i32(rope), dv = to_device_i32(valid);
    const ops::Qwen4QsaRows rows{
        Tensor(dp.p, DType::I32, {width, batch}), Tensor(dr.p, DType::I32, {width, batch, axes}),
        Tensor(dv.p, DType::I32, {batch}), Tensor(f.d_table_rows.p, DType::I32, {batch})};
    DeviceBuffer output(iq.size() * sizeof(float));
    Tensor query(output.p, DType::FP32, {128, 4, width, batch});
    ops::qwen4_qsa_index_prepare(Tensor(dq.p, DType::BF16, {128, 4, width, batch}),
                                 Tensor(dk.p, DType::BF16, {128, width, batch}), f.norms(), rows,
                                 f.index_cache(), query, stream);
    cuda_synchronize(stream);
    const auto q     = from_device<float>(output.p, iq.size());
    const auto pools = from_device<std::uint16_t>(f.d_pooled.p, f.d_pooled.bytes / 2);
    // Pool-only preparation uses a single warp. Clear the output so
    // a skipped tail or a write to the padded batch row is observable.
    CUDA_CHECK(cudaMemsetAsync(f.d_pooled.p, 0x7f, f.d_pooled.bytes, stream));
    Tensor no_query;
    ops::qwen4_qsa_index_prepare(Tensor{}, Tensor(dk.p, DType::BF16, {128, width, batch}),
                                 f.norms(), rows, f.index_cache(), no_query, stream);
    cuda_synchronize(stream);
    const auto only = from_device<std::uint16_t>(f.d_pooled.p, f.d_pooled.bytes / 2);
    if (pools != only) {
        std::fprintf(stderr, "prepare tail: pool-only output differs\n");
        return 1;
    }
    // The mask-producing path has no query or query scratch. Use the
    // widest admissible visibility envelope to check trailing zeroes.
    constexpr int words = 17;
    DeviceBuffer scores(512 * batch * 4), bits(std::size_t(words) * width * batch * 4);
    const ops::Qwen4QsaSelection sel{Tensor(scores.p, DType::FP32, {512, 1, batch}),
                                     Tensor(bits.p, DType::I32, {words, width, batch}), 2051};
    CUDA_CHECK(cudaMemsetAsync(f.d_pooled.p, 0x7f, f.d_pooled.bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(bits.p, 0x55, bits.bytes, stream));
    ops::qwen4_qsa_index_prepare(Tensor{}, Tensor(dk.p, DType::BF16, {128, width, batch}),
                                 f.norms(), rows, f.index_cache(), no_query, stream, &sel);
    cuda_synchronize(stream);
    if (pools != from_device<std::uint16_t>(f.d_pooled.p, pools.size())) return 1;
    const auto mask = from_device<std::uint32_t>(bits.p, bits.bytes / 4);
    for (int col = 0; col < width * batch; ++col) {
        const int count = col % width < valid[col / width] ? pos[col] / 4 + 1 : 0;
        for (int i = 0; i < words * 32; ++i) {
            if (((mask[col * words + i / 32] >> (i % 32)) & 1u) != unsigned(i < count)) return 1;
        }
    }
    std::vector<double> expected(q.size(), 0.0);
    int errors = 0;
    for (int b = 0; b < batch; ++b) {
        const int offset = f.table[b * f.logical_pages] * 16 * 128;
        if (valid[b]) {
            std::vector<double> got(128);
            for (int d = 0; d < 128; ++d) got[d] = bf16_to_f32(pools[offset + d]);
            errors += verify_pointwise("prepare tail", got, f.oracle_pool(b, 0), {1.0e-3, 8.0e-3});
        } else {
            for (int d = 0; d < 128; ++d) errors += pools[offset + d] != 0x7f7f;
        }
        for (int i = 0; i < valid[b]; ++i) {
            const int col = b * width + i;
            int p[axes];
            for (int a = 0; a < axes; ++a) p[a] = rope[a * batch * width + col];
            const auto ref =
                oq::index_query(iq.data() + col * 512, f.q_norm.data(), kEps, p, axes, kTheta);
            std::copy_n(ref.begin(), 512, expected.begin() + col * 512);
        }
    }
    return errors + verify_pointwise("prepare query", std::vector<double>(q.begin(), q.end()),
                                     expected, {1.0e-4, 1.0e-4});
}

int check_joint_pools(cudaStream_t stream) {
    Case c;
    c.width    = 73;
    c.axes     = 1;
    c.contexts = {1, 2, 3, 4};
    c.seed     = 9401;
    Fixture f(c);
    const int widths[] = {73, 31, 14, 1};
    std::vector<int> positions;
    std::vector<float> input;
    for (int i = 0; i < 4; i++) {
        const int start = i + 1;
        f.generate(i, 0, start + widths[i]);
        f.build_history(i, start, stream);
        for (int t = 0; t < widths[i]; t++) {
            positions.push_back(start + t);
            auto it = f.seqs[i].raw_k.begin() + (start + t) * 128;
            input.insert(input.end(), it, it + 128);
        }
    }
    const auto dk = upload_bf16(input.data(), input.size()), pos = to_device_i32(positions);
    const int tokens = static_cast<int>(positions.size());
    Tensor k(dk.p, DType::BF16, {128, tokens}), p(pos.p, DType::I32, {tokens}),
        idx(f.d_table_rows.p, DType::I32, {4});
    ops::Qwen4QsaRows prompts[4]{};
    const auto clear = [&]() {
        CUDA_CHECK(cudaMemsetAsync(f.d_pooled.p, 0x7f, f.d_pooled.bytes, stream));
    };
    clear();
    int off = 0;
    for (int i = 0; i < 4; i++) {
        const auto row = p.slice(0, off, widths[i]);
        prompts[i]     = {row, row, {}, idx.slice(0, i, 1)};
        Tensor query;
        ops::qwen4_qsa_index_prepare(Tensor{}, k.slice(1, off, widths[i]), f.norms(), prompts[i],
                                     f.index_cache(), query, stream);
        off += widths[i];
    }
    cuda_synchronize(stream);
    const auto ref = from_device<std::uint16_t>(f.d_pooled.p, f.d_pooled.bytes / 2);
    clear();
    ops::qwen4_qsa_joint_pools(k, f.norms(), prompts, f.index_cache(), stream);
    cuda_synchronize(stream);
    return ref != from_device<std::uint16_t>(f.d_pooled.p, f.d_pooled.bytes / 2);
}

// Four full pool warps per CTA plus a trailing pool. The ordinary
// joint path must agree with the masked path when all rows are live.
int check_prepare_wide(cudaStream_t stream) {
    constexpr int width = 3079;
    Case c;
    c.width    = width;
    c.axes     = 1;
    c.contexts = {0};
    c.seed     = 41142;
    Fixture f(c);
    auto k  = bf16_random(width * 128, f.rng, -1.0F, 1.0F);
    auto q  = bf16_random(width * 512, f.rng, -1.0F, 1.0F);
    auto dk = upload_bf16(k.data(), k.size()), dq = upload_bf16(q.data(), q.size());
    std::vector<int> pos(width);
    std::iota(pos.begin(), pos.end(), 0);
    auto dp = to_device_i32(pos), dv = to_device_i32({width});
    DeviceBuffer output(q.size() * sizeof(float));
    const auto prepare = [&](Tensor valid) {
        output.fill(0x55);
        f.d_pooled.fill(0x7f);
        ops::Qwen4QsaRows rows{Tensor(dp.p, DType::I32, {width, 1}),
                               Tensor(dp.p, DType::I32, {width, 1, 1}), valid,
                               Tensor(f.d_table_rows.p, DType::I32, {1})};
        Tensor query(output.p, DType::FP32, {128, 4, width, 1});
        ops::qwen4_qsa_index_prepare(Tensor(dq.p, DType::BF16, {128, 4, width, 1}),
                                     Tensor(dk.p, DType::BF16, {128, width, 1}), f.norms(), rows,
                                     f.index_cache(), query, stream);
        cuda_synchronize(stream);
        return std::pair{from_device<std::uint32_t>(output.p, q.size()),
                         from_device<std::uint16_t>(f.d_pooled.p, f.d_pooled.bytes / 2)};
    };
    const auto reference = prepare(Tensor(dv.p, DType::I32, {1}));
    if (prepare(Tensor{}) != reference) {
        std::fprintf(stderr, "wide QSA preparation disagrees with all-live metadata\n");
        return 1;
    }
    return 0;
}

// Several layers can commit together. One unaligned layer sends the whole call down
// the scalar path. Both layouts must keep the previous members of a partial pool.
int check_commit_layers(cudaStream_t stream, ops::Qwen4QsaCount count) {
    constexpr int width = 4, batch = 4;
    Case c;
    c.width    = width;
    c.contexts = {4, 4, 4, 4};
    c.axes     = 3;
    Fixture a(c), b(c);
    std::vector<int> pos(width * batch), rope(3 * width * batch);
    for (int i = 0; i < width * batch; ++i) {
        pos[i] = i / width + i % width;
        for (int axis = 0; axis < 3; ++axis) rope[axis * width * batch + i] = 100 + 11 * axis + i;
    }
    const auto dp = to_device_i32(pos), dr = to_device_i32(rope);
    const int anchor = count == ops::Qwen4QsaCount::Drafts ? 1 : 0;
    const auto dc    = to_device_i32(std::vector<int>{4 - anchor, 2 - anchor, -anchor, 3 - anchor});
    const ops::Qwen4QsaRows rows{Tensor(dp.p, DType::I32, {width, batch}),
                                 Tensor(dr.p, DType::I32, {width, batch, 3}), Tensor{},
                                 Tensor(a.d_table_rows.p, DType::I32, {batch})};
    constexpr int size = 128 * width * batch;
    std::vector<std::uint16_t> data(2 * size + 1);
    std::iota(data.begin(), data.end(), std::uint16_t(1));
    auto d  = to_device(data);
    auto* p = static_cast<std::uint16_t*>(d.p);
    const ops::Qwen4QsaIndexCache caches[]{a.index_cache(), b.index_cache()};
    int errors = 0;
    for (int offset : {0, 1}) {
        const Tensor keys[]{Tensor(p, DType::BF16, {128, width, batch}),
                            Tensor(p + size + offset, DType::BF16, {128, width, batch})};
        for (auto* f : {&a, &b}) {
            f->d_tail.fill(0);
            f->d_tail_pos.fill(0);
        }
        ops::qwen4_qsa_commit(keys, caches, rows, Tensor(dc.p, DType::I32, {batch}), stream, count);
        cuda_synchronize(stream);
        for (auto* f : {&a, &b}) {
            const auto tail      = from_device<std::uint16_t>(f->d_tail.p, size);
            const auto positions = from_device<int>(f->d_tail_pos.p, batch * 3);
            // Accepted source row, or -1 for an untouched cache row.
            constexpr int src[] = {0, 1, 2, 3, -1, 4, 5, -1, -1, -1, -1, -1, 13, 14, -1, -1};
            const int start     = f == &a ? 0 : size + offset;
            for (int row = 0; row < 16; ++row)
                for (int i = 0; i < 128; ++i)
                    errors += tail[128 * row + i] !=
                              (src[row] < 0 ? 0 : data[start + 128 * src[row] + i]);
            for (int r = 0; r < batch; ++r)
                for (int axis = 0; axis < 3; ++axis) {
                    const int col = src[width * r];
                    errors +=
                        positions[r * 3 + axis] != (col < 0 ? 0 : rope[axis * width * batch + col]);
                }
        }
    }
    return errors;
}

int run_case(const Case& c, DeviceExecutionView execution) {
    if (c.sms > 0) { execution.multiprocessor_count = c.sms; }
    const ops::ScopedInvariantRoutes routes(c.exact);
    const auto start = std::chrono::steady_clock::now();
    Fixture f(c);
    std::vector<int> valid = c.valid.empty() ? std::vector<int>(f.batch, c.width) : c.valid;
    for (int b = 0; b < f.batch; ++b) {
        const int L = c.contexts[b] - valid[b];
        f.generate(b, 0, L);
        f.build_history(b, L, execution.stream);
    }
    f.rewrite_last(c.name + " after its history", execution.stream);
    f.round(1, valid, execution);
    f.rewrite_last(c.name + " between the rounds", execution.stream);
    f.round(2, valid, execution);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << c.name << (f.errors ? " FAILED" : " ok") << " (" << seconds << " s)\n";
    return f.errors;
}

// Under the invariant route profile (`exact`), and over INT8 keys without it, a row's bytes follow
// the row alone: `width` rows from rank L on in one call against the same rows in calls of other
// widths, each call through the whole chain (prepare, select, attention, commit) with the envelope
// of its own last row.
int run_width_case(int L, int width, int heads, KvCacheStorage storage, bool exact,
                   DeviceExecutionView execution) {
    const ops::ScopedInvariantRoutes routes(exact);
    const cudaStream_t stream = execution.stream;
    Case c;
    c.name = (exact ? "exact_widths_" : "widths_") +
             std::string(storage == KvCacheStorage::BFloat16        ? "bf16"
                         : storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8"
                                                                    : "int8") +
             "_ctx" + std::to_string(L) + "_H" + std::to_string(heads);
    c.width    = width;
    c.contexts = {L + width};
    c.storage  = storage;
    c.heads    = heads;
    c.seed     = 7;
    Fixture f(c);
    f.generate(0, 0, L + width);
    f.build_history(0, L, stream);
    const auto tail_keys = from_device<std::uint16_t>(f.d_tail.p, 128 * 4);
    const auto tail_pos  = from_device<std::int32_t>(f.d_tail_pos.p, 1);
    // The rows' indexer queries share a base, so that their selections overlap in part.
    std::mt19937 g(3);
    const auto base = bf16_random(512, g, -1.0F, 1.0F);
    std::vector<float> iq(std::size_t(width) * 512);
    std::normal_distribution<float> noise(0.0F, 0.3F);
    for (std::size_t e = 0; e < iq.size(); ++e) iq[e] = base[e % 512] + noise(g);
    const auto q    = bf16_random(std::size_t(width) * heads * kD, g, -1.0F, 1.0F);
    const auto gate = bf16_random(q.size(), g, -3.0F, 3.0F);
    const auto& s   = f.seqs[0];
    const auto d_iq = upload_bf16(iq.data(), iq.size()), d_q = upload_bf16(q.data(), q.size()),
               d_g  = upload_bf16(gate.data(), gate.size()),
               d_ik = upload_bf16(s.raw_k.data() + std::size_t(L) * 128, std::size_t(width) * 128),
               d_k  = upload_bf16(s.k.data() + std::size_t(L) * kHkv * kD,
                                  std::size_t(width) * kHkv * kD),
               d_v  = upload_bf16(s.v.data() + std::size_t(L) * kHkv * kD,
                                  std::size_t(width) * kHkv * kD);
    std::vector<int> pos(width);
    std::iota(pos.begin(), pos.end(), L);
    const auto d_pos = to_device_i32(pos);
    DeviceBuffer d_query(std::size_t(width) * 512 * 4), d_out(q.size() * 2);
    const auto at = [](const DeviceBuffer& buffer, std::size_t values) {
        return static_cast<void*>(static_cast<std::uint16_t*>(buffer.p) + values);
    };
    // The outputs of the rows in calls of these widths; the decode Op for the calls it takes.
    const auto run = [&](const std::vector<int>& widths, bool decode) {
        f.d_tail.copy_from_host(tail_keys.data(), tail_keys.size() * 2);
        f.d_tail_pos.copy_from_host(tail_pos.data(), 4);
        d_out.fill(0x55);
        int first = 0;
        for (const int w : widths) {
            const int keys = L + first + w;
            int* p         = static_cast<int*>(d_pos.p) + first;
            const ops::Qwen4QsaRows rows{Tensor(p, DType::I32, {w, 1}),
                                         Tensor(p, DType::I32, {w, 1, 1}), Tensor{},
                                         Tensor(f.d_table_rows.p, DType::I32, {1})};
            const auto cache = f.index_cache();
            Tensor query(d_query.p, DType::FP32, {128, 4, w, 1});
            const Tensor ik(at(d_ik, std::size_t(first) * 128), DType::BF16, {128, w, 1});
            ops::qwen4_qsa_index_prepare(
                Tensor(at(d_iq, std::size_t(first) * 512), DType::BF16, {128, 4, w, 1}), ik,
                f.norms(), rows, cache, query, stream);
            const ops::CausalAttentionExecutionEnvelope envelope{1, std::uint32_t(keys)};
            // Exact calls get the scratch planned for the widest one and no more, as a server's do:
            // their bytes do not follow it, for they never cut a row by what is left.
            const int planned = exact ? width : w;
            DeviceArena selected(ops::qwen4_qsa_selection_bytes(keys, w, 1) + 4096);
            DeviceArena arena(std::max(ops::qwen4_qsa_sparse_attention_workspace_bytes(
                                           storage, keys, planned, 1, heads, execution),
                                       ops::qwen4_qsa_masked_attention_workspace_bytes(
                                           storage, envelope, planned, 1, heads, execution)));
            const auto selection = ops::qwen4_qsa_allocate_selection(selected, keys, w, 1);
            ops::qwen4_qsa_index_select(query, rows, cache, selection, stream);
            const std::size_t q_at = std::size_t(first) * heads * kD,
                              k_at = std::size_t(first) * kHkv * kD;
            const Tensor qt(at(d_q, q_at), DType::BF16, {kD, heads, w, 1}),
                gt(at(d_g, q_at), DType::BF16, {kD, heads, w, 1}),
                kt(at(d_k, k_at), DType::BF16, {kD, kHkv, w, 1}),
                vt(at(d_v, k_at), DType::BF16, {kD, kHkv, w, 1});
            Tensor out(at(d_out, q_at), DType::BF16, {kD, heads, w, 1});
            if (decode && w <= ops::kQwen4QsaMaxSparseRows)
                ops::qwen4_qsa_sparse_attention(qt, kt, vt, rows, selection, f.kv_view(), arena,
                                                out, execution, &gt);
            else
                ops::qwen4_qsa_masked_attention(qt, kt, vt, rows, selection, f.kv_view(), envelope,
                                                arena, out, execution, &gt);
            std::vector<int> committed{w};
            const auto d_committed = to_device_i32(committed);
            ops::qwen4_qsa_commit({&ik, 1}, {&cache, 1}, rows,
                                  Tensor(d_committed.p, DType::I32, {1}), stream);
            cuda_synchronize(stream);
            first += w;
        }
        return from_device<std::uint16_t>(d_out.p, q.size());
    };
    const auto wide = run({width}, false);
    int errors      = 0;
    // Widths a decode step, a verify call, a prompt's end and its chunks have, then the prompt cut
    // in two.
    for (const auto& [widths, decode] :
         {std::pair{std::vector<int>{1, 6, 64, 1024, 3, 17, width - 1115}, false},
          {std::vector<int>{16, 1, 6, width - 23}, true},
          {std::vector<int>{width / 2, width - width / 2}, false}}) {
        const auto split  = run(widths, decode);
        std::size_t moved = 0;
        for (std::size_t i = 0; i < wide.size(); ++i) moved += wide[i] != split[i];
        if (moved == 0) continue;
        ++errors;
        std::cerr << c.name << ": " << moved << " of " << wide.size()
                  << " output values follow the widths of the calls"
                  << (decode ? " (decode Op)" : "") << '\n';
    }
    std::cout << c.name << (errors ? " FAILED" : " ok") << '\n';
    return errors;
}

// Per-layer times of the QSA stages and of the dense attention at one context (B = 1, W rows).
// The rows' indexer queries share a base plus 10 % noise, so their selections overlap as
// consecutive tokens' do.
struct BenchTimes {
    float prepare = 0, select = 0, sparse = 0, chain = 0, masked = 0, dense = 0;
};

BenchTimes bench_case(int context, int width, KvCacheStorage storage, DeviceExecutionView execution,
                      float spread = 0.1F, int heads = kHq, bool mask_only = false) {
    Case c;
    c.name     = "bench";
    c.width    = width;
    c.contexts = {context};
    c.storage  = storage;
    c.seed     = 7;
    Fixture f(c);
    const int L = context - width;
    f.generate(0, 0, context);
    f.build_history(0, L, execution.stream);
    std::mt19937 g(3);
    auto base = bf16_random(512, g, -1.0F, 1.0F);
    std::vector<float> iq(std::size_t(width) * 512), ik(std::size_t(width) * 128);
    std::normal_distribution<float> noise(0.0F, spread);
    for (int i = 0; i < width; ++i)
        for (int e = 0; e < 512; ++e) iq[std::size_t(i) * 512 + e] = base[e] + noise(g);
    std::copy_n(f.seqs[0].raw_k.begin() + std::size_t(L) * 128, std::size_t(width) * 128,
                ik.begin());
    auto q = bf16_random(std::size_t(width) * heads * kD, g, -1.0F, 1.0F);
    std::vector<float> k(f.seqs[0].k.begin() + std::size_t(L) * kHkv * kD, f.seqs[0].k.end());
    std::vector<float> v(f.seqs[0].v.begin() + std::size_t(L) * kHkv * kD, f.seqs[0].v.end());
    auto d_iq = upload_bf16(iq.data(), iq.size()), d_ik = upload_bf16(ik.data(), ik.size());
    auto d_q = upload_bf16(q.data(), q.size()), d_k = upload_bf16(k.data(), k.size()),
         d_v = upload_bf16(v.data(), v.size());
    std::vector<int> pos(width), row0{0};
    std::iota(pos.begin(), pos.end(), L);
    auto d_pos = to_device_i32(pos), d_row = to_device_i32(row0);
    ops::Qwen4QsaRows rows{Tensor(d_pos.p, DType::I32, {width, 1}),
                           Tensor(d_pos.p, DType::I32, {width, 1, 1}), Tensor{},
                           Tensor(d_row.p, DType::I32, {1})};
    DeviceBuffer d_query(std::size_t(width) * 512 * 4), d_out(q.size() * 2);
    Tensor query(d_query.p, DType::FP32, {128, 4, width, 1});
    Tensor out(d_out.p, DType::BF16, {kD, heads, width, 1});
    const Tensor qt(d_q.p, DType::BF16, {kD, heads, width, 1});
    const Tensor kt(d_k.p, DType::BF16, {kD, kHkv, width, 1});
    const Tensor vt(d_v.p, DType::BF16, {kD, kHkv, width, 1});
    const auto cache = f.index_cache();
    const ops::CausalAttentionExecutionEnvelope env{1, std::uint32_t(context)};
    const bool has_dense = heads == kHq; // no dense kernel of 24 heads over 2
    DeviceArena arena(
        ops::qwen4_qsa_selection_bytes(context, width, 1) +
        ops::qwen4_qsa_sparse_attention_workspace_bytes(storage, context, width, 1, heads,
                                                        execution) +
        ops::qwen4_qsa_masked_attention_workspace_bytes(storage, env, width, 1, heads, execution) +
        (has_dense ? ops::causal_softmax_attention_workspace_capacity_bytes(
                         {256, 16, 2}, storage, env, 1, width, width, execution)
                   : 0) +
        (1 << 20));
    const auto sel = ops::qwen4_qsa_allocate_selection(arena, context, width, 1);
    // Each call starts with a cold L2 (a decode step streams the other layers' weights between two
    // attention layers): 128 MB written before every timed call.
    DeviceBuffer flush(std::size_t(128) << 20);
    const auto time = [&](auto&& fn, bool select_only = false) {
        for (int i = 0; i < 3; ++i) fn();
        // Timed as a CUDA Graph, as the engine runs a round.
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cuda_check(cudaStreamBeginCapture(execution.stream, cudaStreamCaptureModeRelaxed),
                   "capture");
        fn();
        cuda_check(cudaStreamEndCapture(execution.stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        if (select_only) {
            // A single tile is a score kernel followed by selection. Warm-up left exactly
            // these scores in the buffer. With multiple tiles they'd overwrite one another.
            std::size_t nodes = 0, roots = 1;
            cudaGraphNode_t score{};
            cuda_check(cudaGraphGetNodes(graph, nullptr, &nodes), "index nodes");
            cuda_check(cudaGraphGetRootNodes(graph, &score, &roots), "index root");
            if (nodes != 2 || roots != 1) throw std::logic_error("expected score then selection");
            cuda_check(cudaGraphNodeSetEnabled(exec, score, 0), "disable score");
        }
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        constexpr int kIters = 40;
        float total          = 0;
        for (int i = 0; i < kIters; ++i) {
            cudaMemsetAsync(flush.p, i & 0xff, flush.bytes, execution.stream);
            cudaEventRecord(a, execution.stream);
            cudaGraphLaunch(exec, execution.stream);
            cudaEventRecord(b, execution.stream);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            total += ms;
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return total * 1000.0F / kIters;
    };
    const auto prepare = [&] {
        ops::qwen4_qsa_index_prepare(Tensor(d_iq.p, DType::BF16, {128, 4, width, 1}),
                                     Tensor(d_ik.p, DType::BF16, {128, width, 1}), f.norms(), rows,
                                     cache, query, execution.stream);
    };
    if (mask_only) prepare();
    const float t_prepare = mask_only ? 0.0F : time(prepare);
    const auto select     = [&] {
        ops::qwen4_qsa_index_select(query, rows, cache, sel, execution.stream);
    };
    const float t_select = time(select);
    if (mask_only && sel.scores.ne[1] == width) {
        std::printf("selector only %.2f us\n", time(select, true));
    }
    const bool sparse    = !mask_only && width <= ops::kQwen4QsaMaxSparseRows;
    const float t_sparse = !sparse ? 0.0F : time([&] {
        ops::qwen4_qsa_sparse_attention(qt, kt, vt, rows, sel, f.kv_view(), arena, out, execution);
    });
    // The decode chain as one graph, as a round runs it.
    const float t_chain  = !sparse ? 0.0F : time([&] {
        ops::qwen4_qsa_index_prepare(Tensor(d_iq.p, DType::BF16, {128, 4, width, 1}),
                                      Tensor(d_ik.p, DType::BF16, {128, width, 1}), f.norms(), rows,
                                      cache, query, execution.stream);
        ops::qwen4_qsa_index_select(query, rows, cache, sel, execution.stream);
        ops::qwen4_qsa_sparse_attention(qt, kt, vt, rows, sel, f.kv_view(), arena, out, execution);
    });
    const float t_masked = time([&] {
        ops::qwen4_qsa_masked_attention(qt, kt, vt, rows, sel, f.kv_view(), env, arena, out,
                                        execution);
    });
    const float t_dense  = mask_only || !has_dense ? 0.0F : time([&] {
        ops::causal_softmax_attention(qt, kt, vt, rows.positions, Tensor{}, rows.table_rows,
                                       {256, 16, 2}, 0.0625F, f.kv_view(), env, arena, out,
                                       execution);
    });
    cuda_synchronize(execution.stream);
    const char* name = storage == KvCacheStorage::BFloat16        ? "bf16"
                       : storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8"
                                                                  : "int8";
    if (mask_only) {
        std::printf("bench %s ctx %6d T %2d H %d: select %6.1f us masked %6.1f us\n", name, context,
                    width, heads, t_select, t_masked);
        return {0, t_select, 0, 0, t_masked, 0};
    }
    std::printf("bench %s ctx %6d T %2d H %d: prepare %6.1f us select %6.1f us sparse %6.1f us "
                "masked %6.1f us | QSA chain %6.1f us | dense %6.1f us\n",
                name, context, width, heads, t_prepare, t_select, t_sparse, t_masked, t_chain,
                t_dense);
    std::fflush(stdout);
    return {t_prepare, t_select, t_sparse, t_chain, t_masked, t_dense};
}

// The score of a one-hot query against a key is proportional to the chosen coordinate.
// Use this to place the 512th score exactly, including ties across equality chunks.
// The three-row score buffer forces reuse with a nonzero row offset and a masked last row.
void selection_chunks(cudaStream_t stream, int stripe = 0) {
    // A broad score plane exercises the four-bank selector. The last
    // few rows fall back to the original kernel after the tile advance.
    const int width = stripe ? stripe + 5 : 11, tile = stripe ? stripe : 3, live = width - 1;
    std::vector<float> q(width * 512);
    for (int i = 0; i < width; ++i) q[i * 512 + std::min(i, 10)] = 1.0F;
    auto query = to_device_f32(q);
    auto valid = to_device_i32({live}), table_row = to_device_i32({0});
    DeviceBuffer tail(128 * 4 * sizeof(std::uint16_t)), tail_pos(sizeof(int));
    // Both sides of the register-tile and streaming capacity boundaries.
    for (int pools : {513, 514, 543, 544, 545, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193,
                      16384, 16385, 33337, 66067}) {
        if (stripe && pools != 2049 && pools != 4096) continue;
        const int max_keys = 4 * pools + 3;
        const int pages = (pools + 16) / 16, words = (pools + 32) / 32;
        std::vector<int> positions(width), table(pages), order(pools);
        std::iota(positions.begin(), positions.end(), max_keys - width);
        std::iota(table.begin(), table.end(), 0);
        std::vector<std::uint16_t> keys(std::size_t(pages) * 16 * 128);
        std::vector<std::uint32_t> expected(width * words);
        for (int i = 0; i < live; ++i) {
            const int end = positions[i] + 1, n = end / 4;
            const auto value = [&](int j) {
                if (i == 0) return 0;
                if (i <= 3) return int(j >= n - (510 + i));
                if (i == 4) return int(j >= 32768 - 178);
                if (i == 5) return int(j >= 65536 - 129);
                if (i == 6) return j % 3;
                // A one-hot query preserves this ordering across the four
                // heads. Resolve bins at several scales and with ties.
                if (i == 7) return (j * 3011 + 17) % 4096;
                // A short list of exactly 1,024 tied winners, then one
                // too many. Cross a 4,096-score sector boundary.
                if (pools >= 65536 && (i == 8 || i == 9))
                    return j >= 32768 - 512 && j < 32768 + 512 + i - 8 ? 2176 : 0;
                if (i == 8) return (j / 17) % 113;
                return (j * 5 + 13) % 32;
            };
            for (int j = 0; j < n; ++j) {
                const int v       = value(j);
                keys[j * 128 + std::min(i, 10)] = i >= 7   ? static_cast<std::uint16_t>(0x3800 + v)
                                                  : v == 0 ? 0
                                                  : v == 1 ? 0x3f80
                                                           : 0x4000;
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(
                order.begin(), order.begin() + std::min(n, 512), order.begin() + n,
                [&](int a, int b) { return value(a) == value(b) ? a < b : value(a) > value(b); });
            const auto take = [&](int j) { expected[i * words + j / 32] |= 1U << (j & 31); };
            for (int j = 0; j < std::min(n, 512); ++j) take(order[j]);
            if (end % 4 != 0) take(n);
        }
        auto pos = to_device_i32(positions), tables = to_device_i32(table),
             pooled = to_device(keys);
        DeviceBuffer scores(std::size_t(tile) * pools * 4), bits(expected.size() * 4);
        bits.fill(0x55);
        const Tensor ranks(pos.p, DType::I32, {width, 1});
        const ops::Qwen4QsaRows rows{ranks, ranks, Tensor(valid.p, DType::I32, {1}),
                                     Tensor(table_row.p, DType::I32, {1})};
        const ops::Qwen4QsaIndexCache cache{Tensor(pooled.p, DType::BF16, {128, 16, pages}),
                                            Tensor(tables.p, DType::I32, {pages, 1}),
                                            Tensor(tail.p, DType::BF16, {128, 4, 1}),
                                            Tensor(tail_pos.p, DType::I32, {1, 1})};
        const ops::Qwen4QsaSelection selection{Tensor(scores.p, DType::FP32, {pools, tile, 1}),
                                               Tensor(bits.p, DType::I32, {words, width, 1}),
                                               max_keys};
        ops::qwen4_qsa_index_select(Tensor(query.p, DType::FP32, {128, 4, width, 1}), rows, cache,
                                    selection, stream);
        cuda_check(cudaStreamSynchronize(stream), "selection chunks");
        if (from_device<std::uint32_t>(bits.p, expected.size()) != expected)
            throw std::runtime_error("incorrect QSA selection with " + std::to_string(pools) +
                                     " pools");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) return 0;
    int sms = 0;
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sm count");
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "stream");
    const DeviceExecutionView execution{stream, sms};
    const std::string only = argc > 1 ? argv[1] : "";
    if (only.empty() || only == "selection_chunks") {
        selection_chunks(stream);
        selection_chunks(stream, std::max(16, 6 * sms));
        if (!only.empty()) {
            std::cout << "PASS selection_chunks\n";
            cuda_check(cudaStreamDestroy(stream), "stream destroy");
            return 0;
        }
    }
    if (only == "--bench-prefill" && argc >= 5) {
        // A prompt of `total` tokens in chunks of `chunk` rows: per-layer attention time summed.
        const int total = std::atoi(argv[2]), chunk = std::atoi(argv[3]);
        const std::string st = argv[4];
        const float spread   = argc >= 6 ? std::strtof(argv[5], nullptr) : 1.0F;
        const auto storage   = st == "fp8"    ? KvCacheStorage::Fp8E4M3Row256
                               : st == "int8" ? KvCacheStorage::Int8Group64
                                              : KvCacheStorage::BFloat16;
        BenchTimes sum;
        for (int end = chunk; end <= total; end += chunk) {
            const auto t = bench_case(end, chunk, storage, execution, spread);
            sum.prepare += t.prepare;
            sum.select += t.select;
            sum.masked += t.masked;
            sum.dense += t.dense;
        }
        std::printf("prefill %s %d tokens in %d-row chunks, spread %.2f: prepare %.2f ms select "
                    "%.2f ms masked %.2f ms | QSA %.2f ms | dense %.2f ms (per layer)\n",
                    st.c_str(), total, chunk, spread, sum.prepare / 1e3, sum.select / 1e3,
                    sum.masked / 1e3, (sum.prepare + sum.select + sum.masked) / 1e3,
                    sum.dense / 1e3);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
        return 0;
    }
    // --bench CTX ROWS bf16|fp8|int8 [SPREAD [exact|fast [HEADS]]]
    // --bench-mask takes the same arguments and times only selection and masked attention.
    if ((only == "--bench" || only == "--bench-mask") && argc >= 5) {
        const std::string st = argv[4];
        const ops::ScopedInvariantRoutes routes(argc >= 7 && std::string(argv[6]) == "exact");
        bench_case(std::atoi(argv[2]), std::atoi(argv[3]),
                   st == "fp8"    ? KvCacheStorage::Fp8E4M3Row256
                   : st == "int8" ? KvCacheStorage::Int8Group64
                                  : KvCacheStorage::BFloat16,
                   execution, argc >= 6 ? std::strtof(argv[5], nullptr) : 0.1F,
                   argc >= 8 ? std::atoi(argv[7]) : kHq, only == "--bench-mask");
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
        return 0;
    }
    if (only == "--bench") {
        for (const auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256})
            for (const int context : {4096, 8192, 32768})
                for (const int width : {1, 8}) bench_case(context, width, storage, execution);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
        return 0;
    }

    // The selection's bytes (#1577, codex #1579): monotone in max_keys, and every call of fewer
    // keys than the plan's (a prefill chunk's envelope sees only its own) fits the plan's bytes:
    // its tile of scores and its bitmap.
    {
        int bound_failures = 0;
        for (const std::int32_t width : {1, 16, 512, 4096, 16384}) {
            std::size_t previous = 0;
            for (std::int32_t keys = 16; keys < 1100000; keys += 997) {
                const std::size_t planned = ops::qwen4_qsa_selection_bytes(keys, width, 1);
                const std::int32_t rows   = ops::qwen4_qsa_score_rows(keys, width, 1);
                const std::size_t pools   = std::max(keys / 4, 1);
                const std::size_t needed =
                    (pools * rows * 4 + 255) / 256 * 256 +
                    ((keys / 4 + 1 + 31) / 32 * std::size_t(width) * 4 + 255) / 256 * 256;
                if (planned < previous || needed > planned) ++bound_failures;
                previous = planned;
            }
        }
        if (bound_failures != 0) {
            std::cerr << "FAIL: the selection's bytes are not a monotone bound (" << bound_failures
                      << " cases)\n";
            return 1;
        }
        std::cout << "selection bytes: monotone in max_keys and a bound on every tile\n";
    }
#if NINFERNO_BUILD_ARCH >= 80
    // The row kernel's scratch: a narrower call, as a prompt's last chunk is, fits a wider one's.
    for (const int heads : {16, 24}) {
        std::size_t previous = 0;
        for (std::int32_t width = 1; width <= 4096; width += width < 300 ? 1 : 97) {
            const std::size_t bytes = ops::qwen4_qsa_masked_attention_workspace_bytes(
                KvCacheStorage::Int8Group64, {1, 40960}, width, 1, heads, execution);
            if (bytes < previous) {
                std::cerr << "FAIL: the row kernel's scratch shrinks at " << width << " rows, "
                          << heads << " heads\n";
                return 1;
            }
            previous = bytes;
        }
    }
#endif

    std::vector<Case> cases;
    std::uint32_t seed = 11;
    // All pools selected, on both sides of the eight-word boundary; the last CTA has one row to
    // fill. A call of more than 16 columns takes one sequence (causal_domain_refusal), so the one
    // that ends early is its own call.
    for (const auto& [context, valid] :
         {std::pair{1023, 129}, std::pair{1024, 129}, std::pair{383, 123}}) {
        Case mask;
        mask.name     = "pool_mask_ctx" + std::to_string(context);
        mask.width    = 129;
        mask.contexts = {context};
        mask.valid    = {valid};
        mask.seed     = 8200 + context;
        cases.push_back(mask);
    }
    for (const int context : {100, 2051, 2052, 5000, 33000})
        for (const int width : {1, 4, 8})
            for (const int batch : {1, 3}) {
                if (context == 33000 && batch == 3 && width != 8) continue; // time
                Case c;
                c.name = "ctx" + std::to_string(context) + "_T" + std::to_string(width) + "_B" +
                         std::to_string(batch);
                c.width = width;
                for (int b = 0; b < batch; ++b) c.contexts.push_back(context + b); // tails vary
                if (batch == 3 && width > 1) c.valid = {width, width - 1, width};
                c.seed = seed++;
                cases.push_back(c);
            }
    for (const auto storage : {KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Int8Group64})
        for (const int width : {1, 8}) {
            Case c;
            c.name = std::string(storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "int8") +
                     "_ctx5000_T" + std::to_string(width) + "_B3";
            c.width    = width;
            c.contexts = {5000, 2600, 3001};
            c.storage  = storage;
            c.seed     = seed++;
            cases.push_back(c);
        }
    {
        Case c;
        {
            Case probe;
            probe.name     = "split_sum_gate";
            probe.width    = 2;
            probe.contexts = {1061, 1031};
            probe.valid    = {2, 1};
            probe.axes     = 1;
            probe.heads    = 24;
            probe.storage  = KvCacheStorage::BFloat16;
            probe.gate     = true;
            probe.seed     = 4448;
            cases.push_back(probe);
        }
        // Eight D256 head rows per sequence enter the two-warp
        // schedule. One request ends early, the other crosses a page.
        for (const int width : {3, 4, 5}) {
            Case pages;
            pages.name     = "bf16_batch_append_" + std::to_string(width);
            pages.width    = width;
            pages.contexts = {width + 63, 126};
            pages.valid    = {width, width - 1};
            pages.storage  = KvCacheStorage::BFloat16;
            pages.seed     = 7970 + width;
            cases.push_back(pages);
        }
        c.name     = "ties_ctx6000_T4_B2";
        c.poison_pages = true;
        c.width    = 4;
        c.contexts = {6000, 4003};
        c.ties     = true;
        c.seed     = seed++;
        cases.push_back(c);
        {
            // Reserve the invariant split grid with a single live tile.
            Case probe;
            probe.name     = "fp8_one_live_split";
            probe.width    = 2;
            probe.contexts = {17, 23};
            probe.valid    = {2, 1};
            probe.heads    = 24;
            probe.storage  = KvCacheStorage::Fp8E4M3Row256;
            probe.gate     = true;
            probe.exact    = true;
            probe.seed     = 9179;
            cases.push_back(probe);
        }
        c.name     = "mrope_gate_ctx3000_T16_B2";
        c.poison_pages = false;
        c.width    = 16;
        c.contexts = {3000, 2700};
        c.ties     = false;
        c.axes     = 3;
        c.gate     = true;
        c.seed     = seed++;
        cases.push_back(c);
        // Eight sequences of 16 random rows: splits of more than 32 tiles (the metadata ring).
        c.name     = "ring_ctx20000_T16_B8";
        c.width    = 16;
        c.contexts = {20000, 20001, 20002, 20003, 19000, 18001, 17002, 16003};
        c.axes     = 1;
        c.gate     = false;
        c.seed     = seed++;
        cases.push_back(c);
        {
            Case probe;
            probe.name     = "rotate_fp8_24";
            probe.width    = 2;
            probe.contexts = {33, 65};
            probe.valid    = {2, 1};
            probe.axes     = 1;
            probe.heads    = 24;
            probe.storage  = KvCacheStorage::Fp8E4M3Row256;
            probe.gate     = true;
            probe.seed     = 4447;
            cases.push_back(probe);
        }
        // A selected final pool with one, two or three live rows. The
        // poisoned FP16 scales are NaN, including those paired on FP8.
        for (const auto storage : {KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256}) {
            Case tail;
            tail.name =
                storage == KvCacheStorage::Int8Group64 ? "tail_poison_int8" : "tail_poison_fp8";
            tail.width        = 4;
            tail.contexts     = {2053, 2054, 2055};
            tail.valid        = {4, 3, 1};
            tail.storage      = storage;
            tail.poison_pages = true;
            tail.gate         = true;
            tail.seed         = 6537;
            cases.push_back(tail);
        }
        // The same pool in a prompt's call, one sequence on every storage.
        for (const auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                                   KvCacheStorage::Fp8E4M3Row256}) {
            for (const int context : {3001, 3002, 3003}) {
                Case tail;
                tail.name = std::string("tail_poison_") +
                            (storage == KvCacheStorage::BFloat16      ? "bf16"
                             : storage == KvCacheStorage::Int8Group64 ? "int8"
                                                                      : "fp8") +
                            "_T45_ctx" + std::to_string(context);
                tail.width        = 45;
                tail.contexts     = {context};
                tail.storage      = storage;
                tail.poison_pages = true;
                tail.gate         = true;
                tail.seed         = 6541;
                cases.push_back(tail);
            }
        }
        // A masked FP8 batch, immediately before and at the packet path.
        for (const int width : {127, 128}) {
            Case pages;
            pages.name     = "fp8_batch_append_" + std::to_string(width);
            pages.width    = width;
            pages.contexts = {width + 63, 227};
            pages.valid    = {width, width - 7};
            pages.storage  = KvCacheStorage::Fp8E4M3Row256;
            pages.seed     = 7850 + width;
            cases.push_back(pages);
        }
        // Quantized prefill through the masked op (16-row chunks): a partial last chunk, an inert
        // tail of the second sequence and the gate.
        for (const auto storage : {KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Int8Group64}) {
            c.name = std::string(storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "int8") +
                     "_prefill_ctx3000_T45_B2";
            c.width    = 45;
            c.contexts = {3000, 2100};
            c.valid    = {45, 21};
            c.storage  = storage;
            c.gate     = true;
            c.seed     = seed++;
            cases.push_back(c);
        }
        // A prompt's last chunk in the scratch of its full ones, on a board whose SMs those fill
        // without splits: a narrow call, cut as fine as the SMs ask, wants more.
        for (const auto& [storage, width, planned, sms] :
             {std::tuple{KvCacheStorage::Fp8E4M3Row256, 500, 640, 80}, // the dense prompt kernel
              {KvCacheStorage::Fp8E4M3Row256, 40, 768, 48},            // the union-sparse one
              // the grouped one; Volta's tile takes 17 tokens and more, without scratch
              {KvCacheStorage::BFloat16, NINFERNO_BUILD_ARCH < 75 ? 16 : 40, 640, 80}}) {
            Case tail;
            tail.name = std::string(storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "bf16") +
                        "_tail_T" + std::to_string(width);
            tail.width    = width;
            tail.contexts = {5000};
            tail.storage  = storage;
            tail.planned  = planned;
            tail.sms      = sms;
            tail.seed     = seed++;
            cases.push_back(tail);
        }
        // A 24-head union call uses FP8 keys at either side of the
        // four-head packet threshold, with one partly active sequence.
        for (const int width : {31, 32, 33, 64}) {
            Case rotate;
            rotate.name     = "rotate_fp8_H24_T" + std::to_string(width);
            rotate.width    = width;
            rotate.contexts = {4139, 2029};
            rotate.valid    = {width, width - 3};
            rotate.heads    = 24;
            rotate.storage  = KvCacheStorage::Fp8E4M3Row256;
            rotate.gate     = true;
            rotate.seed     = 7200 + width;
            cases.push_back(rotate);
        }
        // FP8 on both sides of masked_attention.cu's dense_masked_takes: the union-sparse kernel
        // has the first call of a pair, the dense prompt kernel with the key mask the second.
        for (const auto [context, width] : {std::pair{3000, 40},
                                            {3000, 48},
                                            {9000, 48},
                                            {8000, 48},
                                            {20000, 2048},
                                            {17000, 2048}}) {
            c.name     = "fp8_prefill_ctx" + std::to_string(context) + "_T" + std::to_string(width);
            c.width    = width;
            c.contexts = {context};
            c.valid    = {};
            if (width < 64) { // a second row, shorter, with an inert tail
                c.contexts.push_back(context - 900);
                c.valid = {width, width / 2};
            }
            c.storage = KvCacheStorage::Fp8E4M3Row256;
            c.gate    = true;
            c.seed    = seed++;
            cases.push_back(c);
        }
        // One gated FP8 tile, the last column of a tile, then the second tile.
        for (int w : {73, 128, 129}) {
            Case probe;
            probe.name     = "fp8_masked_gate_tile_" + std::to_string(w);
            probe.width    = w;
            probe.contexts = {3139, 2770};
            probe.valid    = {w, w - 13};
            probe.storage  = KvCacheStorage::Fp8E4M3Row256;
            probe.gate     = true;
            probe.seed     = 15734 + w;
            cases.push_back(probe);
        }
        // Wide quantized prefill: INT8 on the row kernel; on sm < 80 the union-sparse kernel serves
        // it (240 groups of 8 rows: one split a group on 60 SMs, the output written by the main
        // kernel, no merge).
        c.name     = "int8_prefill_ctx2600_T1920_B1";
        c.width    = 1920;
        c.contexts = {2600};
        c.valid    = {};
        c.storage  = KvCacheStorage::Int8Group64;
        c.gate     = true;
        c.seed     = seed++;
        cases.push_back(c);
        c.name     = "int8_prefill_ctx32000_T1920_B1";
        c.contexts = {32000};
        c.seed     = seed++;
        cases.push_back(c);
        // 24 query heads (Qwen3.8-Flash-Next, 12 a KV head: MMA rows straddle tokens): decode
        // and verify widths at each storage, and prefill through the masked op (union-sparse at
        // every storage).
        for (const auto storage :
             {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Int8Group64})
            for (const int width : {1, 3, 8, 16}) {
                Case h;
                h.name = std::string("h24_") +
                         (storage == KvCacheStorage::BFloat16        ? "bf16"
                          : storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8"
                                                                     : "int8") +
                         "_ctx5000_T" + std::to_string(width) + "_B2";
                h.width    = width;
                h.contexts = {5000, 3001};
                if (width > 1) h.valid = {width, width - 1};
                h.storage = storage;
                h.gate    = width == 8;
                h.heads   = 24;
                h.seed    = seed++;
                cases.push_back(h);
            }
        // A full score plane uses compact mask CTAs while the fixture's
        // tiled replay uses three rows at a time. Compare all mask words,
        // including a tied boundary, inactive rows and partial pools.
        for (int context : {3023, 5209}) {
            Case h;
            h.name     = "wide_pool_mask_" + std::to_string(context);
            h.width    = 513;
            h.contexts = {context};
            h.valid    = {487};
            h.ties     = context > 4096;
            h.seed     = 7409 + context;
            cases.push_back(h);
        }
        // A complete set of 512 pools and a partial final word, plus a short row.
        // Cross the last accepted capacity in the same fixture.
        for (const int total : {2048, 2051, 2052}) {
            Case h;
            h.name     = "h24_pool_boundary_" + std::to_string(total);
            h.width    = 5;
            h.contexts = {total - h.width, 127};
            h.valid    = {h.width, 2};
            h.heads    = 24;
            h.seed     = 5050 + total;
            cases.push_back(h);
        }
        // Six MMA columns of head pairs. Test both sides of the
        // shortened panel and an incomplete final pool in each row.
        for (int width : {9, 10, 11, 12, 13}) {
            Case h;
            h.name     = "medium_score_grid_" + std::to_string(width);
            h.width    = width;
            h.contexts = {4101, 2705};
            h.valid    = {width, width - 3};
            h.heads    = 24;
            h.seed     = 4810 + width;
            cases.push_back(h);
        }
        // A short tile split into pairs or groups of four can end inside either group.
        for (const int width : {2, 3, 4, 5, 7, 8}) {
            Case h;
            h.name     = "short_score_grid_" + std::to_string(width);
            h.width    = width;
            h.contexts = {4099, 2801};
            h.valid    = {width, width - 1};
            h.heads    = 24;
            h.seed     = 2050 + width;
            cases.push_back(h);
        }
        // A ragged score walk spanning noncontiguous pages. The
        // final stage does not have keys for every warp.
        {
            Case h;
            h.name     = "wide_score_walk";
            h.width    = 65;
            h.contexts = {33041, 3685};
            h.valid    = {65, 33};
            h.heads    = 24;
            h.seed     = 4872;
            cases.push_back(h);
        }
        // Decode scores across the two-way and four-way head split.
        for (const int context : {3000, 10020}) {
            Case h;
            h.name     = "head_score_grid_" + std::to_string(context);
            h.width    = 1;
            h.contexts = {context};
            h.heads    = 24;
            h.seed     = 870 + context;
            cases.push_back(h);
        }
        // The last union has a different number of live rows and splits.
        // Keep a partial final group, then poison the unused cache tail.
        for (int sms : {20, 36, 80}) {
            Case h;
            h.name         = "h24_union_fold_" + std::to_string(sms);
            h.width        = 43;
            h.contexts     = {283, 622};
            h.valid        = {43, 31};
            h.heads        = 24;
            h.sms          = sms;
            h.gate         = sms != 36;
            h.poison_pages = true;
            h.seed         = 8910 + sms;
            cases.push_back(h);
        }
        // Below the dense context (2051 keys) every block is selected: Flash-Next runs these
        // through the union-sparse kernel too (the dense causal kernels have no 24/2 instance).
        for (const int width : {1, 8, 45}) {
            Case h;
            h.name     = "h24_bf16_short_ctx1500_T" + std::to_string(width) + "_B2";
            h.width    = width;
            h.contexts = {1500, 90};
            h.heads    = 24;
            h.seed     = seed++;
            cases.push_back(h);
        }
        for (const auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64}) {
            Case h;
            h.name = std::string("h24_") + (storage == KvCacheStorage::BFloat16 ? "bf16" : "int8") +
                     "_prefill_ctx3000_T45_B2";
            h.width    = 45;
            h.contexts = {3000, 2100};
            h.valid    = {45, 21};
            h.storage  = storage;
            h.gate     = true;
            h.heads    = 24;
            h.seed     = seed++;
            cases.push_back(h);
        }
        for (const auto storage : {KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Int8Group64}) {
            c.name = std::string(storage == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "int8") +
                     "_prefill_dense_ctx3000_T200_B2";
            c.width    = 200;
            c.contexts = {3000, 2300};
            c.valid    = {200, 77};
            c.storage  = storage;
            c.gate     = true;
            c.seed     = seed++;
            cases.push_back(c);
        }
        c.valid    = {};
        c.storage  = KvCacheStorage::BFloat16;
        c.gate     = false;
        c.name     = "prefill_ctx4500_T300_B1";
        c.width    = 300;
        c.contexts = {4500};
        c.axes     = 1;
        c.gate     = false;
        c.seed     = seed++;
        cases.push_back(c);
        // Decode visits disjoint pooled-key pages. Leave one incomplete
        // physical page, and one dead row in the second sequence.
        for (int width : {1, 2}) {
            Case h;
            h.name     = "decode_pooled_pages_" + std::to_string(width);
            h.width    = width;
            h.contexts = {45071, 15323};
            h.valid    = {width, width - 1};
            h.heads    = 24;
            h.seed     = 8411 + width;
            cases.push_back(h);
        }
        // Partial score words straddling both register-capacity boundaries.
        for (const int total : {4095, 4099, 4100, 8195, 8196}) {
            Case h;
            h.name     = "pool_registers_" + std::to_string(total);
            h.width    = 3;
            h.contexts = {total - h.width};
            h.heads    = 24;
            h.seed     = 4120 + total;
            cases.push_back(h);
        }
        // A partial boundary bin must take the lowest positions across warps.
        for (const int total : {2111, 4099, 7429}) {
            Case h;
            h.name     = "pool_ties_" + std::to_string(total);
            h.width    = 4;
            h.contexts = {total - h.width, 2019};
            h.valid    = {h.width, 1};
            h.ties     = true;
            h.seed     = 4420 + total;
            cases.push_back(h);
        }
        // A row with over 16384 visible pools needs the streaming selection. Exercise
        // ties cut in pool order, the boundary within one call, and a partial final word.
        for (const bool ties : {true, false}) {
            Case h;
            h.name     = ties ? "ties_ctx65549_T4" : "stream_ctx65542_T4";
            h.width    = 4;
            h.contexts = {ties ? 65549 : 65542};
            h.ties     = ties;
            h.seed     = ties ? 4301 : 4302;
            cases.push_back(h);
        }
        // Long, single-sequence sparse unions. Check both codecs and
        // both ends of a live group, including an inactive tail.
        for (auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256}) {
            Case h;
            h.storage      = storage;
            const bool fp8 = storage == KvCacheStorage::Fp8E4M3Row256;
            h.name         = fp8 ? "union_fp8_131073" : "union_bf16_131072";
            h.width        = fp8 ? 8 : 1;
            h.valid        = {fp8 ? 7 : 1};
            h.contexts     = {fp8 ? 131073 : 131072};
            h.gate         = true;
            h.seed         = fp8 ? 5321 : 5322;
            cases.push_back(h);
        }
        // Under the invariant route profile: decode, verify and more rows than one launch takes,
        // with inert rows.
        for (const int heads : {16, 24})
            for (const int width : {1, 8, 90}) {
                Case e;
                e.name = "exact_int8_ctx5000_T" + std::to_string(width) + "_B2_H" +
                         std::to_string(heads);
                e.width    = width;
                e.contexts = {5000, 2100};
                if (width > 1) e.valid = {width, width - 3};
                e.storage = KvCacheStorage::Int8Group64;
                e.gate    = width == 8;
                e.heads   = heads;
                e.exact   = true;
                e.seed    = seed++;
                cases.push_back(e);
            }
        // Short uniform Qwen4 prompt continuations share an INT8 launch
        // across independent sequences. Keep different histories and tails.
        for (int width : {1, 4}) {
            Case joint;
            joint.name     = "int8_continuations_T" + std::to_string(width);
            joint.width    = width;
            joint.contexts = {2055, 2459, 4095, 4096, 5099, 3097, 2056, 4097};
            joint.storage  = KvCacheStorage::Int8Group64;
            joint.gate     = true;
            joint.seed     = 7381 + width;
            cases.push_back(joint);
        }
        // BF16 grouped cache reads with an inert tail. The widest case
        // crosses from the grouped plan into the full tiled producer.
        // Several rows take at most 16 columns each (the execution contract).
        for (int w : {9, 16, 48, 256, 257}) {
            Case probe;
            probe.name     = "bf16_grouped_gate_" + std::to_string(w);
            probe.width    = w;
            probe.contexts = w <= 16 ? std::vector<int>{2817, 2350} : std::vector<int>{2817};
            probe.valid    = w <= 16 ? std::vector<int>{w, w - 3} : std::vector<int>{w - 3};
            probe.gate     = true;
            probe.seed     = 15407 + w;
            cases.push_back(probe);
        }
        // BF16 masked prefill at the long-call boundary (49,248 mean visible keys) and
        // beyond it. Check an odd last row, a partially live call and the
        // gate. Unwritten lanes of the last pool carry NaNs from the pages' previous owner.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
        for (const auto [context, width] :
             {std::pair{49504, 511}, {49503, 512}, {49504, 512}, {65537, 513}}) {
            Case h;
            h.name     = "bf16_long_ctx" + std::to_string(context) + "_T" + std::to_string(width);
            h.width    = width;
            h.contexts = {context};
            h.valid    = {5};
            if (context == 49504 && width == 512) {
                h.valid.clear();
                h.gate = true;
            } else if (width == 513) {
                h.valid        = {width - 2};
                h.gate         = true;
                h.poison_pages = true;
            }
            h.seed = context;
            cases.push_back(h);
        }
#endif
    }
    for (int heads : {16, 24})
        for (int width : {1, 4})
            for (int context : {126, 1010, 2046, 2051}) {
                Case c;
                c.name = "live_merge_H" + std::to_string(heads) + "_T" + std::to_string(width) +
                         "_L" + std::to_string(context);
                c.width    = width;
                c.contexts = {context, context / 2};
                if (width > 1) c.valid = {width, width - 1};
                c.storage = KvCacheStorage::Int8Group64;
                c.gate    = context != 126;
                c.heads   = heads;
                c.seed    = 7101 + seed++;
                cases.push_back(c);
            }
    // Invariant rows of two sequences cross the 64-row launch boundary.
    // The short history has fewer than sixteen live splits and an inert suffix.
    for (int heads : {16, 24}) {
        Case c;
        c.name     = "exact_partial_groups_H" + std::to_string(heads);
        c.width    = 41;
        c.contexts = {2157, 167};
        c.valid    = {41, 32};
        c.storage  = KvCacheStorage::Fp8E4M3Row256;
        c.exact    = true;
        c.gate     = heads == 24;
        c.heads    = heads;
        c.seed     = 3610 + heads;
        cases.push_back(c);
    }
    for (int heads : {16, 24})
        for (int width : {2, 8})
            for (int context : {16, 124, 251, 980, 1100}) {
                Case c;
                c.name = "compact_grid_H" + std::to_string(heads) + "_T" + std::to_string(width) +
                         "_L" + std::to_string(context);
                c.width    = width;
                c.contexts = {context, context / 2};
                if (width > 1) c.valid = {width, width - 1};
                c.storage = KvCacheStorage::Int8Group64;
                c.gate    = width == 2;
                c.heads   = heads;
                c.seed    = 7101 + seed++;
                cases.push_back(c);
            }
    for (int heads : {16, 24})
        for (int width : {3, 8})
            for (int context : {124, 128, 255, 1700, 2053, 3900, 4100}) {
                Case c;
                c.name = "warp_pages_H" + std::to_string(heads) + "_T" + std::to_string(width) +
                         "_L" + std::to_string(context);
                c.width    = width;
                c.contexts = {context, context / 2};
                if (width > 1) c.valid = {width, width - 1};
                c.storage = KvCacheStorage::Int8Group64;
                c.gate    = true;
                c.heads   = heads;
                c.seed    = 7101 + seed++;
                cases.push_back(c);
            }
    int failures = 0;
    if (only.empty() || only == "prepare_tails") {
        failures += check_prepare_tails(stream) != 0;
        // The large-grid joint preparer and the pool-only call must
        // agree on the entire cache, including old tails and padding.
        failures += check_prepare_tails(stream, 513) != 0;
    }
    if (only.empty() || only == "commit_layers") {
        failures += check_commit_layers(stream, ops::Qwen4QsaCount::Rows) != 0;
        failures += check_commit_layers(stream, ops::Qwen4QsaCount::Drafts) != 0;
    }
    for (const auto& c : cases)
        if (only.empty() || c.name.find(only) != std::string::npos)
            failures += run_case(c, execution) ? 1 : 0;
    // The short calls cross into words 33, 65 and 129. At L=16382 the first
    // call counts one word per thread and the next counts two. Compare both
    // against the same whole-row launch, including the partially filled tail.
    if (ops::prefill_attention_ignores_width(KvCacheStorage::Int8Group64, NINFERNO_BUILD_ARCH) &&
        (only.empty() || only == "row_pairs"))
        for (const int heads : {16, 24})
            for (const int L : {4223, 8191, 16382})
                failures +=
                    run_width_case(L, 1200, heads, KvCacheStorage::Int8Group64, false, execution)
                        ? 1
                        : 0;

    if (only.empty() || only == "prepare_wide") failures += check_prepare_wide(stream);
    if (only.empty() || only == "prepare_joint") failures += check_joint_pools(stream);
    // 2040: the first rows see every key, the last ones a selection.
    if (only.empty() || std::string("exact_widths").find(only) != std::string::npos)
        for (const auto storage : {KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256})
            for (const int heads : {16, 24})
                for (const int L : {2040, 8000, 33000})
                    failures += run_width_case(L, 1200, heads, storage, true, execution) ? 1 : 0;
    // A prompt's rows in the default mode, where the row kernel serves INT8 keys (sm_80 on).
    if (ops::prefill_attention_ignores_width(KvCacheStorage::Int8Group64, NINFERNO_BUILD_ARCH) &&
        (only.empty() || std::string("widths_int8").find(only) != std::string::npos))
        for (const int heads : {16, 24})
            for (const int L : {2052, 5000})
                failures +=
                    run_width_case(L, 1200, heads, KvCacheStorage::Int8Group64, false, execution)
                        ? 1
                        : 0;
    // The first one-row call sees 4,092 keys in 32 bitmap words. The next six
    // need 33 words. The reference runs every row in one whole-row launch. Cover
    // both one and two eight-head query tiles and the unused columns of the second.
    if (ops::prefill_attention_ignores_width(KvCacheStorage::Int8Group64, NINFERNO_BUILD_ARCH) &&
        (only.empty() || only == "row_qk"))
        for (const int heads : {16, 24})
            failures +=
                run_width_case(4091, 1200, heads, KvCacheStorage::Int8Group64, false, execution)
                    ? 1
                    : 0;
    // A call crosses from 15 to 16 bitmap words, then from a complete
    // 16-split prefix to the last partial split. Compare with the whole CTA.
    if (ops::prefill_attention_ignores_width(KvCacheStorage::Int8Group64, NINFERNO_BUILD_ARCH) &&
        (only.empty() || only == "row_merge"))
        for (const int heads : {16, 24})
            for (const int L : {1919, 2047})
                failures +=
                    run_width_case(L, 1200, heads, KvCacheStorage::Int8Group64, false, execution)
                        ? 1
                        : 0;

    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    std::cout << (failures ? "FAILED " : "PASSED ") << failures << " case(s) failed\n";
    return failures ? 1 : 0;
}
