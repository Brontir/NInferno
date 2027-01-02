// The Qwen4 PLE / engram Ops (ninferno/ops/qwen4_ple.h) against oracles of llama.cpp's
// src/models/qwen4exp.cpp: the n-gram rows by a verbatim port of
// llm_graph_input_qwen4exp_ple::set_input (with get_prev_tokens' cell semantics: an embedding
// position stores ple_embd_token, a position before the sequence start reads LLAMA_TOKEN_NULL),
// the table gather by an independent FP64 decode, and build_ple in FP64 from the represented
// inputs. `--time` also prints graph-replayed kernel times (not part of the ctest verdict).
#include "core/device.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/qwen4_ple.h"
#include "ops/cooperative_nodes.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::quantized_weight;

namespace {

// The shape under test: Qwen4-35B-A3B's (H 2048, 128-value table rows), then Qwen3.8-Flash-Next's
// (H 2560, 160) for the gather and post cases (main).
int kHidden = 2048, kChannels = 4 * 2048, kDim = 128;
constexpr int kHistory       = ops::kQwen4PleConvHistory;
constexpr std::int32_t kNull = -1; // LLAMA_TOKEN_NULL

// ---------------------------------------------------------------------------------------------
// hash: the published Qwen4 constants (GGUF qwen4exp.ple.*)

struct RefHparams {
    std::int64_t ngram = 3, per_gram = 8, eos = 248044, image = 248056;
    std::vector<std::uint64_t> multipliers{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::vector<std::uint32_t> offsets{
        0,        10000019, 20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    std::vector<std::uint32_t> vocab{10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                     10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                     10000261, 10000271, 10000303, 10000339};

    std::int64_t heads() const { return (ngram - 1) * per_gram; }

    // ple_embd_token: the image token id, or EOS where the file has none
    std::int64_t embd_token() const { return image != 0 ? image : eos; }
};

ops::Qwen4PleHash op_hash(const RefHparams& hp) {
    ops::Qwen4PleHash h;
    h.ngram           = std::int32_t(hp.ngram);
    h.heads_per_ngram = std::int32_t(hp.per_gram);
    h.eos             = std::int32_t(hp.eos);
    for (std::size_t i = 0; i < hp.multipliers.size(); ++i) {
        h.multipliers[i] = hp.multipliers[i];
    }
    for (std::size_t i = 0; i < hp.offsets.size(); ++i) {
        h.head_offsets[i] = hp.offsets[i];
        h.head_vocab[i]   = hp.vocab[i];
    }
    return h;
}

// set_input for one token: its own id (already tok_of) and prev[] oldest-first, as
// get_prev_tokens returns them (LLAMA_TOKEN_NULL where missing). Verbatim but for the container.
std::vector<std::int32_t> reference_rows(const RefHparams& hp, std::int64_t own,
                                         const std::vector<std::int32_t>& prev) {
    const std::int64_t n_gram = hp.ngram, n_heads = hp.heads(), per_gram = hp.per_gram;
    const std::int64_t eos = hp.eos, n_prev = n_gram - 1;
    std::vector<std::int32_t> idx(static_cast<std::size_t>(n_heads));
    std::vector<std::int64_t> ctx(static_cast<std::size_t>(n_gram));
    ctx[0]   = own;
    bool cut = false;
    for (std::int64_t s = 1; s < n_gram; ++s) {
        const std::int32_t t = cut ? kNull : prev[std::size_t(n_prev - s)];
        cut                  = cut || t < 0 || t == eos;
        ctx[std::size_t(s)]  = cut ? eos : t;
    }
    for (std::int64_t n = 2; n <= n_gram; ++n) {
        std::uint64_t mixed = std::uint64_t(ctx[0]) * hp.multipliers[0];
        for (std::int64_t j = 1; j < n; ++j) {
            mixed ^= std::uint64_t(ctx[std::size_t(j)]) * hp.multipliers[std::size_t(j)];
        }
        const std::int64_t base = (n - 2) * per_gram;
        for (std::int64_t g = 0; g < per_gram; ++g) {
            const std::int64_t h = base + g;
            idx[std::size_t(h)] =
                std::int32_t(mixed % hp.vocab[std::size_t(h)] + hp.offsets[std::size_t(h)]);
        }
    }
    return idx;
}

// One sequence's positions: a token id, or kImage for an embedding (image) position.
constexpr std::int32_t kImage = -100;

// What a KV cell stores for a position (ext.tok) and what tok_of gives at it.
std::int32_t cell_token(const RefHparams& hp, std::int32_t entry) {
    return entry == kImage ? std::int32_t(hp.embd_token()) : entry;
}

// The rows of every position of `seq` (reference), and the op's context form for the same.
void sequence_case(const RefHparams& hp, const std::vector<std::int32_t>& seq,
                   std::vector<std::int32_t>& expected, std::vector<std::int32_t>& context) {
    const std::int64_t n_prev = hp.ngram - 1;
    for (std::size_t i = 0; i < seq.size(); ++i) {
        std::vector<std::int32_t> prev(std::size_t(n_prev), kNull);
        for (std::int64_t j = 0; j < n_prev; ++j) {
            const std::int64_t p = std::int64_t(i) - (n_prev - j);
            if (p >= 0) { prev[std::size_t(j)] = cell_token(hp, seq[std::size_t(p)]); }
        }
        const auto rows = reference_rows(hp, cell_token(hp, seq[i]), prev);
        expected.insert(expected.end(), rows.begin(), rows.end());
        context.push_back(cell_token(hp, seq[i]));
        for (std::int64_t s = 1; s <= n_prev; ++s) {
            const std::int64_t p = std::int64_t(i) - s;
            context.push_back(p >= 0 ? cell_token(hp, seq[std::size_t(p)]) : kNull);
        }
    }
}

int hash_context_case(const RefHparams& hp, const char* label) {
    std::mt19937 rng(17);
    std::uniform_int_distribution<std::int32_t> tok(0, 248319);
    std::vector<std::int32_t> expected, context;
    const std::int32_t eos = std::int32_t(hp.eos);
    // sequence start; EOS at the own position, one back, two back; EOS EOS; images in and around
    const std::vector<std::vector<std::int32_t>> seqs = {
        {11, 22, 33, 44},
        {eos, 5, eos, 6, 7, eos, eos, 8, 9, 10},
        {1, kImage, kImage, 2, 3, kImage, eos, kImage, 4},
        {kImage, 9},
        {248319, 0, 248319, 0},
    };
    for (const auto& s : seqs) { sequence_case(hp, s, expected, context); }
    std::vector<std::int32_t> random(300);
    for (auto& t : random) { t = (rng() % 7 == 0) ? eos : tok(rng); }
    sequence_case(hp, random, expected, context);
    const int columns = int(context.size() / std::size_t(hp.ngram));
    const auto h      = op_hash(hp);
    int failures      = 0;
    // host form
    std::vector<std::int32_t> host(expected.size());
    for (int j = 0; j < columns; ++j) {
        ops::qwen4_ple_hash_rows(h, context.data() + std::size_t(j) * std::size_t(hp.ngram),
                                 host.data() + std::size_t(j) * std::size_t(hp.heads()));
    }
    failures += verify_exact((std::string(label) + " host rows").c_str(), host, expected);
    std::fill(host.begin(), host.end(), -1);
    ops::qwen4_ple_hash_rows(h, context.data(), host.data(), columns);
    failures += verify_exact((std::string(label) + " host block").c_str(), host, expected);
    // device, context form
    auto dctx = to_device_i32(context);
    DeviceBuffer drows(expected.size() * 4);
    Tensor trows(drows.p, DType::I32, {std::int32_t(hp.heads()), columns});
    ops::Qwen4PleTokens tk;
    tk.context = static_cast<const std::int32_t*>(dctx.p);
    ops::qwen4_ple_rows(h, tk, columns, trows, nullptr);
    cuda_synchronize();
    failures += verify_exact((std::string(label) + " device rows").c_str(),
                             from_device_i32(drows, expected.size()), expected);
    return failures;
}

// Chain form: B sequences of T rows with parents (a tree) and a two-token history each; each row's
// reference context is its branch: history (oldest first) then the row's ancestors.
int hash_chain_case(const RefHparams& hp, int T, int B, bool tree, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::int32_t eos = std::int32_t(hp.eos);
    std::vector<std::int32_t> tokens(std::size_t(T) * B), parents(std::size_t(T) * B),
        history(std::size_t(2) * (B + 1), kNull);
    std::vector<std::int32_t> slots(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) { slots[std::size_t(b)] = (b + 1) % (B + 1); }
    for (auto& t : tokens) { t = rng() % 5 == 0 ? eos : std::int32_t(rng() % 248320); }
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            parents[std::size_t(b) * T + t] =
                tree ? (t == 0 ? -1 : std::int32_t(rng() % std::uint32_t(t + 1)) - 1) : t - 1;
        }
        // b 0: no history (a sequence start); others: two tokens, one of them sometimes EOS
        const std::size_t at = std::size_t(slots[std::size_t(b)]) * 2;
        if (b > 0) {
            history[at]     = std::int32_t(rng() % 248320);
            history[at + 1] = b == 2 ? eos : std::int32_t(rng() % 248320);
        }
    }
    std::vector<std::int32_t> expected;
    for (int b = 0; b < B; ++b) {
        const std::size_t at = std::size_t(slots[std::size_t(b)]) * 2;
        for (int t = 0; t < T; ++t) {
            std::vector<std::int32_t> branch; // newest first
            for (int r = t; r >= 0; r = parents[std::size_t(b) * T + r]) {
                branch.push_back(tokens[std::size_t(b) * T + r]);
            }
            branch.push_back(history[at]);
            branch.push_back(history[at + 1]);
            const std::vector<std::int32_t> prev{branch[2], branch[1]}; // oldest first
            const auto rows = reference_rows(hp, branch[0], prev);
            expected.insert(expected.end(), rows.begin(), rows.end());
        }
    }
    auto dtok = to_device_i32(tokens), dpar = to_device_i32(parents),
         dhist = to_device_i32(history), dslots = to_device_i32(slots);
    DeviceBuffer drows(expected.size() * 4);
    Tensor trows(drows.p, DType::I32, {std::int32_t(hp.heads()), T * B});
    ops::Qwen4PleTokens tk;
    tk.tokens            = static_cast<const std::int32_t*>(dtok.p);
    tk.parents           = tree ? static_cast<const std::int32_t*>(dpar.p) : nullptr;
    tk.history           = static_cast<const std::int32_t*>(dhist.p);
    tk.slots             = static_cast<const std::int32_t*>(dslots.p);
    tk.rows_per_sequence = T;
    tk.sequences         = B;
    ops::qwen4_ple_rows(op_hash(hp), tk, T * B, trows, nullptr);
    cuda_synchronize();
    return verify_exact(tree ? "qwen4_ple_rows chain tree" : "qwen4_ple_rows chain",
                        from_device_i32(drows, expected.size()), expected);
}

// ---------------------------------------------------------------------------------------------
// gather

struct Table {
    PackedWeight packed;             // quantized formats
    std::vector<std::uint16_t> bf16; // BF16
    QType qtype{};
    std::int32_t rows = 0;

    double value(std::int32_t row, int d) const {
        if (qtype == QType::BF16) { return bf16_to_f32(bf16[std::size_t(row) * kDim + d]); }
        return logical_weight_fp64(packed, row, d);
    }

    std::size_t bytes() const {
        return qtype == QType::BF16 ? bf16.size() * 2 : packed.payload_size;
    }

    const void* host() const {
        return qtype == QType::BF16 ? static_cast<const void*>(bf16.data())
                                    : static_cast<const void*>(packed.payload.data());
    }

    Weight device(void* p) const {
        if (qtype == QType::BF16) {
            direct_bf16_weight::HostWeight w;
            w.n = rows;
            w.k = kDim;
            return w.device_weight(p);
        }
        return packed.device_weight(p);
    }
};

Table make_table(QType qtype, std::int32_t rows, std::uint32_t seed) {
    Table t;
    t.qtype = qtype;
    t.rows  = rows;
    if (qtype == QType::BF16) {
        std::vector<float> v(std::size_t(rows) * kDim);
        fill_uniform(v, seed, -1.5f, 1.5f);
        t.bf16.resize(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) { t.bf16[i] = f32_to_bf16(v[i]); }
    } else {
        t.packed = make_patterned_weight(qtype, rows, kDim, seed);
    }
    return t;
}

const char* qtype_label(QType q) {
    switch (q) {
    case QType::GGML_IQ4_NL:
        return "IQ4_NL";
    case QType::GGML_Q5_1:
        return "Q5_1";
    case QType::Q8_G32_FP16:
        return "Q8_0";
    case QType::BF16:
        return "BF16";
    default:
        return "?";
    }
}

// Small head ranges so every row falls inside a test-sized table.
RefHparams small_hparams() {
    RefHparams hp;
    for (int h = 0; h < 16; ++h) {
        hp.offsets[std::size_t(h)] = std::uint32_t(h) * 1000;
        hp.vocab[std::size_t(h)]   = 991 + std::uint32_t(h);
    }
    return hp;
}

int gather_case(QType qtype, int columns, bool host_mapped, std::uint32_t seed) {
    RefHparams hp = small_hparams();
    // A unit divisor, a power of two and an ordinary divisor. The first
    // column needs the remainder correction (nonzero exact multiples).
    hp.vocab[0]         = 1;
    hp.vocab[1]         = 512;
    hp.vocab[2]         = 257;
    const Table table   = make_table(qtype, 17000, seed);
    const float scale   = 0.75f;
    std::mt19937 rng(seed + 1);
    std::vector<std::int32_t> context(std::size_t(columns) * 3);
    for (auto& t : context) {
        t = rng() % 9 == 0 ? std::int32_t(hp.eos) : std::int32_t(rng() % 248320);
    }
    context[0] = 512 * 257;
    context[1] = 0;
    context[2] = -1;
    std::vector<std::int32_t> rows(std::size_t(columns) * 16);
    for (int j = 0; j < columns; ++j) {
        const std::vector<std::int32_t> prev{context[std::size_t(j) * 3 + 2],
                                             context[std::size_t(j) * 3 + 1]};
        const auto r = reference_rows(hp, context[std::size_t(j) * 3], prev);
        std::copy(r.begin(), r.end(), rows.begin() + std::ptrdiff_t(j) * 16);
    }
    std::vector<double> expected(std::size_t(columns) * 16 * kDim);
    for (int j = 0; j < columns; ++j) {
        for (int h = 0; h < 16; ++h) {
            for (int d = 0; d < kDim; ++d) {
                expected[(std::size_t(j) * 16 + h) * kDim + d] =
                    double(scale) * table.value(rows[std::size_t(j) * 16 + h], d);
            }
        }
    }
    // the table: device memory, or mapped pinned host memory read in place
    DeviceBuffer dtable;
    void* pinned    = nullptr;
    void* table_ptr = nullptr;
    if (host_mapped) {
        cuda_check(cudaHostAlloc(&pinned, table.bytes(), cudaHostAllocMapped), "cudaHostAlloc");
        std::memcpy(pinned, table.host(), table.bytes());
        cuda_check(cudaHostGetDevicePointer(&table_ptr, pinned, 0), "cudaHostGetDevicePointer");
    } else {
        dtable = DeviceBuffer(table.bytes());
        dtable.copy_from_host(table.host(), table.bytes());
        table_ptr = dtable.p;
    }
    const Weight w = table.device(table_ptr);
    auto drows = to_device_i32(rows), dctx = to_device_i32(context);
    DeviceBuffer bf(std::size_t(columns) * 16 * kDim * 2),
        f32(std::size_t(columns) * 16 * kDim * 4), fused(std::size_t(columns) * 16 * kDim * 2);
    Tensor trows(drows.p, DType::I32, {16, columns});
    Tensor tbf(bf.p, DType::BF16, {16 * kDim, columns}),
        tf32(f32.p, DType::FP32, {16 * kDim, columns}),
        tfused(fused.p, DType::BF16, {16 * kDim, columns});
    ops::qwen4_ple_gather(trows, w, scale, tbf, nullptr);
    ops::qwen4_ple_gather(trows, w, scale, tf32, nullptr);
    ops::Qwen4PleTokens tk;
    tk.context = static_cast<const std::int32_t*>(dctx.p);
    ops::qwen4_ple_embed(op_hash(hp), tk, columns, w, scale, tfused, nullptr, !host_mapped);
    cuda_synchronize();
    const std::string label = std::string("qwen4_ple_gather ") + qtype_label(qtype) +
                              (host_mapped ? " host-mapped" : "") + " N=" + std::to_string(columns);
    int failures = 0;
    // one rounding of an FP32 product (BF16 out); FP32 out: two FP32 roundings
    failures += verify_pointwise(label + " bf16", from_device_bf16(bf, expected.size()), expected,
                                 {1e-30, 1.0 / 256});
    failures += verify_pointwise(label + " f32", from_device_f32(f32, expected.size()), expected,
                                 {1e-30, 3e-7});
    failures += verify_exact((label + " embed == gather").c_str(),
                             from_device<std::uint16_t>(fused, expected.size()),
                             from_device<std::uint16_t>(bf, expected.size()));
    if (pinned != nullptr) { cudaFreeHost(pinned); }
    return failures;
}

// ---------------------------------------------------------------------------------------------
// post (build_ple) oracle

struct PostWeights {
    std::vector<float> nk, nq, nc, conv; // [8192] x 3, [4, 8192] (conv[k + 4 c])
    DeviceBuffer dnk, dnq, dnc, dconv;
    ops::Qwen4PleWeights op;
};

PostWeights make_post_weights(std::uint32_t seed) {
    PostWeights w;
    w.nk.resize(kChannels);
    w.nq.resize(kChannels);
    w.nc.resize(kChannels);
    w.conv.resize(std::size_t(4) * kChannels);
    fill_uniform(w.nk, seed, 0.3f, 1.7f);
    fill_uniform(w.nq, seed + 1, 0.3f, 1.7f);
    fill_uniform(w.nc, seed + 2, 0.3f, 1.7f);
    fill_uniform(w.conv, seed + 3, -0.6f, 0.6f);
    w.dnk           = to_device_f32(w.nk);
    w.dnq           = to_device_f32(w.nq);
    w.dnc           = to_device_f32(w.nc);
    w.dconv         = to_device_f32(w.conv);
    w.op.norm_key   = Tensor(w.dnk.p, DType::FP32, {kHidden, 4});
    w.op.norm_query = Tensor(w.dnq.p, DType::FP32, {kHidden, 4});
    w.op.norm_conv  = Tensor(w.dnc.p, DType::FP32, {kHidden, 4});
    w.op.conv       = Tensor(w.dconv.p, DType::FP32, {4, kChannels});
    w.op.eps        = 1e-6f;
    return w;
}

// The FP64 state of one sequence: [9][8192], column 8 the latest.
using History = std::vector<double>;

struct PostOracle {
    std::vector<double> out; // [8192, N]
    std::vector<double> u;   // [8192, N]
};

// build_ple over one call: key/value/residual as represented; parents null (chain) or [T, B];
// hist[b] the history of sequence b (read; replaced on a chain call).
PostOracle post_oracle(const PostWeights& w, const std::vector<float>& key,
                       const std::vector<float>& value, const std::vector<float>& res, int T, int B,
                       const std::vector<std::int32_t>* parents, std::vector<History>& hist) {
    const int N      = T * B;
    const double eps = 1e-6;
    PostOracle o;
    o.out.resize(std::size_t(kChannels) * N);
    o.u.resize(std::size_t(kChannels) * N);
    std::vector<double> gated(std::size_t(kChannels) * N);
    for (int j = 0; j < N; ++j) {
        double mv = 0;
        for (int c = 0; c < kHidden; ++c) {
            const double v = value[std::size_t(j) * kHidden + c];
            mv += v * v;
        }
        for (int s = 0; s < 4; ++s) {
            const std::size_t base = std::size_t(j) * kChannels + std::size_t(s) * kHidden;
            double kk = 0, rr = 0;
            for (int c = 0; c < kHidden; ++c) {
                kk += double(key[base + c]) * key[base + c];
                rr += double(res[base + c]) * res[base + c];
            }
            const double ik = 1 / std::sqrt(kk / kHidden + eps),
                         ir = 1 / std::sqrt(rr / kHidden + eps);
            double dot      = 0;
            for (int c = 0; c < kHidden; ++c) {
                const std::size_t ch = std::size_t(s) * kHidden + c;
                dot += (key[base + c] * ik * w.nk[ch]) * (res[base + c] * ir * w.nq[ch]);
            }
            const double a  = dot / std::sqrt(double(kHidden));
            const double sg = a > 0 ? 1.0 : (a < 0 ? -1.0 : 0.0);
            const double g  = 1 / (1 + std::exp(-(sg * std::sqrt(std::max(std::abs(a), 1e-6)))));
            double gg       = 0;
            for (int c = 0; c < kHidden; ++c) {
                gated[base + c] = value[std::size_t(j) * kHidden + c] * g;
                gg += gated[base + c] * gated[base + c];
            }
            const double ig = 1 / std::sqrt(gg / kHidden + eps);
            for (int c = 0; c < kHidden; ++c) {
                o.u[base + c] = gated[base + c] * ig * w.nc[std::size_t(s) * kHidden + c];
            }
            (void)mv;
        }
    }
    // the conv: ancestors along the sequence or the parents, else the history
    for (int b = 0; b < B; ++b) {
        auto anc = [&](int t, int d, int& outside) {
            int cur = t;
            for (int i = 1; i <= d; ++i) {
                const int p = parents ? (*parents)[std::size_t(b) * T + cur] : cur - 1;
                if (p < 0) {
                    outside = d - i + 1;
                    return -1;
                }
                cur = p;
            }
            return cur;
        };
        for (int t = 0; t < T; ++t) {
            const std::size_t j = std::size_t(b) * T + t;
            for (int c = 0; c < kChannels; ++c) {
                double y = 0;
                for (int k = 0; k < 4; ++k) {
                    int outside = 0;
                    const int a = anc(t, 3 * (3 - k), outside);
                    const double x =
                        a >= 0
                            ? o.u[(std::size_t(b) * T + a) * kChannels + c]
                            : hist[std::size_t(b)][std::size_t(kHistory - outside) * kChannels + c];
                    y += double(w.conv[std::size_t(c) * 4 + k]) * x;
                }
                const double silu        = y / (1 + std::exp(-y));
                o.out[j * kChannels + c] = res[j * kChannels + c] + gated[j * kChannels + c] + silu;
            }
        }
        if (!parents) {
            History next(std::size_t(kHistory) * kChannels);
            for (int m = 0; m < kHistory; ++m) {
                const int src = T + m;
                for (int c = 0; c < kChannels; ++c) {
                    next[std::size_t(m) * kChannels + c] =
                        src < kHistory
                            ? hist[std::size_t(b)][std::size_t(src) * kChannels + c]
                            : o.u[(std::size_t(b) * T + (src - kHistory)) * kChannels + c];
                }
            }
            hist[std::size_t(b)] = std::move(next);
        }
    }
    return o;
}

// Device side of a run: the state slots (slot of b = slots[b]) and the call.
struct PostDevice {
    DeviceBuffer state; // [Slots][9][8192]
    DeviceBuffer slots;
    std::vector<std::int32_t> slot_of;
    int nslots = 0;
};

PostDevice make_state(int B, const std::vector<History>& hist) {
    PostDevice d;
    d.nslots = B + 1;
    for (int b = 0; b < B; ++b) { d.slot_of.push_back((b + 1) % d.nslots); }
    std::vector<float> host(std::size_t(d.nslots) * kHistory * kChannels, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < std::size_t(kHistory) * kChannels; ++i) {
            host[std::size_t(d.slot_of[std::size_t(b)]) * kHistory * kChannels + i] =
                float(hist[std::size_t(b)][i]);
        }
    }
    d.state = to_device_f32(host);
    d.slots = to_device_i32(d.slot_of);
    return d;
}

std::vector<double> state_of(const PostDevice& d, int b) {
    const auto all = from_device_f32(d.state, std::size_t(d.nslots) * kHistory * kChannels);
    const auto at  = std::size_t(d.slot_of[std::size_t(b)]) * kHistory * kChannels;
    return std::vector<double>(all.begin() + std::ptrdiff_t(at),
                               all.begin() +
                                   std::ptrdiff_t(at + std::size_t(kHistory) * kChannels));
}

struct CallInputs {
    std::vector<float> key, value, res; // [8192, N] bf16-valued, [2048, N] bf16-valued, FP32
};

CallInputs make_inputs(int N, std::uint32_t seed) {
    CallInputs in;
    in.key.resize(std::size_t(kChannels) * N);
    in.value.resize(std::size_t(kHidden) * N);
    in.res.resize(std::size_t(kChannels) * N);
    fill_uniform(in.key, seed, -2.0f, 2.0f);
    round_to_bf16(in.key);
    fill_uniform(in.value, seed + 1, -2.0f, 2.0f);
    round_to_bf16(in.value);
    fill_uniform(in.res, seed + 2, -3.0f, 3.0f);
    return in;
}

// FP32 arithmetic against FP64: the gate's sums run over 2048 values.
constexpr PointwiseCriterion kPostOut{2e-5, 2e-5};
constexpr PointwiseCriterion kPostState{2e-6, 2e-5};

// Runs one call on the device; key and value are row views of one [10240, N] buffer when `fused`.
void run_post(const PostWeights& w, PostDevice& d, const CallInputs& in, int T, int B,
              const std::vector<std::int32_t>* parents, bool fused, bool in_place,
              std::vector<double>& out, std::vector<double>* normalized) {
    const int N = T * B;
    std::vector<float> kv(std::size_t(5 * kHidden) * N);
    for (int j = 0; j < N; ++j) {
        std::copy_n(in.key.begin() + std::ptrdiff_t(j) * kChannels, kChannels,
                    kv.begin() + std::ptrdiff_t(j) * 5 * kHidden);
        std::copy_n(in.value.begin() + std::ptrdiff_t(j) * kHidden, kHidden,
                    kv.begin() + std::ptrdiff_t(j) * 5 * kHidden + kChannels);
    }
    auto dkv = to_device_bf16(kv), dk = to_device_bf16(in.key), dv = to_device_bf16(in.value);
    auto dres = to_device_f32(in.res);
    DeviceBuffer dout(std::size_t(kChannels) * N * 4), dnorm(std::size_t(kChannels) * N * 4),
        work(ops::qwen4_ple_post_workspace_bytes(N, kHidden));
    Tensor tk, tv;
    if (fused) {
        const Tensor all(dkv.p, DType::BF16, {5 * kHidden, N});
        tk = all.slice(0, 0, kChannels);
        tv = all.slice(0, kChannels, kHidden);
    } else {
        tk = Tensor(dk.p, DType::BF16, {kChannels, N});
        tv = Tensor(dv.p, DType::BF16, {kHidden, N});
    }
    Tensor tin(dres.p, DType::FP32, {kHidden, 4, N});
    Tensor tout(in_place ? dres.p : dout.p, DType::FP32, {kHidden, 4, N});
    const Tensor twork(work.p, DType::FP32, {std::int32_t(work.bytes / 4)});
    auto dpar = parents ? to_device_i32(*parents) : DeviceBuffer();
    ops::Qwen4PleConvState st{static_cast<float*>(d.state.p), std::int64_t(kHistory) * kChannels,
                              static_cast<const std::int32_t*>(d.slots.p)};
    ops::Qwen4PleRound round;
    if (normalized) {
        round.parents    = static_cast<const std::int32_t*>(dpar.p);
        round.normalized = static_cast<float*>(dnorm.p);
    }
    ops::qwen4_ple_post(tk, tv, tin, tout, w.op, st, round, T, B, twork, nullptr);
    cuda_synchronize();
    out = from_device_f32(in_place ? dres : dout, std::size_t(kChannels) * N);
    if (normalized) { *normalized = from_device_f32(dnorm, std::size_t(kChannels) * N); }
}

// Four unrelated sequences, including a prompt shorter than one
// stride. Compare every residual and history lane to serial post calls.
int post_joint_case() {
    constexpr int n  = 1 + 8 + 17 + 39;
    const auto w     = make_post_weights(562u);
    const auto input = make_inputs(n, 563u);
    const auto key = to_device_bf16(input.key), value = to_device_bf16(input.value);
    auto a = to_device_f32(input.res), b = to_device_f32(input.res);
    const int stride = kHistory * kChannels;
    std::vector<float> state(4 * stride);
    fill_uniform(state, 564u, -.5f, .5f);
    auto base = to_device_f32(state), group = to_device_f32(state);
    DeviceBuffer scratch(ops::qwen4_ple_post_workspace_bytes(n, kHidden));
    const Tensor k(key.p, DType::BF16, {kChannels, n}), v(value.p, DType::BF16, {kHidden, n});
    Tensor x(a.p, DType::FP32, {kHidden, 4, n}), y(b.p, DType::FP32, {kHidden, 4, n});
    Tensor work(scratch.p, DType::FP32, {static_cast<int>(scratch.bytes / 4)});
    ops::Qwen4PlePrompt prompts[4]{};
    int first = 0, i = 0;
    for (int count : {1, 8, 17, 39}) {
        const int offset = (3 - i) * stride;
        prompts[i++]     = {static_cast<float*>(group.p) + offset, count};
        auto res         = x.slice(2, first, count);
        const ops::Qwen4PleConvState st{static_cast<float*>(base.p) + offset, stride, nullptr};
        ops::qwen4_ple_post(k.slice(1, first, count), v.slice(1, first, count), res, res, w.op, st,
                            {}, count, 1, work, nullptr);
        first += count;
    }
    const ops::Qwen4PleConvState st{static_cast<float*>(group.p), stride, nullptr};
    ops::qwen4_ple_post(k, v, y, y, w.op, st, {}, n, 1, work, nullptr, prompts);
    cuda_synchronize();
    return from_device<float>(a, input.res.size()) != from_device<float>(b, input.res.size()) ||
           from_device<float>(base, state.size()) != from_device<float>(group, state.size());
}

std::vector<History> random_history(int B, std::uint32_t seed, bool zero_first) {
    std::vector<History> h(static_cast<std::size_t>(B));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int b = 0; b < B; ++b) {
        h[std::size_t(b)].resize(std::size_t(kHistory) * kChannels);
        for (auto& x : h[std::size_t(b)]) { x = (zero_first && b == 0) ? 0.0 : double(dist(rng)); }
    }
    return h;
}

// Plain calls of T rows continuing one state: T at a sequence start (zero state) then more calls.
int post_chain_case(const std::vector<int>& calls, int B, bool fused, bool in_place,
                    std::uint32_t seed) {
    const PostWeights w = make_post_weights(seed);
    auto hist           = random_history(B, seed + 7, true);
    PostDevice d        = make_state(B, hist);
    int failures        = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const int T         = calls[i];
        const CallInputs in = make_inputs(T * B, seed + 100 + std::uint32_t(i));
        const PostOracle o  = post_oracle(w, in.key, in.value, in.res, T, B, nullptr, hist);
        std::vector<double> out;
        run_post(w, d, in, T, B, nullptr, fused, in_place, out, nullptr);
        const std::string label = "qwen4_ple_post T=" + std::to_string(T) +
                                  " B=" + std::to_string(B) + (fused ? " fused-kv" : "") +
                                  (in_place ? " in-place" : "") + " call " + std::to_string(i);
        failures += verify_pointwise(label, out, o.out, kPostOut);
        for (int b = 0; b < B; ++b) {
            failures += verify_pointwise(label + " state b" + std::to_string(b), state_of(d, b),
                                         hist[std::size_t(b)], kPostState);
        }
    }
    return failures;
}

int post_cuts_case() {
    constexpr int n  = 1 + 3 + 18 + 7 + 35;
    const auto w     = make_post_weights(641u);
    const auto input = make_inputs(n, 642u);
    const auto key = to_device_bf16(input.key), value = to_device_bf16(input.value);
    auto a = to_device_f32(input.res), b = to_device_f32(input.res);
    const int stride = kHistory * kChannels;
    std::vector<float> state(5 * stride);
    fill_uniform(state, 643u, -.5f, .5f);
    auto base = to_device_f32(state), group = to_device_f32(state);
    DeviceBuffer scratch(ops::qwen4_ple_post_workspace_bytes(n, kHidden));
    const Tensor k(key.p, DType::BF16, {kChannels, n}), v(value.p, DType::BF16, {kHidden, n});
    Tensor x(a.p, DType::FP32, {kHidden, 4, n}), y(b.p, DType::FP32, {kHidden, 4, n});
    Tensor work(scratch.p, DType::FP32, {static_cast<int>(scratch.bytes / 4)});
    DeviceContext context;
    ops::Qwen4PleCuts cuts{};
    int at = 0, i = 0;
    for (int count : {1, 3, 18, 7, 35}) {
        const int offset = (4 - i) * stride;
        if (i == 0 || i == 3) cuts.rows[cuts.count++].begin = at;
        auto& row     = cuts.rows[cuts.count - 1];
        auto* history = static_cast<float*>(base.p) + offset;
        if (row.count)
            CUDA_CHECK(cudaMemcpyAsync(history, history + stride, stride * sizeof(float),
                                       cudaMemcpyDeviceToDevice, context.stream));
        row.history[row.count] = static_cast<float*>(group.p) + offset;
        row.end[row.count++]   = at + count - row.begin;
        auto res               = x.slice(2, at, count);
        const ops::Qwen4PleConvState st{history, stride, nullptr};
        ops::qwen4_ple_post(k.slice(1, at, count), v.slice(1, at, count), res, res, w.op, st, {},
                            count, 1, work, context.stream);
        at += count;
        ++i;
    }
    const ops::Qwen4PleConvState st{static_cast<float*>(group.p), stride, nullptr, &cuts};
    ops::qwen4_ple_post(k, v, y, y, w.op, st, {}, n, 1, work, context.stream);
    context.synchronize();
    return from_device<float>(a, input.res.size()) != from_device<float>(b, input.res.size()) ||
           from_device<float>(base, state.size()) != from_device<float>(group, state.size());
}

// The conv's shape carries its layout: a taps-major [8192, 4] tensor (the GDN conv's layout, which
// the converter once wrote for PLE) is refused, not read as conv[k + 4 c].
int post_layout_case(std::uint32_t seed) {
    PostWeights w       = make_post_weights(seed);
    w.op.conv           = Tensor(w.dconv.p, DType::FP32, {kChannels, 4});
    auto hist           = random_history(1, seed + 7, true);
    PostDevice d        = make_state(1, hist);
    const CallInputs in = make_inputs(2, seed + 100);
    std::vector<double> out;
    try {
        run_post(w, d, in, 2, 1, nullptr, false, false, out, nullptr);
    } catch (const std::exception&) { return 0; }
    std::cout << "FAIL qwen4_ple_post accepted a taps-major [8192, 4] conv" << std::endl;
    return 1;
}

// Prefill in chunks equals one call: outputs and state bit for bit.
int post_chunked_case(const std::vector<int>& chunks, std::uint32_t seed) {
    const PostWeights w = make_post_weights(seed);
    int total           = 0;
    for (int c : chunks) { total += c; }
    const CallInputs all = make_inputs(total, seed + 1);
    std::vector<History> zero(1, History(std::size_t(kHistory) * kChannels, 0.0));
    PostDevice one = make_state(1, zero), parts = make_state(1, zero);
    std::vector<double> whole, pieces;
    run_post(w, one, all, total, 1, nullptr, false, false, whole, nullptr);
    int at = 0;
    for (int c : chunks) {
        CallInputs in;
        in.key.assign(all.key.begin() + std::ptrdiff_t(at) * kChannels,
                      all.key.begin() + std::ptrdiff_t(at + c) * kChannels);
        in.value.assign(all.value.begin() + std::ptrdiff_t(at) * kHidden,
                        all.value.begin() + std::ptrdiff_t(at + c) * kHidden);
        in.res.assign(all.res.begin() + std::ptrdiff_t(at) * kChannels,
                      all.res.begin() + std::ptrdiff_t(at + c) * kChannels);
        std::vector<double> out;
        run_post(w, parts, in, c, 1, nullptr, false, false, out, nullptr);
        pieces.insert(pieces.end(), out.begin(), out.end());
        at += c;
    }
    std::string label = "qwen4_ple_post chunked";
    for (int c : chunks) { label += " " + std::to_string(c); }
    return verify_exact((label + " out").c_str(), pieces, whole) +
           verify_exact((label + " state").c_str(), state_of(parts, 0), state_of(one, 0));
}

// A speculative round: rows on a tree (or a chain given as parents), the state unchanged by the
// call, then qwen4_ple_commit at each sequence's tip; then a plain call continues from it.
int post_round_case(int T, int B, bool tree, std::uint32_t seed, bool implicit = false) {
    const PostWeights w = make_post_weights(seed);
    auto hist           = random_history(B, seed + 3, false);
    PostDevice d        = make_state(B, hist);
    std::mt19937 rng(seed);
    std::vector<std::int32_t> parents(std::size_t(T) * B), tips(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            parents[std::size_t(b) * T + t] =
                tree ? (t == 0 ? -1 : std::int32_t(rng() % std::uint32_t(t + 1)) - 1) : t - 1;
        }
        tips[std::size_t(b)] = b == 1 ? -1 : std::int32_t(rng() % std::uint32_t(T));
        if (!tree && B >= 3) {
            if (b == 0) tips[0] = 0;
            if (b == 2) tips[2] = T - 1;
        }
    }
    const CallInputs in = make_inputs(T * B, seed + 11);
    auto oracle_hist    = hist;
    const PostOracle o  = post_oracle(w, in.key, in.value, in.res, T, B, &parents, oracle_hist);
    std::vector<double> out, normalized;
    run_post(w, d, in, T, B, implicit ? nullptr : &parents, implicit, implicit, out, &normalized);
    const std::string label = std::string("qwen4_ple_post round ") + (tree ? "tree" : "chain") +
                              " T=" + std::to_string(T) + " B=" + std::to_string(B);
    int failures = verify_pointwise(label, out, o.out, kPostOut);
    failures += verify_pointwise(label + " normalized", normalized, o.u, kPostState);
    for (int b = 0; b < B; ++b) {
        failures += verify_pointwise(label + " state kept b" + std::to_string(b), state_of(d, b),
                                     hist[std::size_t(b)], {0, 0});
    }
    // commit: the nine u along each accepted branch; the token history along the same branch
    std::vector<std::int32_t> tokens(std::size_t(T) * B), history(std::size_t(2) * d.nslots);
    for (auto& t : tokens) { t = std::int32_t(rng() % 248320); }
    for (auto& t : history) { t = std::int32_t(rng() % 248320); }
    auto dnorm = to_device_f32(std::vector<float>(normalized.begin(), normalized.end()));
    auto dpar = to_device_i32(parents), dtips = to_device_i32(tips), dtok = to_device_i32(tokens),
         dhist = to_device_i32(history);
    ops::Qwen4PleConvState st{static_cast<float*>(d.state.p), std::int64_t(kHistory) * kChannels,
                              static_cast<const std::int32_t*>(d.slots.p)};
    ops::qwen4_ple_commit(st, Tensor(dnorm.p, DType::FP32, {kChannels, T * B}),
                          tree ? static_cast<const std::int32_t*>(dpar.p) : nullptr,
                          static_cast<const std::int32_t*>(dtips.p), T, B,
                          static_cast<const std::int32_t*>(dtok.p),
                          static_cast<std::int32_t*>(dhist.p), 2, nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> expected_history = history;
    for (int b = 0; b < B; ++b) {
        const int tip = tips[std::size_t(b)];
        if (tip < 0) { continue; }
        std::vector<std::int32_t> tok_branch; // newest first
        for (int r = tip; r >= 0; r = parents[std::size_t(b) * T + r]) {
            tok_branch.push_back(tokens[std::size_t(b) * T + r]);
        }
        History next(std::size_t(kHistory) * kChannels);
        for (int m = 0; m < kHistory; ++m) {
            const int dist = kHistory - 1 - m;
            int cur = tip, outside = 0;
            for (int i = 1; i <= dist; ++i) {
                const int p = parents[std::size_t(b) * T + cur];
                if (p < 0) {
                    outside = dist - i + 1;
                    break;
                }
                cur = p;
            }
            for (int c = 0; c < kChannels; ++c) {
                next[std::size_t(m) * kChannels + c] =
                    outside == 0
                        ? normalized[(std::size_t(b) * T + cur) * kChannels + c]
                        : hist[std::size_t(b)][std::size_t(kHistory - outside) * kChannels + c];
            }
        }
        hist[std::size_t(b)]    = next;
        const std::size_t slot  = std::size_t(d.slot_of[std::size_t(b)]);
        const std::int32_t old0 = history[slot * 2], old1 = history[slot * 2 + 1];
        std::vector<std::int32_t> seq = tok_branch; // newest first
        seq.push_back(old0);
        seq.push_back(old1);
        expected_history[slot * 2]     = seq[0];
        expected_history[slot * 2 + 1] = seq[1];
    }
    for (int b = 0; b < B; ++b) {
        failures += verify_pointwise(label + " commit b" + std::to_string(b), state_of(d, b),
                                     hist[std::size_t(b)], {0, 0});
    }
    failures += verify_exact((label + " commit token history").c_str(),
                             from_device_i32(dhist, history.size()), expected_history);
    // a plain call continues from the committed state
    const CallInputs next_in = make_inputs(B, seed + 21);
    const PostOracle on =
        post_oracle(w, next_in.key, next_in.value, next_in.res, 1, B, nullptr, hist);
    std::vector<double> next_out;
    run_post(w, d, next_in, 1, B, nullptr, false, false, next_out, nullptr);
    failures += verify_pointwise(label + " after commit", next_out, on.out, kPostOut);
    return failures;
}

// ---------------------------------------------------------------------------------------------
// the projections: ple_key and ple_value as one BF16 [10240, 2048] parent through ops::linear

int linear_case(int T, std::uint32_t seed) {
    const auto host = direct_bf16_weight::make_patterned(10240, 2048, seed);
    DeviceBuffer dw(host.bits.size() * 2);
    dw.copy_from_host(host.bits.data(), host.bits.size() * 2);
    const Weight w = host.device_weight(dw.p);
    std::vector<float> x(std::size_t(2048) * T);
    fill_uniform(x, seed + 1, -1.0f, 1.0f);
    round_to_bf16(x);
    auto dx = to_device_bf16(x);
    DeviceBuffer dout(std::size_t(10240) * T * 2);
    Tensor tx(dx.p, DType::BF16, {2048, T}), tout(dout.p, DType::BF16, {10240, T});
    ops::linear(tx, w, tout, nullptr);
    cuda_synchronize();
    std::vector<double> expected(std::size_t(10240) * T);
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < 10240; ++n) {
            double acc = 0;
            for (int k = 0; k < 2048; ++k) {
                acc += double(bf16_to_f32(host.bits[std::size_t(n) * 2048 + k])) *
                       x[std::size_t(t) * 2048 + k];
            }
            expected[std::size_t(t) * 10240 + n] = acc;
        }
    }
    return verify_pointwise("linear BF16 [10240,2048] T=" + std::to_string(T),
                            from_device_bf16(dout, expected.size()), expected, {2e-3, 8e-3});
}

// ---------------------------------------------------------------------------------------------
// --time: graph-replayed kernel times

double graph_us(const std::function<void(cudaStream_t)>& body, int chain = 20, int reps = 200) {
    cudaStream_t st;
    cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "capture");
    for (int i = 0; i < chain; ++i) { body(st); }
    cuda_check(cudaStreamEndCapture(st, &g), "end capture");
    cuda_check(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    for (int i = 0; i < 3; ++i) { cuda_check(cudaGraphLaunch(ge, st), "launch"); }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < reps; ++i) { cuda_check(cudaGraphLaunch(ge, st), "launch"); }
    cudaEventRecord(b, st);
    cuda_check(cudaEventSynchronize(b), "sync");
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaStreamDestroy(st);
    return double(ms) * 1000.0 / (double(reps) * chain);
}

// The published table's size (160003584 rows, IQ4_NL GgmlPlanes, 11.5 GB) in mapped pinned host
// memory, with the published hash: what one embed call costs read in place over PCIe.
// A decode graph's companion keeps its SMs until the graph ends, and a wide window's grid must not
// wait for them.
int post_beside_companion() {
    constexpr int kRows = 64;
    const PostWeights w = make_post_weights(113);
    DeviceBuffer kv(std::size_t(kRows) * 5 * kHidden * 2), res(std::size_t(kRows) * kChannels * 4),
        state(std::size_t(kHistory) * kChannels * 4),
        work(ops::qwen4_ple_post_workspace_bytes(kRows, kHidden));
    const Tensor all(kv.p, DType::BF16, {5 * kHidden, kRows});
    Tensor residual(res.p, DType::FP32, {kHidden, 4, kRows});
    return check_cooperative_grids("qwen4_ple_post", [&](const DeviceContext& device) {
        ops::qwen4_ple_post(all.slice(0, 0, kChannels), all.slice(0, kChannels, kHidden), residual,
                            residual, w.op, {static_cast<float*>(state.p), 0, nullptr}, {}, kRows,
                            1, Tensor(work.p, DType::FP32, {std::int32_t(work.bytes / 4)}),
                            device.stream);
    });
}

void time_host_table() {
    const std::int64_t rows = 160003584;
    const std::size_t codes = std::size_t(rows) * 64, scales_at = (codes + 255) / 256 * 256;
    const std::size_t bytes = scales_at + std::size_t(rows) * 8;
    void* pinned            = nullptr;
    if (cudaHostAlloc(&pinned, bytes, cudaHostAllocMapped) != cudaSuccess) {
        std::cout << "time host table: pinning " << bytes << " bytes failed\n";
        cudaGetLastError();
        return;
    }
    std::memset(pinned, 0x11, bytes);
    void* mapped = nullptr;
    cuda_check(cudaHostGetDevicePointer(&mapped, pinned, 0), "cudaHostGetDevicePointer");
    Weight w{};
    w.qtype    = QType::GGML_IQ4_NL;
    w.layout   = QuantLayout::GgmlPlanes;
    w.qdata    = mapped;
    w.scales   = static_cast<const std::uint8_t*>(mapped) + scales_at;
    w.n        = std::int32_t(rows);
    w.k        = 128;
    w.shape[0] = w.padded_shape[0] = w.n;
    w.shape[1] = w.padded_shape[1] = 128;
    w.ndim                         = 2;
    const RefHparams hp;
    for (int T : {1, 8, 64, 2048}) {
        std::vector<std::int32_t> ctx(std::size_t(T) * 3);
        std::mt19937 rng(static_cast<std::uint32_t>(T));
        for (auto& t : ctx) { t = std::int32_t(rng() % 248320); }
        auto dctx = to_device_i32(ctx);
        DeviceBuffer emb(std::size_t(T) * 2048 * 2);
        Tensor temb(emb.p, DType::BF16, {2048, T});
        ops::Qwen4PleTokens tk;
        tk.context = static_cast<const std::int32_t*>(dctx.p);
        // the same rows every replay (the probe in kernel-proposals.md moves them between calls)
        const double us = graph_us(
            [&](cudaStream_t s) { ops::qwen4_ple_embed(op_hash(hp), tk, T, w, 1.0f, temb, s); }, 20,
            T >= 2048 ? 10 : 100);
        std::cout << "time T=" << T << ": embed from the 11.5 GB host-mapped table " << us
                  << " us\n";
    }
    cudaFreeHost(pinned);
}

void time_kernels() {
    const RefHparams hp = small_hparams();
    const Table table   = make_table(QType::GGML_IQ4_NL, 17000, 5);
    DeviceBuffer dtable(table.bytes());
    dtable.copy_from_host(table.host(), table.bytes());
    const Weight tw     = table.device(dtable.p);
    const PostWeights w = make_post_weights(9);
    const auto bf       = direct_bf16_weight::make_patterned(10240, 2048, 3);
    DeviceBuffer dw(bf.bits.size() * 2);
    dw.copy_from_host(bf.bits.data(), bf.bits.size() * 2);
    const Weight lw = bf.device_weight(dw.p);
    for (int T : {1, 8, 64}) {
        std::vector<std::int32_t> ctx(std::size_t(T) * 3);
        for (auto& t : ctx) { t = std::int32_t(std::rand() % 248320); }
        auto dctx = to_device_i32(ctx);
        DeviceBuffer emb(std::size_t(T) * 2048 * 2), kv(std::size_t(T) * 10240 * 2),
            res(std::size_t(T) * kChannels * 4), state(std::size_t(kHistory) * kChannels * 4),
            work(ops::qwen4_ple_post_workspace_bytes(T, kHidden)),
            norm(std::size_t(T) * kChannels * 4);
        kv.fill(0);
        res.fill(0);
        state.fill(0);
        std::vector<std::int32_t> parents(static_cast<std::size_t>(T)), tips{T - 1};
        for (int t = 0; t < T; ++t) { parents[std::size_t(t)] = t - 1; }
        auto dpar = to_device_i32(parents), dtips = to_device_i32(tips);
        ops::Qwen4PleTokens tk;
        tk.context = static_cast<const std::int32_t*>(dctx.p);
        Tensor temb(emb.p, DType::BF16, {2048, T}), tkv(kv.p, DType::BF16, {10240, T});
        const Tensor tk8 = tkv.slice(0, 0, kChannels), tv = tkv.slice(0, kChannels, kHidden);
        Tensor tres(res.p, DType::FP32, {kHidden, 4, T});
        const Tensor twork(work.p, DType::FP32, {std::int32_t(work.bytes / 4)});
        ops::Qwen4PleConvState st{static_cast<float*>(state.p), 0, nullptr};
        ops::Qwen4PleRound round{static_cast<const std::int32_t*>(dpar.p),
                                 static_cast<float*>(norm.p)};
        const double t_embed = graph_us(
            [&](cudaStream_t s) { ops::qwen4_ple_embed(op_hash(hp), tk, T, tw, 1.0f, temb, s); });
        const double t_linear = graph_us([&](cudaStream_t s) { ops::linear(temb, lw, tkv, s); });
        const double t_post   = graph_us([&](cudaStream_t s) {
            ops::qwen4_ple_post(tk8, tv, tres, tres, w.op, st, {}, T, 1, twork, s);
        });
        const double t_round  = graph_us([&](cudaStream_t s) {
            ops::qwen4_ple_post(tk8, tv, tres, tres, w.op, st, round, T, 1, twork, s);
        });
        const double t_commit = graph_us([&](cudaStream_t s) {
            ops::qwen4_ple_commit(st, Tensor(norm.p, DType::FP32, {kChannels, T}),
                                  static_cast<const std::int32_t*>(dpar.p),
                                  static_cast<const std::int32_t*>(dtips.p), T, 1, nullptr, nullptr,
                                  0, s);
        });
        std::cout << "time T=" << T << ": embed(device IQ4_NL) " << t_embed << " us, linear "
                  << "[10240,2048] BF16 " << t_linear << " us, post " << t_post
                  << " us, post(round) " << t_round << " us, commit " << t_commit << " us\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--time") {
        time_kernels();
        time_host_table();
        return 0;
    }
    int failures = 0;
    RefHparams hp;
    failures += hash_context_case(hp, "qwen4_ple_rows image");
    RefHparams no_image = hp;
    no_image.image      = 0; // a file without image_token_id: images hash (and cut) as EOS
    failures += hash_context_case(no_image, "qwen4_ple_rows no-image");
    failures += hash_chain_case(hp, 8, 3, false, 31u);
    failures += hash_chain_case(hp, 8, 3, true, 37u);
    failures += hash_chain_case(hp, 1, 2, true, 41u);
    for (QType q : {QType::GGML_IQ4_NL, QType::GGML_Q5_1, QType::Q8_G32_FP16, QType::BF16}) {
        failures += gather_case(q, 3, false, 51u);
        failures += gather_case(q, 64, false, 53u);
    }
    failures += gather_case(QType::GGML_IQ4_NL, 8, true, 57u);
    failures += gather_case(QType::Q8_G32_FP16, 8, true, 59u);
    failures += post_joint_case();
    // plain calls: a sequence start, then decode steps and a verify-width call on one state
    failures += post_chain_case({1, 1, 3, 8}, 1, false, false, 61u);
    failures += post_chain_case({3, 1, 8}, 3, true, true, 67u);
    failures += post_chain_case({64}, 1, true, false, 71u);
    failures += post_chain_case({64, 1}, 3, false, true, 73u);
    // Cross the oldest tap twice with distinct live slots, then consume
    // all nine saved planes through a multi-row continuation.
    failures += post_chain_case({3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9}, 6, true, true, 14635u);
    failures += post_layout_case(77u);
    failures += post_cuts_case();
    failures += post_chunked_case({5, 16, 1, 42}, 79u);
    failures += post_chunked_case({7, 9, 2, 30, 1}, 83u);
    for (int width : {3, 4, 5, 16, 64}) {
        failures += post_round_case(width, 4, false, 702u + width);
    }
    failures += post_round_case(8, 1, false, 89u);
    failures += post_round_case(1, 3, false, 92u);
    failures += post_round_case(24, 4, false, 93u);
    // Last accepted tip leaves one old plane, none, or drops a new plane.
    for (int n : {8, 9, 10}) { failures += post_round_case(n, 4, false, 109u + n); }
    // Above 32768 channel-sequences. First, skipped and final tips,
    // a partial old window, then a continuation on the same state.
    failures += post_round_case(5, 5, false, 129u);
    failures += post_round_case(11, 8, false, 137u);
    failures += post_round_case(5, 5, true, 139u);
    failures += post_round_case(8, 3, true, 97u);
    failures += post_round_case(3, 3, true, 101u);
    failures += linear_case(1, 103u);
    failures += linear_case(8, 107u);
    failures += post_beside_companion();
    // The full call shares row factors, its chunks sum them at each tap.
    failures += post_chunked_case({63, 64, 1}, 111u);
    // Each residue reads a different part of nonzero history. Use an
    // incomplete final tile and consume the resulting state in a new call.
    failures += post_chain_case({8, 133, 2, 11}, 2, true, true, 19532u);
    failures += post_chunked_case({37, 7, 85}, 19533u);
    // Qwen3.8-Flash-Next: H 2560 (10 chunks a stream), 160-value table rows (a second pass of 8
    // lanes).
    kHidden   = 2560;
    kChannels = 4 * kHidden;
    kDim      = 160;
    for (QType q : {QType::GGML_IQ4_NL, QType::GGML_Q5_1, QType::Q8_G32_FP16, QType::BF16}) {
        failures += gather_case(q, 5, false, 151u);
        failures += gather_case(q, 17, false, 152u);
        failures += gather_case(q, 32, false, 153u);
        failures += gather_case(q, 33, false, 154u);
        failures += gather_case(q, 5, true, 155u);
    }
    failures += gather_case(QType::GGML_IQ4_NL, 8, true, 157u);
    failures += post_chain_case({1, 1, 3, 8}, 1, false, false, 161u);
    failures += post_chain_case({3, 1, 8}, 3, true, true, 167u);
    failures += post_chunked_case({5, 16, 1, 42}, 179u);
    failures += post_round_case(8, 3, true, 197u);
    failures += post_round_case(32, 4, false, 198u, true);
    failures += post_round_case(3, 5, false, 214u, true);
    failures += post_chunked_case({1, 128, 8, 9}, 199u);
    failures += post_round_case(5, 3, false, 742u);
    failures += post_round_case(4, 4, false, 743u);
    failures += post_round_case(7, 8, false, 744u, true);
    failures += post_round_case(48, 3, true, 200u);
    failures += post_chunked_case({51, 51, 1}, 217u);
    // A legal width not covered by either constant-bound loop.
    kHidden   = 7 * 256;
    kChannels = 4 * kHidden;
    failures += post_chunked_case({3, 5, 9}, 223u);
    std::cout << (failures ? "FAIL" : "OK") << " qwen4_ple\n";
    return failures ? 1 : 0;
}
