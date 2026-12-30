// The exact mode's promise on a small Qwen4 (ActivationMode::Exact, #1652): a token gets the same
// bytes whatever call carries it. The model is made here, as a llama.cpp GGUF of random weights
// that ninferno-convert's library converts: the published kernel geometry at a quarter of the
// hidden width, three GatedDeltaNet layers (one with the n-gram table) and one of sparse attention,
// the MTP block. No file, no network.
//   - score_tokens: targets that see more keys than a row selects, in a prompt's chunks and 1, 6,
//     17, 64 and 128 tokens a call, and in chunks of 128: the same log-probabilities;
//   - generate: eight prompts alone, four and eight at once, plain and with MTP: the same tokens
//     and log-probabilities;
//   - a prompt closed while it is read and sent again, plain and with MTP: it goes on from what was
//     read, with the tokens and log-probabilities of a cold run;
//   - a turn that ends inside the drafts its last round accepted: the next one goes on from what is
//     kept of it, with the tokens and log-probabilities of a cold run.
//   - experts whose up matrices have a format of their own (ops::MoeWeights::up), which hold the
//     very weights of a file with one format: the same scores but for a rounding, and the promise
//     of the first line kept.
// And the default mode's over INT8 keys (DECISIONS 163): a prompt that passes the context whose
// keys a row selects all of, in calls of any width above 64 tokens, the same log-probabilities.

#include "convert/convert.h"
#include "convert_native/gguf_writer.h"
#include "ninferno/engine.h"
#include "ninferno/ops/prefill_routes.h"
#include "support/engine_options.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using ninferno::TokenId;

constexpr int H = 512, kLayers = 4;
constexpr int kVocab = 512, kPlain = 508; // the last four are control tokens
constexpr int kHeads = 16, kKvHeads = 2, kHeadDim = 256;
constexpr int kKeyHeads = 16, kKeyDim = 128, kValueHeads = 32, kValueDim = 128, kTaps = 4;
constexpr int kExperts = 8, kTopExperts = 2, kFfn = 512;
constexpr int kStreams = 4, kRank = 256, HC = kStreams * H;
constexpr int kIndexHeads = 4, kIndexDim = 128, kCompress = 4;
constexpr int kWord     = 300; // of the two that `two_words` answers with
constexpr int kPleHeads = 16, kPleDim = H / kPleHeads, kPleRows = 25, kPleTaps = 4;

int failures = 0;

void check(bool condition, const std::string& message) {
    std::cout << (condition ? "ok: " : "FAIL: ") << message << '\n';
    failures += condition ? 0 : 1;
}

// The GGUF's tensors: uniform random values, or random Q8_0 / Q4_K blocks, of a given size.
class Model {
public:
    ninferno::convert::testing::GgufWriter gguf;

    void f32(const std::string& name, std::vector<std::uint64_t> ne, float low, float high) {
        std::vector<std::uint8_t> bytes(count(ne) * 4);
        for (std::size_t i = 0; i < bytes.size(); i += 4) { put(bytes, i, uniform(low, high)); }
        gguf.tensor(name, ne, 0, bytes);
    }

    void f16(const std::string& name, std::vector<std::uint64_t> ne, float low, float high) {
        std::vector<std::uint8_t> bytes(count(ne) * 2);
        for (std::size_t i = 0; i < bytes.size(); i += 2) {
            put(bytes, i, half(uniform(low, high)));
        }
        gguf.tensor(name, ne, 1, bytes);
    }

    void bf16(const std::string& name, std::vector<std::uint64_t> ne, float size) {
        std::vector<std::uint8_t> bytes(count(ne) * 2);
        for (std::size_t i = 0; i < bytes.size(); i += 2) {
            put(bytes, i,
                static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(uniform(-size, size)) >>
                                           16));
        }
        gguf.tensor(name, ne, 30, bytes);
    }

    // Codes -127..127, one of them at the end of the range, as ggml's quantizer leaves a block.
    // `two_words`: row kWord is a dozen times as large and the next one its negative.
    void q8(const std::string& name, std::vector<std::uint64_t> ne, float size,
            bool two_words = false) {
        std::vector<std::uint8_t> bytes(count(ne) / 32 * 34);
        for (std::size_t i = 0; i < bytes.size(); i += 34) {
            put(bytes, i, half(size / 127.0F * uniform(0.7F, 1.0F)));
            for (int j = 0; j < 32; ++j) {
                bytes[i + 2 + j] =
                    static_cast<std::uint8_t>(j == 5 ? 127 : int(next() % 255) - 127);
            }
        }
        if (two_words) {
            const std::size_t row = ne[0] / 32 * 34;
            for (std::size_t i = kWord * row; i < (kWord + 1) * row; i += 34) {
                put(bytes, i, half(12.0F * size / 127.0F));
                put(bytes, i + row, half(12.0F * size / 127.0F));
                for (std::size_t j = i + 2; j < i + 34; ++j) {
                    bytes[j + row] = static_cast<std::uint8_t>(-static_cast<int>(bytes[j]));
                }
            }
        }
        gguf.tensor(name, ne, 8, bytes);
    }

    // d and dmin such that the sixteen codes lie about zero.
    void q4k(const std::string& name, std::vector<std::uint64_t> ne, float size) {
        std::vector<std::uint8_t> bytes(count(ne) / 256 * 144);
        for (std::size_t i = 0; i < bytes.size(); i += 144) {
            const float d = size / 500.0F * uniform(0.7F, 1.0F);
            put(bytes, i, half(d));
            put(bytes, i + 2, half(7.5F * d));
            for (int j = 4; j < 144; ++j) { bytes[i + j] = static_cast<std::uint8_t>(next()); }
        }
        gguf.tensor(name, ne, 12, bytes);
    }

    // Weights that Q4_K and Q8_0 both hold to the bit, written as either: each 32 of them are
    // s (2 c - 15) with sixteen codes c and s a small multiple of a power of two.
    void q4k_or_q8(const std::string& name, std::vector<std::uint64_t> ne, bool as_q8) {
        const std::size_t blocks = count(ne) / 256;
        std::vector<std::uint8_t> q4(blocks * 144), q8(blocks * 8 * 34);
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint8_t* k = q4.data() + b * 144;
            put(q4, b * 144, half(0x1p-13F));
            put(q4, b * 144 + 2, half(7.5F * 0x1p-13F));
            for (int part = 0; part < 8; ++part) {
                const std::uint32_t scale = 32 + next() % 32; // six bits, the minimum's the same
                const int at              = part & 3;
                if (part < 4) {
                    k[4 + at] |= static_cast<std::uint8_t>(scale);
                    k[8 + at] |= static_cast<std::uint8_t>(scale);
                } else {
                    k[4 + at] |= static_cast<std::uint8_t>(scale >> 4 << 6);
                    k[8 + at] |= static_cast<std::uint8_t>(scale >> 4 << 6);
                    k[12 + at] = static_cast<std::uint8_t>((scale & 15) * 17);
                }
                const std::size_t q = (b * 8 + part) * 34;
                put(q8, q, half(static_cast<float>(scale) * 0x1p-14F));
                for (int j = 0; j < 32; ++j) {
                    const int code = static_cast<int>(next() % 16);
                    k[16 + part / 2 * 32 + j] |=
                        static_cast<std::uint8_t>((part & 1) != 0 ? code << 4 : code);
                    q8[q + 2 + j] = static_cast<std::uint8_t>(2 * code - 15);
                }
            }
        }
        gguf.tensor(name, ne, as_q8 ? 8 : 12, as_q8 ? q8 : q4);
    }

    std::uint32_t next() {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return state_ >> 7;
    }

private:
    static std::size_t count(const std::vector<std::uint64_t>& ne) {
        std::size_t n = 1;
        for (const auto v : ne) { n *= v; }
        return n;
    }

    template <typename T>
    static void put(std::vector<std::uint8_t>& bytes, std::size_t at, T value) {
        std::memcpy(bytes.data() + at, &value, sizeof(T));
    }

    float uniform(float low, float high) {
        return low + (high - low) * static_cast<float>(next() & 0xFFFFFF) / 16777216.0F;
    }

    // Binary16 of a value whose magnitude is a normal of it, or below: zero.
    static std::uint16_t half(float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        const int e     = static_cast<int>(bits >> 23 & 0xFF) - 112;
        const auto sign = static_cast<std::uint16_t>(bits >> 16 & 0x8000);
        if (e <= 0) { return sign; }
        return static_cast<std::uint16_t>(sign | e << 10 | (bits >> 13 & 0x3FF));
    }

    std::uint32_t state_ = 2463534242U;
};

void mixer(Model& m, const std::string& site) {
    m.f32(site + "_norm.weight", {HC}, 0.8F, 1.2F);
    m.q8(site + "_down_inject.weight", {HC, kRank + kStreams}, 0.15F);
    m.q8(site + "_up.weight", {kRank, HC}, 0.2F);
}

// The experts' up matrices: like the gates', or weights that two formats hold alike, in either.
enum class Ups { Q4, SharedQ4, SharedQ8 };

void block(Model& m, int index, bool attends, bool ple, Ups ups) {
    const std::string s = "blk." + std::to_string(index) + ".";
    mixer(m, s + "hc_attn");
    mixer(m, s + "hc_ffn");
    if (attends) {
        m.q4k(s + "attn_q.weight", {H, 2 * kHeads * kHeadDim}, 0.08F);
        m.q4k(s + "attn_k.weight", {H, kKvHeads * kHeadDim}, 0.08F);
        m.q4k(s + "attn_v.weight", {H, kKvHeads * kHeadDim}, 0.08F);
        m.q4k(s + "attn_output.weight", {kHeads * kHeadDim, H}, 0.05F);
        m.f32(s + "attn_q_norm.weight", {kHeadDim}, 0.8F, 1.2F);
        m.f32(s + "attn_k_norm.weight", {kHeadDim}, 0.8F, 1.2F);
        m.q8(s + "indexer.q_proj.weight", {H, kIndexHeads * kIndexDim}, 0.08F);
        m.q8(s + "indexer.k_proj.weight", {H, kIndexDim}, 0.08F);
        m.f32(s + "indexer.q_norm.weight", {kIndexDim}, 0.8F, 1.2F);
        m.f32(s + "indexer.k_norm.weight", {kIndexDim}, 0.8F, 1.2F);
    } else {
        constexpr int keys = kKeyHeads * kKeyDim, values = kValueHeads * kValueDim;
        m.q4k(s + "attn_qkv_gate.weight", {H, 2 * keys + 2 * values}, 0.08F);
        m.q8(s + "ssm_beta_alpha.weight", {H, 2 * kValueHeads}, 0.08F);
        m.q4k(s + "ssm_out.weight", {values, H}, 0.05F);
        m.f32(s + "ssm_norm.weight", {kValueDim}, 0.8F, 1.2F);
        m.f32(s + "ssm_conv1d.weight", {kTaps, 2 * keys + values}, -0.6F, 0.6F);
        m.f32(s + "ssm_a", {kValueHeads}, -8.0F, -1.0F);
        m.f32(s + "ssm_dt.bias", {kValueHeads}, -4.0F, -1.0F);
    }
    if (ple) {
        m.q8(s + "ple_key.weight", {H, HC}, 0.08F);
        m.q8(s + "ple_value.weight", {H, H}, 0.08F);
        for (const char* norm : {"key", "query", "conv"}) {
            m.f32(s + "ple_norm_" + norm + ".weight", {HC}, 0.8F, 1.2F);
        }
        m.f16(s + "ple_conv1d.weight", {kPleTaps, HC}, -0.5F, 0.5F);
    }
    m.bf16(s + "ffn_gate_inp.weight", {H, kExperts}, 0.2F);
    m.f32(s + "ffn_gate_inp_shexp.weight", {H}, -0.1F, 0.1F);
    for (const char* role : {"gate", "up", "down"}) {
        m.q4k(s + "ffn_" + role + "_shexp.weight", {H, kFfn}, 0.08F);
        const std::string bank = s + "ffn_" + role + "_exps.weight";
        if (ups != Ups::Q4 && std::string_view(role) == "up") {
            m.q4k_or_q8(bank, {H, kFfn, kExperts}, ups == Ups::SharedQ8);
        } else {
            m.q4k(bank, {H, kFfn, kExperts}, 0.08F);
        }
    }
}

// `two_words`: whatever the model reads, it and its MTP block nearly always say one of two words.
void write_model(const fs::path& path, bool two_words, Ups ups) {
    static_assert(H == kFfn); // a down projection's shape is a gate's
    Model m;
    auto& g             = m.gguf;
    const std::string a = "qwen4exp.";
    g.kv_str("general.architecture", "qwen4exp");
    const std::pair<const char*, std::uint32_t> numbers[] = {
        {"block_count", kLayers + 1},
        {"context_length", 65536},
        {"embedding_length", H},
        {"attention.head_count", kHeads},
        {"attention.head_count_kv", kKvHeads},
        {"attention.key_length", kHeadDim},
        {"attention.value_length", kHeadDim},
        {"expert_count", kExperts},
        {"expert_used_count", kTopExperts},
        {"expert_feed_forward_length", kFfn},
        {"expert_shared_feed_forward_length", kFfn},
        {"nextn_predict_layers", 1},
        {"ssm.conv_kernel", kTaps},
        {"ssm.state_size", kKeyDim},
        {"ssm.group_count", kKeyHeads},
        {"ssm.time_step_rank", kValueHeads},
        {"ssm.inner_size", kValueHeads * kValueDim},
        {"full_attention_interval", kLayers},
        {"rope.dimension_count", kHeadDim / 4},
        {"hyper_connection.count", kStreams},
        {"hyper_connection.low_rank", kRank},
        {"attention.indexer.head_count", kIndexHeads},
        {"attention.indexer.key_length", kIndexDim},
        {"attention.indexer.top_k", 2048},
        {"ple.ngram_size", 3},
        {"ple.heads_per_ngram", kPleHeads / 2},
        {"ple.conv_kernel", kPleTaps},
        {"ple.eos_token_id", kPlain},
        {"ple.image_token_id", kPlain + 3},
        {"embedding_length_per_layer_input", kPleDim}};
    for (const auto& [key, value] : numbers) { g.kv_u32(a + key, value); }
    g.kv_f32(a + "rope.freq_base", 10000000.0F);
    g.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6F);
    g.kv_arr_i32(a + "rope.dimension_sections", {11, 11, 10, 0});
    g.kv_arr_bool(a + "attention.recurrent_layers", {true, true, true, false, false});
    g.kv_arr_i32(a + "attention.compress_ratios", {0, 0, 0, kCompress, kCompress});
    g.kv_arr_i32(a + "ple.layers", {1});
    g.kv_arr_i32(a + "ple.layer_multipliers", {1, 1000003, 999999937});
    std::vector<std::int32_t> offsets;
    for (int h = 0; h < kPleHeads; ++h) { offsets.push_back(kPleRows * h); }
    g.kv_arr_i32(a + "ple.head_offsets", offsets);
    g.kv_arr_i32(a + "ple.head_vocab_sizes", std::vector<std::int32_t>(kPleHeads, kPleRows));

    // GPT-2's byte pieces, two merges, unused words and, past them, the control tokens.
    std::vector<std::string> tokens;
    for (int byte = 0, next = 256; byte < 256; ++byte) {
        const bool printable =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = printable ? byte : next++;
        std::string piece;
        if (code < 128) {
            piece = static_cast<char>(code);
        } else {
            piece += static_cast<char>(0xC0 | code >> 6);
            piece += static_cast<char>(0x80 | (code & 63));
        }
        tokens.push_back(piece);
    }
    tokens.insert(tokens.end(), {"he", "th"});
    while (tokens.size() < kPlain) { tokens.push_back("word" + std::to_string(tokens.size())); }
    tokens.insert(tokens.end(), {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>"});
    std::vector<std::int32_t> types(kPlain, 1);
    types.insert(types.end(), kVocab - kPlain, 3);
    g.kv_str("tokenizer.ggml.model", "gpt2");
    g.kv_str("tokenizer.ggml.pre", "qwen4");
    g.kv_arr_str("tokenizer.ggml.tokens", tokens);
    g.kv_arr_i32("tokenizer.ggml.token_type", types);
    g.kv_arr_str("tokenizer.ggml.merges", {"h e", "t h"});
    g.kv_u32("tokenizer.ggml.bos_token_id", kPlain);
    g.kv_u32("tokenizer.ggml.eos_token_id", kPlain + 2);
    g.kv_u32("tokenizer.ggml.padding_token_id", kPlain);
    g.kv_str("tokenizer.chat_template", "{% for m in messages %}<|im_start|>{{ m['content'] }}"
                                        "<|im_end|>{% endfor %}\n");

    m.bf16("token_embd.weight", {H, kVocab}, 1.0F);
    m.q8("output.weight", {H, kVocab}, 0.3F, two_words);
    m.f32("output_hc_norm.weight", {HC}, 0.8F, 1.2F);
    m.q8("output_hc_down.weight", {HC, kRank}, 0.15F);
    m.q8("output_hc_up.weight", {kRank, HC}, 0.2F);
    m.q8("per_layer_token_embd.weight", {kPleDim, kPleHeads * kPleRows}, 1.0F);
    for (int i = 0; i < kLayers; ++i) { block(m, i, i == kLayers - 1, i == 1, ups); }
    block(m, kLayers, true, false, ups);
    const std::string mtp = "blk." + std::to_string(kLayers) + ".nextn.";
    m.q8(mtp + "eh_proj.weight", {2 * H, H}, 0.06F);
    m.f32(mtp + "enorm.weight", {H}, 0.8F, 1.2F);
    m.f32(mtp + "hnorm.weight", {HC}, 0.8F, 1.2F);
    m.f32(mtp + "hc_head_norm.weight", {HC}, 0.8F, 1.2F);
    m.q8(mtp + "hc_head_down.weight", {HC, kRank}, 0.15F);
    m.q8(mtp + "hc_head_up.weight", {kRank, HC}, 0.2F);

    const auto bytes = g.finish();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

ninferno::EngineOptions exact(const fs::path& artifact, std::uint32_t streams,
                              ninferno::KvCacheStorage keys) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = artifact.string();
    options.activations             = ninferno::ActivationMode::Exact;
    options.kv_cache                = keys;
    options.max_context             = 4096;
    options.kv_capacity          = ninferno::KvCapacityPolicy::explicit_capacity(4096ULL * streams);
    options.max_concurrency      = streams;
    options.max_pending_requests = 16;
    options.context_cache.host_state_slots       = 0;
    options.context_cache.host_kv_capacity_bytes = 0;
    return options;
}

std::vector<TokenId> random_tokens(Model& m, int count) {
    std::vector<TokenId> tokens;
    for (int i = 0; i < count; ++i) { tokens.push_back(static_cast<TokenId>(m.next() % kPlain)); }
    return tokens;
}

void scores(const fs::path& artifact, ninferno::KvCacheStorage keys, const std::string& name) {
    Model random;
    const auto tokens             = random_tokens(random, 2600);
    constexpr std::uint32_t first = 2200; // past the 513 blocks of four keys a row selects
    std::vector<float> reference;
    for (const std::uint32_t chunk : {1024U, 128U}) {
        auto options          = exact(artifact, 1, keys);
        options.purpose       = ninferno::EnginePurpose::CausalScoring;
        options.prefill_chunk = chunk;
        ninferno::Engine engine(options);
        for (const std::uint32_t step : {0U, 1U, 6U, 17U, 64U, 128U}) {
            ninferno::ScoreDetailRequest request;
            request.step_tokens = step;
            ninferno::ScoreDetail detail;
            const auto got = engine.score_tokens(tokens, first, request, detail);
            if (reference.empty()) { reference = got; }
            std::size_t same = 0;
            for (std::size_t i = 0; i < reference.size() && i < got.size(); ++i) {
                same += std::bit_cast<std::uint32_t>(got[i]) ==
                        std::bit_cast<std::uint32_t>(reference[i]);
            }
            check(got.size() == tokens.size() - first && same == got.size(),
                  name + " keys, scored in chunks of " + std::to_string(chunk) + ", " +
                      (step == 0 ? "the targets too"
                                 : "the targets " + std::to_string(step) + " a call") +
                      ": " + std::to_string(same) + " of " + std::to_string(got.size()) +
                      " log-probabilities as in the first run");
            if (chunk == 128 && step == 6) { break; }
        }
    }
}

// How many log-probabilities have other bits than the first run's.
std::size_t others(const std::vector<float>& got, const std::vector<float>& reference) {
    std::size_t count = got.size() != reference.size();
    for (std::size_t i = 0; i < got.size() && i < reference.size(); ++i) {
        count += std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(reference[i]);
    }
    return count;
}

// The default mode: the row's place in the context names its attention kernel, not the call. No
// chunk leaves a call of up to 64 tokens, whose projections have a tile of their own.
void default_scores(const fs::path& artifact) {
    const auto keys = ninferno::KvCacheStorage::Int8Group64;
    if (!ninferno::ops::prefill_attention_ignores_width(keys, NINFERNO_BUILD_ARCH)) { return; }
    Model random;
    const auto tokens = random_tokens(random, 2760);
    std::vector<float> reference;
    for (const std::uint32_t chunk : {4096U, 1024U, 640U, 128U}) {
        auto options          = exact(artifact, 1, keys);
        options.activations   = ninferno::ActivationMode::Fast;
        options.purpose       = ninferno::EnginePurpose::CausalScoring;
        options.prefill_chunk = chunk;
        ninferno::Engine engine(options);
        const auto got = engine.score_tokens(tokens, 1);
        if (reference.empty()) { reference = got; }
        const std::size_t moved = others(got, reference);
        check(moved == 0, "the default mode in calls of " + std::to_string(chunk) + ": " +
                              std::to_string(moved) + " of " + std::to_string(got.size()) +
                              " log-probabilities follow the call");
    }
}

// `apart` holds the weights of `one`, its up matrices in another format: two banks and two launches
// of the experts' first stage, whose product is rounded once more on its way. The scores differ by
// less than those of `one` under the default mode's int8 activations do.
void same_weights(const fs::path& one, const fs::path& apart) {
    Model random;
    const auto tokens = random_tokens(random, 600);
    const auto run    = [&](const fs::path& artifact, ninferno::ActivationMode mode) {
        auto options        = exact(artifact, 1, ninferno::KvCacheStorage::BFloat16);
        options.activations = mode;
        options.purpose     = ninferno::EnginePurpose::CausalScoring;
        ninferno::Engine engine(options);
        return engine.score_tokens(tokens, 1);
    };
    const auto distance = [](const std::vector<float>& a, const std::vector<float>& b) {
        double sum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) { sum += std::abs(double(a[i]) - b[i]); }
        return sum / static_cast<double>(a.size());
    };
    const auto exact_one = run(one, ninferno::ActivationMode::Exact);
    const double fast    = distance(run(one, ninferno::ActivationMode::Fast), exact_one);
    const double exact_apart = distance(run(apart, ninferno::ActivationMode::Exact), exact_one);
    const double fast_apart  = distance(run(apart, ninferno::ActivationMode::Fast), exact_one);
    check(exact_apart > 0 && exact_apart < fast && fast_apart < 2 * fast,
          "experts of two formats, the same weights: the scores lie " +
              std::to_string(exact_apart) + " apart under exact and " +
              std::to_string(fast_apart) + " by default; those of one format " +
              std::to_string(fast) + " by default");
}

struct Answer {
    std::vector<TokenId> tokens;
    std::vector<std::uint32_t> logprobs; // their bits

    bool operator==(const Answer&) const = default;
};

Answer answer_of(const ninferno::GenerationResult& result) {
    Answer answer;
    answer.tokens.assign(result.generated_token_ids.begin(), result.generated_token_ids.end());
    for (const auto& entry : result.logprobs) {
        answer.logprobs.push_back(std::bit_cast<std::uint32_t>(entry.logprob));
    }
    return answer;
}

ninferno::RequestOptions greedy(bool reuse) {
    ninferno::RequestOptions request;
    request.execution.requested_output_tokens = 24;
    request.execution.allow_prefix_reuse      = reuse;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.sampling.logprobs       = 0;
    return request;
}

void with_mtp(ninferno::EngineOptions& options, std::uint32_t draft) {
    if (draft == 0) { return; }
    options.speculative.backend       = ninferno::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens  = draft;
    options.speculative.proposal_head = ninferno::ProposalHead::Full;
}

std::vector<Answer> answers(ninferno::Engine& engine,
                            const std::vector<std::vector<TokenId>>& prompts, std::size_t streams) {
    const ninferno::RequestOptions request = greedy(/*reuse=*/false);
    std::vector<Answer> out;
    for (std::size_t first = 0; first < prompts.size(); first += streams) {
        std::vector<ninferno::GenerationHandle> handles;
        for (std::size_t i = first; i < first + streams && i < prompts.size(); ++i) {
            handles.push_back(engine.submit(engine.prepare_tokens(prompts[i]), request));
        }
        for (auto& handle : handles) { out.push_back(answer_of(handle.wait())); }
    }
    return out;
}

void conversations(const fs::path& artifact) {
    Model random;
    std::vector<std::vector<TokenId>> prompts;
    for (int i = 0; i < 8; ++i) { prompts.push_back(random_tokens(random, 2100 + 61 * i)); }
    std::vector<Answer> reference;
    for (const std::uint32_t draft : {0U, 3U}) {
        auto options = exact(artifact, 8, ninferno::KvCacheStorage::Int8Group64);
        with_mtp(options, draft);
        ninferno::Engine engine(options);
        for (const std::size_t streams : {1U, 4U, 8U}) {
            const auto got = answers(engine, prompts, streams);
            if (reference.empty()) {
                reference          = got;
                std::size_t tokens = 0;
                for (const auto& a : got) { tokens += a.tokens.size(); }
                check(tokens > 100, "eight prompts alone: " + std::to_string(tokens) + " tokens");
            }
            std::size_t same = 0;
            for (std::size_t i = 0; i < got.size(); ++i) { same += got[i] == reference[i]; }
            check(same == prompts.size(),
                  std::to_string(streams) + " at once" + (draft > 0 ? " with mtp:3" : "") + ": " +
                      std::to_string(same) + " of 8 answers as alone, log-probabilities included");
        }
    }
}

// A client closes the connection when the engine has read four of a prompt's two dozen calls, and
// sends the prompt again. With MTP every other client asks for log-probabilities, and those
// requests do not draft.
void closed_prompts(const fs::path& artifact) {
    constexpr std::uint32_t kPrompts = 8, kRead = 512;
    Model random;
    for (const std::uint32_t draft : {0U, 3U}) {
        auto options          = exact(artifact, 1, ninferno::KvCacheStorage::Int8Group64);
        options.prefill_chunk = 128;
        with_mtp(options, draft);
        ninferno::Engine engine(options);
        std::uint32_t kept = 0, same = 0, drafted = 0;
        for (std::uint32_t i = 0; i < kPrompts; ++i) {
            const auto tokens   = random_tokens(random, 3000 + 61 * static_cast<int>(i));
            const auto computed = [&] { return engine.runtime_stats().computed_prefill_tokens; };
            const auto read     = computed() + kRead;
            ninferno::RequestOptions request = greedy(/*reuse=*/true);
            if (i % 2 == 0) { request.execution.sampling.logprobs.reset(); }
            {
                const ninferno::GenerationHandle closed =
                    engine.submit(engine.prepare_tokens(tokens), request);
                while (computed() < read) { std::this_thread::yield(); }
            }
            const ninferno::GenerationResult again =
                engine.generate(engine.prepare_tokens(tokens), request);
            request.execution.allow_prefix_reuse = false;
            const ninferno::GenerationResult cold =
                engine.generate(engine.prepare_tokens(tokens), request);
            kept += again.reused_prompt_tokens >= kRead;
            same += answer_of(again) == answer_of(cold);
            drafted += again.speculative.drafted_tokens != 0;
        }
        const std::string what = draft > 0 ? " with mtp:3" : "";
        // The connection may close a call later than its client meant to, but not two dozen.
        check(kept == kPrompts, std::to_string(kept) + " of 8 closed prompts sent again" + what +
                                    " go on from what was read");
        check(same == kPrompts, std::to_string(same) + " of 8 answers" + what +
                                    " as a cold run's, log-probabilities included");
        check(drafted == (draft > 0 ? kPrompts / 2 : 0),
              std::to_string(drafted) + " of them drafted");
    }
}

// A turn ends on a stop string whose last token has accepted drafts behind it: the host keeps fewer
// tokens than the device accepted. What the round had advanced by all of them (the n-gram table's
// histories, the sparse attention's open pools, #2238) goes back to the last one kept. The request
// allows one word alone; for one of the two it is what the MTP block drafts.
void ended_turns(const fs::path& artifact) {
    Model random;
    auto options = exact(artifact, 1, ninferno::KvCacheStorage::Int8Group64);
    with_mtp(options, 3);
    ninferno::Engine engine(options);
    std::uint32_t turns = 0, inside = 0, kept = 0, same = 0;
    for (int i = 0; i < 8; ++i) {
        const TokenId word               = kWord + i % 2;
        const auto prompt                = random_tokens(random, 300 + 350 * i);
        ninferno::RequestOptions request = greedy(/*reuse=*/true);
        request.execution.sampling.logprobs.reset(); // such a request does not draft
        for (TokenId token = 0; token < kVocab; ++token) {
            if (token != word) {
                request.execution.sampling.logit_bias.push_back({.token = token, .bias = -100.0F});
            }
        }
        // The next turn leaves both words out: the others' logits lie closer together.
        const auto others = [](bool reuse) {
            ninferno::RequestOptions out      = greedy(reuse);
            out.execution.sampling.logit_bias = {{.token = kWord, .bias = -100.0F},
                                                 {.token = kWord + 1, .bias = -100.0F}};
            return out;
        };
        std::uint64_t before = 0; // the rounds of the turn a word shorter
        std::string text;
        for (std::size_t words = 1; words < 14; ++words) {
            text += "word" + std::to_string(word);
            if (words < 6) { continue; }
            ninferno::RequestOptions turn = request;
            turn.stop.strings             = {{.text = text}};
            const ninferno::GenerationResult said =
                engine.generate(engine.prepare_tokens(prompt), turn);
            turns += said.generated_token_ids.size() == words;
            // As many rounds as the shorter turn: that one's last round had accepted this word.
            inside += said.speculative.rounds == before;
            before                    = said.speculative.rounds;
            std::vector<TokenId> next = prompt;
            next.insert(next.end(), said.generated_token_ids.begin(),
                        said.generated_token_ids.end());
            const auto more = random_tokens(random, 40);
            next.insert(next.end(), more.begin(), more.end());
            const auto on   = engine.generate(engine.prepare_tokens(next), others(/*reuse=*/true));
            const auto cold = engine.generate(engine.prepare_tokens(next), others(/*reuse=*/false));
            kept += on.reused_prompt_tokens + 1 >= prompt.size() + words;
            same += answer_of(on) == answer_of(cold);
        }
    }
    check(turns == 64, std::to_string(turns) + " of 64 turns end at their stop string");
    check(inside >= 16, std::to_string(inside) + " of them inside what their last round accepted");
    check(kept == 64, std::to_string(kept) + " of the next ones go on from their ends");
    check(same == 64,
          std::to_string(same) + " answers as a cold run's, log-probabilities included");
}

} // namespace

int main() {
    const fs::path root =
        fs::temp_directory_path() / ("ninferno-qwen4-exact-" + std::to_string(::getpid()));
    int result = 1;
    try {
        fs::create_directories(root);
        const auto made = [&](const std::string& name, bool two_words, Ups ups = Ups::Q4) {
            write_model(root / (name + ".gguf"), two_words, ups);
            ninferno::convert::ConvertOptions options;
            options.model      = root / (name + ".gguf");
            options.recipe     = "qwen4_published";
            options.components = "text,mtp";
            options.out        = root / (name + ".ninferno");
            options.threads    = 4;
            (void)ninferno::convert::convert(options);
            return options.out;
        };
        const fs::path small = made("small", false);
        scores(small, ninferno::KvCacheStorage::Int8Group64, "INT8");
        scores(small, ninferno::KvCacheStorage::Fp8E4M3Row256, "FP8");
        conversations(small);
        closed_prompts(small);
        ended_turns(made("two-words", true));
        default_scores(small);
        const fs::path apart = made("apart", false, Ups::SharedQ8);
        same_weights(made("one", false, Ups::SharedQ4), apart);
        scores(apart, ninferno::KvCacheStorage::Int8Group64, "two formats, INT8");
        default_scores(apart);
        result = failures == 0 ? 0 : 1;
    } catch (const std::exception& error) { std::cerr << "error: " << error.what() << '\n'; }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::cout << (result == 0 ? "PASS" : "FAILED") << '\n';
    return result;
}
