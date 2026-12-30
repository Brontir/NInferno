// A dense-decoder artifact end to end on the device. NINFERNO_TEST_DENSE_ARTIFACTS names one or
// more artifacts (':'-separated), NINFERNO_TEST_DENSE_TOKENS a token file (little-endian int32 ids
// of real text in that model's vocabulary; one per artifact, ':'-separated); without them the test
// skips. Per artifact:
//   - chunk invariance: scoring the same 700 tokens with chunks 128 and 2048 gives bit-identical
//     log-probabilities (the prefill route profile);
//     and a 704-slot context under the 2048 chunk scores them identically too;
//   - the teacher-forced NLL is finite and plausible for real text (below 5 nats);
//   - greedy decode is deterministic: two sessions give the same 32 tokens, and the argmax the
//     scorer predicts for the prompt's last position is the first decoded token;
//   - calls that return their last output alone (KvBindings::last_output) leave the same keys and
//     values in every layer, the same last output, and the same outputs of the call behind them.

#include "core/device.h"
#include "core/arena.h"
#include "models/dense/session.h"
#include "models/dense/target.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::models::dense;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ':')) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

std::vector<std::int32_t> read_tokens(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::vector<std::int32_t> out;
    std::int32_t v = 0;
    while (file.read(reinterpret_cast<char*>(&v), 4)) { out.push_back(v); }
    return out;
}

// What a prompt read in calls of these widths leaves behind: the last output of every call, every
// output of the last call, and each layer's keys, values and their scales.
struct Prompt {
    std::vector<std::vector<char>> outputs;
    std::vector<std::vector<char>> rows;
};

std::vector<char> bytes_of(const void* data, std::size_t bytes, DeviceContext& device) {
    std::vector<char> out(bytes);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), data, bytes, cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    return out;
}

Prompt read_prompt(const Model& model, DeviceContext& device, std::span<const std::int32_t> tokens,
                   std::span<const std::int32_t> widths, bool fp8, bool last_output) {
    const Config& c              = model.config();
    const std::int32_t context   = static_cast<std::int32_t>(tokens.size());
    const std::int32_t widest    = *std::max_element(widths.begin(), widths.end());
    const std::size_t values     = std::size_t(c.head_dim) * context * c.kv_heads;
    const std::size_t row_bytes  = fp8 ? values : values * 2;
    const std::size_t scale_size = sizeof(float) * std::size_t(context) * c.kv_heads;
    std::vector<DeviceBuffer> planes;
    std::vector<ops::Gemma4KvLayer> layers;
    const auto plane = [&](std::size_t bytes) {
        planes.emplace_back(bytes);
        planes.back().fill();
        return planes.back().p;
    };
    for (std::int32_t i = 0; i < c.layers; ++i) {
        // The prompt is shorter than a window or fills it: a sliding layer needs no ring here.
        ops::Gemma4KvLayer layer;
        const DType dtype = fp8 ? ops::kGemma4RowDtype : DType::BF16;
        layer.k           = Tensor(plane(row_bytes), dtype, {c.head_dim, context, c.kv_heads});
        layer.v           = Tensor(plane(row_bytes), dtype, {c.head_dim, context, c.kv_heads});
        if (fp8) {
            layer.k_scale = Tensor(plane(scale_size), DType::FP32, {context, c.kv_heads});
            layer.v_scale = Tensor(plane(scale_size), DType::FP32, {context, c.kv_heads});
        }
        layers.push_back(layer);
    }
    const ops::ScopedPrefillRoutes routes(true);
    DeviceArena work(DensePass::workspace_bytes(model, context, widest, 1, Activations::Prompt) +
                     std::size_t(widest) * 8 + 1024);
    const DensePass pass(model, device);
    Prompt out;
    std::int32_t base = 0;
    for (std::size_t call = 0; call < widths.size(); ++call) {
        const std::int32_t t = widths[call];
        work.reset();
        Tensor ids = work.alloc(DType::I32, {t});
        Tensor pos = work.alloc(DType::I32, {t});
        std::vector<std::int32_t> places(static_cast<std::size_t>(t));
        std::iota(places.begin(), places.end(), base);
        copy_from_host(tokens.data() + base, ids, device.stream);
        copy_from_host(places.data(), pos, device.stream);
        const bool last     = call + 1 == widths.size();
        const Tensor normed = pass.forward(
            work, ids, pos, {.layers = layers, .last_output = last_output && !last}, context,
            {.max_visible_keys = std::uint32_t(base + t), .max_tokens = t}, Activations::Prompt);
        device.synchronize();
        const std::int32_t columns = normed.ne[1];
        check(columns == (last_output && !last ? 1 : t), "a call returns the outputs it was asked");
        const Tensor read = last ? normed : normed.slice(1, columns - 1, 1);
        out.outputs.push_back(bytes_of(read.data, read.bytes(), device));
        base += t;
    }
    for (const auto& buffer : planes) {
        out.rows.push_back(bytes_of(buffer.p, buffer.bytes, device));
    }
    return out;
}

void last_output_alone(const Model& model, DeviceContext& device,
                       std::span<const std::int32_t> tokens, const std::string& label) {
    // Inside the prompt a wide call, one of a single token and a narrow one; the last ends it.
    const std::int32_t widths[] = {384, 1, 127, 188};
    for (const bool fp8 : {false, true}) {
        const std::string rows = label + (fp8 ? ", FP8 rows" : ", BF16 rows");
        const Prompt whole     = read_prompt(model, device, tokens, widths, fp8, false);
        const Prompt alone     = read_prompt(model, device, tokens, widths, fp8, true);
        for (std::size_t call = 0; call < std::size(widths); ++call) {
            check(whole.outputs[call] == alone.outputs[call],
                  rows + ": call " + std::to_string(call) + " of " + std::to_string(widths[call]) +
                      " tokens gives another output");
        }
        std::size_t apart = 0, empty = 0;
        for (std::size_t i = 0; i < whole.rows.size(); ++i) {
            apart += whole.rows[i] != alone.rows[i];
            empty += std::ranges::all_of(whole.rows[i], [](char byte) { return byte == 0; });
        }
        check(apart == 0, rows + ": " + std::to_string(apart) + " planes of keys or values differ");
        check(empty == 0, rows + ": " + std::to_string(empty) + " planes were never written");
    }
}

void run(const std::string& artifact, const std::vector<std::int32_t>& all) {
    const std::string label = artifact.substr(artifact.find_last_of('/') + 1);
    check(all.size() >= 700, label + ": the token file holds fewer than 700 ids");
    if (all.size() < 700) { return; }
    const std::vector<std::int32_t> tokens(all.begin(), all.begin() + 700);
    DeviceContext device(0);
    auto model = Model::load(artifact, device, ActivationProfile::Artifact);
    last_output_alone(*model, device, tokens, label);
    std::vector<float> scores[2];
    std::vector<std::int32_t> predictions;
    const std::int32_t chunks[2] = {128, 2048};
    for (int i = 0; i < 2; ++i) {
        SessionOptions options;
        options.max_context   = 4096;
        options.prefill_chunk = chunks[i];
        Session session(*model, device, options);
        scores[i] = session.score(tokens, i == 1 ? &predictions : nullptr);
    }
    check(scores[0].size() == 699 && scores[1].size() == 699, label + ": 699 scores");
    check(std::memcmp(scores[0].data(), scores[1].data(), scores[0].size() * 4) == 0,
          label + ": log-probabilities depend on the prefill chunk");
    // A context shorter than the prefill chunk (2048 against 704 slots): the session runs the chunk
    // as the context and scores the same log-probabilities.
    {
        SessionOptions options;
        options.max_context   = 704;
        options.prefill_chunk = 2048;
        Session session(*model, device, options);
        const auto short_context = session.score(tokens, nullptr);
        check(short_context.size() == 699 &&
                  std::memcmp(short_context.data(), scores[1].data(), 699 * 4) == 0,
              label + ": a context below the chunk changes the log-probabilities");
    }
    double nll = 0;
    for (const float v : scores[1]) { nll -= v; }
    nll /= static_cast<double>(scores[1].size());
    std::cout << label << ": NLL " << nll << " over 699 tokens\n";
    check(std::isfinite(nll) && nll > 0 && nll < 5.0, label + ": implausible NLL");

    const std::vector<std::int32_t> prompt(tokens.begin(), tokens.begin() + 300);
    std::vector<std::int32_t> decoded[2];
    for (int i = 0; i < 2; ++i) {
        SessionOptions options;
        options.max_context   = 4096;
        options.prefill_chunk = 2048;
        Session session(*model, device, options);
        session.prefill(prompt);
        decoded[i] = session.decode(32);
    }
    check(decoded[0] == decoded[1], label + ": greedy decode is not deterministic");
    // An id past the embedding table (a tokenizer's added token the model cannot read) is refused.
    {
        SessionOptions options;
        options.max_context   = 64;
        options.prefill_chunk = 64;
        Session session(*model, device, options);
        const std::vector<std::int32_t> outside = {tokens[0], model->config().vocab_size};
        bool refused                            = false;
        try {
            session.prefill(outside);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, label + ": prefill accepted an id past the vocabulary");
    }
    // The scorer's argmax after token 299 predicts the token the decode's first step consumes.
    check(!decoded[0].empty() && decoded[0][0] == predictions[299],
          label + ": the first decoded token differs from the scorer's argmax");
}

} // namespace

int main() {
    const char* artifacts = std::getenv("NINFERNO_TEST_DENSE_ARTIFACTS");
    const char* tokens    = std::getenv("NINFERNO_TEST_DENSE_TOKENS");
    if (artifacts == nullptr || tokens == nullptr) {
        std::cout << "SKIP: set NINFERNO_TEST_DENSE_ARTIFACTS and NINFERNO_TEST_DENSE_TOKENS\n";
        return 77;
    }
    const auto paths = split(artifacts);
    const auto files = split(tokens);
    if (paths.size() != files.size()) {
        std::cerr << "one token file per artifact\n";
        return 1;
    }
    try {
        for (std::size_t i = 0; i < paths.size(); ++i) { run(paths[i], read_tokens(files[i])); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "dense session real: all checks passed\n";
    return 0;
}
