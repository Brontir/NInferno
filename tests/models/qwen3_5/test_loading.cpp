#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/model.h"
#include "ops/common/native_nvfp4.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_workspace.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <limits>

namespace {

using namespace ninferno;
using namespace ninferno::models;
namespace qwen = ninferno::models::qwen3_5;
using namespace ninferno::test::artifact_fixture;

Json added_token(int id, const std::string& content) {
    return {{"id", id},        {"content", content}, {"special", true},    {"single_word", false},
            {"lstrip", false}, {"rstrip", false},    {"normalized", false}};
}

struct ModelFixture {
    Fixture file;

    void tensor(const std::string& id, std::vector<std::uint64_t> shape, QType format = QType::BF16,
                QuantLayout layout = QuantLayout::Contiguous) {
        const auto geometry = weight_geometry(format, layout, shape);
        const auto offset   = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(offset + geometry.bytes);
        if (format == QType::NVFP4) {
            put_word(file.payload, offset + geometry.divisor_offset, 0x3f800000, 4);
        }
        file.root["objects"].push_back({{"id", id},
                                        {"kind", "tensor"},
                                        {"shape", shape},
                                        {"format", artifact::format_name(format)},
                                        {"layout", artifact::layout_name(layout)},
                                        {"offset", offset},
                                        {"bytes", geometry.bytes}});
    }

    void resource(const std::string& role, const std::string& bytes) {
        const auto offset = file.payload.size();
        for (const auto byte : bytes) { file.payload.push_back(std::byte(byte)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", offset},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    }

    void use(const std::string& name, const std::string& input, std::optional<int> divisor = {}) {
        Json value{{"parameter", name}, {"input", input}, {"activation_policy", "AllowA4"}};
        if (divisor) {
            value["auxiliaries"] = {
                {"activation_input_divisor",
                 {{"parts", Json::array({{{"object", "calibration"},
                                          {"range", {*divisor, *divisor + 1}}}})}}}};
        }
        file.root["uses"].push_back(value);
    }

    void parameter(const std::string& name, std::vector<std::uint64_t> shape,
                   const std::string& input = {}) {
        tensor(name, shape);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { use(name, input); }
    }

    ModelFixture() {
        file.payload.clear();
        file.root = {{"components",
                      {{"text",
                        {{"config",
                          {{"architectures", {"Qwen3_5ForCausalLM"}},
                           {"model_type", "qwen3_5_text"},
                           {"hidden_size", 128},
                           {"vocab_size", 272},
                           {"num_hidden_layers", 1},
                           {"max_position_embeddings", 128},
                           {"tie_word_embeddings", true},
                           {"rms_norm_eps", 1e-6},
                           {"layer_types", {"full_attention"}},
                           {"num_attention_heads", 2},
                           {"num_key_value_heads", 1},
                           {"head_dim", 8},
                           {"intermediate_size", 24},
                           {"rope_parameters",
                            {{"rope_theta", 10000},
                             {"partial_rotary_factor", 0.5},
                             {"mrope_section", {1, 1, 0}}}}}}}}}},
                     {"objects", Json::array()},
                     {"bindings", Json::object()},
                     {"uses", Json::array()},
                     {"metadata", {{"name", "a-user-trained-model"}}}};
        tensor("embedding-storage", {272, 128});
        file.root["bindings"]["text/token_embedding"] = {{"object", "embedding-storage"}};
        file.root["bindings"]["text/output_head"]     = {{"object", "embedding-storage"}};
        use("text/output_head", "text/final_hidden");
        parameter("text/final_norm", {128});
        const std::string p = "text/layers/0/";
        parameter(p + "input_norm", {128});
        parameter(p + "post_attention_norm", {128});
        tensor("mixer-storage", {128, 128}, QType::NVFP4, QuantLayout::BlockScaleK16M128x4);
        tensor("calibration", {2}, QType::FP32);
        const auto calibration = file.root["objects"].back()["offset"].get<std::size_t>();
        put_word(file.payload, calibration, 0x40000000, 4);
        put_word(file.payload, calibration + 4, 0x40400000, 4);
        const std::array roles = {"query", "key", "gate", "value"};
        const std::array rows  = {0, 16, 24, 40, 48};
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto name             = p + "attention/" + roles[i];
            file.root["bindings"][name] = {
                {"parts", Json::array({{{"object", "mixer-storage"},
                                        {"range", {rows[i] * 128, rows[i + 1] * 128}}}})}};
            use(name, p + "mixer_input", i < 2 ? 0 : 1);
        }
        parameter(p + "attention/query_norm", {8});
        parameter(p + "attention/key_norm", {8});
        parameter(p + "attention/output", {128, 16}, p + "attention/gated_output");
        parameter(p + "mlp/gate", {24, 128}, p + "ffn_input");
        parameter(p + "mlp/up", {24, 128}, p + "ffn_input");
        tensor("down-storage", {128, 24}, QType::Q6_G64_FP16, QuantLayout::RowSplit);
        file.root["bindings"][p + "mlp/down"] = {{"object", "down-storage"}};
        use(p + "mlp/down", p + "mlp/product");

        Json vocab    = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) {
                token.push_back(static_cast<char>(cp));
            } else {
                token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                token.push_back(static_cast<char>(0x80 | (cp & 63)));
            }
            vocab[token] = byte;
        }
        Json added                = Json::array();
        Json decoder              = Json::object();
        const std::array specials = {"<|endoftext|>",  "<|im_start|>",  "<|im_end|>",
                                     "<think>",        "</think>",      "<|vision_start|>",
                                     "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
        for (std::size_t i = 0; i < specials.size(); ++i) {
            const auto token = added_token(static_cast<int>(256 + i), specials[i]);
            if (i < 8) { added.push_back(token); }
            decoder[std::to_string(256 + i)] = token;
        }
        resource("tokenizer.json",
                 Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                      {"added_tokens", added}}
                     .dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
        resource("chat_template.jinja", "a user-provided template, preserved as data");
        file.root["files"] =
            Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
    }
};

// A layer whose input matrices lie in two FP8 objects, one with FP32 multipliers and one with BF16
// ones: the load places them as one parent, and the plan without the weights describes that parent.
void joined_input_rows() {
    ModelFixture fixture;
    fixture.tensor("fp32-rows", {24, 128}, QType::FP8_E4M3FN_ROW_F32, QuantLayout::RowScale);
    fixture.tensor("bf16-rows", {24, 128}, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale);
    const std::array roles = {"query", "key", "gate", "value"};
    const std::array rows  = {0, 16, 24, 40, 48};
    for (std::size_t i = 0; i < roles.size(); ++i) {
        const int base = i < 2 ? 0 : 24;
        fixture.file.root["bindings"][std::string("text/layers/0/attention/") + roles[i]] = {
            {"parts",
             Json::array({{{"object", i < 2 ? "fp32-rows" : "bf16-rows"},
                           {"range", {(rows[i] - base) * 128, (rows[i + 1] - base) * 128}}}})}};
    }
    fixture.file.root["files"][0]["payload_bytes"] = fixture.file.payload.size();
    fixture.file.write();
    const artifact::Reader reader(fixture.file.entry);
    const auto plan    = qwen::plan_load(reader);
    std::size_t joined = 0;
    for (const auto& placement : plan.materialization().device_objects) {
        if (placement.joined.empty()) { continue; }
        ++joined;
        require(placement.object == reader.find("fp32-rows") &&
                    placement.joined ==
                        std::vector<artifact::ObjectHandle>{reader.find("bf16-rows")} &&
                    placement.bytes == 48 * 128 + 48 * 4,
                "the load does not place a layer's FP8 input rows as one parent");
    }
    require(joined == 1, "a layer's FP8 input rows with both scale words stay apart");
    auto directory = reader.directory();
    for (auto& [key, use] : directory.uses) { use.auxiliaries.clear(); }
    const auto described = qwen::describe_model(directory, {}, 265);
    const auto& attention =
        std::get<qwen::AttentionWeights>(described->weights().text.layers[0].mixer);
    WeightView all{{48, 128}, {}};
    for (const auto id : {attention.query, attention.key, attention.gate, attention.value}) {
        const auto& view = described->weight(id).view;
        all.parts.insert(all.parts.end(), view.parts.begin(), view.parts.end());
    }
    require(is_complete_weight(all) &&
                all.parts.front().parent->geometry.format == QType::FP8_E4M3FN_ROW_F32,
            "the plan without the weights describes other parents than the load makes");
}

void logical_data_and_instances() {
    ModelFixture fixture;
    fixture.file.root["components"]["vision"] = {{"config", Json::object()}, {"target", "text"}};
    fixture.file.root["components"]["text"]["config"]["rope_parameters"]["partial_rotary_factor"] =
        0.4999999999;
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    auto plan = qwen::plan_load(reader);
    require(plan.config().text.rope_parameters->partial_rotary_factor == 0.5F &&
                plan.config().text.rope_parameters->rotary_dim == 4,
            "rotary width was derived before normalizing the PositiveF32 config value");
    require(plan.config().text.architecture == Architecture::Qwen3_5 &&
                plan.config().text.hidden_size == 128,
            "binding chose a checkpoint-specific geometry");
    // The files tell the tokenizer's ids, so the load leaves building it for after the weights.
    qwen::FrontendResources built = plan.resources();
    require(!built.tokenizer && built.public_token_count == 265,
            "plan_load did not count the tokenizer's ids alone");
    qwen::parse_resources(built, plan.config());
    require(built.public_token_count == 265 &&
                built.tokenizer->encode("<|video_pad|>") == std::vector<int>{264},
            "tokenizer_config added tokens were not included in the public domain");
    // The plan without the weights (#615 W2) reads the same public ids from the tokenizer
    // resources alone (265 of the embedding's 272 rows), and binds the directory without its
    // payload only where no binding reads it: these Uses' activation divisors do.
    require(qwen::public_token_count(reader) == 265,
            "the plan's tokenizer read differs from plan_load's public domain");
    rejects([&] { (void)qwen::describe_model(reader.directory(), {}, 265); },
            "a directory-only binding read a Use's activation divisor from the payload");
    {
        auto divisorless = reader.directory();
        for (auto& [key, use] : divisorless.uses) { use.auxiliaries.clear(); }
        const auto described = qwen::describe_model(divisorless, {}, 265);
        require(described->weights().text.layers.size() == 1 &&
                    described->weight(described->weights().text.output_head).view.shape ==
                        std::vector<std::uint64_t>{272, 128},
                "the directory-only binding differs from plan_load's");
        // A dense model has no experts to bind in host memory: the load itself refuses
        // --expert-offload, with the words of the plan and the Engine.
        std::string refused;
        try {
            (void)qwen::describe_model(divisorless, {.experts_mapped = true}, 265);
        } catch (const std::invalid_argument& e) { refused = e.what(); }
        require(refused == runtime::expert_offload_refusal("Qwen3_5ForCausalLM") &&
                    !runtime::expert_offload_family("qwen3_5_text"),
                "a Qwen 3.5 load accepted --expert-offload");
    }
    {
        // A binding of a loaded component the model never binds: plan_load refuses the artifact,
        // and so does the directory-only binding (#892 item 6).
        auto extra = reader.directory();
        for (auto& [key, use] : extra.uses) { use.auxiliaries.clear(); }
        const auto text = std::find_if(extra.bindings.begin(), extra.bindings.end(),
                                       [](const auto& b) { return b.first.starts_with("text/"); });
        require(text != extra.bindings.end(), "the fixture binds a text weight");
        const auto copy = text->second;
        extra.bindings.emplace("text/unused_extra", copy);
        std::string refused;
        try {
            (void)qwen::describe_model(extra, {}, 265);
        } catch (const artifact::ArtifactError& e) { refused = e.what(); }
        require(refused.find("never binds") != std::string::npos &&
                    refused.find("text/unused_extra") != std::string::npos,
                ("the directory-only binding accepted a text binding the model never binds (" +
                 refused + ")")
                    .c_str());
    }
    {
        // --plan's facts of the artifact file, the queries registered as ninferno-serve registers
        // them: the tokenizer's 265 ids and the directory reach the workspace query, read once
        // (a second read of the same file shares the kept directory).
        runtime::register_plan_workspace_queries();
        const auto facts = product::plan_facts_of_artifact(fixture.file.entry).model;
        require(facts.artifact_directory != nullptr && facts.tokenizer_tokens == 265,
                "--plan's facts of the artifact lack its directory or its tokenizer's 265 ids");
        const auto again = product::plan_facts_of_artifact(fixture.file.entry).model;
        require(again.artifact_directory == facts.artifact_directory &&
                    again.tokenizer_tokens == 265,
                "a second read of the artifact's facts did not share the kept directory");
        // #837: kept by the canonical path, and a bounded number of files, the least recently read
        // dropped first: a read through another spelling of the path shares the directory; the
        // entry read again after three other files outlives a fourth (first-in-first-out would
        // drop it); after four more it is read anew.
        const auto& entry = fixture.file.entry;
        const auto dotted = entry.parent_path() / "." / entry.filename();
        require(product::plan_facts_of_artifact(dotted).model.artifact_directory ==
                    facts.artifact_directory,
                "a read through another spelling of the path did not share the kept directory");
        const auto read_copy = [&](int i) {
            const auto copy =
                entry.parent_path() / ("kept_copy_" + std::to_string(i) + ".ninferno");
            std::filesystem::copy_file(entry, copy,
                                       std::filesystem::copy_options::overwrite_existing);
            require(product::plan_facts_of_artifact(copy).model.artifact_directory !=
                        facts.artifact_directory,
                    "a copy at another path shared the first file's kept directory");
        };
        for (int i = 0; i < 3; ++i) { read_copy(i); }
        require(product::plan_facts_of_artifact(entry).model.artifact_directory ==
                    facts.artifact_directory,
                "the file was dropped after three other files (the bound is four)");
        read_copy(3);
        require(product::plan_facts_of_artifact(entry).model.artifact_directory ==
                    facts.artifact_directory,
                "the file read most recently was dropped before the least recently read one");
        for (int i = 4; i < 8; ++i) { read_copy(i); }
        const auto later = product::plan_facts_of_artifact(entry).model;
        require(later.artifact_directory != facts.artifact_directory &&
                    later.tokenizer_tokens == 265,
                "the kept artifacts are not bounded: the first file outlived four others");
        // A symlink to the file in another directory (codex on #1011): the reader resolves a
        // multipart file's continuations beside the path it is given, so the entry is another
        // key, never the canonical file's kept directory.
        const auto elsewhere = entry.parent_path() / "kept_link_dir";
        std::filesystem::create_directories(elsewhere);
        const auto link = elsewhere / entry.filename();
        std::error_code link_error;
        std::filesystem::create_symlink(entry, link, link_error);
        // A host that cannot make a symlink (Windows without the privilege) skips the check.
        if (!link_error) {
            require(product::plan_facts_of_artifact(link).model.artifact_directory !=
                        later.artifact_directory,
                    "a symlink in another directory shared the canonical file's kept directory");
        }
    }
    const auto& attention = std::get<qwen::AttentionWeights>(plan.weights().text.layers[0].mixer);
    const auto& query     = plan.parameter(attention.query);
    const auto& gate      = plan.parameter(attention.gate);
    require(query.binding.parts[0].object == gate.binding.parts[0].object &&
                query.binding.parts[0].begin == 0 && gate.binding.parts[0].begin == 24 * 128,
            "Q/gate logical row correspondence changed");
    require(plan.uses(attention.query)[0].activation_input_divisor == 2.0F &&
                plan.uses(attention.gate)[0].activation_input_divisor == 3.0F,
            "shared-parent Uses contaminated one another");
    require(plan.parameter(plan.weights().text.token_embedding).binding.parts[0].object ==
                plan.parameter(plan.weights().text.output_head).binding.parts[0].object,
            "explicit shared embedding/head did not bind the same parent");
    const auto capacity = plan.materialization().device_capacity_bytes;
    require(!plan.weights().vision && plan.resources().preprocessor_config_json.empty(),
            "unused Vision was required");
    rejects([&] { (void)qwen::plan_load(reader, {.vision = true}); },
            "incomplete selected Vision was accepted");
    rejects([&] { (void)qwen::plan_load(reader, {.speculative = SpeculativeBackend::Mtp}); },
            "absent MTP was accepted");

    fixture.file.root["metadata"]["name"] = "another-training-run-and-recipe";
    fixture.file.root["components"]["text"]["config"]["num_hidden_layers"] = 2;
    fixture.file.root["components"]["text"]["config"]["layer_types"]       = {"full_attention",
                                                                              "full_attention"};
    const auto original_bindings = fixture.file.root["bindings"];
    for (const auto& [name, binding] : original_bindings.items()) {
        if (name.starts_with("text/layers/0/")) {
            auto second = name;
            second.replace(12, 1, "1");
            fixture.file.root["bindings"][second] = binding;
        }
    }
    const auto original_uses = fixture.file.root["uses"];
    for (auto use : original_uses) {
        auto parameter = use["parameter"].get<std::string>();
        if (parameter.starts_with("text/layers/0/")) {
            auto input = use["input"].get<std::string>();
            parameter.replace(12, 1, "1");
            input.replace(12, 1, "1");
            use["parameter"] = parameter;
            use["input"]     = input;
            fixture.file.root["uses"].push_back(use);
        }
    }
    fixture.file.write();
    artifact::Reader changed(fixture.file.entry);
    auto expanded = qwen::plan_load(changed);
    require(expanded.weights().text.layers.size() == 2 &&
                expanded.config().text.compact_layer_indices == std::vector<std::uint32_t>{0, 1},
            "config did not drive layer geometry and compact indices");
    require(expanded.materialization().device_capacity_bytes == capacity,
            "cross-layer sharing duplicated parent storage");
}

// A drafter in a file of its own is uploaded beside the artifact, and what a start chooses counts
// it (planning_of): the bytes of the file the model's speculation names, nothing for a component
// of the artifact.
void separate_drafter_counted() {
    ModelFixture drafter;
    drafter.file.write();
    const artifact::Reader reader(drafter.file.entry);
    std::uint64_t bytes = 0;
    for (const auto& object : reader.directory().objects) {
        if (const auto* tensor = std::get_if<artifact::TensorObject>(&object)) {
            bytes += tensor->bytes;
        }
    }
    product::SpeculationSubject subject;
    const auto counted = [&] { return product::resolved_drafter_memory(subject, 128).bytes; };
    require(counted() == 0, "a model without speculation has a drafter to count");
    subject.resolved.emplace();
    subject.resolved->drafters["mtp"] = "component:mtp";
    require(counted() == 0, "a component of the artifact was counted beside it");
    subject.resolved->drafters["dflash"] = drafter.file.entry.string();
    require(bytes != 0 && counted() == bytes, "a drafter in a file of its own was not counted");
}

// A file's FP8 matrices take the four-bit policy of its NVFP4 ones, only where those read their
// activations in four bits; an FP8 use kept at 16 bits stays there.
void four_bit_policy_is_shared() {
    const std::array<std::uint64_t, 2> shape{128, 64};
    std::vector<std::byte> bytes(1 << 16);
    const WeightParent nvfp4{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape),
                             bytes.data(), 8.0F};
    const WeightParent fp8{weight_geometry(QType::FP8_E4M3FN_ROW_F32, QuantLayout::RowScale, shape),
                           bytes.data()};
    const auto weights = [&](ops::LinearPolicy experts, std::optional<float> divisor) {
        return std::vector<qwen::BoundWeight>{
            {"expert", {}, {{128, 64}, {{&nvfp4, 0, 8192}}}, {{"x", experts, divisor}}},
            {"mixer", {}, {{128, 64}, {{&fp8, 0, 8192}}}, {{"x", ops::LinearPolicy::AllowA8, {}}}},
            {"kept", {}, {{128, 64}, {{&fp8, 0, 8192}}}, {{"x", ops::LinearPolicy::A16Only, {}}}}};
    };
    const auto mixer = [&](ops::LinearPolicy experts, std::optional<float> divisor) {
        auto all = weights(experts, divisor);
        qwen::share_four_bit_policy(all);
        require(all[0].uses[0].policy == experts &&
                    all[2].uses[0].policy == ops::LinearPolicy::A16Only,
                "sharing the four-bit policy moved an NVFP4 use or one kept at 16 bits");
        return all[1].uses[0].policy;
    };
    require(mixer(ops::LinearPolicy::AllowA4, 2.0F) == ops::LinearPolicy::AllowA4,
            "an FP8 matrix beside W4A4 ones kept its own policy");
    require(mixer(ops::LinearPolicy::AllowA4, {}) == ops::LinearPolicy::AllowA8 &&
                mixer(ops::LinearPolicy::AllowA8, 2.0F) == ops::LinearPolicy::AllowA8,
            "an FP8 matrix took a four-bit policy no NVFP4 matrix of its file runs");
}

void native_uses() {
    const std::array<std::uint64_t, 2> shape{128, 64};
    const auto geometry = weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape);
    std::vector<std::byte> bytes(geometry.bytes);
    const WeightParent parent{geometry, bytes.data(), 8.0F};
    const WeightView gate{{64, 64}, {{&parent, 0, 4096}}};
    const WeightView up{{64, 64}, {{&parent, 4096, 8192}}};
    const auto joined = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                          {up, ops::LinearPolicy::AllowA8, 2.0F});
    require(joined.policy == ops::LinearPolicy::AllowA8 && joined.weight.payload == bytes.data() &&
                joined.weight.n == 128 && joined.weight.weight_scale_divisor == 8.0F &&
                joined.weight.input_scale_divisor == 2.0F,
            "shared quantization did not intersect Uses or preserve the complete parent");
    const WeightView full{{128, 64}, {{&parent, 0, 8192}}};
    for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        const auto no_aux = ops::prepare_linear_weight({full, policy});
        require(no_aux.policy == policy && no_aux.weight.payload == bytes.data(),
                "non-A4 NVFP4 use required an unused activation divisor");
        const auto mixed = ops::prepare_linear_swiglu_weight(
            {gate, ops::LinearPolicy::AllowA4, 2.0F}, {up, policy});
        require(mixed.policy == policy, "combined use required an unused child auxiliary");
        rejects<std::invalid_argument>(
            [&] { (void)ops::prepare_linear_weight({full, policy, 0.0F}); },
            "present activation divisor was accepted without value validation");
    }
    rejects<std::invalid_argument>(
        [&] { (void)ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4}); },
        "A4 NVFP4 use accepted a missing activation divisor");
    const auto a16 = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                       {up, ops::LinearPolicy::AllowA4, 3.0F});
    require(a16.policy == ops::LinearPolicy::A16Only && a16.weight.input_scale_divisor == 2.0F,
            "A16-only use intersection rejected independent unused activation divisors");
    const auto second = ops::prepare_linear_weight({full, ops::LinearPolicy::A16Only, 3.0F});
    const auto first  = ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4, 2.0F});
    require(first.weight.input_scale_divisor == 2.0F && second.weight.input_scale_divisor == 3.0F &&
                first.policy == ops::LinearPolicy::AllowA4 &&
                second.policy == ops::LinearPolicy::A16Only && parent.weight_scale_divisor == 8.0F,
            "preparing one use modified another use or its shared parent");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                    {up, ops::LinearPolicy::AllowA4, 3.0F});
        },
        "one native activation silently used differing divisors");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({up, ops::LinearPolicy::A16Only, 2.0F},
                                                    {gate, ops::LinearPolicy::A16Only, 2.0F});
        },
        "reordered parent regions silently changed fused gate/up row order");
    const WeightView short_gate{{64, 64}, {{&parent, 0, 4032}}};
    const WeightView long_up{{64, 64}, {{&parent, 4032, 8192}}};
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({short_gate, ops::LinearPolicy::A16Only, 2.0F},
                                                    {long_up, ops::LinearPolicy::A16Only, 2.0F});
        },
        "combined coverage hid an incorrect gate/up boundary");

    // A dense FFN's gate and up: one parent stays the fused form; separate parents (a GGUF that
    // publishes them in different formats) become a two-slice segmented bank in gate, up order.
    const auto shared = ops::prepare_dense_gate_up_weights({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                           {up, ops::LinearPolicy::A16Only, 2.0F});
    require(std::holds_alternative<ops::SingleProjectionWeight>(shared) &&
                std::get<ops::SingleProjectionWeight>(shared).weight.n == 128,
            "gate and up of one parent did not keep the fused form");
    std::vector<std::byte> other_bytes(geometry.bytes);
    const WeightParent other{geometry, other_bytes.data(), 8.0F};
    const WeightView other_up{{64, 64}, {{&other, 4096, 8192}}};
    const auto split = ops::prepare_dense_gate_up_weights({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                          {other_up, ops::LinearPolicy::A16Only, 2.0F});
    const auto* bank = std::get_if<ops::SegmentedProjectionWeights>(&split);
    require(bank && bank->slices.size() == 2 && bank->rows() == 128 && bank->columns() == 64 &&
                bank->slices[0].parent.payload == bytes.data() && bank->slices[0].row_begin == 0 &&
                bank->slices[1].parent.payload == other_bytes.data() &&
                bank->slices[1].row_begin == 64 && bank->slices[1].rows == 64,
            "gate and up of two parents did not become a gate, up segmented bank");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_dense_gate_up_weights({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                     {full, ops::LinearPolicy::A16Only, 2.0F});
        },
        "gate and up of different geometry were accepted");
}

// Which MoE path a layer takes: SparseMoe only for its registered geometry (256 experts of 512,
// hidden 2048, shared 512), BF16 routers and one of its codec profiles as a whole - the gate/up and
// down pair together, and the shared pair - and the generic moe Op for anything else, including a
// pair SparseMoe has a kernel for on each side but not together.
void moe_path_selection() {
    const auto weight = [](QType qtype, std::int32_t n, std::int32_t k) {
        Weight w;
        w.qtype = qtype;
        w.n     = n;
        w.k     = k;
        return w;
    };
    const auto layer = [&](QType gate_up, QType down, QType shared, QType shared_down,
                           std::int32_t experts = 256, QType router = QType::BF16) {
        ops::MoeWeights w;
        w.router         = weight(router, experts, 2048);
        w.shared_gate    = weight(QType::BF16, 1, 2048);
        w.gate_up        = weight(gate_up, experts * 1024, 2048);
        w.down           = weight(down, experts * 2048, 512);
        w.shared_gate_up = weight(shared, 1024, 2048);
        w.shared_down    = weight(shared_down, 2048, 512);
        return w;
    };
    const QType q4 = QType::Q4_G64_FP16, q5 = QType::Q5_G64_FP16, q6 = QType::Q6_G64_FP16;
    const QType q8 = QType::Q8_G32_FP16, fp4 = QType::NVFP4;
    require(ops::sparse_moe_admits(layer(q4, q5, q8, q8)) &&
                ops::sparse_moe_admits(layer(q4, q6, q8, q8)) &&
                ops::sparse_moe_admits(layer(q8, q8, q8, q8)),
            "a SparseMoe codec profile was sent to the generic MoE path");
    // The NVFP4 profile runs on the sm_120a expert kernels; a build without them sends its layers
    // to the generic moe Op, which reads NVFP4 on every architecture.
    require(ops::sparse_moe_admits(layer(fp4, fp4, fp4, fp4)) == ops::detail::kNativeNvfp4,
            ops::detail::kNativeNvfp4
                ? "the NVFP4 SparseMoe profile was sent to the generic MoE path"
                : "the NVFP4 SparseMoe profile was admitted without the sm_120a expert kernels");
    // By the width of the call: the NVFP4 profile alone.
    require(ops::sparse_moe_wide_only(layer(fp4, fp4, fp4, fp4)) == ops::detail::kNativeNvfp4 &&
                !ops::sparse_moe_wide_only(layer(fp4, fp4, q8, q8)) &&
                !ops::sparse_moe_wide_only(layer(q4, q5, q8, q8)) &&
                !ops::sparse_moe_wide_only(layer(q8, q8, q8, q8)),
            "another profile than NVFP4's leaves its narrow rounds to the generic MoE path");
    require(!ops::sparse_moe_admits(layer(q8, q6, q8, q8)) &&
                !ops::sparse_moe_admits(layer(q4, q8, q8, q8)) &&
                !ops::sparse_moe_admits(layer(q8, q5, q8, q8)) &&
                !ops::sparse_moe_admits(layer(fp4, q8, fp4, fp4)) &&
                !ops::sparse_moe_admits(layer(q4, q5, fp4, fp4)) &&
                !ops::sparse_moe_admits(layer(fp4, fp4, q8, q8)),
            "a mixed gate/down or routed/shared pair was sent to SparseMoe");
    require(!ops::sparse_moe_admits(layer(QType::GGML_IQ2_S, QType::GGML_IQ3_XXS, QType::GGML_Q6_K,
                                          QType::GGML_Q6_K)) &&
                !ops::sparse_moe_admits(layer(q4, q5, q8, q8, 128)) &&
                !ops::sparse_moe_admits(layer(q4, q5, q8, q8, 256, QType::GGML_Q6_K)),
            "a GGUF bank, another geometry or a quantized router was sent to SparseMoe");
}

// A MoE layer with int4 zero-point experts (GPTQ / AWQ / AutoRound) takes the generic MoE Op: its
// gate/up bank is one converter parent that the per-expert Uses (2 per expert, in bank order)
// cover exactly, and preparing them must give that whole parent as one Weight, unmoved, the
// format and zero-point layout intact. Gaps or a reordered expert are refused.
void u4_expert_bank() {
    constexpr std::uint64_t experts = 4, width = 64, hidden = 256;
    for (const auto format : {QType::U4_G128_ZP_FP16, QType::U4_G32_ZP_FP16}) {
        const std::array<std::uint64_t, 2> shape{experts * 2 * width, hidden};
        const auto geometry = weight_geometry(format, QuantLayout::RowGroupZp, shape);
        std::vector<std::byte> bytes(geometry.bytes);
        const WeightParent parent{geometry, bytes.data(), 0.0F};
        const std::uint64_t matrix = width * hidden;
        std::vector<WeightView> views;
        for (std::uint64_t i = 0; i < 2 * experts; ++i) {
            views.push_back({{width, hidden}, {{&parent, i * matrix, (i + 1) * matrix}}});
        }
        std::vector<ops::WeightInput> inputs;
        for (const auto& view : views) { inputs.push_back({view, ops::LinearPolicy::AllowA8}); }
        const auto bank = ops::prepare_linear_weight(inputs);
        require(bank.weight.qtype == format && bank.weight.layout == QuantLayout::RowGroupZp &&
                    bank.weight.payload == bytes.data() &&
                    bank.weight.n == static_cast<std::int32_t>(experts * 2 * width) &&
                    bank.weight.k == static_cast<std::int32_t>(hidden),
                "an int4 zero-point expert bank did not prepare as its whole parent");
        // WeightInput holds a reference: the altered banks are built, not edited.
        std::vector<ops::WeightInput> swapped, gap;
        for (std::size_t i = 0; i < views.size(); ++i) {
            const std::size_t j = i == 2 ? 3 : i == 3 ? 2 : i;
            swapped.push_back({views[j], ops::LinearPolicy::AllowA8});
            if (i != 1) { gap.push_back({views[i], ops::LinearPolicy::AllowA8}); }
        }
        rejects<std::invalid_argument>([&] { (void)ops::prepare_linear_weight(swapped); },
                                       "reordered experts silently changed the bank's row order");
        rejects<std::invalid_argument>([&] { (void)ops::prepare_linear_weight(gap); },
                                       "an expert bank with a missing matrix was accepted");
    }
}

void invalid_model_data() {
    ModelFixture fixture;
    const Json original = fixture.file.root;
    const auto bad      = [&](auto mutate) {
        fixture.file.root = original;
        mutate(fixture.file.root);
        fixture.file.write();
        rejects(
            [&] {
                artifact::Reader reader(fixture.file.entry);
                (void)qwen::plan_load(reader);
            },
            "invalid model data was accepted");
    };
    bad([](Json& root) { root["components"]["text"]["config"]["layer_types"] = Json::array(); });
    bad([](Json& root) { root["components"]["text"]["config"]["num_key_value_heads"] = 3; });
    bad([](Json& root) {
        root["components"]["text"]["config"]["rope_parameters"]["mrope_section"] = {0, 2, 0};
    });
    bad([](Json& root) {
        root["bindings"]["text/layers/0/attention/query"]["parts"][0]["range"] = {0, 8 * 128};
    });
    bad([](Json& root) { root["uses"][1].erase("activation_policy"); });
    bad([](Json& root) { root["components"]["text"]["config"]["vocab_size"] = 264; });
}

} // namespace

// A text-only artifact (no Vision component) loads its Text backbone; asking it for Vision is
// refused by naming the missing component.
void text_only_artifact() {
    ModelFixture fixture;
    fixture.file.root["components"].erase("vision");
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    auto plan = qwen::plan_load(reader);
    require(!plan.config().vision && !plan.weights().vision, "a text-only plan bound Vision");
    std::string refusal;
    try {
        (void)qwen::plan_load(reader, {.vision = true});
    } catch (const std::exception& error) { refusal = error.what(); }
    require(refusal.find("no vision component") != std::string::npos,
            ("a text-only artifact refused Vision without naming the missing component: " +
             refusal)
                .c_str());
}

// A drafter's positions (#458): one of sliding layers only drafts at any position (its scores read
// distances within its window); a full-attention layer keeps its trained positions, until it folds
// (FOLD: its window at their own positions, the rows before at one shared position).
void draft_positions() {
    qwen::DraftConfig d;
    d.num_hidden_layers       = 6;
    d.max_position_embeddings = 262144;
    d.layer_types.assign(5, qwen::DraftAttentionKind::SlidingAttention);
    d.layer_types.push_back(qwen::DraftAttentionKind::FullAttention);
    require(d.position_capacity() == 262144, "a full-attention drafter layer lost its trained positions");
    d.fold_window = 4096;
    require(d.full_layer_count() == 1 && d.position_capacity() == std::numeric_limits<std::uint64_t>::max(),
            "a folding full layer kept a position bound");
    qwen::DraftConfig sliding = d;
    sliding.fold_window       = 0;
    sliding.layer_types.assign(6, qwen::DraftAttentionKind::SlidingAttention);
    require(sliding.position_capacity() == std::numeric_limits<std::uint64_t>::max(),
            "a sliding-only drafter kept a position bound");
}

// The Qwen4 kernels' geometry: the published one passes; any field off it is refused at engine
// start with the field and the supported value named.
void qwen4_kernel_geometry() {
    namespace q35 = ninferno::models::qwen3_5;
    q35::TextConfig text;
    text.hidden_size = 2048;
    text.attention   = q35::AttentionConfig{16, 2, 256};
    q35::Qwen4TextConfig q;
    q.hc      = {4, 256};
    q.indexer = {4, 128, 2048, 4, {0, 0, 0, 4, 0, 0, 0, 4}};
    q35::PleConfig ple;
    ple.ngram_size      = 3;
    ple.heads_per_ngram = 8;
    ple.dim             = 128;
    ple.conv_kernel     = 4;
    q.ple               = ple;
    text.qwen4          = q;
    q35::require_qwen4_kernel_geometry(text);
    const auto refused = [](q35::TextConfig bad, const std::string& field) {
        try {
            q35::require_qwen4_kernel_geometry(bad);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find(field) == std::string::npos) {
                throw std::runtime_error("Qwen4 geometry refusal does not name " + field + ": " +
                                         error.what());
            }
            return;
        }
        throw std::runtime_error("Qwen4 geometry with another " + field + " was accepted");
    };
    auto bad                          = text;
    bad.qwen4->indexer.compress_ratio = 8;
    refused(bad, "compress_ratio");
    bad                                = text;
    bad.qwen4->indexer.layer_ratios[3] = 8;
    refused(bad, "compress_ratios[]");
    bad                        = text;
    bad.qwen4->ple->ngram_size = 4;
    refused(bad, "ple_ngram_size");
    bad                 = text;
    bad.qwen4->hc.count = 2;
    refused(bad, "hc_count");
    bad             = text;
    bad.hidden_size = 2304; // not a multiple of 512
    refused(bad, "hidden_size");
    bad                                = text;
    bad.attention->num_key_value_heads = 4;
    refused(bad, "num_key_value_heads");
    bad                                = text;
    bad.attention->num_attention_heads = 32;
    refused(bad, "num_attention_heads");
    bad                 = text;
    bad.qwen4->ple->dim = 100;
    refused(bad, "ple_dim");
    // Qwen3.8-Flash-Next: hidden 2560, 24 query heads, low rank 320, 160-value PLE rows.
    auto flash                           = text;
    flash.hidden_size                    = 2560;
    flash.attention->num_attention_heads = 24;
    flash.qwen4->hc.low_rank             = 320;
    flash.qwen4->ple->dim                = 160;
    q35::require_qwen4_kernel_geometry(flash);
}

// The proposal head keeps the rows its most demanding drafter asks for; a load takes those of its
// own drafter alone, the leading ones, and their ids. DFlash2 reads all of them.
void proposal_rows_per_drafter() {
    ModelFixture fixture;
    fixture.tensor("proposal/head", {64, 128}, QType::Q4_G64_FP16, QuantLayout::RowSplit);
    fixture.tensor("proposal/head-fp8", {64, 128}, QType::FP8_E4M3FN_ROW_BF16,
                   QuantLayout::RowScale);
    fixture.tensor("proposal/token_ids", {64}, QType::INT32);
    const auto ids = fixture.file.root["objects"].back()["offset"].get<std::size_t>();
    for (std::size_t i = 0; i < 64; ++i) { put_word(fixture.file.payload, ids + 4 * i, 63 - i, 4); }
    fixture.file.root["bindings"]["proposal/token_ids"] = {{"object", "proposal/token_ids"}};
    for (const char* drafter : {"mtp", "dflash", "dflash2"}) {
        fixture.use("proposal/head", std::string(drafter) + "/final_hidden");
    }
    fixture.file.root["files"] =
        Json::array({{{"path", nullptr}, {"payload_bytes", fixture.file.payload.size()}}});
    artifact::Proposal proposal;
    proposal.indexed      = true;
    proposal.rows         = 64;
    proposal.drafter_rows = {{"mtp", 24}, {"dflash2", 48}};
    qwen::TextConfig text;
    text.hidden_size = 128;
    text.vocab_size  = 272;
    const auto check = [&](const char* object, SpeculativeBackend backend, std::uint64_t rows) {
        fixture.file.root["bindings"]["proposal/head"] = {{"object", object}};
        fixture.file.write();
        const artifact::Reader reader(fixture.file.entry);
        artifact::Binder binder(reader);
        qwen::loading::Bindings bindings(binder);
        const auto bound =
            qwen::loading::bind_proposal(bindings, proposal, text, {.speculative = backend}, 272);
        require(bound.rows == rows && bound.global_token_ids.size() == rows &&
                    bound.global_token_ids.front() == 63 &&
                    bindings.at(bound.head).reference.shape == artifact::Shape{rows, 128} &&
                    bindings.at(*bound.token_ids).reference.shape == artifact::Shape{rows},
                "a drafter binds other rows of the proposal head than its own");
        const auto plan = std::move(binder).finish();
        require(plan.device_objects.size() == 2, "the proposal head places more than head and ids");
        for (const auto& placed : plan.device_objects) {
            const auto geometry = artifact::device_geometry(reader, placed);
            require(geometry.shape.at(0) == rows && placed.bytes == geometry.bytes,
                    "rows no drafter reads take device memory");
        }
    };
    check("proposal/head", SpeculativeBackend::Mtp, 24);
    check("proposal/head", SpeculativeBackend::DFlash, 64);
    check("proposal/head", SpeculativeBackend::DFlash2, 64);
    // Row-scaled FP8 is read whole.
    check("proposal/head-fp8", SpeculativeBackend::Mtp, 64);
}

int main() {
    try {
        text_only_artifact();
        proposal_rows_per_drafter();
        draft_positions();
        joined_input_rows();
        logical_data_and_instances();
        separate_drafter_counted();
        four_bit_policy_is_shared();
        native_uses();
        u4_expert_bank();
        invalid_model_data();
        moe_path_selection();
        qwen4_kernel_geometry();
        std::cout << "model config, binding, resources and Use checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
