// Whether the engine runs a model, from what a repository shows before a download
// (convert/support.h): each rule on the facts that trigger it, and the facts of real hub
// repositories that the plan without weights accepted before (2026-10-25).

#include "convert/fetch.h"
#include "convert/gemma4.h"
#include "convert/gguf_model.h"
#include "convert/ggml_quants.h"
#include "convert/support.h"
#include "gguf_writer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cv = ninferno::convert;
using Json   = nlohmann::json;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

cv::Support of(const cv::SupportFacts& facts) { return cv::model_support(facts); }

cv::SupportFacts chat(const std::string& architecture) {
    cv::SupportFacts f;
    f.pipeline      = "text-generation";
    f.config        = Json{{"architectures", Json::array({architecture})}};
    f.chat_template = true;
    return f;
}

bool says(const cv::Support& s, cv::Verdict verdict, const std::string& part) {
    return s.verdict == verdict && s.reason.find(part) != std::string::npos;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: ninferno_convert_model_support_test SOURCE_DIR\n";
        return 2;
    }
    using cv::Verdict;
    // The task: autotrust/JEV-9B (a decision model) is tagged text-classification.
    {
        auto f     = chat("Qwen3_5ForCausalLM");
        f.pipeline = "text-classification";
        expect(says(of(f), Verdict::Unsupported, "not a text generation model"), "task");
        f.pipeline.clear();
        expect(of(f).verdict == Verdict::Supported, "an unsaid task is no reason to refuse");
    }
    // The weights' format: MLX by library or by packed U32 tensors, bitsandbytes by its method.
    {
        auto f    = chat("LlamaForCausalLM");
        f.library = "mlx";
        expect(says(of(f), Verdict::Unsupported, "MLX"), "MLX by library");
        f.library       = "transformers";
        f.weight_dtypes = {"U32", "BF16"}; // openbmb/MiniCPM5-2B-MLX
        expect(says(of(f), Verdict::Unsupported, "packed U32"), "MLX by its packing");
        f.config["quantization_config"] = {{"quant_method", "gptq"}, {"bits", 4}};
        expect(of(f).verdict == Verdict::Supported, "U32 under a GPTQ quantization_config");
        // openbmb/MiniCPM5-2B-MLX: MLX's own block, repeated as a quantization_config without a
        // method.
        auto mlx                           = chat("LlamaForCausalLM");
        mlx.config["quantization"]         = {{"group_size", 64}, {"bits", 4}, {"mode", "affine"}};
        mlx.config["quantization_config"]  = mlx.config["quantization"];
        expect(says(of(mlx), Verdict::Unsupported, "MLX"), "MLX by its quantization block");
        mlx.config.erase("quantization");
        mlx.weight_dtypes = {"U32", "BF16"};
        expect(says(of(mlx), Verdict::Unsupported, "packed U32"),
               "U32 under a quantization_config without a method");
        f.config["quantization_config"] = {{"quant_method", "bitsandbytes"}, {"load_in_4bit", true}};
        expect(says(of(f), Verdict::Unsupported, "bitsandbytes"), "bitsandbytes");
        // RadixArk/Muse-Glimmer-NVFP4: Model Optimizer's mixed NVFP4 and MXFP8 layers (its
        // tensors U8 and BF16, not the packed U32 above).
        f.weight_dtypes                 = {"U8", "BF16"};
        f.config["quantization_config"] = {
            {"quant_algo", "MIXED_PRECISION"},
            {"quantized_layers",
             {{"model.layers.0.mlp.up_proj", {{"quant_algo", "NVFP4"}, {"group_size", 16}}},
              {"model.layers.0.mlp.down_proj", {{"quant_algo", "MXFP8"}}}}}};
        expect(says(of(f), Verdict::Unsupported, "MXFP8"), "Model Optimizer MXFP8 layers");
        f.config["quantization_config"]["quantized_layers"].erase("model.layers.0.mlp.down_proj");
        expect(of(f).verdict == Verdict::Supported, "Model Optimizer NVFP4 layers");
        // meta-models/Muse-Glimmer-1.5-30B-NVFP4: MXFP8 only in the vision encoder, which a text
        // conversion does not read.
        f.config["quantization_config"]["quantized_layers"]
                ["model.vision_tower.encoder.layers.0.mlp.fc1"] = {{"quant_algo", "MXFP8"}};
        expect(of(f).verdict == Verdict::Supported, "MXFP8 only in the vision encoder");
    }
    // The architecture: the converter's lists, a drafter's kind, a GGUF's general.architecture.
    {
        expect(says(of(chat("GPTNeoXForCausalLM")), Verdict::Unsupported, "GPTNeoXForCausalLM"),
               "another architecture");
        expect(says(of(chat("Qwen3VLForConditionalGeneration")), Verdict::Unsupported,
                    "Qwen3VLForConditionalGeneration"),
               "Qwen3-VL");
        const auto qwen = of(chat("Qwen3ForCausalLM"));
        expect(qwen.verdict == Verdict::Supported && qwen.role == "model" &&
                   qwen.reason.find("not checked") != std::string::npos,
               "a dense decoder from the hub's part of config.json, its fields not checked");
        // Inkling 2 from the hub's part of config.json, both classes the converter takes (#1226).
        for (const char* arch :
             {"Inkling2LoopForCausalLM", "Inkling2LoopForConditionalGeneration"}) {
            expect(of(chat(arch)).verdict == Verdict::Supported, std::string("Inkling 2: ") + arch);
        }
        expect(of(chat("Qwen3_5ForConditionalGeneration")).verdict == Verdict::Supported,
               "Qwen3.5");
        const auto dflash = of(chat("DFlashDraftModel"));
        expect(dflash.verdict == Verdict::Supported && dflash.role == "drafter", "a DFlash drafter");
        expect(cv::serve_refusal(dflash).find("beside its model") != std::string::npos &&
                   cv::serve_refusal(qwen).empty(),
               "a drafter is not served alone, a model is");
        expect(says(of(chat("Eagle3DraftModel")), Verdict::Unsupported, "no engine runs"),
               "an EAGLE-3 drafter");
        // nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark: a drafter, not the model.
        const auto dspark = of(chat("Qwen3DSparkModel"));
        expect(dspark.verdict == Verdict::Unsupported && dspark.role == "drafter" &&
                   dspark.reason.find("no engine runs") != std::string::npos,
               "a DSpark drafter: " + dspark.reason);
        cv::SupportFacts g;
        g.gguf              = true;
        g.gguf_architecture = "lfm2";
        expect(says(of(g), Verdict::Unsupported, "lfm2"), "a GGUF of another architecture");
        g.gguf_architecture = "qwen35";
        expect(of(g).verdict == Verdict::Supported, "a Qwen3.5 GGUF");
        // Inkling 2's GGUF under both names map_gguf_model accepts (#1226 codex).
        for (const char* name : {"inkling2_loop", "inkling2"}) {
            g.gguf_architecture = name;
            expect(of(g).verdict == Verdict::Supported, std::string("an Inkling 2 GGUF: ") + name);
        }
        g.gguf_architecture = "qwen35";
        // cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF: 374 NVFP4 matrices beside Q5_K/Q6_K/Q8_0
        // ones. The official NVFP4 layout (NVFP4 beside unquantized tensors) and a K-quant run.
        g.gguf_nvfp4_matrices = 374;
        g.gguf_block_matrices = 122;
        expect(says(of(g), Verdict::Unsupported, "mixes NVFP4 matrices (374)"),
               "a GGUF mixing NVFP4 and GGML blocks");
        g.gguf_block_matrices = 0;
        expect(of(g).verdict == Verdict::Supported, "an NVFP4 GGUF beside unquantized tensors");
        g.gguf_nvfp4_matrices = 0;
        g.gguf_block_matrices = 400;
        expect(of(g).verdict == Verdict::Supported, "a K-quant GGUF");
        // prism-ml/Ternary-Bonsai-2-2B-gguf: every matrix is W * D * H.
        g.gguf_rotated = true;
        expect(says(of(g), Verdict::Unsupported, "prism.hadamard"), "a GGUF of turned weights");
        g.gguf_rotated        = false;
        g.gguf_block_matrices = 0;
        g.gguf_architecture = "clip";
        expect(of(g).verdict == Verdict::Unsupported && of(g).role == "projector", "a projector");
        g.gguf_architecture.clear();
        expect(of(g).verdict == Verdict::Unknown, "a GGUF not read yet");
        g.gguf_error = "output.weight: unknown ggml type 142";
        expect(says(of(g), Verdict::Unsupported, "unknown ggml type"), "an unreadable GGUF");
    }
    // Qwen/Qwen3.6-35B-A3B: a Qwen3.5/3.6 MoE published unquantized has no recipe the engine
    // runs as published; a quantized release of it does, and so does the dense model.
    {
        auto moe          = chat("Qwen3_5MoeForConditionalGeneration");
        moe.config["text_config"] = {{"num_experts", 256}};
        moe.weight_dtypes = {"BF16"};
        expect(says(of(moe), Verdict::Unsupported, "unquantized Qwen3.5/3.6 MoE"),
               "an unquantized Qwen3.6 MoE");
        moe.weight_dtypes = {"BF16", "F8_E4M3", "U8"};
        expect(of(moe).verdict == Verdict::Supported, "an NVFP4 Qwen3.6 MoE");
        moe.weight_dtypes.clear();
        expect(of(moe).verdict == Verdict::Supported, "dtypes not known: not refused");
        auto dense          = chat("Qwen3_5ForConditionalGeneration");
        dense.weight_dtypes = {"BF16"};
        expect(of(dense).verdict == Verdict::Supported, "an unquantized dense Qwen3.5");
    }
    // A gated repository: a token is what is missing, unless the architecture already refuses.
    {
        auto f        = chat("LlamaForCausalLM");
        f.needs_token = true;
        expect(of(f).verdict == Verdict::NeedsToken, "a gated Llama");
        auto other        = chat("GPTNeoXForCausalLM");
        other.needs_token = true;
        expect(of(other).verdict == Verdict::Unsupported, "a gated model of another architecture");
    }
    // The chat template: a base model has none (PowCal/deepseek-math-7b-base-4bit).
    {
        auto f          = chat("LlamaForCausalLM");
        f.chat_template = false;
        expect(says(of(f), Verdict::Unsupported, "no chat template"), "a base model");
        f.chat_template.reset();
        expect(of(f).verdict == Verdict::Supported, "an unknown template is no reason to refuse");
    }
    // The whole config.json: the converter's field checks.
    {
        std::ifstream in(std::string(argv[1]) + "/tests/convert_native/fixtures/dense_rope.json");
        const auto config = Json::parse(in).at("llama32_1b").at("config");
        auto f            = chat("LlamaForCausalLM");
        f.config          = config;
        f.full_config     = true;
        const auto ok     = of(f);
        expect(ok.verdict == Verdict::Supported && ok.reason.empty(),
               "Llama 3.2 1B's whole config.json: " + ok.reason);
        f.config["mlp_bias"] = true;
        expect(says(of(f), Verdict::Unsupported, "mlp_bias"), "a field the converter refuses");
    }
    // GGUF files on disk: a split model's parts count together (NVFP4 in one, Q8_0 in the other),
    // and a plain type (F64) is no block encoding beside NVFP4.
    {
        namespace gg = ninferno::convert::ggml;
        const auto dir = std::filesystem::temp_directory_path() / "ninferno_model_support_gguf";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto blocks = [](std::uint32_t type, std::uint64_t elements) {
            const auto t = gg::traits(type);
            return std::vector<std::uint8_t>(elements / t->block * t->bytes, 0);
        };
        const auto write = [&](const std::string& name, bool head, std::uint32_t type,
                               std::uint64_t columns) {
            ninferno::convert::testing::GgufWriter w;
            if (head) {
                w.kv_str("general.architecture", "qwen35");
                w.kv_str("tokenizer.chat_template", "{{ messages }}");
            }
            w.tensor(name + ".weight", {columns, 2}, type, blocks(type, columns * 2));
            const auto bytes = w.finish();
            std::ofstream(dir / name, std::ios::binary)
                .write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
        };
        write("m-00001-of-00002.gguf", true, gg::NVFP4, 64);
        write("m-00002-of-00002.gguf", false, gg::Q8_0, 64);
        const auto split = cv::local_support_facts(dir / "m-00001-of-00002.gguf");
        expect(split.gguf_nvfp4_matrices == 1 && split.gguf_block_matrices == 1 &&
                   says(of(split), Verdict::Unsupported, "mixes NVFP4"),
               "a split GGUF mixing NVFP4 and Q8_0 across its parts");
        write("plain.gguf", true, gg::NVFP4, 64);
        auto plain = cv::local_support_facts(dir / "plain.gguf");
        expect(plain.gguf_block_matrices == 0 && of(plain).verdict == Verdict::Supported,
               "an NVFP4 GGUF alone");
        write("f64.gguf", false, gg::F64, 64);
        const auto f64 = cv::local_support_facts(dir / "f64.gguf");
        expect(f64.gguf_block_matrices == 0, "an F64 matrix is plain, no block encoding");
        expect(!f64.gguf_rotated, "an ordinary GGUF is not turned");
        {
            ninferno::convert::testing::GgufWriter w;
            w.kv_str("general.architecture", "qwen35");
            w.kv_u32("prism.hadamard.version", 2);
            w.tensor("t.weight", {64, 2}, gg::Q8_0, blocks(gg::Q8_0, 128));
            const auto bytes = w.finish();
            std::ofstream(dir / "turned.gguf", std::ios::binary)
                .write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
        }
        const auto turned = cv::local_support_facts(dir / "turned.gguf");
        expect(turned.gguf_rotated && says(of(turned), Verdict::Unsupported, "prism.hadamard"),
               "a GGUF of turned weights is told by its header");
        // No template in the header: none, unless a chat_template.jinja lies beside the file (as
        // the converter reads it, and the hub facts count it, #587).
        expect(f64.chat_template == false, "a GGUF without a template ships none");
        std::ofstream(dir / "chat_template.jinja") << "{{ messages }}";
        expect(cv::local_support_facts(dir / "f64.gguf").chat_template == true,
               "a GGUF with a chat_template.jinja beside it ships that template");
        std::filesystem::remove_all(dir);
    }
    // A DSpine drafter is a DFlash draft by architecture name (and as a GGUF), not by arithmetic:
    // reported unsupported by every route, never converted as a plain DFlash draft.
    {
        namespace gg   = ninferno::convert::ggml;
        const auto dir = std::filesystem::temp_directory_path() / "ninferno_model_support_dspine";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto write = [&](const std::string& name, bool dspine) {
            ninferno::convert::testing::GgufWriter w;
            w.kv_str("general.architecture", "dflash");
            w.tensor("fc.weight", {4, 2}, gg::F32, std::vector<std::uint8_t>(32, 0));
            if (dspine) {
                w.tensor("dspine_codebook.weight", {4, 2}, gg::F32,
                         std::vector<std::uint8_t>(32, 0));
            }
            const auto bytes = w.finish();
            std::ofstream(dir / name, std::ios::binary)
                .write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            return bytes;
        };
        write("plain.gguf", false);
        const auto bytes = write("dspine.gguf", true);
        const auto plain = cv::local_support_facts(dir / "plain.gguf");
        expect(!plain.dspine && of(plain).verdict == Verdict::Supported &&
                   of(plain).role == "drafter",
               "a DFlash GGUF drafter is supported");
        const auto facts = cv::local_support_facts(dir / "dspine.gguf");
        expect(facts.dspine && says(of(facts), Verdict::Unsupported, "DSpine") &&
                   of(facts).role == "drafter",
               "a DSpine GGUF drafter is not supported yet");
        // The mapper refuses it by name, whatever the metadata (the head-only read falls
        // through to a whole download otherwise).
        const auto file = cv::parse_gguf_head(reinterpret_cast<const std::byte*>(bytes.data()),
                                              bytes.size(), bytes.size(), "dspine.gguf");
        std::map<std::string, cv::TensorInfo> stored;
        for (const auto& tensor : file.tensors) {
            cv::TensorInfo info;
            info.name  = tensor.name;
            info.shape = tensor.shape();
            stored.emplace(tensor.name, std::move(info));
        }
        bool refused = false;
        try {
            (void)cv::map_gguf_model(
                file,
                [&](const std::string& name) -> const cv::TensorInfo* {
                    const auto it = stored.find(name);
                    return it == stored.end() ? nullptr : &it->second;
                },
                [](const cv::TensorInfo&, std::uint64_t, std::uint64_t, void*) {}, "dspine.gguf");
        } catch (const std::exception& error) {
            refused = std::string(error.what()).find("DSpine") != std::string::npos;
        }
        expect(refused, "the GGUF mapper refuses a DSpine file by name");
        std::filesystem::remove_all(dir);

        // The hub's tag and a config with the bridge.
        const auto tagged = cv::search_support_facts(
            Json{{"pipeline_tag", "text-generation"}, {"tags", Json::array({"dspine"})}});
        expect(tagged.dspine, "the hub's dspine tag");
        auto config = chat("DFlashDraftModel");
        expect(of(config).verdict != Verdict::Unsupported ||
                   of(config).reason.find("DSpine") == std::string::npos,
               "a DFlash config is no DSpine");
        config.config["dflash_config"] = Json{{"selected_prefix_code_bridge", Json::object()}};
        expect(says(of(config), Verdict::Unsupported, "DSpine"), "a config with the bridge");

        // Converting a DSpine config, Tencent's real ones (full-attention Qwen3-8B, which the
        // block-DFlash adapter would take, and the sliding 27B), is refused.
        for (const char* name : {"config_qwen3_8b.json", "config.json"}) {
            std::ifstream in(std::string(argv[1]) + "/tests/fixtures/dspine/" + name);
            const auto source = ninferno::convert::OJson::parse(in);
            bool converted    = true;
            try {
                (void)cv::default_recipe(source);
            } catch (const std::exception& error) {
                converted = std::string(error.what()).find("DSpine") == std::string::npos;
            }
            expect(!converted, std::string("converting ") + name + " is refused as DSpine");
        }
    }
    // A checkpoint folder on disk: its config.json and its template files.
    {
        std::ifstream in(std::string(argv[1]) + "/tests/convert_native/fixtures/dense_rope.json");
        const auto config = Json::parse(in).at("llama32_1b").at("config");
        const auto dir    = std::filesystem::temp_directory_path() / "ninferno_model_support_disk";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "config.json") << config.dump();
        std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token": "<s>"})";
        expect(says(of(cv::local_support_facts(dir)), Verdict::Unsupported, "no chat template"),
               "a folder without a template");
        std::ofstream(dir / "chat_template.jinja") << "{{ messages }}";
        const auto ok = of(cv::local_support_facts(dir));
        expect(ok.verdict == Verdict::Supported && ok.reason.empty(),
               "a folder with config.json and a template: " + ok.reason);
        std::filesystem::remove_all(dir);
    }
    // The token a gated model needs: the hf CLI's file, replaced by a new one; the environment
    // first.
    {
        const auto dir = std::filesystem::temp_directory_path() / "ninferno_model_support_token";
        std::filesystem::remove_all(dir);
        ::unsetenv("HF_TOKEN");
        ::unsetenv("HUGGING_FACE_HUB_TOKEN");
        ::setenv("HF_TOKEN_PATH", (dir / "token").c_str(), 1);
        expect(cv::hub_token().value.empty(), "no token anywhere");
        cv::save_hub_token("hf_first");
        cv::save_hub_token("hf_second");
        const auto saved = cv::hub_token();
        expect(saved.value == "hf_second" && saved.source == (dir / "token").string(),
               "a saved token replaces the one before: " + saved.value);
        ::setenv("HF_TOKEN", "hf_env", 1);
        expect(cv::hub_token().value == "hf_env" && cv::hub_token().source == "HF_TOKEN",
               "HF_TOKEN comes first");
        ::unsetenv("HF_TOKEN");
        cv::save_hub_token("");
        expect(cv::hub_token().value.empty() && !std::filesystem::exists(dir / "token"),
               "an empty token removes the file");
        ::unsetenv("HF_TOKEN_PATH");
        std::filesystem::remove_all(dir);
    }
    // A rate-limited answer's wait: the hub's RateLimit t= of an exhausted quota (the largest of
    // several), else Retry-After in seconds, else none.
    expect(cv::rate_limit_reset_seconds({{"ratelimit", "\"api\";r=0;t=89"}}) == 89 &&
               cv::rate_limit_reset_seconds(
                   {{"ratelimit", "\"api\";r=0;t=12, \"pages\";r=0;t=40"}}) == 40 &&
               cv::rate_limit_reset_seconds({{"retry-after", "30"}}) == 30 &&
               !cv::rate_limit_reset_seconds({{"retry-after", "Wed, 21 Oct 2026 07:28:00 GMT"}}) &&
               !cv::rate_limit_reset_seconds({}),
           "a rate limit's reset from its headers");
    expect(cv::rate_limit_reset_seconds(
               {{"ratelimit", "\"api\";r=10;t=299"}, {"retry-after", "2"}}) == 2 &&
               cv::rate_limit_reset_seconds(
                   {{"ratelimit", "\"api\";r=10;t=299, \"resolvers\";r=0;t=7"}}) == 7 &&
               !cv::rate_limit_reset_seconds({{"ratelimit", "\"api\";r=3;t=120"}}),
           "a quota with requests left is not what refused");
    // The hub search's answer for one model: its facts.
    {
        const auto facts = cv::search_support_facts(Json::parse(R"({
            "id": "PowCal/deepseek-math-7b-base-4bit", "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "config": {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
                       "quantization_config": {"quant_method": "bitsandbytes"},
                       "tokenizer_config": {"bos_token": "<s>"}},
            "safetensors": {"parameters": {"F32": 1, "BF16": 2, "U8": 3}}})"));
        // The summary shows no template: unknown (the file itself may hold one), not "none".
        expect(!facts.chat_template && facts.weight_dtypes.size() == 3,
               "the search's facts: the template unknown, three dtypes");
        expect(says(of(facts), Verdict::Unsupported, "bitsandbytes"),
               "the search's facts refuse bitsandbytes first");
        const auto gguf = cv::search_support_facts(Json::parse(R"({
            "id": "unsloth/Qwen3.5-9B-GGUF", "pipeline_tag": "image-text-to-text",
            "gguf": {"architecture": "qwen35", "chat_template": "{{ x }}"}})"));
        expect(gguf.gguf && of(gguf).verdict == Verdict::Supported, "a GGUF from the search");
        // Safetensors beside a GGUF: the fetch takes them, so their config decides.
        const auto mixed = cv::search_support_facts(Json::parse(R"({
            "id": "org/mixed", "pipeline_tag": "text-generation",
            "config": {"architectures": ["Qwen3ForCausalLM"],
                       "tokenizer_config": {"chat_template": "{{ x }}"}},
            "gguf": {"architecture": "lfm2", "chat_template": "{{ x }}"},
            "safetensors": {"parameters": {"BF16": 1}}})"));
        expect(!mixed.gguf && of(mixed).verdict == Verdict::Supported,
               "a mixed search result is judged by its safetensors");
        // A model card's base models, in its order: one named, a merge's several, none.
        const auto merge = cv::search_support_facts(Json::parse(R"({
            "id": "org/merge", "cardData": {"base_model": ["org/a", "org/b"]}})"));
        expect(merge.base_models == std::vector<std::string>{"org/a", "org/b"} &&
                   cv::card_base_models(Json::parse(R"({"cardData": {"base_model": "org/a"}})")) ==
                       std::vector<std::string>{"org/a"} &&
                   facts.base_models.empty(),
               "the card's base models");
    }
    // --quant picks one GGUF model as the fetch does, for the plan without weights too
    // (convert::gguf_group_for_quant, convert::listed_quant_for): "Q4_K_M" takes UD-Q4_K_M where
    // that is the only one, an exact label wins, "4bit" the largest 4-bit model.
    {
        const std::map<std::string, std::uint64_t> groups = {
            {"m-UD-Q4_K_M", 10}, {"m-Q4_K_S", 9}, {"m-UD-Q4_K_XL", 11}, {"m-Q8_0", 20}};
        expect(cv::gguf_group_for_quant(groups, "Q4_K_M", "r") == "m-UD-Q4_K_M",
               "a label inside a longer one takes it");
        expect(cv::gguf_group_for_quant(groups, "4bit", "r") == "m-UD-Q4_K_XL",
               "a width takes the largest of that width");
        bool threw = false;
        try {
            (void)cv::gguf_group_for_quant(groups, "Q4_K", "r");
        } catch (const std::runtime_error&) { threw = true; }
        expect(threw, "a label several models hold, none exactly, names them");
        // A split model's group starts with its folder (unsloth/Qwen4-35B-A3B-GGUF): the label
        // ending the file's name is the exact one, not the folder's.
        const std::map<std::string, std::uint64_t> folders = {{"UD-Q6_K/m-UD-Q6_K", 40},
                                                              {"UD-Q6_K_XL/m-UD-Q6_K_XL", 42},
                                                              {"UD-Q4_K_M/m-UD-Q4_K_M", 20}};
        expect(cv::gguf_group_for_quant(folders, "UD-Q6_K", "r") == "UD-Q6_K/m-UD-Q6_K" &&
                   cv::gguf_group_for_quant(folders, "UD-Q6_K_XL", "r") ==
                       "UD-Q6_K_XL/m-UD-Q6_K_XL",
               "an exact label in a folder of its name wins");
        std::vector<cv::RepoQuant> listing(3);
        listing[0].quant  = "UD-Q4_K_M";
        listing[0].format = "gguf";
        listing[0].bytes  = 10;
        listing[0].files  = {{.path = "m-UD-Q4_K_M.gguf", .size = 10}};
        listing[1].quant  = "Q8_0";
        listing[1].format = "gguf";
        listing[1].bytes  = 20;
        listing[1].files  = {{.path = "Q8_0/m-Q8_0-00001-of-00002.gguf", .size = 10},
                             {.path = "Q8_0/m-Q8_0-00002-of-00002.gguf", .size = 10}};
        listing[2].quant   = "mtp-m";
        listing[2].format  = "gguf";
        listing[2].drafter = true;
        listing[2].files   = {{.path = "mtp-m-Q4_K_M.gguf"}};
        const auto q4 = cv::listed_quant_for(listing, "Q4_K_M", "r");
        const auto q8 = cv::listed_quant_for(listing, "q8_0", "r");
        expect(q4.quant == "UD-Q4_K_M" && q8.quant == "Q8_0" && q8.files.size() == 2,
               "the listing's quantization for --quant, a drafter beside them not one");
        // A whole file's group is its file name (gguf_group): a width reads its label from it.
        expect(cv::listed_quant_for(listing, "4bit", "r").quant == "UD-Q4_K_M",
               "a width over whole files");
        // A split model without a label in its names, listed a part at a time: one entry of both
        // parts, named by its group, as the fetch matches --quant.
        std::vector<cv::RepoQuant> parts(2);
        for (int i = 0; i < 2; ++i) {
            parts[i].quant  = "model-0000" + std::to_string(i + 1) + "-of-00002";
            parts[i].format = "gguf";
            parts[i].bytes  = 7;
            parts[i].files  = {{.path   = parts[i].quant + ".gguf",
                                .size   = 7,
                                .sha256 = std::string(64, char('a' + i))}};
        }
        const auto whole = cv::listed_quant_for(parts, "model", "r");
        expect(whole.quant == "model" && whole.bytes == 14 && whole.files.size() == 2 &&
                   whole.digests() == std::vector<std::string>{std::string(64, 'a'),
                                                               std::string(64, 'b')},
               "an unlabelled split model is one entry of its parts");
        // Two models one label's entry holds (A-Q4_K_M, B-Q4_K_M): each addressable by its own
        // name, a width comparing each model's own bytes.
        std::vector<cv::RepoQuant> two(2);
        two[0].quant  = "Q4_K_M";
        two[0].format = "gguf";
        two[0].files  = {{.path = "A-Q4_K_M.gguf", .size = 5, .sha256 = std::string(64, 'a')},
                         {.path = "B-Q4_K_M.gguf", .size = 9, .sha256 = std::string(64, 'b')}};
        two[0].bytes  = 14;
        two[1].quant  = "Q4_0";
        two[1].format = "gguf";
        two[1].files  = {{.path = "A-Q4_0.gguf", .size = 12}};
        two[1].bytes  = 12;
        const auto b = cv::listed_quant_for(two, "B-Q4_K_M", "r");
        expect(b.quant == "B-Q4_K_M" && b.bits == 4 &&
                   b.paths() == std::vector<std::string>{"B-Q4_K_M.gguf"} && b.bytes == 9 &&
                   b.digests() == std::vector<std::string>{std::string(64, 'b')},
               "a second model of one label's entry, by its name");
        expect(cv::listed_quant_for(two, "4bit", "r").paths() ==
                   std::vector<std::string>{"A-Q4_0.gguf"},
               "a width compares each model's own bytes (12 over B's 9, not the label's 14)");
        // One name in two folders: the entry keeps the folder, the fetch's second selection (its
        // header read) takes the same group again.
        std::vector<cv::RepoQuant> dirs(1);
        dirs[0].quant  = "Q4_K_M";
        dirs[0].format = "gguf";
        dirs[0].files  = {{.path = "A/model-Q4_K_M.gguf", .size = 5},
                          {.path = "B/model-Q4_K_M.gguf", .size = 9}};
        dirs[0].bytes  = 14;
        const auto wide = cv::listed_quant_for(dirs, "4bit", "r");
        const std::map<std::string, std::uint64_t> fetch_groups = {{"A/model-Q4_K_M.gguf", 5},
                                                                   {"B/model-Q4_K_M.gguf", 9}};
        expect(wide.quant == "B/model-Q4_K_M" &&
                   cv::gguf_group_for_quant(fetch_groups, wide.quant, "r") == "B/model-Q4_K_M.gguf",
               "a folder's model keeps its folder in the name the fetch selects again");
        const std::map<std::string, std::uint64_t> files = {{"m-UD-Q4_K_M.gguf", 10},
                                                             {"m-Q8_0.gguf", 20}};
        expect(cv::gguf_group_for_quant(files, "4bit", "r") == "m-UD-Q4_K_M.gguf",
               "a width over the fetch's whole-file groups");
    }
    // The model among a repository's files (convert::gguf_models), by the listings of repositories
    // downloaded some million times a month (2026-12-25, sizes in MiB): each was refused, or
    // planned from the shape of a file that is no model.
    {
        const auto offered = [](const std::string& repo,
                                const std::vector<std::pair<std::string, std::uint64_t>>& listing) {
            std::vector<cv::RemoteFile> files;
            for (const auto& [path, mib] : listing) {
                files.push_back({.path = path, .size = mib << 20});
            }
            std::string out;
            for (const auto& model : cv::gguf_models(files, repo)) {
                if (model.offered) { out += (out.empty() ? "" : " | ") + model.group; }
            }
            return out;
        };
        const auto expect_offered = [&](const std::string& got, const std::string& want,
                                        const std::string& what) {
            if (got != want) { std::cerr << what << ": " << got << "\n"; }
            expect(got == want, what);
        };
        // A LoRA in F16 beside split quantizations in folders of their labels.
        expect_offered(
            offered("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                    {{"Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf", 66},
                     {"UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf", 12354},
                     {"UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf", 10987},
                     {"UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf", 22568},
                     {"UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf", 10987},
                     {"mmproj-BF16.gguf", 861}}),
            "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS | "
            "UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M",
            "a LoRA is no quantization of the model beside it");
        // An older run of one quantization in a folder, LoRAs without a label.
        expect_offered(offered("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                               {{"Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", 18661},
                                {"Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf", 10987},
                                {"Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf", 30882},
                                {"Qwen4-35B-A3B-Uncensored-AD-Q6_K-00002-of-00002.gguf", 20752},
                                {"Qwen4-35B-A3B-Uncensored-LoRA.gguf", 102},
                                {"Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 4},
                                {"recompute-20261205/gguf/"
                                 "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
                                 18661},
                                {"recompute-20261205/gguf/"
                                 "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
                                 10987}}),
                       "Qwen4-35B-A3B-Uncensored-AD-IQ3_S | Qwen4-35B-A3B-Uncensored-AD-Q6_K",
                       "the quantization at the top, not the older run's");
        // One label four times: another author's file, with MTP layers and without, a variant.
        expect_offered(offered("0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
                               {{"Qwen3.8-27B-Heretic-Q4_K_M.gguf", 15781},
                                {"RVN-BF16.gguf", 51316},
                                {"RVN-IQ3_M-mtp.gguf", 12428},
                                {"RVN-IQ3_M-multilingual-mtp.gguf", 12428},
                                {"RVN-IQ3_M.gguf", 11998},
                                {"RVN-Q4_K_M-mtp.gguf", 16211},
                                {"RVN-Q4_K_M-vision.gguf", 17877},
                                {"RVN-Q4_K_M.gguf", 15781},
                                {"mtp-RVN.gguf", 1730}}),
                       "RVN-BF16.gguf | RVN-IQ3_M-mtp.gguf | RVN-Q4_K_M-mtp.gguf",
                       "of one label the file with MTP layers of its own");
        // Patches for another repository's files; a second fine-tune's quantizations.
        expect_offered(
            offered("huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
                    {{"Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf", 11559},
                     {"Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S.gguf", 11226},
                     {"Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf", 27701},
                     {"Huihui-Qwen3.8-27B-abliterated-Swift-1.5-GSQ-RCO-IQ3_S-mtp.gguf", 11559},
                     {"patch-unsloth/patch-unsloth-all/"
                      "Huihui-Qwen3.8-27B-abliterated-patch-all-0.gguf",
                      11792},
                     {"patch-unsloth/patch-unsloth-all/"
                      "Huihui-Qwen3.8-27B-abliterated-patch-all-5.gguf",
                      607}}),
            "Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf | "
            "Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf",
            "a patch without a label is no choice, nor another fine-tune's file");
        // The repository's name says which: "...-MAX-MTP", not its LOW or TBrill variants.
        const std::vector<std::pair<std::string, std::uint64_t>> david = {
            {"Qwen3.8-27B-TBrill-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ4_XS.gguf",
             14848},
            {"Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-IQ4_XS.gguf", 15770},
            {"Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-LOW-MTP-IQ4_XS.gguf",
             14643},
            {"Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ4_XS.gguf", 16282}};
        const std::string max_mtp =
            "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ4_XS.gguf";
        const std::string turbo = "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-"
                                  "Uncensored-NEO-CODER-MAX-MTP-GGUF";
        expect_offered(offered(turbo, david), max_mtp, "the variant the repository is named by");
        // --quant takes the same one.
        std::map<std::string, std::uint64_t> sizes;
        for (const auto& [path, mib] : david) { sizes[path] = mib << 20; }
        expect(cv::gguf_group_for_quant(sizes, "IQ4_XS", turbo) == max_mtp &&
                   cv::gguf_group_for_quant(sizes, "MAX-LOW-MTP-IQ4_XS", turbo) == david[2].first,
               "a label names the model a start is offered, a longer name its own");
        // A split without a label at its name's end is one model of all its parts.
        expect_offered(
            offered("AtomicChat/Qwen3.8-Flash-Next-GGUF",
                    {{"Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64-00001-of-00003.gguf", 42803},
                     {"Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64-00002-of-00003.gguf", 1536},
                     {"Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64-00003-of-00003.gguf", 36659},
                     {"imatrix.gguf", 512}}),
            "Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64", "an unlabelled split, whole");
        // Its other half is in another repository: nothing to start.
        expect_offered(
            offered("SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF",
                    {{"Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf", 12800}}),
            "", "a split without its second part");
        // The builds' n-gram table at other widths, each a file of ten gigabytes with a label.
        expect_offered(offered("dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF",
                               {{"Qwen4-35B-A3B-IQ2_XXS.gguf", 21370},
                                {"Qwen4-35B-A3B-Q4_K_M.gguf", 35717},
                                {"engram/Qwen4-35B-A3B-engram-BF16.gguf", 39065},
                                {"engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf", 10987},
                                {"engram/Qwen4-35B-A3B-engram-Q5_1.gguf", 14653}}),
                       "Qwen4-35B-A3B-IQ2_XXS.gguf | Qwen4-35B-A3B-Q4_K_M.gguf",
                       "an n-gram table is no quantization of the model it belongs to");
        // One n-gram table for every build, which the card has the user link as each one's second
        // part: the listing gives it to them, the Q8_0 one.
        {
            const std::string build           = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-0000";
            const std::string whole           = "old/Qwen4-35B-A3B-Q4_K_S-0000";
            const auto mib                    = [](std::uint64_t n) { return n << 20; };
            std::vector<cv::RemoteFile> files = {
                {.path = build + "1-of-00002.gguf", .size = mib(12769)},
                {.path = whole + "1-of-00002.gguf", .size = mib(19957)},
                {.path = whole + "2-of-00002.gguf", .size = mib(10987)},
                {.path   = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                 .size   = mib(39065),
                 .sha256 = "bf16"},
                {.path   = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                 .size   = mib(20756),
                 .sha256 = "q8"}};
            cv::share_ngram_table(files);
            cv::share_ngram_table(files); // of a listing read again
            const auto models = cv::gguf_models(files, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF");
            expect(files.size() == 6 && models.size() == 2 && models[0].offered &&
                       models[0].files.size() == 2 && models[0].bytes == mib(12769 + 20756) &&
                       models[0].files[1].path == build + "2-of-00002.gguf" &&
                       models[0].files[1].stored == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" &&
                       models[0].files[1].sha256 == "q8",
                   "a build without its second part takes the shared n-gram table");
            expect(models[1].files.size() == 2 && models[1].files[1].stored.empty(),
                   "a whole split keeps its own");
        }
        // --quant with a label takes the file a start without one is offered of that label,
        // whatever else carries it; a file's whole name takes that file.
        {
            const auto takes =
                [](const std::string& repo, const std::string& quant,
                   const std::vector<std::pair<std::string, std::uint64_t>>& listing) {
                    std::vector<cv::RemoteFile> files;
                    for (const auto& [path, mib] : listing) {
                        files.push_back({.path = path, .size = mib << 20});
                    }
                    std::map<std::string, std::uint64_t> sizes;
                    std::set<std::string> offered;
                    for (const auto& model : cv::gguf_models(files, repo)) {
                        sizes[model.group] = model.bytes;
                        if (model.offered) { offered.insert(model.group); }
                    }
                    return cv::gguf_group_for_quant(sizes, quant, repo, offered);
                };
            expect(takes("org/X-27B-GGUF", "Q8_0",
                         {{"X-27B-Q8_0-00001-of-00002.gguf", 14000},
                          {"v1/X-27B-Q8_0-00001-of-00002.gguf", 14000},
                          {"v1/X-27B-Q8_0-00002-of-00002.gguf", 13900},
                          {"X-27B-Q4_K_M.gguf", 16000}}) == "v1/X-27B-Q8_0",
                   "a split cut short at the top is not taken for the whole one in a folder");
            const std::vector<std::pair<std::string, std::uint64_t>> layers = {
                {"X-MTP-Q8_0.gguf", 800}, {"X-Q8_0.gguf", 28000}, {"X-Q4_K_M.gguf", 16000}};
            expect(takes("org/X-GGUF", "Q8_0", layers) == "X-Q8_0.gguf" &&
                       takes("org/X-GGUF", "X-MTP-Q8_0", layers) == "X-MTP-Q8_0.gguf",
                   "nor the MTP layers alone for the model, but by their whole name");
            const std::vector<std::pair<std::string, std::uint64_t>> tunes = {
                {"Huihui-X-27B-Q4_K_M.gguf", 16000},
                {"X-27B-Q4_K_M.gguf", 16000},
                {"old/X-27B-Q4_K_M.gguf", 16000}};
            expect(takes("huihui/Huihui-X-27B-GGUF", "X-27B-Q4_K_M", tunes) ==
                           "X-27B-Q4_K_M.gguf" &&
                       takes("huihui/Huihui-X-27B-GGUF", "old/X-27B-Q4_K_M", tunes) ==
                           "old/X-27B-Q4_K_M.gguf" &&
                       takes("huihui/Huihui-X-27B-GGUF", "Q4_K_M", tunes) ==
                           "Huihui-X-27B-Q4_K_M.gguf",
                   "a whole name is its file's, though another ends the same");
            expect(takes("org/X-GGUF", "Q4_K_M",
                         {{"X-no-MTP-Q4_K_M.gguf", 16000}, {"X-Q4_K_M.gguf", 16300}}) ==
                       "X-Q4_K_M.gguf",
                   "a name that says no MTP has none");
            expect(cv::gguf_model_name("Q8_0/m-Q8_0-00002-of-00002.gguf") == "Q8_0/m-Q8_0" &&
                       cv::gguf_model_name("m-Q8_0.gguf") == "m-Q8_0",
                   "a model's whole name, from any of its files");
        }
        // An ordinary repository: every quantization, in the listing's order.
        expect_offered(offered("unsloth/Qwen3.5-9B-GGUF", {{"Qwen3.5-9B-BF16.gguf", 17100},
                                                           {"Qwen3.5-9B-Q8_0.gguf", 9100},
                                                           {"Qwen3.5-9B-UD-IQ1_S.gguf", 2500},
                                                           {"Qwen3.5-9B-UD-Q4_K_XL.gguf", 5700},
                                                           {"mmproj-F16.gguf", 880}}),
                       "Qwen3.5-9B-BF16.gguf | Qwen3.5-9B-Q8_0.gguf | Qwen3.5-9B-UD-IQ1_S.gguf | "
                       "Qwen3.5-9B-UD-Q4_K_XL.gguf",
                       "every quantization of one model");
    }
    std::cout << (failures == 0 ? "model support: ok\n" : "model support: FAILED\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
