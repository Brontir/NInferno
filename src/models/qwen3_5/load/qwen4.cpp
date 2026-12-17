#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/qwen4_weights.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninferno::models::qwen3_5::loading {
namespace {

// The block prefix of a name ("text/layers/3/", "mtp/layers/0/") or "" for a model-level name.
std::string block_prefix(const std::string& name) {
    for (const std::string_view root : {"text/layers/", "mtp/layers/"}) {
        if (name.starts_with(root)) {
            const auto end = name.find('/', root.size());
            if (end != std::string::npos) { return name.substr(0, end + 1); }
        }
    }
    return {};
}

bool ends(const std::string& name, std::string_view suffix) { return name.ends_with(suffix); }

} // namespace

// The parameters of a Qwen4 artifact (docs/maintainer/qwen4-model.md, "Parameters"): each name
// bind_qwen4_weights asks for, bound with the shape and the inputs convert/qwen4.cpp gives it.
Qwen4Weights bind_qwen4(Bindings& b, const TextConfig& config, bool mtp, HostTablePlacement table,
                        bool experts_mapped, std::string_view draft,
                        std::uint32_t expert_file_layers) {
    if (!config.qwen4 || !config.attention || !config.gdn) {
        throw std::invalid_argument("bind_qwen4: not a Qwen4 text config");
    }
    const auto& q    = *config.qwen4;
    const auto& moe  = std::get<MoeConfig>(config.ffn);
    const auto h     = std::uint64_t(config.hidden_size);
    const auto hc    = q.hc.residual_width(config.hidden_size);
    const auto lr    = std::uint64_t(q.hc.low_rank);
    const auto& a    = *config.attention;
    const auto& g    = *config.gdn;
    const auto ik    = std::uint64_t(q.indexer.head_dim);
    const auto iq    = std::uint64_t(q.indexer.heads) * ik;
    const auto fp32  = std::optional<QType>(QType::FP32);
    const auto taps  = std::uint64_t(g.linear_conv_kernel_dim);
    const auto vocab = std::uint64_t(config.vocab_size);

    const auto find = [&](const std::string& name) -> WeightId {
        const std::string l = block_prefix(name);
        const auto mixer    = [&](std::string_view leaf) {
            return name.substr(0, name.size() - leaf.size());
        };
        // Model-level names.
        if (name == "text/token_embedding") { return b.parameter(name, {vocab, h}); }
        if (name == "text/output_head") {
            std::vector<std::string> inputs{"text/final_hidden"};
            if (mtp) { inputs.emplace_back("mtp/final_hidden"); }
            // A DFlash2 round's drafted rows go through the target's head (load/dflash2.cpp).
            if (!draft.empty()) { inputs.push_back(std::string(draft) + "/final_hidden"); }
            return b.parameter(name, {vocab, h}, std::move(inputs));
        }
        if (name == "text/ple_table") {
            if (!q.ple) { throw std::invalid_argument("bind_qwen4: PLE table without PLE"); }
            const artifact::Shape shape{q.ple->table_rows, q.ple->dim};
            if (table == HostTablePlacement::Device) { return b.parameter(name, shape); }
            if (table == HostTablePlacement::Disk) { return b.file(name, shape); }
            return b.mapped(name, shape);
        }
        if (name == "text/ple_table_scale") { return b.direct(name, {1}, QType::FP32); }
        if (name == "mtp/input_projection") {
            return b.parameter(name, {h, 2 * h}, {"mtp/stem_input"});
        }
        if (name == "mtp/embedding_norm") { return b.direct(name, {h}, QType::FP32); }
        if (name == "mtp/hidden_norm") { return b.direct(name, {hc}, QType::FP32); }
        // Hyper-connection mixers (a block's two and the heads').
        if (name.find("/hc_") != std::string::npos) {
            if (ends(name, "/norm")) { return b.direct(name, {hc}, QType::FP32); }
            if (ends(name, "/down_inject")) {
                return b.parameter(name, {lr + q.hc.count, hc}, {mixer("down_inject") + "input"});
            }
            if (ends(name, "/down")) {
                return b.parameter(name, {lr, hc}, {mixer("down") + "input"});
            }
            // Inject rows stored apart from down (FP32, Qwen3.8-Flash-Next): read by the mix's
            // own kernel.
            if (ends(name, "/inject")) { return b.direct(name, {q.hc.count, hc}, QType::FP32); }
            if (ends(name, "/up")) {
                return b.parameter(name, {hc, lr}, {mixer("up") + "low_rank"});
            }
        }
        const auto in = l + "mixer_input";
        if (name.starts_with(l + "attention/")) {
            const auto leaf = name.substr(l.size() + 10);
            if (leaf == "query" || leaf == "gate") {
                return b.parameter(name, {a.query_width(), h}, {in});
            }
            if (leaf == "key" || leaf == "value") {
                return b.parameter(name, {a.key_width(), h}, {in});
            }
            if (leaf == "query_norm" || leaf == "key_norm") {
                return b.direct(name, {a.head_dim}, QType::FP32);
            }
            if (leaf == "output") {
                return b.parameter(name, {h, a.query_width()}, {l + "attention/gated_output"});
            }
        }
        if (name.starts_with(l + "indexer/")) {
            const auto leaf = name.substr(l.size() + 8);
            if (leaf == "query") { return b.parameter(name, {iq, h}, {in}); }
            if (leaf == "key") { return b.parameter(name, {ik, h}, {in}); }
            if (leaf == "query_norm" || leaf == "key_norm") {
                return b.direct(name, {ik}, QType::FP32);
            }
        }
        if (name.starts_with(l + "gdn/")) {
            const auto leaf = name.substr(l.size() + 4);
            if (leaf == "query" || leaf == "key") {
                return b.parameter(name, {g.key_width(), h}, {in});
            }
            if (leaf == "value" || leaf == "z") {
                return b.parameter(name, {g.value_width(), h}, {in});
            }
            if (leaf == "a_projection" || leaf == "b_projection") {
                return b.parameter(name, {g.linear_num_value_heads, h}, {in});
            }
            if (leaf == "convolution") {
                return b.direct(name, {taps, g.conv_channels()}, QType::FP32);
            }
            if (leaf == "a_log" || leaf == "dt_bias") {
                return b.direct(name, {g.linear_num_value_heads}, QType::FP32);
            }
            if (leaf == "norm") { return b.direct(name, {g.linear_value_head_dim}, QType::FP32); }
            if (leaf == "output") {
                return b.parameter(name, {h, g.value_width()}, {l + "gdn/gated_output"});
            }
        }
        if (name.starts_with(l + "ple/")) {
            const auto leaf = name.substr(l.size() + 4);
            if (leaf == "key") { return b.parameter(name, {hc, h}, {l + "ple/gathered"}); }
            if (leaf == "value") { return b.parameter(name, {h, h}, {l + "ple/gathered"}); }
            if (leaf == "norm_key" || leaf == "norm_query" || leaf == "norm_conv") {
                return b.direct(name, {hc}, QType::FP32);
            }
            if (leaf == "convolution") {
                return b.direct(name, {hc, std::uint64_t(q.ple->conv_kernel)}, QType::FP32);
            }
        }
        if (name.starts_with(l + "moe/")) {
            const auto m      = l + "moe/";
            const auto leaf   = name.substr(m.size());
            const auto fin    = l + "ffn_input";
            const auto ir     = std::uint64_t(moe.moe_intermediate_size);
            const auto shared = std::uint64_t(moe.shared_expert_intermediate_size);
            if (leaf == "router") { return b.parameter(name, {moe.num_experts, h}, {fin}); }
            if (leaf == "shared_score") { return b.parameter(name, {1, h}, {fin}); }
            if (leaf == "shared/gate" || leaf == "shared/up") {
                return b.parameter(name, {shared, h}, {fin});
            }
            if (leaf == "shared/down") {
                return b.parameter(name, {h, shared}, {m + "shared/product"});
            }
            if (leaf.starts_with("experts/")) {
                // Expert offload (EngineOptions::expert_offload): every routed expert in pinned
                // host memory mapped into the Device; the expert cache
                // (models/common/expert_cache.h) holds the hot ones in Device memory.
                // The last expert_file_layers routed layers (the MTP block's last) stay in the
                // file (#1574): the host could not pin them.
                const std::uint32_t routed = config.num_hidden_layers + (mtp ? 1U : 0U);
                const std::uint32_t first_file =
                    expert_file_layers < routed ? routed - expert_file_layers : 0U;
                const std::uint32_t index = name.starts_with("mtp/")
                                                ? config.num_hidden_layers
                                                : static_cast<std::uint32_t>(std::stoul(
                                                      name.substr(sizeof("text/layers/") - 1)));
                const auto residency      = !experts_mapped       ? artifact::Residency::Device
                                            : index >= first_file ? artifact::Residency::Remote
                                                                  : artifact::Residency::Mapped;
                if (ends(leaf, "/gate") || ends(leaf, "/up")) {
                    return b.parameter(name, {ir, h}, {fin}, std::nullopt, residency);
                }
                if (ends(leaf, "/down")) {
                    return b.parameter(name, {h, ir}, {mixer("down") + "product"}, std::nullopt,
                                       residency);
                }
            }
        }
        (void)fp32;
        throw std::invalid_argument("bind_qwen4: no binding rule for " + name);
    };
    const auto has = [&](const std::string& name) { return b.binder.contains(name); };
    return bind_qwen4_weights(config, mtp, find, has);
}

} // namespace ninferno::models::qwen3_5::loading
