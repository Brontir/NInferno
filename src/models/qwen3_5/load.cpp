#include "models/qwen3_5/load.h"

#include "artifact/reader.h"
#include "models/qwen3_5/load/bindings.h"
#include "runtime/contract/expert_offload.h"

#include <map>
#include <stdexcept>
#include <utility>

namespace ninferno::models::qwen3_5 {

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<loading::PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

const artifact::ParameterReference& LoadPlan::parameter(WeightId id) const {
    return impl_->pending.at(id.index).reference;
}

std::span<const WeightUse> LoadPlan::uses(WeightId id) const {
    return impl_->pending.at(id.index).uses;
}

namespace {

// The weights a load binds for `options` (plan_load's, describe_model's): the text, the Vision
// encoder, the MTP layer, the drafter and the proposal head the config and the options select.
// `read_ids` false: an indexed proposal head's ids stay unread (no payload behind the directory).
ModelWeights bind_model(loading::Bindings& bindings, const artifact::Directory& directory,
                        const Config& config, const LoadOptions& options,
                        std::uint32_t public_tokens, bool read_ids) {
    ModelWeights out;
    const auto& text = config.text;
    if (text.architecture == Architecture::Qwen4Moe) {
        // Qwen4: its own blocks (load/qwen4.cpp); the text weights carry the embedding and head.
        auto qwen4               = std::make_shared<Qwen4Weights>(loading::bind_qwen4(
            bindings, text, config.mtp, options.host_table, options.experts_mapped,
            config.draft ? options.speculative_component() : "", options.expert_file_layers));
        out.text.token_embedding = qwen4->text.token_embedding;
        out.text.output_head     = qwen4->text.output_head;
        out.qwen4                = std::move(qwen4);
    } else {
        // Of this program only Qwen4 binds its routed experts in host memory (load/qwen4.cpp).
        if (options.experts_mapped) {
            throw std::invalid_argument(
                runtime::expert_offload_refusal(architecture_name(text.architecture)));
        }
        out.text = loading::bind_text(bindings, text, options);
    }
    if (config.vision) { out.vision = loading::bind_vision(bindings, *config.vision, text); }
    if (config.mtp && !out.qwen4) { out.mtp = loading::bind_mtp(bindings, text, out.text); }
    if (config.draft) {
        out.draft = loading::bind_draft(bindings, *config.draft, text, out.text,
                                        std::string(options.speculative_component()));
    }
    if (options.proposal_enabled()) {
        const auto& proposal = directory.component("text").proposal;
        if (!proposal) {
            throw artifact::ArtifactError("selected proposal head is absent from artifact");
        }
        out.proposal =
            loading::bind_proposal(bindings, *proposal, text, options, public_tokens, read_ids);
        if (config.draft && config.draft->dflash2) {
            const auto domain = proposal->indexed ? proposal->rows : public_tokens;
            if (config.draft->dflash2->selector_top_k > domain) {
                throw artifact::ArtifactError(
                    "proposal domain is smaller than DFlash2 selector_top_k");
            }
        }
        if (out.mtp) { out.mtp->output_head = out.proposal->head; }
        if (out.draft) { out.draft->output_head = out.proposal->head; }
    }
    out.text.output_head_use = bindings.use(out.text.output_head, "text/final_hidden");
    if (out.qwen4) {
        auto qwen4                  = std::make_shared<Qwen4Weights>(*out.qwen4);
        qwen4->text.output_head_use = out.text.output_head_use;
        out.qwen4                   = std::move(qwen4);
    }
    if (out.mtp) {
        out.mtp->output_head_use = bindings.use(out.mtp->output_head, "mtp/final_hidden");
    }
    if (out.draft) {
        out.draft->output_head_use = bindings.use(
            out.draft->output_head, std::string(options.speculative_component()) + "/final_hidden");
    }
    return out;
}

} // namespace

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    artifact::Binder binder(reader);
    // The tokenizer takes a third of a second to build: materialize_model attaches it, after the
    // weights it can be built beside (runtime::build_start_tokenizer).
    out->resources = loading::bind_resources(binder, out->config, false);
    loading::Bindings bindings(binder);
    const auto& text = out->config.text;
    out->weights     = bind_model(bindings, reader.directory(), out->config, options,
                                  out->resources.public_token_count, true);
    out->pending     = std::move(bindings.weights);
    // Every binding of a component this model loads must be bound.
    out->materialization =
        std::move(binder).finish(artifact::UnusedBindings::RefuseInLoadedComponents);
    out->info.name = reader.directory().metadata.value(
        "name", std::string(architecture_name(text.architecture)));
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer, artifact::Upload upload) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data = std::move(plan.impl_);
    // Beside the caller in any case: a tokenizer that cannot be built is refused at once, not after
    // the last weight.
    auto backing =
        artifact::materialize(*data->materialization.source, std::move(data->materialization),
                              device, observer, artifact::Upload::Beside);
    if (!data->resources.tokenizer) {
        const std::uint32_t counted = data->resources.public_token_count;
        parse_resources(data->resources, data->config);
        if (data->resources.public_token_count != counted) {
            throw artifact::ArtifactError("the tokenizer has other ids than its files count");
        }
    }
    auto bound =
        loading::resolve_weights(std::move(data->pending), backing, *data->materialization.source);
    DeviceBuffer yarn;
    if (auto& rope = data->config.text.rope_parameters; rope && rope->yarn()) {
        yarn = DeviceBuffer(rope->yarn_inv_freq.size() * sizeof(float));
        yarn.copy_from_host(rope->yarn_inv_freq.data(), yarn.bytes);
        rope->yarn_frequencies = static_cast<const float*>(yarn.p);
    }
    // Qwen4's parameters read some vectors back from the device at once (execution::Parameters).
    if (upload == artifact::Upload::Done || data->weights.qwen4) { backing.finish_upload(); }
    return std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(bound),
        std::move(data->resources), std::move(data->info), std::move(backing), std::move(yarn)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

ops::WeightInput DescribedModel::input(WeightUseId id) const {
    return bound_weight_input(weight(id.parameter), id.use_index, options_);
}

ops::WeightInput DescribedModel::input(WeightId id) const {
    return bound_weight_input(weight(id), options_);
}

std::uint32_t public_token_count(const artifact::Reader& reader) {
    const Config config = parse_config(reader.directory(), {});
    artifact::Binder binder(reader);
    return loading::bind_resources(binder, config, false).public_token_count;
}

void build_tokenizer(const artifact::Reader& reader) {
    artifact::Binder binder(reader);
    (void)loading::bind_resources(binder, parse_config(reader.directory(), {}));
}

std::unique_ptr<DescribedModel> describe_model(const artifact::Directory& directory,
                                               LoadOptions options, std::uint32_t public_tokens) {
    std::unique_ptr<DescribedModel> out(new DescribedModel);
    out->options_ = options;
    out->config_  = parse_config(directory, options);
    // The binder over the directory alone: a binding that reads the payload (a Use's activation
    // divisor) throws, and the plan says so.
    const auto reader = artifact::Reader::detached(directory);
    artifact::Binder binder(reader);
    loading::Bindings bindings(binder);
    // The tokenizer's public ids, as plan_load checks the proposal head and the selector against.
    out->weights_ = bind_model(bindings, directory, out->config_, options, public_tokens, false);
    // As plan_load: a binding of a component this model loads that it never binds is refused
    // (#892 item 6), so --plan no longer sizes the workspace by the start's forms for an artifact
    // the start refuses: it takes the formula and its basis names the refusal.
    const auto plan = std::move(binder).finish(artifact::UnusedBindings::RefuseInLoadedComponents);
    // One parent an object, as materialize gives each object its device parent: its geometry, an
    // address never read (distinct a parent; the forms compare parents, not addresses), and for
    // NVFP4 a positive weight divisor in place of the payload's (the forms read whether it is
    // there, not its value).
    out->parents_.resize(directory.objects.size());
    for (std::size_t i = 0; i < directory.objects.size(); ++i) {
        if (!std::holds_alternative<artifact::TensorObject>(directory.objects[i])) { continue; }
        const auto& geometry = reader.geometry(artifact::ObjectHandle{i});
        out->parents_[i]     = WeightParent{
            geometry, reinterpret_cast<const std::byte*>((std::uintptr_t{i} + 1) << 32),
            geometry.format == QType::NVFP4 ? 1.0F : 0.0F};
    }

    // Joined rows lie in the parent of the first of their objects.
    struct Place {
        std::size_t object  = 0;
        std::uint64_t begin = 0;
    };

    std::map<std::size_t, Place> joined;
    for (const auto& placement : plan.device_objects) {
        if (placement.joined.empty()) { continue; }
        std::uint64_t begin = reader.geometry(placement.object).elements;
        for (const auto handle : placement.joined) {
            joined[handle.index] = {placement.object.index, begin};
            begin += reader.geometry(handle).elements;
        }
        out->parents_[placement.object.index].geometry =
            artifact::device_geometry(reader, placement);
    }
    out->bound_.reserve(bindings.weights.size());
    for (auto& pending : bindings.weights) {
        const auto& reference = pending.reference;
        WeightView view;
        view.shape = reference.shape;
        for (const auto& part : reference.binding.parts) {
            const auto found  = joined.find(part.object.index);
            const Place place = found != joined.end() ? found->second : Place{part.object.index, 0};
            view.parts.push_back({&out->parents_.at(place.object), place.begin + part.begin,
                                  place.begin + part.end});
        }
        out->bound_.push_back({reference.name, std::move(pending.source_objects), std::move(view),
                               std::move(pending.uses)});
    }
    return out;
}

} // namespace ninferno::models::qwen3_5
