#pragma once

#include "artifact/binder.h"
#include "models/common/expert_offload.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/qwen4_weights.h"
#include "models/qwen3_5/weights.h"
#include "ninferno/types.h"

#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::models::qwen3_5::loading {

// The frontend's resources. `tokenizer`: built and checked now, else where the files do not tell
// its ids by themselves (parse_resources_without_tokenizer), and left to parse_resources.
[[nodiscard]] FrontendResources bind_resources(artifact::Binder& binder, const Config& config,
                                               bool tokenizer = true);

struct PendingWeight {
    artifact::ParameterReference reference;
    std::vector<WeightUse> uses;
    std::vector<std::string> source_objects;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder(binder) {}

    // `residency`: Device unless the caller places the weight elsewhere (routed experts held in
    // pinned host memory, read in place: artifact::Residency::Mapped).
    [[nodiscard]] WeightId parameter(std::string name, artifact::Shape shape,
                                     std::vector<std::string> inputs   = {},
                                     std::optional<QType> exact_format = {},
                                     artifact::Residency residency = artifact::Residency::Device);
    // The leading `rows` rows of a weight alone (artifact::Binder::leading_rows).
    [[nodiscard]] WeightId leading_rows(std::string name, artifact::Shape shape, std::uint64_t rows,
                                        std::vector<std::string> inputs   = {},
                                        std::optional<QType> exact_format = {});
    [[nodiscard]] WeightId direct(std::string name, artifact::Shape shape,
                                  QType format = QType::BF16);
    // A table read in place from pinned host memory mapped into the device (Residency::Mapped).
    [[nodiscard]] WeightId mapped(std::string name, artifact::Shape shape);
    // A table whose rows are read from the artifact's file on demand (Residency::File).
    [[nodiscard]] WeightId file(std::string name, artifact::Shape shape);

    // The matrices of one fused input projection, in its order (artifact::Binder::join_rows).
    void join_rows(std::initializer_list<WeightId> rows);

    [[nodiscard]] const PendingWeight& at(WeightId id) const { return weights.at(id.index); }

    [[nodiscard]] WeightUseId use(WeightId id, std::string_view input) const;

    artifact::Binder& binder;
    std::vector<PendingWeight> weights;

private:
    WeightId add(std::string name, artifact::ParameterReference reference,
                 const std::vector<std::string>& inputs);

    std::map<std::string, WeightId, std::less<>> parameters_;
};

[[nodiscard]] AttentionWeights bind_attention(Bindings& bindings, const TextConfig& config,
                                              const std::string& prefix);
[[nodiscard]] DenseWeights bind_dense(Bindings& bindings, std::uint64_t hidden,
                                      std::uint64_t intermediate, const std::string& prefix,
                                      bool draft = false);
[[nodiscard]] BlockWeights bind_block(Bindings& bindings, const TextConfig& config,
                                      const std::string& prefix, MixerKind mixer,
                                      artifact::Residency experts);
// `mtp`: the load binds the MTP block too, whose experts are the last of the routed layers.
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config,
                                    const LoadOptions& options, bool mtp);
[[nodiscard]] VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config,
                                        const TextConfig& target);
[[nodiscard]] MtpWeights bind_mtp(Bindings& bindings, const TextConfig& config,
                                  const TextWeights& target, const LoadOptions& options);
[[nodiscard]] DraftWeights bind_draft(Bindings& bindings, const DraftConfig& config,
                                      const TextConfig& target, const TextWeights& weights,
                                      const std::string& component);
void bind_dflash2(Bindings& bindings, DraftWeights& weights, const DraftConfig& config,
                  const TextConfig& target);
// `read_ids` false leaves an indexed head's global ids unread and unchecked (a model described
// without its payload, describe_model: what it sizes is the head's rows).
[[nodiscard]] ProposalWeights bind_proposal(Bindings& bindings, const artifact::Proposal& proposal,
                                            const TextConfig& target, const LoadOptions& options,
                                            std::uint32_t public_tokens, bool read_ids = true);
// Qwen4's parameters (load/qwen4.cpp); `mtp`: bind the MTP component; `draft`: the companion
// drafter the load runs ("dflash2"; empty: none), whose final hidden rows the output head reads.
// `table`: where the engram table lives (Device: device memory; Host or Auto: mapped pinned host;
// Disk: read from the artifact's file a call at a time). `experts_mapped`: the routed experts in
// mapped pinned host memory (LoadOptions::experts_mapped, expert offload); of them the last
// `expert_file_layers` routed layers (the MTP block's last) left in the artifact's file
// (artifact::Residency::Remote, LoadOptions::expert_file_layers, #1574).
[[nodiscard]] Qwen4Weights bind_qwen4(Bindings& bindings, const TextConfig& config, bool mtp,
                                      HostTablePlacement table, bool experts_mapped = false,
                                      std::string_view draft           = {},
                                      std::uint32_t expert_file_layers = 0);
[[nodiscard]] std::vector<BoundWeight>
resolve_weights(std::vector<PendingWeight>&& pending,
                const artifact::MaterializedArtifact& materialized, const artifact::Reader& reader);

} // namespace ninferno::models::qwen3_5::loading
