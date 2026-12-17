#pragma once

// Qwen4's bound weights (docs/maintainer/qwen4-model.md, "Parameters"): Qwen 3.6's MoE block
// weights (weights.h) without the per-layer norms, plus the hyper-connection mixers, the QSA
// indexer, PLE and the head mixers. Handles into the frozen model's weight array, as weights.h's.
// The artifact names are convert/qwen4.cpp's; bind_qwen4_weights resolves them.

#include "models/qwen3_5/config.h"
#include "models/qwen3_5/weights.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ninferno::models::qwen3_5 {

// One hyper-connection mixer: grouped RMSNorm gammas [streams x hidden] (FP32, the multipliers
// as stored: 1 + w folded), down: the merged down/inject projection [low_rank + streams, streams x
// hidden], or the low-rank rows alone [low_rank, streams x hidden] (a head's, with no inject rows,
// or a sublayer's whose inject rows are `inject`, FP32 [streams, streams x hidden], as
// Qwen3.8-Flash-Next ships them beside a Q8_0 down), up [streams x hidden, low_rank].
struct HcMixerWeights {
    WeightId norm, down, up;
    std::optional<WeightId> inject;
};

struct IndexerWeights {
    WeightId query, key;           // [heads x dim, hidden], [dim, hidden] (BF16 in the GGUF)
    WeightId query_norm, key_norm; // [dim] FP32
};

struct PleWeights {
    WeightId key, value;                      // [hc, hidden], [hidden, hidden]
    WeightId norm_key, norm_query, norm_conv; // [hc] FP32
    WeightId convolution;                     // [taps, hc] FP32 (taps-major, as gdn/convolution)
};

struct Qwen4BlockWeights {
    HcMixerWeights hc_attention, hc_ffn;
    // AttentionWeights' gate / query split of q_proj and GdnWeights (a_log, not A) as Qwen 3.5's.
    std::variant<AttentionWeights, GdnWeights> mixer;
    std::optional<IndexerWeights> indexer; // attention blocks
    std::optional<PleWeights> ple;         // the PLE layer
    MoeWeights moe;
};

// Where the engram table lives: in device memory, or pinned host memory mapped into the device's
// address space (cudaHostGetDevicePointer, as the materializer's pinned host placement; a kernel
// reads its gathered rows over PCIe, graph-safe). The plan decides (plan_dry_run.cpp
// dry_run_plan: DryRunPlan::host_table_placement).
enum class TablePlacement : std::uint8_t { Device, MappedHost };

struct Qwen4TextWeights {
    WeightId token_embedding, output_head;
    WeightUseId output_head_use;
    HcMixerWeights hc_head; // no inject rows
    std::optional<WeightId> ple_table, ple_table_scale;
    TablePlacement ple_table_placement = TablePlacement::Device;
    std::vector<Qwen4BlockWeights> layers;
};

struct Qwen4MtpWeights {
    WeightId input_projection; // eh_proj [hidden, 2 x hidden]
    WeightId embedding_norm;   // [hidden]
    WeightId hidden_norm;      // [streams x hidden]: a stream's own gammas
    HcMixerWeights hc_head;
    Qwen4BlockWeights layer;
};

struct Qwen4Weights {
    Qwen4TextWeights text;
    std::optional<Qwen4MtpWeights> mtp;
};

// The handles of a Qwen4 artifact's parameters: `find` maps an artifact name
// ("text/layers/3/indexer/query") to its handle and throws for a missing one; `has` says whether
// the artifact holds a name (the parameters one artifact has and another not). `mtp`: bind the
// MTP component (the config's mtp_layers must be 1).
[[nodiscard]] Qwen4Weights
bind_qwen4_weights(const TextConfig& config, bool mtp,
                   const std::function<WeightId(const std::string&)>& find,
                   const std::function<bool(const std::string&)>& has);

} // namespace ninferno::models::qwen3_5
