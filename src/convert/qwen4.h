#pragma once

// Qwen4-35B-A3B text decoder with its MTP block (llama.cpp's qwen4exp GGUF, read by gguf_model.cpp
// map_qwen4exp). The mathematics, the parameter names and the state contract are
// docs/maintainer/qwen4-model.md's. The Hugging Face safetensors checkpoint
// (Qwen4MoeForConditionalGeneration, model_type qwen4_moe) is not converted yet: its tensor
// names are not mapped, and it is refused by name.

#include "convert/checks.h"
#include "convert/model.h"

#include <string>
#include <string_view>
#include <vector>

namespace ninferno::convert {

// The architecture the GGUF mapping declares (Qwen4MoeForCausalLM).
[[nodiscard]] bool is_qwen4_architecture(std::string_view architecture) noexcept;

// A Hugging Face Qwen4 checkpoint's architecture (Qwen4MoeForConditionalGeneration and kin), which
// the converter refuses: throws naming the GGUF route.
void refuse_qwen4_safetensors(std::string_view architecture);

// `components`: text, optionally mtp (the GGUF's NextN block).
[[nodiscard]] Model build_qwen4_model(const Checkpoint& base,
                                      const std::vector<std::string>& components,
                                      const ResourceOverrides& overrides);

[[nodiscard]] bool is_qwen4_recipe(std::string_view name) noexcept;

// qwen4_published: every tensor as published (the GGUF's k-quant, i-quant and Q8_0 blocks, the
// engram table's IQ4_NL / Q5_1 / Q8_0 / BF16 rows, BF16 indexer and PLE projections, FP32 norms
// and hyper-connection gammas).
void apply_qwen4_recipe(std::string_view name, Model& model, Recipe& recipe,
                        const Checkpoint& base);

[[nodiscard]] std::string default_qwen4_recipe(const OJson& config);

} // namespace ninferno::convert
