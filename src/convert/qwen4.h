#pragma once

// Qwen4-35B-A3B text decoder with its MTP block, from llama.cpp's qwen4exp GGUF (read by
// gguf_model.cpp map_qwen4exp) or the Hugging Face checkpoint (Qwen4MoeForConditionalGeneration,
// model_type qwen4_moe: BF16 with block-scaled FP8 experts and an FP8 n-gram table; its Vision
// tower is not converted). The mathematics, the parameter names and the state contract are
// docs/maintainer/qwen4-model.md's.

#include "convert/checks.h"
#include "convert/model.h"

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::convert {

// The architecture the GGUF mapping declares (Qwen4MoeForCausalLM) or a Hugging Face Qwen4
// checkpoint's (Qwen4MoeForConditionalGeneration and kin).
[[nodiscard]] bool is_qwen4_architecture(std::string_view architecture) noexcept;

// `components`: text, optionally mtp (the checkpoint's MTP block) and dflash2 (a DFlash2 drafter,
// `companions`' "dflash2" checkpoint).
[[nodiscard]] Model build_qwen4_model(const Checkpoint& base,
                                      const std::vector<std::string>& components,
                                      const std::map<std::string, const Checkpoint*>& companions,
                                      const ResourceOverrides& overrides);

[[nodiscard]] bool is_qwen4_recipe(std::string_view name) noexcept;
// qwen4_q4 (the checkpoint's default), qwen4_q4_q8, qwen4_nvfp4: NInferno's own quantization of
// the Hugging Face checkpoint for a 24-32 GB card (routed experts 4-bit, q4_g64_fp16 or
// round-to-nearest NVFP4; the rest Q6 or Q8, the head Q6, the engram table q8_g32_fp16); the
// conversion records it as --maintainer-quantize does.
[[nodiscard]] bool is_qwen4_own_quantization(std::string_view name) noexcept;

// qwen4_published: every tensor as published (the GGUF's k-quant, i-quant and Q8_0 blocks, the
// engram table's IQ4_NL / Q5_1 / Q8_0 / BF16 rows, the checkpoint's block-scaled FP8 experts,
// BF16 projections, FP32 norms and hyper-connection gammas); the checkpoint's FP8 engram table
// as q8_g32_fp16.
void apply_qwen4_recipe(std::string_view name, Model& model, Recipe& recipe,
                        const Checkpoint& base);

// `nvfp4`: the checkpoint holds NVFP4 matrices, which run as published.
[[nodiscard]] std::string default_qwen4_recipe(const OJson& config, bool nvfp4);

} // namespace ninferno::convert
