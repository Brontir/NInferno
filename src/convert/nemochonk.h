#pragma once
// Mistral 5 (NemoChonk) text decoder, read from Mistral's consolidated checkpoint with its
// params.json under config.json "mistral_params" (tools/convert/mistral_native.py, #1608). The
// mathematics: docs/maintainer/nemochonk-model.md.

#include "convert/checks.h"
#include "convert/model.h"

#include <string>
#include <string_view>

namespace ninferno::convert {

[[nodiscard]] bool is_nemochonk_architecture(std::string_view architecture) noexcept;
// The text config the engine reads (models/nemochonk/config.cpp) from config.json.
[[nodiscard]] OJson nemochonk_text_config(const OJson& source);
[[nodiscard]] Model build_nemochonk_model(const Checkpoint& base,
                                          const ResourceOverrides& overrides);
[[nodiscard]] bool is_nemochonk_recipe(std::string_view name) noexcept;
// nemochonk_q8: nemochonk_published with the layers' BF16 projections (not the routers) and the
// output head in Q8; nemochonk_q6 / nemochonk_q4: the layers' in Q6 / Q4, the head in Q8.
// nemochonk_published: the MXFP4 experts as published (codes and E8M0 exponents), every other
// tensor in BF16 (the checkpoint's own values; its FP8 qscale_weight grids are not applied). Of a
// GGUF, every quantized matrix, experts and trunk, keeps the file's own words.
void apply_nemochonk_recipe(std::string_view name, Model& model, Recipe& recipe,
                            const Checkpoint& base);
[[nodiscard]] std::string default_nemochonk_recipe(const OJson& config, bool gguf);

} // namespace ninferno::convert
