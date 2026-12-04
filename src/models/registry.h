#pragma once

#include <string_view>

namespace ninferno::models {

enum class Architecture { Qwen3_5, Qwen3_5Moe, Qwen4Moe };

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

} // namespace ninferno::models
