#pragma once

// The MTP (NextN) block of a GGUF model whose own file dropped it, in a sidecar beside it
// (unsloth's MTP/mtp-*.gguf, #1588). The two are read as one file, by the conversion (Checkpoint)
// and by a plan that reads the headers alone, so both count the same model.

#include "convert/gguf.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace ninferno::convert {

// Whether an architecture's conversion makes the MTP block a component of the model's artifact
// (Qwen 3.5 and Qwen4). Nemotron-H drafts with a separate artifact and leaves the block unmapped.
[[nodiscard]] bool converts_mtp_block(std::string_view architecture);

// Why the sidecar's metadata does not complete the model's; "" when it does: the same architecture,
// an MTP block after the model's trunk (its block count the trunk's plus its NextN layers), the
// same width, and the model without a block of its own.
[[nodiscard]] std::string mtp_sidecar_mismatch(const nlohmann::json& model,
                                               const nlohmann::json& sidecar);

// Whether a sidecar's tensor is of its MTP block: not its copy of the model's embedding, output or
// norm. `trunk`: the model's blocks.
[[nodiscard]] bool mtp_block_tensor(const std::string& name, std::int64_t trunk);

// The model's metadata as of one file that holds the block too. The sidecar completes the model.
void join_mtp_metadata(GgufFile& model, const GgufFile& sidecar);

// The model's header as of one file that holds the block too: its metadata and the block's tensors
// (GgufFile::joined_bytes). Returns "", or why the sidecar does not complete the model, which is
// then left as it was.
std::string join_mtp_sidecar(GgufFile& model, const GgufFile& sidecar);

// read_gguf_header of a model's file as its conversion reads it: with the block of the sidecar
// beside it (gguf_mtp_sidecar), where the conversion makes one a component (converts_mtp_block).
[[nodiscard]] GgufFile read_model_header(const std::filesystem::path& file,
                                         GgufArrays arrays = GgufArrays::All);

} // namespace ninferno::convert
