#pragma once

// GGUF container parsing (versions 2 and 3, little-endian): the header, the metadata key/value
// pairs, the tensor infos and the aligned data section. Parsing reads a byte range the caller
// owns (a memory mapping); nothing is copied but the metadata.
//
// Metadata values become JSON: integers stay integers, BOOL a boolean, STRING a string, ARRAY a
// JSON array. An F32 value becomes the double with the shortest decimal that rounds back to the
// same binary32 (1e-06f reads as 1e-06, as a Hugging Face config spells it); F64 is exact.

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::convert {

enum class GgufValueType : std::uint32_t {
    U8     = 0,
    I8     = 1,
    U16    = 2,
    I16    = 3,
    U32    = 4,
    I32    = 5,
    F32    = 6,
    BOOL   = 7,
    STRING = 8,
    ARRAY  = 9,
    U64    = 10,
    I64    = 11,
    F64    = 12,
};

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> ne; // ggml order: ne[0] is the contiguous dimension
    std::uint32_t type  = 0;       // ggml type id
    std::uint64_t offset = 0;      // from the start of the data section
    std::uint64_t bytes  = 0;

    // Row-major shape (ne reversed), as safetensors and PyTorch spell it.
    [[nodiscard]] std::vector<std::uint64_t> shape() const;
    [[nodiscard]] std::uint64_t elements() const noexcept;
};

struct GgufFile {
    std::uint32_t version   = 0;
    std::uint64_t alignment = 32;
    std::uint64_t data_offset = 0; // start of the tensor data section in the file
    nlohmann::json metadata = nlohmann::json::object();
    // Value type of each key (for an ARRAY, the element type) and whether it is an array.
    std::map<std::string, std::pair<GgufValueType, bool>> types;

    // The arrays `metadata` leaves out (GgufArrays): their lengths, and under InPlace their items.
    struct LeftOut {
        std::uint64_t count    = 0;
        const std::byte* items = nullptr;
        const std::byte* end   = nullptr;
    };

    std::map<std::string, LeftOut> left_out;
    std::vector<GgufTensor> tensors;
    // Of `tensors`, the bytes of those joined from the model's MTP sidecar (join_mtp_sidecar): not
    // in this file.
    std::uint64_t joined_bytes = 0;

    [[nodiscard]] bool has(const std::string& key) const { return metadata.contains(key); }

    [[nodiscard]] const nlohmann::json* find(const std::string& key) const {
        const auto it = metadata.find(key);
        return it == metadata.end() ? nullptr : &*it;
    }

    // The length of the array `key`, in `metadata` or left out of it; nullopt: there is none.
    [[nodiscard]] std::optional<std::uint64_t> array_length(const std::string& key) const;
    // Whether array() reads it: in `metadata`, or in place.
    [[nodiscard]] bool holds_array(const std::string& key) const;
    // Its items, T std::string, int or float; empty where there is no such array. Throws where they
    // are of another type, and for one that was left out and is not in place.
    template <class T>
    [[nodiscard]] std::vector<T> array(const std::string& key) const;
};

// Which arrays of the metadata a parse keeps. The tokenizer's three lists have some 700,000 items,
// most of the time a parse takes, and most readers of a header want its other keys and its tensors:
// Short passes over the arrays of more than kShortArray items. InPlace does too and keeps where
// they lie in the parsed bytes, which have to outlive the GgufFile and its copies.
enum class GgufArrays : std::uint8_t { All, InPlace, Short };
inline constexpr std::uint64_t kShortArray = 4096; // items, at most

// Parse a whole GGUF file held in memory. `label` names it in errors. Checks every tensor's type,
// byte size, alignment and extent against the file.
[[nodiscard]] GgufFile parse_gguf(const std::byte* data, std::size_t size, const std::string& label,
                                  GgufArrays arrays = GgufArrays::All);

// The same from the first `size` bytes of a file of `file_size` (its metadata before its tensors
// are downloaded): tensor extents are checked against `file_size`. Throws GgufTruncated when the
// header, metadata or tensor infos run past `size` (a longer head reads them).
[[nodiscard]] GgufFile parse_gguf_head(const std::byte* data, std::size_t size,
                                       std::uint64_t file_size, const std::string& label,
                                       GgufArrays arrays = GgufArrays::All);

// The parts of a split model as one: the first part's metadata, which counts no split where all of
// them are here, and the tensors of each. For what a model holds: an offset stays its own part's.
[[nodiscard]] GgufFile join_gguf_parts(std::vector<GgufFile> parts);

// Whether a GGUF's matrices are stored as W * D * H (prism.hadamard.*, PrismML's ternary models): D
// signs of the input's columns, H a Walsh-Hadamard transform in blocks. The input has to be
// multiplied by the same before every product, and a token's row by its inverse; read as they lie
// they give noise.
[[nodiscard]] bool gguf_rotated(const GgufFile& file);

// The Hugging Face repository (org/name) a GGUF's metadata names as the model's source: the first
// of general.base_model.0.repo_url, general.source.repo_url, general.source.huggingface.repository
// and general.source.url that is a Hugging Face address or an org/name
// ("https://huggingface.co/Qwen/Qwen3.5-9B/tree/main" -> "Qwen/Qwen3.5-9B"); nullopt when none is. The model's lineage, one reading for the plan and the
// converter's drafter lookup alike.
[[nodiscard]] std::optional<std::string> gguf_metadata_base_repository(const nlohmann::json& metadata);

// The metadata key/value pairs the first `size` bytes of a GGUF file hold, in order, up to the
// first one they end inside (no tensor infos); `complete` when every pair was read. Throws where
// the header is no GGUF one, as parse_gguf does.
struct GgufMetadataPrefix {
    nlohmann::json metadata = nlohmann::json::object();
    std::vector<std::string> keys; // in the file's order
    bool complete           = false;
};

[[nodiscard]] GgufMetadataPrefix parse_gguf_metadata_prefix(const std::byte* data, std::size_t size,
                                                            const std::string& label,
                                                            GgufArrays arrays = GgufArrays::All);

// Whether a GGUF model carries MTP (NextN) layers by its metadata (<arch>.nextn_predict_layers,
// as plan_facts and gguf_model.cpp read it): false when all the metadata was read without it, or
// the architecture's block of keys was (its keys, then another namespace's, none of its after: the
// order llama.cpp's writers keep; the specification orders no keys); nullopt when the read ends
// before.
[[nodiscard]] std::optional<bool> gguf_metadata_carries_mtp(const GgufMetadataPrefix& prefix);

// The bytes of the tensor `name` of shape `ne` (ggml order) by its tensor info, found in a window
// of a GGUF file's tensor table (`data`, any part of the file holding that info whole): its name
// length and name, then its dimensions, type and offset. nullopt when the window holds none of
// that shape or its type is unknown.
[[nodiscard]] std::optional<std::uint64_t>
gguf_tensor_info_bytes(const std::byte* data, std::size_t size, std::string_view name,
                       const std::vector<std::uint64_t>& ne);

// A GGUF file this build does not read: not one, of a version or with a tensor type it does not
// know, or broken. (GgufTruncated: the bytes given end inside its header.)
struct GgufUnreadable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GgufTruncated : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A GGUF file beside a model that is not the model: a vision projector (mmproj-*), an importance
// matrix (imatrix*.gguf, *-imatrix.gguf: not a model named "iMatrix" in the middle, cdiamond's
// Qwen3.8-27B-iMatrix-NVFP4-MTP.gguf), an MTP-only sidecar (a4lg's <model>-MTP-ONLY-<quant>.gguf,
// mtp-*.gguf: the NextN block of a model whose GGUF dropped it, read as a target's mtp source), a
// drafter published beside the model (dflash-*.gguf, dspark-*.gguf, eagle*.gguf: meta-models'
// dflash-Muse-Glimmer-30B-Q4_K_M.gguf next to the Q4_K_M model), an n-gram table by itself. By file
// name, case ignored.
[[nodiscard]] bool gguf_auxiliary_file(const std::string& file_name);

// Qwen4's n-gram table without the rest of its model: ngram/Qwen4-35B-A3B-ngram-BF16.gguf, which
// ISTA-DASLab keeps once for eight builds, or engram/Qwen4-35B-A3B-engram-Q5_1.gguf, dealignai's
// other widths of the table its builds hold. By file name, case ignored.
[[nodiscard]] bool gguf_ngram_table(const std::string& file_name);

// The binary32 value `value` as the double of its shortest round-trip decimal.
[[nodiscard]] double f32_shortest(float value);

} // namespace ninferno::convert
