#pragma once

// The headers of GGUF files. A plan reads one of each quantization a repository has, and 10 to 30
// MB of each are the tokenizer that all of them share, so
//   GgufHeaderScan   finds a header's end while its bytes arrive: a read stops there;
//   header_by_ends   reads a header beside another read whole by what lies before and after the
//                    large arrays, some 100 KB, and takes the arrays from the other;
//   GgufHeaders      keeps what was read of a commit, in this process and beside its conversions
//                    (<cache>/models--org--name/ninferno/<commit>/gguf_headers.v1): a commit's
//                    files do not change.
// No network here: fetch.cpp reads the bytes (fetch_gguf_head, fetch_gguf_header).

#include "convert/gguf.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace ninferno::convert {

// A walk over a header that keeps no value, resumed as the file's bytes arrive.
class GgufHeaderScan {
public:
    // A metadata pair whose value is an array.
    struct Array {
        std::size_t begin = 0; // where the pair starts
        std::string key;
        std::uint32_t type  = 0; // of an element
        std::uint64_t count = 0;

        // Whether two pairs name one array, wherever they start.
        [[nodiscard]] bool same(const Array& other) const noexcept {
            return key == other.key && type == other.type && count == other.count;
        }
    };

    // An array this large is the tokenizer's, or another a repository's quantizations share.
    static constexpr std::size_t kLargeArray = std::size_t{64} << 10;

    // Walks on over `data`, the file's bytes from `offset` on (at most next()), of which `size` are
    // here now. True once the header is whole. Throws std::runtime_error where the bytes are no
    // GGUF header.
    bool reach(const std::byte* data, std::size_t size, std::size_t offset = 0);

    bool reach(std::string_view bytes, std::size_t offset = 0) {
        return reach(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size(), offset);
    }

    [[nodiscard]] bool whole() const noexcept { return at_ == At::End; }

    // The first byte the walk has yet to see: those before it are not needed again.
    [[nodiscard]] std::size_t next() const noexcept { return next_; }

    // Of a whole header: where the tensors' data starts, and where the last of it ends (0: a
    // tensor's type is unknown).
    [[nodiscard]] std::size_t end() const noexcept { return end_; }

    [[nodiscard]] std::uint64_t data_end() const noexcept { return data_end_; }

    // The large arrays read so far: the first one, and the end of the last.
    [[nodiscard]] const std::optional<Array>& first_large() const noexcept { return first_large_; }

    [[nodiscard]] std::size_t large_end() const noexcept { return large_end_; }

    // The array the bytes ended in, if they did.
    [[nodiscard]] std::optional<Array> open_array() const {
        return at_ == At::Elements ? std::optional<Array>(array_) : std::nullopt;
    }

private:
    enum class At : std::uint8_t { Counts, Pair, Elements, Infos, End };

    At at_               = At::Counts;
    std::size_t next_    = 0;
    std::uint64_t pairs_ = 0, tensors_ = 0, elements_ = 0; // left
    bool no_tensors_         = false;
    std::uint64_t alignment_ = 32;
    Array array_;
    std::optional<Array> first_large_;
    std::size_t large_end_ = 0;
    std::size_t end_       = 0;
    bool sized_            = true; // every tensor's type is known
    std::uint64_t extent_ = 0, data_end_ = 0;
};

// `bytes` of a file from `begin` on (fewer at its end).
using ReadRange = std::function<std::string(std::uint64_t begin, std::uint64_t bytes)>;

// The header of a file of `file_bytes` whose first bytes, `start`, end inside its first large
// array, beside `other`, the whole header of another quantization of its repository: what lies
// before the large arrays, and after them, read; the arrays are other's. nullopt where the two do
// not line up (another array there, ends that do not meet other's, a header that does not close or
// describes no file of that size): it is then to be read whole.
struct GgufHeaderEnds {
    std::string front; // up to the first large array
    std::string back;  // after the last, to the end of the header
};

[[nodiscard]] std::optional<GgufHeaderEnds> header_by_ends(const std::string& other,
                                                           std::string_view start,
                                                           std::uint64_t file_bytes,
                                                           const ReadRange& read);

// The first bytes of a GGUF file here: its header, `most` bytes where that is longer, or as many as
// show that it has none.
[[nodiscard]] std::string read_header_bytes(const std::filesystem::path& file, std::uint64_t most);

// Its header, parsed. Throws as parse_gguf_head, and where it is longer than 512 MiB.
[[nodiscard]] GgufFile read_gguf_header(const std::filesystem::path& file,
                                        GgufArrays arrays = GgufArrays::All);

// The same of a whole model: the parts of a split one beside `file` as one (join_gguf_parts; one
// that is missing leaves its split.count).
[[nodiscard]] GgufFile read_gguf_model_header(const std::filesystem::path& file,
                                              GgufArrays arrays = GgufArrays::All);

// The headers of one commit's files.
class GgufHeaders {
public:
    // Those of the commit whose directory in the cache is `dir`: one object a directory, the last
    // few asked for held in memory.
    [[nodiscard]] static std::shared_ptr<GgufHeaders> of(const std::filesystem::path& dir);

    // `bytes` of the header of the file `path` of `file_bytes` from `begin` on, fewer at its end;
    // nullopt where it was not read whole.
    [[nodiscard]] std::optional<std::string> find(const std::string& path, std::uint64_t file_bytes,
                                                  std::uint64_t begin, std::uint64_t bytes);

    // The first header read whole that has large arrays (header_by_ends' other), or null; and how
    // many bytes of a file reach into them.
    struct Reference {
        std::shared_ptr<const std::string> whole;
        std::size_t front = 0;
    };

    [[nodiscard]] Reference reference();

    // Held by a reader that finds no reference, until it has read its header: of several files
    // asked for at once one is read whole, and the others wait to be read beside it.
    [[nodiscard]] std::unique_lock<std::mutex> alone() { return std::unique_lock(alone_); }

    // Does nothing to a header that is here whole: a commit's files do not change.
    void keep(const std::string& path, std::uint64_t file_bytes, std::string whole);
    // One read by its ends beside reference().
    void keep(const std::string& path, std::uint64_t file_bytes, GgufHeaderEnds ends);

    // The start of a header whose read ended inside it, kept in this process alone: the next read
    // goes on from its end.
    [[nodiscard]] std::string start_of(const std::string& path);
    void keep_start(const std::string& path, std::string bytes);

private:
    struct Header {
        std::uint64_t file_bytes = 0;
        std::shared_ptr<const std::string> whole; // null: ends beside the reference
        GgufHeaderEnds ends;
    };

    explicit GgufHeaders(std::filesystem::path dir) : dir_(std::move(dir)) {}

    void load();
    [[nodiscard]] bool is_whole(const std::string& path) const;
    void write(const std::string& path, const Header& header) const;
    bool refer_to(const std::string& path, const std::string& whole, std::string arrays = {});

    std::filesystem::path dir_;
    std::mutex mutex_, alone_;
    bool loaded_ = false;
    std::map<std::string, Header> headers_;
    std::string reference_;         // its path; "": none
    std::string arrays_;            // the digest of its large arrays: ends name the ones beside
    std::size_t reference_at_  = 0; // where its first large array begins
    std::size_t reference_end_ = 0; // and where its last one ends
    std::map<std::string, std::string> starts_;
};

} // namespace ninferno::convert
