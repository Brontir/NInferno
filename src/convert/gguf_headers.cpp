#include "convert/gguf_headers.h"

#include "convert/ggml_quants.h"
#include "convert/safetensors.h"
#include "core/cache_file.h"
#include "core/checked.h"
#include "core/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace ninferno::convert {
namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kMagic  = 0x46554747; // "GGUF" little-endian
constexpr std::uint32_t kString = 8, kArray = 9;
// Counts and lengths beyond these are no header's.
constexpr std::uint64_t kMostItems = std::uint64_t{1} << 32;
constexpr std::uint64_t kMostKey   = std::uint64_t{1} << 16;

[[noreturn]] void refuse(const char* what, std::size_t offset) {
    throw std::runtime_error(std::string("GGUF header: ") + what + " at byte " +
                             std::to_string(offset));
}

// The bytes of a value of a scalar metadata type; 0: a string, an array or no type.
std::uint64_t scalar_bytes(std::uint32_t type) {
    constexpr std::uint64_t kBytes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return type < std::size(kBytes) ? kBytes[type] : 0;
}

} // namespace

bool GgufHeaderScan::reach(const std::byte* data, std::size_t size, std::size_t offset) {
    const auto here = [&](std::uint64_t bytes) { return bytes <= offset + size - next_; };
    const auto u32  = [&](std::size_t place) {
        std::uint32_t value = 0;
        std::memcpy(&value, data + (place - offset), sizeof(value));
        return value;
    };
    const auto u64 = [&](std::size_t place) {
        std::uint64_t value = 0;
        std::memcpy(&value, data + (place - offset), sizeof(value));
        return value;
    };
    while (at_ != At::End) {
        switch (at_) {
        case At::Counts: {
            if (!here(24)) { return false; }
            const auto version = u32(4);
            if (u32(0) != kMagic || (version != 2 && version != 3)) {
                refuse("no GGUF of version 2 or 3", 0);
            }
            tensors_ = u64(8);
            pairs_   = u64(16);
            if (tensors_ > kMostItems || pairs_ > kMostItems) { refuse("implausible counts", 8); }
            no_tensors_ = tensors_ == 0;
            next_       = 24;
            at_         = At::Pair;
            break;
        }
        case At::Pair: {
            if (pairs_ == 0) {
                at_ = At::Infos;
                break;
            }
            // The key, the type and a scalar's or a string's value, or an array's type and count:
            // walked again from the pair's start where the bytes end inside them.
            if (!here(8)) { return false; }
            const auto key = u64(next_);
            if (key > kMostKey) { refuse("an implausible key", next_); }
            const std::size_t type_at = next_ + 8 + key;
            if (!here(8 + key + 4)) { return false; }
            const auto type         = u32(type_at);
            const std::size_t value = type_at + 4;
            const std::string_view name(reinterpret_cast<const char*>(data + (next_ + 8 - offset)),
                                        key);
            if (type == kArray) {
                if (!here(value + 12 - next_)) { return false; }
                array_ = {.begin = next_,
                          .key   = std::string(name),
                          .type  = u32(value),
                          .count = u64(value + 4)};
                if (array_.count > kMostItems ||
                    (array_.type != kString && scalar_bytes(array_.type) == 0)) {
                    refuse("an array of no known type", value);
                }
                elements_ = array_.count;
                next_     = value + 12;
                at_       = At::Elements;
                break;
            }
            std::uint64_t bytes = scalar_bytes(type);
            if (type == kString) {
                if (!here(value + 8 - next_)) { return false; }
                const auto text = u64(value);
                if (text > kMostItems) { refuse("an implausible string", value); }
                bytes = 8 + text;
            } else if (bytes == 0) {
                refuse("a value of no known type", type_at);
            }
            if (!here(value + bytes - next_)) { return false; }
            if (name == "general.alignment" && bytes == 4) {
                alignment_ = u32(value);
                if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0) {
                    refuse("an alignment that is no power of two", value);
                }
            }
            next_ = value + bytes;
            --pairs_;
            break;
        }
        case At::Elements: {
            if (array_.type == kString) {
                for (; elements_ != 0; --elements_) {
                    if (!here(8)) { return false; }
                    const auto text = u64(next_);
                    if (text > kMostItems) { refuse("an implausible string", next_); }
                    if (!here(8 + text)) { return false; }
                    next_ += 8 + text;
                }
            } else {
                const std::uint64_t bytes = elements_ * scalar_bytes(array_.type);
                if (!here(bytes)) { return false; }
                next_ += bytes;
            }
            if (next_ - array_.begin >= kLargeArray) {
                if (!first_large_) { first_large_ = array_; }
                large_end_ = next_;
            }
            --pairs_;
            at_ = At::Pair;
            break;
        }
        case At::Infos: {
            if (tensors_ == 0) {
                // A shard of metadata alone ends with it.
                end_ = no_tensors_ ? next_ : (next_ + alignment_ - 1) / alignment_ * alignment_;
                data_end_ = sized_ ? end_ + extent_ : 0;
                at_       = At::End;
                break;
            }
            // Its name, dimensions, type and offset.
            if (!here(8)) { return false; }
            const auto name = u64(next_);
            if (name > kMostKey) { refuse("an implausible tensor name", next_); }
            if (!here(8 + name + 4)) { return false; }
            const auto dims = u32(next_ + 8 + name);
            if (dims == 0 || dims > 4) { refuse("a tensor of no 1 to 4 dimensions", next_); }
            const std::uint64_t bytes = 8 + name + 4 + 8 * std::uint64_t{dims} + 4 + 8;
            if (!here(bytes)) { return false; }
            const std::size_t shape = next_ + 8 + name + 4;
            const auto traits       = ggml::traits(u32(shape + 8 * dims));
            if (traits) {
                std::uint64_t held = u64(shape) / traits->block * traits->bytes;
                for (std::uint32_t d = 1; d < dims; ++d) {
                    sized_ = sized_ && !mul_overflow(held, u64(shape + 8 * d), &held);
                }
                const auto offset = u64(shape + 8 * dims + 4);
                extent_           = std::max(extent_, saturating_add(offset, held));
            } else {
                sized_ = false;
            }
            next_ += bytes;
            --tensors_;
            break;
        }
        case At::End:
            break;
        }
    }
    return true;
}

std::optional<GgufHeaderEnds> header_by_ends(const std::string& other, std::string_view start,
                                             std::uint64_t file_bytes, const ReadRange& read) {
    // Beyond where the header would end: the keys and tensors after the arrays differ a little.
    constexpr std::size_t kSlack = 64 << 10;
    // Of the arrays' last bytes, read again: they are other's.
    constexpr std::size_t kMeet = 4 << 10;
    static_assert(kMeet < GgufHeaderScan::kLargeArray);
    try {
        GgufHeaderScan known, own;
        if (!known.reach(other) || !known.first_large() || own.reach(start)) {
            return std::nullopt;
        }
        const auto open = own.open_array();
        if (!open || !open->same(*known.first_large())) { return std::nullopt; }
        const std::size_t large     = known.large_end() - known.first_large()->begin;
        const std::uint64_t back_at = open->begin + large;
        if (back_at >= file_bytes) { return std::nullopt; }
        GgufHeaderEnds out;
        out.front = start.substr(0, open->begin);
        out.back  = read(back_at - kMeet, kMeet + other.size() - known.large_end() + kSlack);
        if (out.back.size() < kMeet ||
            out.back.compare(0, kMeet, other, known.large_end() - kMeet, kMeet) != 0) {
            return std::nullopt;
        }
        out.back.erase(0, kMeet);
        // The two around the arrays are a header, and it describes a file of this size.
        std::string whole = out.front;
        whole.append(other, known.first_large()->begin, large);
        whole += out.back;
        GgufHeaderScan joined;
        if (!joined.reach(whole) || joined.large_end() != back_at || joined.end() > whole.size() ||
            joined.data_end() == 0 || joined.data_end() > file_bytes ||
            file_bytes - joined.data_end() >= kSlack) {
            return std::nullopt;
        }
        out.back.resize(joined.end() - back_at);
        return out;
    } catch (const std::runtime_error&) {
        return std::nullopt; // no header there, or a read that failed
    }
}

std::string read_header_bytes(const fs::path& file, std::uint64_t most) {
    constexpr std::size_t kStep = std::size_t{4} << 20;
    const std::uint64_t size    = std::min<std::uint64_t>(fs::file_size(file), most);
    std::ifstream in(file, std::ios::binary);
    std::string out;
    GgufHeaderScan scan;
    while (out.size() < size) {
        const std::size_t from = out.size();
        out.resize(static_cast<std::size_t>(std::min<std::uint64_t>(size, from + kStep)));
        in.read(out.data() + from, static_cast<std::streamsize>(out.size() - from));
        if (in.gcount() != static_cast<std::streamsize>(out.size() - from)) {
            throw std::runtime_error("cannot read " + file.string());
        }
        try {
            if (scan.reach(out)) {
                out.resize(std::min(out.size(), scan.end()));
                break;
            }
        } catch (const std::runtime_error&) { break; } // the parser says why
    }
    return out;
}

GgufFile read_gguf_header(const fs::path& file, GgufArrays arrays) {
    // (path::string() throws on Windows for a name outside the ANSI code page.)
    const auto name = file.u8string();
    const std::string label(reinterpret_cast<const char*>(name.data()), name.size());
    constexpr std::uint64_t kMost = std::uint64_t{512} << 20;
    const std::uint64_t size      = fs::file_size(file);
    const std::string bytes       = read_header_bytes(file, kMost);
    if (bytes.size() == kMost && size > kMost) {
        throw std::runtime_error(label + ": the GGUF metadata runs past 512 MiB");
    }
    return parse_gguf_head(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size(), size,
                           label, arrays);
}

GgufFile read_gguf_model_header(const fs::path& file, GgufArrays arrays) {
    std::vector<GgufFile> parts;
    for (const auto& part : gguf_model_files(file, true)) {
        parts.push_back(read_gguf_header(part, arrays));
    }
    return parts.empty() ? read_gguf_header(file, arrays) : join_gguf_parts(std::move(parts));
}

std::shared_ptr<GgufHeaders> GgufHeaders::of(const fs::path& dir) {
    constexpr std::size_t kHeld = 4; // 10 to 30 MB each
    static std::mutex mutex;
    static std::vector<std::shared_ptr<GgufHeaders>> held; // the last asked for last
    const std::lock_guard lock(mutex);
    const fs::path own = dir / "gguf_headers.v1";
    auto it = std::find_if(held.begin(), held.end(), [&](const auto& h) { return h->dir_ == own; });
    if (it == held.end()) {
        if (held.size() == kHeld) { held.erase(held.begin()); }
        held.push_back(std::shared_ptr<GgufHeaders>(new GgufHeaders(own)));
    } else {
        std::rotate(it, it + 1, held.end());
    }
    return held.back();
}

// A file a header: a line of JSON (its path, the file's bytes, and of one kept by its ends how many
// of the bytes that follow are the front), then the bytes. The reference is the one of them that is
// whole; it is written first.
void GgufHeaders::load() {
    if (loaded_) { return; }
    loaded_ = true;
    std::map<std::string, std::string> beside; // the arrays each header's ends were read beside
    std::error_code gone;
    for (const auto& entry : fs::directory_iterator(dir_, gone)) {
        if (entry.path().extension() != ".header") { continue; }
        try {
            std::ifstream in(entry.path(), std::ios::binary);
            std::string line;
            std::getline(in, line);
            const auto about = nlohmann::json::parse(line);
            std::string bytes(about.at("bytes").get<std::size_t>(), '\0');
            in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            if (in.gcount() != static_cast<std::streamsize>(bytes.size()) || in.peek() != EOF) {
                continue;
            }
            const auto path = about.at("path").get<std::string>();
            Header header{.file_bytes = about.at("file_bytes").get<std::uint64_t>()};
            if (const auto front = about.find("front"); front != about.end()) {
                const auto split = front->get<std::size_t>();
                if (split > bytes.size()) { continue; }
                header.ends.back  = bytes.substr(split);
                header.ends.front = bytes.substr(0, split);
                beside[path]      = about.at("beside").get<std::string>();
            } else {
                header.whole = std::make_shared<const std::string>(std::move(bytes));
                if (const auto arrays = about.find("arrays");
                    arrays != about.end() &&
                    !refer_to(path, *header.whole, arrays->get<std::string>())) {
                    continue;
                }
            }
            headers_[path] = std::move(header);
        } catch (const std::exception&) {} // read again from the hub
    }
    // Ends read beside another header's arrays than the reference's (its file was damaged, and the
    // next one read whole took its place) do not go with these.
    std::erase_if(headers_, [&](const auto& entry) {
        const auto it = beside.find(entry.first);
        return it != beside.end() && (reference_.empty() || it->second != arrays_);
    });
}

void GgufHeaders::write(const std::string& path, const Header& header) const {
    try {
        nlohmann::json about{{"path", path}, {"file_bytes", header.file_bytes}};
        std::string name = path;
        std::replace(name.begin(), name.end(), '/', '#');
        std::string bytes;
        if (header.whole) {
            bytes = *header.whole;
            if (path == reference_) { about["arrays"] = arrays_; }
        } else {
            bytes           = header.ends.front + header.ends.back;
            about["front"]  = header.ends.front.size();
            about["beside"] = arrays_;
        }
        about["bytes"] = bytes.size();
        fs::create_directories(dir_);
        write_file_atomic(dir_ / (name + ".header"), about.dump() + "\n" + bytes);
    } catch (const std::exception&) {} // not kept: read again
}

// Makes the header the reference where there is none and it has large arrays (`arrays`: their
// digest where it is known). False: no header.
bool GgufHeaders::refer_to(const std::string& path, const std::string& whole, std::string arrays) {
    GgufHeaderScan scan;
    try {
        if (!scan.reach(whole)) { return false; }
    } catch (const std::runtime_error&) { return false; }
    if (reference_.empty() && scan.first_large()) {
        reference_     = path;
        reference_at_  = scan.first_large()->begin;
        reference_end_ = scan.large_end();
        arrays_        = !arrays.empty() ? std::move(arrays)
                                         : sha256_hex(std::string_view(whole).substr(
                                        reference_at_, reference_end_ - reference_at_));
    }
    return true;
}

std::optional<std::string> GgufHeaders::find(const std::string& path, std::uint64_t file_bytes,
                                             std::uint64_t begin, std::uint64_t bytes) {
    const std::lock_guard lock(mutex_);
    load();
    const auto it = headers_.find(path);
    // (A listing may give no size.)
    if (it == headers_.end() || (file_bytes != 0 && it->second.file_bytes != file_bytes)) {
        return std::nullopt;
    }
    const Header& header = it->second;
    std::string_view parts[3];
    if (header.whole) {
        parts[0] = *header.whole;
    } else {
        parts[0] = header.ends.front;
        parts[1] = std::string_view(*headers_.at(reference_).whole)
                       .substr(reference_at_, reference_end_ - reference_at_);
        parts[2] = header.ends.back;
    }
    std::uint64_t held = 0;
    for (const std::string_view part : parts) { held += part.size(); }
    std::string out;
    out.reserve(static_cast<std::size_t>(std::min(bytes, held - std::min(held, begin))));
    for (std::string_view part : parts) {
        const auto skipped = std::min<std::uint64_t>(begin, part.size());
        begin -= skipped;
        part.remove_prefix(static_cast<std::size_t>(skipped));
        out.append(part.substr(0, static_cast<std::size_t>(bytes - out.size())));
    }
    return out;
}

GgufHeaders::Reference GgufHeaders::reference() {
    const std::lock_guard lock(mutex_);
    load();
    if (reference_.empty()) { return {}; }
    return {headers_.at(reference_).whole, reference_at_};
}

// Whether the header is here whole. Nothing takes such a one's place: it may be the reference,
// whose arrays stand between the others' ends.
bool GgufHeaders::is_whole(const std::string& path) const {
    const auto it = headers_.find(path);
    return it != headers_.end() && it->second.whole != nullptr;
}

void GgufHeaders::keep(const std::string& path, std::uint64_t file_bytes, std::string whole) {
    const std::lock_guard lock(mutex_);
    load();
    starts_.erase(path);
    if (is_whole(path) || !refer_to(path, whole)) { return; }
    Header& header = headers_[path];
    header         = {.file_bytes = file_bytes,
                      .whole      = std::make_shared<const std::string>(std::move(whole))};
    write(path, header);
}

void GgufHeaders::keep(const std::string& path, std::uint64_t file_bytes, GgufHeaderEnds ends) {
    const std::lock_guard lock(mutex_);
    starts_.erase(path);
    if (is_whole(path)) { return; }
    Header& header = headers_[path];
    header         = {.file_bytes = file_bytes, .ends = std::move(ends)};
    write(path, header);
}

std::string GgufHeaders::start_of(const std::string& path) {
    const std::lock_guard lock(mutex_);
    const auto it = starts_.find(path);
    return it == starts_.end() ? std::string() : it->second;
}

void GgufHeaders::keep_start(const std::string& path, std::string bytes) {
    const std::lock_guard lock(mutex_);
    if (starts_.size() >= 4) { starts_.clear(); } // a read that never went on
    std::string& own = starts_[path];
    if (bytes.size() > own.size()) { own = std::move(bytes); }
}

} // namespace ninferno::convert
