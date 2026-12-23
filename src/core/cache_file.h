#pragma once

#include <nlohmann/json.hpp>

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "core/file_io.h"
#include "core/sys.h"

namespace ninferno {

// Replaces `path` with `text` through a temporary of this process's own (its pid and a clock
// reading in the name), so a reader sees the old file or the new one and concurrent writers never
// share a temporary. A failed open or write throws and leaves `path` as it was.
inline void write_file_atomic(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::path temporary = path;
    temporary += ".tmp." + std::to_string(sys::pid()) + "." +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) { throw std::runtime_error("cannot open " + temporary.string()); }
            out.write(text.data(), static_cast<std::streamsize>(text.size()));
            out.close();
            if (!out) { throw std::runtime_error("cannot write " + temporary.string()); }
        }
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

// A cache file's document when it parses, names `schema` and holds an object `section`; nullopt
// for a missing, unreadable or foreign file, which the caller treats as a cache miss.
inline std::optional<nlohmann::json> read_cache_file(const std::filesystem::path& path,
                                                     std::string_view schema, const char* section) {
    if (path.empty()) { return std::nullopt; }
    try {
        std::ifstream in(path);
        if (!in) { return std::nullopt; }
        nlohmann::json document;
        in >> document;
        if (document.value("schema", std::string{}) == schema && document.contains(section) &&
            document[section].is_object()) {
            return document;
        }
    } catch (const std::exception&) {}
    return std::nullopt;
}

// While it lives no other process of the host changes `path`: an exclusive lock on a file beside it
// (`path` itself is replaced by a rename, which would leave the lock on the old one). Where a file
// system gives none, writers go on without: the file stays whole, but the last of two writers at
// once may leave out what the other added.
class CacheFileLock {
public:
    explicit CacheFileLock(const std::filesystem::path& path)
        : fd_(sys::open(std::filesystem::path(path) += ".lock", O_RDWR | O_CREAT | O_CLOEXEC)) {
        while (fd_ >= 0 && sys::lock(fd_, true) != 0 && errno == EINTR) {}
    }

    ~CacheFileLock() {
        if (fd_ >= 0) { sys::close(fd_); } // closing releases the lock
    }

    CacheFileLock(const CacheFileLock&)            = delete;
    CacheFileLock& operator=(const CacheFileLock&) = delete;

private:
    int fd_;
};

// Writes `cache` to `path` after taking in the `section` entries another process wrote since this
// one read the file (this process's own entries keep precedence). Those whose names start with
// `forgotten`, if given, are left out.
inline void save_cache_file(const std::filesystem::path& path, nlohmann::json& cache,
                            std::string_view schema, const char* section,
                            std::string_view forgotten = {}) {
    create_parent_directories(path);
    const CacheFileLock lock(path);
    if (const std::optional<nlohmann::json> disk = read_cache_file(path, schema, section)) {
        for (const auto& [key, value] : (*disk)[section].items()) {
            if (!forgotten.empty() && key.starts_with(forgotten)) { continue; }
            if (!cache[section].contains(key)) { cache[section][key] = value; }
        }
    }
    write_file_atomic(path, cache.dump(1) + '\n');
}

} // namespace ninferno
