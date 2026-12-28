#pragma once

#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/weight_view.h"

#include <filesystem>
#include <memory>
#include <span>

namespace ninferno::artifact {

struct ReadSegment {
    std::size_t file_index           = 0;
    std::uint64_t file_offset        = 0;
    std::uint64_t destination_offset = 0;
    std::uint64_t bytes              = 0;
};

// <entry>.relayout-journal: an in-place `ninferno-convert --relayout` of the artifact that has not
// finished. Until it does, part of the payload is in one layout while the directory names the
// other, so the artifact must not be read.
[[nodiscard]] std::filesystem::path relayout_journal_path(const std::filesystem::path& entry);

// Whether a Reader opens an artifact with a pending relayout: only the relayout itself does.
enum class PendingRelayout { Refuse, Allow };

// While one is open on this thread, its Readers of one artifact share a parsed directory (some
// 30,000 bindings of a 35B-A3B, 0.1 s to parse, and a plan opens an artifact a dozen times). Kept
// for the entry's length, write time and header, by its path. Nested scopes share the outermost
// one's.
class ScopedDirectories {
public:
    ScopedDirectories();
    ~ScopedDirectories();
    ScopedDirectories(const ScopedDirectories&)            = delete;
    ScopedDirectories& operator=(const ScopedDirectories&) = delete;

    struct Kept;

private:
    std::unique_ptr<Kept> kept_; // null: an inner scope
};

// Owns the cold directory and lazily opened files. Runtime views borrow materialized storage,
// never this Reader. Encodings are interpreted only for requested objects.
class Reader {
public:
    explicit Reader(const std::filesystem::path& path,
                    PendingRelayout pending = PendingRelayout::Refuse);
    // A directory without its files (the plan without the weights binds a model over it, #615):
    // its bindings, uses and the objects' geometry; reading a byte of the payload throws.
    [[nodiscard]] static Reader detached(Directory directory);
    [[nodiscard]] bool has_payload() const noexcept;
    ~Reader();
    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    [[nodiscard]] const Directory& directory() const noexcept;
    [[nodiscard]] const ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] std::uint64_t file_bytes() const noexcept;
    [[nodiscard]] ObjectHandle find(std::string_view id) const;
    [[nodiscard]] const WeightGeometry& geometry(ObjectHandle handle) const;
    void validate_object(ObjectHandle handle) const;

    [[nodiscard]] std::vector<ReadSegment> segments(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    // InputFile::drop_cached.
    void drop_cached(std::uint64_t offset, std::uint64_t bytes) const;
    // Past the page cache where `destination` lies as the file does (InputFile::read_blocks).
    void read_into(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::byte> read_range(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    [[nodiscard]] std::vector<std::byte> read_object(ObjectHandle handle) const;
    [[nodiscard]] std::size_t read_direct(std::size_t file_index, std::uint64_t file_offset,
                                          std::span<std::byte> destination) const;
    // The file of a segment (ReadSegment::file_index): the entry, or a continuation part.
    [[nodiscard]] std::filesystem::path file_path(std::size_t file_index) const;

private:
    struct Impl;
    explicit Reader(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace ninferno::artifact
