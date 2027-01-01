#pragma once

#include "artifact/schema.h"
#include "core/arena.h"
#include "core/host_memory.h"
#include "core/weight_view.h"
#include "ninferno/types.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninferno {
struct DeviceContext; // core/device.h: not here, so that the converter builds without CUDA's
                      // headers
}

namespace ninferno::artifact {

class Reader;
class DeviceUpload; // materializer.cpp

// Whether materialize returns with the Device objects' bytes there, or while they come.
enum class Upload : std::uint8_t { Done, Beside };

struct DevicePlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
    // The object's leading rows alone (Binder::leading_rows); 0: all of them.
    std::uint64_t rows = 0;
    // Row-scaled FP8 objects whose rows follow `object`'s in one parent (Binder::join_rows).
    std::vector<ObjectHandle> joined;
};

// The geometry of the parent a placement makes: its object's, that of its leading `rows`, or with
// `joined` ones that of all their rows with FP32 multipliers.
[[nodiscard]] WeightGeometry device_geometry(const Reader& reader,
                                             const DevicePlacement& placement);

struct HostPlacement {
    ObjectHandle object;
    // Already-read resources move into final storage without invalidating their byte views.
    std::vector<std::byte> data;
};

struct MaterializationPlan {
    const Reader* source                = nullptr;
    std::size_t object_count            = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t prior_read_bytes      = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::vector<DevicePlacement> device_objects;
    std::vector<HostPlacement> host_objects;
    // Objects read into pinned host memory the device addresses in place (Residency::Mapped).
    std::vector<ObjectHandle> mapped_objects;
    // Objects left in the file at reserved addresses (Residency::Remote).
    std::vector<ObjectHandle> remote_objects;
    // Bindings of components the model bound nothing of (Binder::finish).
    std::vector<std::string> unbound_bindings;
};

struct MaterializationStats {
    std::uint64_t file_bytes = 0; // Declared container file set, including framing.
    std::uint64_t read_bytes = 0; // Actual payload reads, including direct-I/O alignment.
    std::uint64_t h2d_bytes  = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t retained_host_bytes   = 0;
    std::uint64_t mapped_host_bytes     = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::uint64_t peak_staging_bytes    = 0;
    std::size_t device_object_count     = 0;
    std::size_t host_object_count       = 0;
    std::size_t mapped_object_count     = 0;
    double upload_seconds               = 0;
};

class MaterializedArtifact {
public:
    MaterializedArtifact();
    ~MaterializedArtifact(); // stops an upload that is still on its way
    MaterializedArtifact(MaterializedArtifact&&) noexcept;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept;
    MaterializedArtifact(const MaterializedArtifact&)            = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&) = delete;

    // Waits for the Device objects' bytes, after an upload beside the caller (Upload::Beside), and
    // throws what stopped them. Before it nothing may read an object on the device, and stats()
    // lacks what the upload reads and how long it takes. Once it has returned it does nothing.
    void finish_upload();

    // The parent an object lies in, and which of its elements the object's are: all of them, but
    // for one of joined rows (DevicePlacement::joined).
    [[nodiscard]] const WeightParent& device_parent(ObjectHandle handle) const;
    [[nodiscard]] WeightRegion device_region(ObjectHandle handle) const;
    [[nodiscard]] const WeightParent& host_parent(ObjectHandle handle) const;
    [[nodiscard]] std::span<const std::byte> host_bytes(ObjectHandle handle) const;
    [[nodiscard]] bool has_device(ObjectHandle handle) const noexcept;

    // Residency::Remote objects (#1574) lie at their artifact offsets past one reserved address
    // range: `address` (a view's pointer into one) maps back to its artifact offset; nullopt for
    // any other address. The artifact's bytes at an offset are read through remote_pieces: where
    // each Remote object's bytes lie in the artifact's files (a container may split an object
    // across continuation parts, artifact-container.md §2.2).
    struct RemotePiece {
        std::uint64_t offset      = 0; // artifact offset of the piece's first byte
        std::uint64_t bytes       = 0;
        std::uint32_t file        = 0; // index into remote_files()
        std::uint64_t file_offset = 0;
    };

    [[nodiscard]] std::optional<std::uint64_t> remote_place(const void* address) const;

    [[nodiscard]] const std::vector<RemotePiece>& remote_pieces() const noexcept {
        return remote_pieces_;
    }

    [[nodiscard]] const std::vector<std::filesystem::path>& remote_files() const noexcept {
        return remote_files_;
    }

    [[nodiscard]] const MaterializationStats& stats() const noexcept { return stats_; }

private:
    friend MaterializedArtifact materialize(const Reader&, MaterializationPlan&&, DeviceContext&,
                                            const StartupObserver*, Upload);

    // Where an object of joined rows lies: in the parent of `first`.
    struct JoinedRows {
        std::size_t first   = 0;
        std::uint64_t begin = 0;
        std::uint64_t end   = 0;
    };

    struct ObjectStorage {
        std::optional<WeightParent> device;
        std::optional<JoinedRows> joined;
        std::optional<WeightParent> host;
        std::vector<std::byte> host_data;
        std::optional<PinnedHostBuffer> mapped;
    };

    // The reserved, inaccessible address range Remote objects lie in, at their artifact offsets.
    struct RemoteRange {
        std::byte* base                            = nullptr;
        std::uint64_t bytes                        = 0;
        RemoteRange()                              = default;
        RemoteRange(const RemoteRange&)            = delete;
        RemoteRange& operator=(const RemoteRange&) = delete;
        ~RemoteRange();
    };

    std::unique_ptr<DeviceArena> arena_;
    std::unique_ptr<DeviceArena> peaks_; // WeightParent::peak of the BF16 matrices
    std::unique_ptr<RemoteRange> remote_range_;
    std::vector<RemotePiece> remote_pieces_; // by artifact offset
    std::vector<std::filesystem::path> remote_files_;
    std::vector<ObjectStorage> objects_;
    MaterializationStats stats_;
    std::unique_ptr<DeviceUpload> upload_; // writes into arena_, so it goes first
};

// `upload` Beside: returns with every object at its address and the Device objects' bytes on their
// way, read and copied by a thread of their own (MaterializedArtifact::finish_upload). `reader`,
// `device` and the observer stay until then, and the observer hears of the upload from that thread.
[[nodiscard]] MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                               DeviceContext& device,
                                               const StartupObserver* startup_observer = nullptr,
                                               Upload upload = Upload::Done);

// Throws std::runtime_error, with every number and what to do, when `mapped_bytes` (a plan's
// mapped objects: a host-placed table, such as Qwen4's engram table under --host-table auto|host,
// and the routed experts under --expert-offload) exceed what `memory` can pin (pinned_host_limit,
// the Host tier's rule). materialize calls it with read_host_memory() before pinning: a pinned
// overcommit stalls or reboots the host (#1373).
void require_mapped_host_fits(std::uint64_t mapped_bytes, std::size_t mapped_objects,
                              const HostMemory& memory);

} // namespace ninferno::artifact
