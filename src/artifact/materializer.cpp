#include "artifact/materializer.h"

#include "artifact/framing.h"
#include "artifact/reader.h"
#include "core/cuda_error.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/host_pages.h"
#include "core/debug_poison.h"
#include "core/startup.h"
#include "core/units.h"
#include "core/weight_peak.h"

#include "ninferno/types.h"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace ninferno::artifact {
namespace {

constexpr std::size_t kSlotBytes = 64 * kMiB;
// One is read into while the other is copied. A read waits for a copy 6 ms of 2.3 s on an RTX 4060
// Ti, and where the link is slower than the disk more slots would only wait longer.
constexpr std::size_t kMaximumSlotCount = 2;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) { throw ArtifactError(cuda_error_message(operation, status)); }
}

// Where `buffer` has its first payload boundary, which direct reads need: a small page-locked
// allocation of the driver's may lie inside an earlier small one's pages.
std::byte* payload_boundary(const PinnedHostBuffer& buffer) {
    auto* const start = static_cast<std::byte*>(buffer.data());
    return start + -reinterpret_cast<std::uintptr_t>(start) % kPayloadAlignment;
}

class Slot {
public:
    explicit Slot(std::size_t bytes)
        : buffer(bytes + kPayloadAlignment), data(payload_boundary(buffer)) {
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                   "create weight staging completion event");
    }

    ~Slot() {
        if (pending) { (void)cudaEventSynchronize(event); }
        if (event) { (void)cudaEventDestroy(event); }
    }

    void wait() {
        if (pending) {
            check_cuda(cudaEventSynchronize(event), "wait for weight staging transfer");
            pending = false;
        }
    }

    PinnedHostBuffer buffer;
    std::byte* data   = nullptr; // kPayloadAlignment-aligned start inside `buffer`.
    cudaEvent_t event = nullptr;
    bool pending      = false;
};

// Also covers failure between a queued copy and its event record. Destruct before slots.
struct TransferCompletion {
    cudaStream_t stream;
    bool pending = true;

    ~TransferCompletion() {
        if (pending) { (void)cudaStreamSynchronize(stream); }
    }

    void finish() {
        check_cuda(cudaStreamSynchronize(stream), "complete weight upload");
        pending = false;
    }
};

struct CopyRange {
    std::size_t file       = 0;
    std::uint64_t begin    = 0;
    std::uint64_t end      = 0;
    std::byte* destination = nullptr;
};

struct ReadSpan {
    std::size_t file    = 0;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

// The files' stretches that hold `ranges` (sorted), each from a payload boundary on.
std::vector<ReadSpan> read_spans(const std::vector<CopyRange>& ranges) {
    std::vector<ReadSpan> spans;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        if (i && ranges[i - 1].file == range.file && ranges[i - 1].end > range.begin) {
            throw ArtifactError("device source ranges overlap");
        }
        const auto begin = range.begin / kPayloadAlignment * kPayloadAlignment;
        if (spans.empty() || spans.back().file != range.file ||
            begin > align_up(spans.back().end, kPayloadAlignment, "direct range")) {
            spans.push_back({range.file, begin, range.end});
        } else {
            spans.back().end = std::max(spans.back().end, range.end);
        }
    }
    return spans;
}

float read_divisor(const Reader& reader, ObjectHandle handle, const WeightGeometry& geometry,
                   std::span<const std::byte> host, MaterializationStats& stats) {
    if (geometry.format != QType::NVFP4) { return 0.0F; }
    const auto bytes = checked_mul(geometry.divisor_count, sizeof(float), "weight divisors");
    std::vector<std::byte> words(bytes);
    if (!host.empty()) {
        std::copy_n(host.data() + geometry.divisor_offset, bytes, words.data());
    } else {
        const auto& object = reader.directory().tensor(handle);
        reader.read_into(checked_add(object.offset, geometry.divisor_offset, "weight divisor"),
                         words);
        stats.read_bytes = checked_add(stats.read_bytes, bytes, "read bytes");
    }
    // Every divisor is read by a kernel, so every one is checked before anything binds.
    for (std::uint64_t index = 0; index < geometry.divisor_count; ++index) {
        const auto value = std::bit_cast<float>(read_u32_le(words.data() + index * sizeof(float)));
        if (!std::isfinite(value) || value <= 0) {
            throw ArtifactError(reader.directory().tensor(handle).id +
                                ": invalid NVFP4 weight divisor");
        }
    }
    return std::bit_cast<float>(read_u32_le(words.data()));
}

// A kernel gathers input column order[j] for every j, so a plane's column order must be a
// permutation of 0..K-1 before anything binds.
void check_order(const Reader& reader, ObjectHandle handle, const WeightGeometry& geometry,
                 std::span<const std::byte> host, MaterializationStats& stats) {
    if (geometry.layout != QuantLayout::RowGroupZpOrdered) { return; }
    const auto k     = geometry.shape.at(1);
    const auto bytes = checked_mul(k, sizeof(std::uint32_t), "column order");
    std::vector<std::byte> words(bytes);
    if (!host.empty()) {
        std::copy_n(host.data() + geometry.order_offset, bytes, words.data());
    } else {
        const auto& object = reader.directory().tensor(handle);
        reader.read_into(checked_add(object.offset, geometry.order_offset, "column order"),
                         words);
        stats.read_bytes = checked_add(stats.read_bytes, bytes, "read bytes");
    }
    std::vector<bool> seen(k, false);
    for (std::uint64_t j = 0; j < k; ++j) {
        const auto column = read_u32_le(words.data() + j * sizeof(std::uint32_t));
        if (column >= k || seen[column]) {
            throw ArtifactError(reader.directory().tensor(handle).id +
                                ": the column order is not a permutation of K");
        }
        seen[column] = true;
    }
}

// The bytes of a joined parent behind its codes: the padding and an FP32 multiplier a row, those
// of the objects with BF16 ones widened (the same sign, exponent and fraction).
std::vector<std::byte> joined_scales(const Reader& reader, const DevicePlacement& placement,
                                     const WeightGeometry& parent, MaterializationStats& stats) {
    std::vector<std::byte> out(static_cast<std::size_t>(parent.bytes - parent.code_bytes));
    std::size_t at = static_cast<std::size_t>(parent.scale_offset - parent.code_bytes);
    const auto put = [&](ObjectHandle object) {
        const auto& geometry = reader.geometry(object);
        const auto word      = static_cast<std::size_t>(geometry.scale_bytes_per_row);
        std::vector<std::byte> words(static_cast<std::size_t>(geometry.scale_bytes));
        reader.read_into(checked_add(reader.directory().tensor(object).offset,
                                     geometry.scale_offset, "row multipliers"),
                         words);
        stats.read_bytes = checked_add(stats.read_bytes, words.size(), "read bytes");
        // Little endian: a BF16 word is the upper half of its FP32 word.
        for (std::size_t row = 0; row < words.size(); row += word, at += sizeof(float)) {
            std::copy_n(words.data() + row, word, out.data() + at + (sizeof(float) - word));
        }
    };
    put(placement.object);
    for (const auto object : placement.joined) { put(object); }
    if (at != out.size()) { throw ArtifactError("joined rows differ from their parent"); }
    return out;
}

// What helps a host that cannot pin what a model keeps off the GPU.
constexpr const char* kMappedRemedy =
    "Use a smaller quantization (Qwen4-35B-A3B's UD-IQ3_XXS and below keep an 11.5 GB table) "
    "or free memory. A host table can stay on the disk (--host-table disk: its rows read a "
    "call at a time), and --expert-offload off keeps routed experts on the GPU.";

// Why the weight arena did not fit, with the numbers.
std::string device_shortage(const MaterializationPlan& plan, const char* error) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    (void)cudaGetLastError();
    (void)cudaMemGetInfo(&free_bytes, &total_bytes);
    return "the weights need " + format_gib(plan.device_capacity_bytes) + " of Device memory and " +
           format_gib(free_bytes) + " of " + format_gib(total_bytes) + " is free (" + error +
           "). A smaller quantization of the model needs less.";
}

} // namespace

void require_mapped_host_fits(std::uint64_t mapped_bytes, std::size_t mapped_objects,
                              const HostMemory& memory) {
    require_pinned_host_fits(mapped_bytes, memory,
                             "what this model keeps off the GPU (" +
                                 std::to_string(mapped_objects) +
                                 " object(s) it reads in place from pinned Host memory)",
                             kMappedRemedy);
}

// The bound of a BF16 matrix on the device (WeightParent::peak), to be found once it is there.
struct Peak {
    const std::byte* values = nullptr;
    std::uint64_t rows      = 0;
    std::uint64_t k         = 0;
    bool codes              = false; // E4M3
    float* out              = nullptr;
};

// The Device objects' bytes, from the artifact's files through a few pinned slots, and the bounds
// of the matrices among them that have one (weight_has_peak).
class DeviceUpload {
public:
    // The slots are made here, by the caller's thread: nothing else of the upload takes memory of
    // the device. `total`: the bytes of all `ranges`.
    DeviceUpload(const Reader& reader, const DeviceContext& device,
                 std::unique_ptr<StartupPhaseScope> phase, const StartupObserver& observer,
                 std::vector<CopyRange> ranges, std::uint64_t total, std::vector<Peak> peaks);
    ~DeviceUpload();

    DeviceUpload(const DeviceUpload&)            = delete;
    DeviceUpload& operator=(const DeviceUpload&) = delete;

    void start(); // on a thread of its own
    // Returns once every byte is on the device, and adds what it read and copied to `stats`.
    void finish(MaterializationStats& stats);

    [[nodiscard]] std::uint64_t staging_bytes() const noexcept {
        return slot_bytes_ * slots_.size();
    }

private:
    void run();

    const Reader& reader_;
    const DeviceContext& device_;
    std::unique_ptr<StartupPhaseScope> phase_;
    std::vector<CopyRange> ranges_;
    std::vector<ReadSpan> spans_;
    std::uint64_t total_ = 0;
    std::vector<Peak> peaks_;
    std::size_t slot_bytes_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::uint64_t read_ = 0;
    double seconds_     = 0;
    std::exception_ptr error_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

DeviceUpload::DeviceUpload(const Reader& reader, const DeviceContext& device,
                           std::unique_ptr<StartupPhaseScope> phase,
                           const StartupObserver& observer, std::vector<CopyRange> ranges,
                           std::uint64_t total, std::vector<Peak> peaks)
    : reader_(reader), device_(device), phase_(std::move(phase)), ranges_(std::move(ranges)),
      total_(total), peaks_(std::move(peaks)) {
    std::sort(ranges_.begin(), ranges_.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });
    spans_                      = read_spans(ranges_);
    std::uint64_t aligned_bytes = 0;
    for (const auto& span : spans_) {
        aligned_bytes = checked_add(
            aligned_bytes, align_up(span.end - span.begin, kPayloadAlignment, "direct range bytes"),
            "direct bytes");
    }
    slot_bytes_ = static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_bytes));
    const auto slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_bytes - 1) / slot_bytes_));
    StartupPhaseScope pin_phase(observer, StartupPhase::WeightsStagingPin,
                                StartupProgressUnit::Bytes, slot_bytes_ * slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots_.push_back(std::make_unique<Slot>(slot_bytes_));
    }
    pin_phase.complete();
}

DeviceUpload::~DeviceUpload() {
    stop_ = true;
    if (thread_.joinable()) { thread_.join(); }
}

void DeviceUpload::start() {
    thread_ = std::thread([this] {
        try {
            device_.bind_to_current_thread();
            run();
        } catch (...) { error_ = std::current_exception(); }
    });
}

void DeviceUpload::finish(MaterializationStats& stats) {
    if (thread_.joinable()) {
        thread_.join();
    } else {
        run();
    }
    if (error_) { std::rethrow_exception(error_); }
    slots_.clear();
    stats.read_bytes     = checked_add(stats.read_bytes, read_, "read bytes");
    stats.upload_seconds = seconds_;
}

MaterializedArtifact::MaterializedArtifact()                                = default;
MaterializedArtifact::~MaterializedArtifact()                               = default;
MaterializedArtifact::MaterializedArtifact(MaterializedArtifact&&) noexcept = default;

MaterializedArtifact& MaterializedArtifact::operator=(MaterializedArtifact&& other) noexcept {
    if (this != &other) {
        std::destroy_at(this); // in its order: the upload before the arena it writes into
        std::construct_at(this, std::move(other));
    }
    return *this;
}

void MaterializedArtifact::finish_upload() {
    if (const auto upload = std::exchange(upload_, nullptr)) { upload->finish(stats_); }
}

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle) const {
    return *device_region(handle).parent;
}

WeightRegion MaterializedArtifact::device_region(ObjectHandle handle) const {
    if (!has_device(handle)) { throw ArtifactError("object has no device weight backing"); }
    const auto& object = objects_[handle.index];
    if (object.joined) {
        return {&*objects_[object.joined->first].device, object.joined->begin, object.joined->end};
    }
    return {&*object.device, 0, object.device->geometry.elements};
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].host) {
        throw ArtifactError("object has no Host weight backing");
    }
    return *objects_[handle.index].host;
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].host_data.empty()) {
        throw ArtifactError("object has no retained Host bytes");
    }
    return objects_[handle.index].host_data;
}

bool MaterializedArtifact::has_device(ObjectHandle handle) const noexcept {
    return handle.index < objects_.size() &&
           (objects_[handle.index].device.has_value() || objects_[handle.index].joined.has_value());
}

namespace {

// An address range nothing can read (no access, no backing): a Remote object's pointers lie in it.
void* reserve_address_range(std::uint64_t bytes) {
#ifdef _WIN32
    void* p = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE, PAGE_NOACCESS);
    if (p == nullptr) { throw ArtifactError("cannot reserve an address range for remote weights"); }
    return p;
#else
    void* p = mmap(nullptr, static_cast<std::size_t>(bytes), PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        throw ArtifactError("cannot reserve an address range for remote weights");
    }
    return p;
#endif
}

void release_address_range(void* base, std::uint64_t bytes) noexcept {
#ifdef _WIN32
    (void)bytes;
    (void)VirtualFree(base, 0, MEM_RELEASE);
#else
    (void)munmap(base, static_cast<std::size_t>(bytes));
#endif
}

} // namespace

MaterializedArtifact::RemoteRange::~RemoteRange() {
    if (base != nullptr) { release_address_range(base, bytes); }
}

std::optional<std::uint64_t> MaterializedArtifact::remote_place(const void* address) const {
    const auto* p = static_cast<const std::byte*>(address);
    if (!remote_range_ || p < remote_range_->base ||
        p >= remote_range_->base + remote_range_->bytes) {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(p - remote_range_->base);
}

namespace {

// A plane of a parent's leading rows: where it lies in the whole object and in the parent.
struct RowPlane {
    std::uint64_t source      = 0;
    std::uint64_t destination = 0;
    std::uint64_t bytes       = 0;
};

// What of an object goes to the device: all its bytes, or each plane's leading rows (the column
// order, one for all rows, whole).
std::vector<RowPlane> placed_planes(const Reader& reader, const DevicePlacement& placement) {
    const auto& own = reader.geometry(placement.object);
    if (placement.rows == 0) { return {{0, 0, own.bytes}}; }
    const auto cut = device_geometry(reader, placement);
    std::vector<RowPlane> out{{0, 0, cut.code_bytes}};
    if (cut.high_bytes != 0) { out.push_back({own.high_offset, cut.high_offset, cut.high_bytes}); }
    if (cut.scale_bytes != 0) {
        out.push_back({own.scale_offset, cut.scale_offset, cut.scale_bytes});
    }
    if (cut.order_offset != 0) {
        out.push_back({own.order_offset, cut.order_offset, cut.bytes - cut.order_offset});
    }
    return out;
}

} // namespace

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 DeviceContext& device, const StartupObserver* startup_observer,
                                 Upload upload) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    static const StartupObserver no_observer; // an upload beside the caller holds it
    const auto& observer = startup_observer ? *startup_observer : no_observer;
    std::uint64_t total  = 0; // of the upload: joined rows send their codes with it
    for (const auto& placement : plan.device_objects) {
        if (!placement.joined.empty()) {
            total = checked_add(total, device_geometry(reader, placement).code_bytes,
                                "device payload bytes");
            continue;
        }
        for (const auto& plane : placed_planes(reader, placement)) {
            total = checked_add(total, plane.bytes, "device payload bytes");
        }
    }
    auto phase = std::make_unique<StartupPhaseScope>(observer, StartupPhase::WeightsMaterialize,
                                                     StartupProgressUnit::Bytes, total);
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    out.stats_.file_bytes            = reader.file_bytes();
    out.stats_.read_bytes            = plan.prior_read_bytes;
    out.stats_.owned_value_bytes     = plan.owned_value_bytes;
    out.stats_.device_capacity_bytes = plan.device_capacity_bytes;
    out.stats_.device_object_count   = plan.device_objects.size();
    out.stats_.host_object_count     = plan.host_objects.size();
    if (plan.device_capacity_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("device backing exceeds size_t");
    }
    if (plan.device_capacity_bytes) {
        try {
            out.arena_ =
                std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.device_capacity_bytes));
        } catch (const std::runtime_error& error) {
            // A capacity refusal, like a context that does not fit: --spec auto then drops its
            // drafter (whose weights share this arena) instead of the server failing to start.
            throw CapacityError(device_shortage(plan, error.what()));
        }
        // Debug poison (--debug-poison): the weight arena starts as poison, so
        // a parameter byte the upload never wrote reads as NaN instead of the allocator's zeros.
        // cudaMemset runs on the legacy default stream, which does not order against the
        // non-blocking transfer stream the uploads below use: without the synchronize, the fill
        // may land after (on top of) weights already uploaded.
        if (const auto byte = debug_poison_byte_for("weights")) {
            check_cuda(cudaMemset(out.arena_->base(), *byte,
                                  static_cast<std::size_t>(plan.device_capacity_bytes)),
                       "poison the weight arena");
            check_cuda(cudaDeviceSynchronize(), "complete the weight arena poison");
        }
    }
    for (auto& placement : plan.host_objects) {
        reader.validate_object(placement.object);
        auto& storage = out.objects_.at(placement.object.index);
        if (!storage.host_data.empty()) { throw ArtifactError("duplicate Host placement"); }
        const auto& object = reader.directory().object(placement.object);
        if (placement.data.empty()) {
            placement.data = reader.read_object(placement.object);
            out.stats_.read_bytes =
                checked_add(out.stats_.read_bytes, placement.data.size(), "Host read bytes");
        }
        if (placement.data.size() != object_bytes(object)) {
            throw ArtifactError("Host placement size differs from object");
        }
        storage.host_data = std::move(placement.data);
        out.stats_.retained_host_bytes =
            checked_add(out.stats_.retained_host_bytes, storage.host_data.size(), "retained bytes");
        if (std::holds_alternative<TensorObject>(object)) {
            const auto& geometry = reader.geometry(placement.object);
            const auto divisor =
                read_divisor(reader, placement.object, geometry, storage.host_data, out.stats_);
            check_order(reader, placement.object, geometry, storage.host_data, out.stats_);
            storage.host = WeightParent{geometry, storage.host_data.data(), divisor};
        }
    }
    std::uint64_t mapped_total = 0;
    for (const auto handle : plan.mapped_objects) {
        reader.validate_object(handle);
        mapped_total = checked_add(mapped_total, reader.geometry(handle).bytes, "mapped bytes");
    }
    if (mapped_total != 0) {
        if (const std::optional<HostMemory> memory = read_host_memory()) {
            require_mapped_host_fits(mapped_total, plan.mapped_objects.size(), *memory);
        }
    }
    // What is read here is read past the page cache, once. What the cache holds of it, after a copy
    // of the file was made, takes the host's free pieces of 2 MiB from the buffers below. Experts
    // that stay in the file are read through the cache as long as the model runs, and keep it, and
    // a model that leaves nothing on the host leaves the cache alone.
    if (!plan.mapped_objects.empty()) {
        const auto drop_cached = [&](ObjectHandle handle) {
            const auto& descriptor = reader.directory().tensor(handle);
            reader.drop_cached(descriptor.offset, descriptor.bytes);
        };
        for (const auto handle : plan.mapped_objects) { drop_cached(handle); }
        for (const auto& placement : plan.device_objects) {
            drop_cached(placement.object);
            for (const auto handle : placement.joined) { drop_cached(handle); }
        }
    }
    // An object lies in its memory as it does in its file, so its bytes come straight from the
    // disk. The next one's pages are made meanwhile.
    const auto room_of = [&](ObjectHandle handle) {
        const auto& geometry = reader.geometry(handle);
        if (geometry.bytes > std::numeric_limits<std::size_t>::max() - 2 * kPayloadAlignment) {
            throw ArtifactError(reader.directory().tensor(handle).id +
                                ": mapped object exceeds size_t");
        }
        return static_cast<std::size_t>(geometry.bytes + 2 * kPayloadAlignment);
    };
    std::unique_ptr<HostPages> next;
    for (std::size_t i = 0; i < plan.mapped_objects.size(); ++i) {
        const auto handle = plan.mapped_objects[i];
        auto& storage     = out.objects_.at(handle.index);
        if (storage.mapped) { throw ArtifactError("duplicate mapped placement"); }
        const auto& geometry   = reader.geometry(handle);
        const auto& descriptor = reader.directory().tensor(handle);
        try {
            storage.mapped.emplace(room_of(handle), std::move(next));
        } catch (const PinnedHostError& refused) { // the memory went since the check above
            throw PinnedHostError(std::string(refused.what()) + " " + kMappedRemedy,
                                  refused.bytes());
        }
        if (i + 1 < plan.mapped_objects.size()) {
            next = PinnedHostBuffer::begin(room_of(plan.mapped_objects[i + 1]));
        }
        // (A file of ours has every object at a multiple of its alignment. One that has not is read
        // the ordinary way, to a place that suits the kernels.)
        const auto place          = reader.segments(descriptor.offset, geometry.bytes);
        const std::uint64_t shift = place.front().file_offset % kPayloadAlignment;
        std::byte* const start =
            payload_boundary(*storage.mapped) + (shift % geometry.alignment == 0 ? shift : 0);
        const std::span<std::byte> bytes(start, static_cast<std::size_t>(geometry.bytes));
        reader.read_into(descriptor.offset, bytes);
        out.stats_.read_bytes = checked_add(out.stats_.read_bytes, geometry.bytes, "mapped read");
        out.stats_.mapped_host_bytes =
            checked_add(out.stats_.mapped_host_bytes, geometry.bytes, "mapped bytes");
        const auto divisor = read_divisor(reader, handle, geometry, bytes, out.stats_);
        storage.device =
            WeightParent{geometry,
                         static_cast<const std::byte*>(storage.mapped->device()) +
                             (start - static_cast<const std::byte*>(storage.mapped->data())),
                         divisor};
    }
    out.stats_.mapped_object_count = plan.mapped_objects.size();
    // Remote objects (#1574): one reserved address range up to the last one's end, an object's
    // parent at its artifact offset past the range's base, and where its bytes lie in the files
    // (any continuation parts). Nothing is read or pinned.
    if (!plan.remote_objects.empty()) {
        std::uint64_t end = 0;
        for (const auto handle : plan.remote_objects) {
            reader.validate_object(handle);
            const auto& geometry   = reader.geometry(handle);
            const auto& descriptor = reader.directory().tensor(handle);
            for (const auto& segment : reader.segments(descriptor.offset, geometry.bytes)) {
                const auto path = reader.file_path(segment.file_index);
                auto file = std::find(out.remote_files_.begin(), out.remote_files_.end(), path);
                if (file == out.remote_files_.end()) {
                    out.remote_files_.push_back(path);
                    file = std::prev(out.remote_files_.end());
                }
                out.remote_pieces_.push_back(
                    {descriptor.offset + segment.destination_offset, segment.bytes,
                     static_cast<std::uint32_t>(file - out.remote_files_.begin()),
                     segment.file_offset});
            }
            end = std::max(end, descriptor.offset + geometry.bytes);
        }
        std::sort(out.remote_pieces_.begin(), out.remote_pieces_.end(),
                  [](const auto& a, const auto& b) { return a.offset < b.offset; });
        out.remote_range_        = std::make_unique<MaterializedArtifact::RemoteRange>();
        out.remote_range_->bytes = end;
        out.remote_range_->base  = static_cast<std::byte*>(reserve_address_range(end));
        for (const auto handle : plan.remote_objects) {
            auto& storage = out.objects_.at(handle.index);
            if (storage.device) { throw ArtifactError("duplicate remote placement"); }
            const auto& geometry   = reader.geometry(handle);
            const auto& descriptor = reader.directory().tensor(handle);
            const auto divisor     = read_divisor(reader, handle, geometry, {}, out.stats_);
            storage.device =
                WeightParent{geometry, out.remote_range_->base + descriptor.offset, divisor};
        }
    }
    std::vector<CopyRange> ranges;
    std::uint64_t widened = 0;
    std::vector<Peak> peaks;
    const auto matrices = std::count_if(
        plan.device_objects.begin(), plan.device_objects.end(),
        [&](const auto& placement) { return weight_has_peak(reader.geometry(placement.object)); });
    if (matrices > 0) {
        out.peaks_ =
            std::make_unique<DeviceArena>(static_cast<std::size_t>(matrices) * sizeof(float));
    }
    // `bytes` of an object in the file from `begin` on, to `destination`.
    const auto send = [&](ObjectHandle handle, std::uint64_t begin, std::uint64_t bytes,
                          std::byte* destination) {
        for (const auto& segment : reader.segments(
                 checked_add(reader.directory().tensor(handle).offset, begin, "copy offset"),
                 bytes)) {
            ranges.push_back({segment.file_index, segment.file_offset,
                              checked_add(segment.file_offset, segment.bytes, "copy range"),
                              destination + segment.destination_offset});
        }
    };
    for (const auto& placement : plan.device_objects) {
        const auto geometry  = device_geometry(reader, placement);
        auto& object         = out.objects_.at(placement.object.index);
        if (object.device || !out.arena_ || geometry.bytes != placement.bytes) {
            throw ArtifactError("invalid or duplicate device placement");
        }
        auto storage      = out.arena_->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                                    static_cast<std::size_t>(placement.alignment));
        const auto offset = static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                                       static_cast<std::byte*>(out.arena_->base()));
        if (offset != placement.offset) {
            throw ArtifactError("device offset differs from materialization plan");
        }
        // Read where the file has them, whatever rows of the object are placed.
        const auto& stored = reader.geometry(placement.object);
        const auto divisor = object.host
                                 ? object.host->weight_scale_divisor
                                 : read_divisor(reader, placement.object, stored, {}, out.stats_);
        if (!object.host) { check_order(reader, placement.object, stored, {}, out.stats_); }
        object.device =
            WeightParent{geometry, static_cast<const std::byte*>(storage.data), divisor};
        auto* const base = static_cast<std::byte*>(storage.data);
        if (weight_has_peak(geometry)) {
            auto* const peak = static_cast<float*>(out.peaks_->base()) + peaks.size();
            peaks.push_back({base, geometry.shape[0], geometry.elements / geometry.shape[0],
                             geometry.format != QType::BF16, peak});
            object.device->peak = peak;
        }
        if (placement.joined.empty()) {
            for (const auto& plane : placed_planes(reader, placement)) {
                send(placement.object, plane.source, plane.bytes, base + plane.destination);
            }
            continue;
        }
        std::uint64_t begin = 0; // a code is a byte: elements and bytes are one count
        const auto place    = [&](ObjectHandle handle) {
            auto& part       = out.objects_.at(handle.index);
            const auto codes = reader.geometry(handle).code_bytes;
            if (part.joined) { throw ArtifactError("an object lies in two joined parents"); }
            part.joined = {placement.object.index, begin, begin + codes};
            send(handle, 0, codes, base + begin);
            begin += codes;
        };
        place(placement.object);
        for (const auto handle : placement.joined) { place(handle); }
        const auto scales = joined_scales(reader, placement, geometry, out.stats_);
        check_cuda(cudaMemcpyAsync(base + geometry.code_bytes, scales.data(), scales.size(),
                                   cudaMemcpyHostToDevice, device.transfer_stream),
                   "upload joined row multipliers");
        check_cuda(cudaStreamSynchronize(device.transfer_stream),
                   "complete joined row multipliers");
        widened = checked_add(widened, scales.size(), "joined row multipliers");
    }
    if (ranges.empty()) {
        phase->complete();
        return out;
    }
    out.upload_ = std::make_unique<DeviceUpload>(reader, device, std::move(phase), observer,
                                                 std::move(ranges), total, std::move(peaks));
    out.stats_.h2d_bytes = total + widened;
    out.stats_.peak_staging_bytes = out.upload_->staging_bytes();
    if (upload == Upload::Beside) {
        out.upload_->start();
    } else {
        out.finish_upload();
    }
    return out;
}

void DeviceUpload::run() {
    TransferCompletion completion{device_.transfer_stream};
    std::size_t next_slot  = 0;
    std::size_t next_range = 0;
    std::uint64_t copied   = 0;
    const auto start       = std::chrono::steady_clock::now();
    for (const auto& span : spans_) {
        for (auto source = span.begin; source < span.end; source += slot_bytes_) {
            if (stop_) { throw ArtifactError("the weights' upload was stopped"); }
            auto& slot = *slots_[next_slot++ % slots_.size()];
            slot.wait();
            const auto remaining = span.end - source;
            const auto request   = static_cast<std::size_t>(std::min<std::uint64_t>(
                slot_bytes_, align_up(remaining, kPayloadAlignment, "direct block bytes")));
            const auto received  = reader_.read_direct(span.file, source, {slot.data, request});
            if (received < std::min<std::uint64_t>(request, remaining)) {
                throw ArtifactError("direct read ended before the required payload");
            }
            read_                = checked_add(read_, received, "read bytes");
            const auto chunk_end = checked_add(source, received, "read block end");
            while (next_range < ranges_.size() && ranges_[next_range].file == span.file &&
                   ranges_[next_range].begin < chunk_end) {
                const auto& range = ranges_[next_range];
                const auto begin  = std::max(source, range.begin);
                const auto end    = std::min(chunk_end, range.end);
                if (begin < end) {
                    check_cuda(
                        cudaMemcpyAsync(range.destination + (begin - range.begin),
                                        static_cast<const std::byte*>(slot.data) + (begin - source),
                                        static_cast<std::size_t>(end - begin),
                                        cudaMemcpyHostToDevice, device_.transfer_stream),
                        "upload weight bytes");
                    copied = checked_add(copied, end - begin, "copied bytes");
                }
                if (range.end > chunk_end) { break; }
                ++next_range;
            }
            check_cuda(cudaEventRecord(slot.event, device_.transfer_stream),
                       "record weight staging completion");
            slot.pending = true;
            phase_->progress(copied, total_);
        }
    }
    for (const auto& slot : slots_) { slot->wait(); }
    for (const Peak& peak : peaks_) {
        if (peak.codes)
            launch_weight_reach(peak.values, peak.rows, peak.k, peak.out, device_.transfer_stream);
        else
            launch_weight_peak(peak.values, peak.rows * peak.k, peak.out, device_.transfer_stream);
    }
    completion.finish();
    if (copied != total_ || next_range != ranges_.size()) {
        throw ArtifactError("incomplete device upload");
    }
    seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    phase_->complete(copied, total_);
}

} // namespace ninferno::artifact
