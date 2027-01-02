#pragma once

#include "models/qwen3_5/program/planning/resource_projection.h"
#include "models/qwen3_5/state/state_image.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

class StateImageStore;

class StateImageHandle {
public:
    StateImageHandle() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] friend bool operator==(StateImageHandle, StateImageHandle) noexcept = default;

private:
    StateImageHandle(const StateImageStore* owner, std::uint32_t index,
                     std::uint32_t generation) noexcept
        : owner_(owner), index_(index), generation_(generation) {}

    const StateImageStore* owner_ = nullptr;
    std::uint32_t index_          = 0;
    std::uint32_t generation_     = 0;

    friend class StateImageStore;
};

enum class StateImageRole : std::uint8_t {
    Free,
    ActiveMutable,
    CheckpointImmutable,
    ReservedDestination,
};

enum class StateReplicaResidency : std::uint8_t {
    None,
    DeviceOnly,
    HostOnly,
    Both,
};

enum class StateTransferDirection : std::uint8_t {
    DeviceToHost,
    HostToDevice,
    HostToFork,
};

struct StateImageSelectors {
    std::int32_t source      = -1;
    std::int32_t destination = -1;
};

class StateImageTransfer {
public:
    StateImageTransfer() noexcept = default;
    ~StateImageTransfer();

    StateImageTransfer(StateImageTransfer&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), id_(std::exchange(other.id_, 0)),
          direction_(other.direction_), source_(other.source_), destination_(other.destination_) {}

    StateImageTransfer& operator=(StateImageTransfer&&)      = delete;
    StateImageTransfer(const StateImageTransfer&)            = delete;
    StateImageTransfer& operator=(const StateImageTransfer&) = delete;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] StateTransferDirection direction() const noexcept { return direction_; }

private:
    StateImageTransfer(StateImageStore& owner, std::uint64_t id, StateTransferDirection direction,
                       StateImageHandle source, StateImageHandle destination) noexcept
        : owner_(&owner), id_(id), direction_(direction), source_(source),
          destination_(destination) {}

    StateImageStore* owner_           = nullptr;
    std::uint64_t id_                 = 0;
    StateTransferDirection direction_ = StateTransferDirection::DeviceToHost;
    StateImageHandle source_;
    StateImageHandle destination_;

    friend class StateImageStore;
};

// Who holds a Device StateImage. The pool has one image a lane and the cached ones on top, and with
// a Host tier behind it, it is a cache of the checkpoints used last. A running sequence always has
// an image of its own. The others, an idle lane's as well, hold checkpoints, whatever each is kept
// for (the session's next turn, a shared prefix, an anchor), for as long as nobody needs the image.
//
// One rule gives an image to whoever needs it, a request that is admitted or the sequence that goes
// on after a capture: a free one, or else the one of the checkpoint used longest ago, a running
// session's too, which moves to Host (StateImageStore::movable_checkpoints). Used is captured, or
// resumed from. The checkpoint in hand is in use now, so it comes last. Where only its image is
// left, it is copied to Host and the sequence goes on in that image.
//
// Nothing is held back for a request that may come: kept free for every idle lane, the images cost
// a conversation alone on the server two copies out and one back at each turn, all before the first
// token (#1639). Given to checkpoints that admission could not move, they left the late requests of
// a burst waiting for a finish (#1633).
//
// Nobody waits for the copy, though. The next checkpoints to move, one for each request served, are
// copied to Host as soon as fewer images are free, while a round or a prompt runs or the Engine
// idles (StateImageStore::CopyAhead): their moves only take the images. Copied when the image was
// needed, the checkpoints made a request wait twice before its first token, for its own image and
// for its capture's: 4 of the 11.4 ms of a short prompt (Qwen3.5 4B, 25 MiB an image, RTX 5070 Ti).
// With one copy at a time, a third of the moves of a batch's requests still waited (decision 502).

// Checkpoints that move to Host for `wanted` Device images and their ring pages, of `movable` ones
// in the order above, each with the pages it holds. Fewer than it takes: an admission waits for one
// of the running requests.
[[nodiscard]] constexpr std::uint32_t
checkpoints_to_move(DeviceImages wanted, DeviceImages free,
                    std::span<const std::uint32_t> movable) noexcept {
    std::uint32_t moves = 0;
    while (!wanted.within(free) && moves < movable.size()) {
        ++free.count;
        free.ring_pages += movable[moves++];
    }
    return moves;
}

// Whether a prompt-frontier capture keeps its checkpoint on Device (a Device-to-Device fork) or
// snapshots it to Host. `checkpoint`: its image; `movable`: the other checkpoints that can move.
// The requests already waiting take their images next, one for each idle lane at most, and are
// taken to need the pages this one holds. If the order reaches the checkpoint in hand for what they
// and the sequence need, it goes to Host now, not a moment later. Without a Host tier, or when the
// sequence takes over the image of the checkpoint this one replaces, the fork is the only
// placement.
[[nodiscard]] constexpr bool capture_prefers_device(DeviceImages checkpoint, DeviceImages free,
                                                    std::span<const std::uint32_t> movable,
                                                    std::uint32_t idle_lanes,
                                                    std::uint32_t waiting_admissions,
                                                    bool host_tier,
                                                    bool recycles_device_checkpoint) noexcept {
    if (recycles_device_checkpoint || !host_tier) { return true; }
    const std::uint32_t images = 1U + std::min(idle_lanes, waiting_admissions);
    const DeviceImages wanted{.count = images, .ring_pages = images * checkpoint.ring_pages};
    for (const std::uint32_t pages : movable) {
        ++free.count;
        free.ring_pages += pages;
    }
    return wanted.within(free);
}

// Whether a running request may keep one more checkpoint. `kept`: the images of those that only a
// finish gives up, the running requests' own and the ones of the owners they resumed from. They can
// move but not go, so all of them must fit in the cached images and on Host: then every idle lane
// finds an image for the next request.
[[nodiscard]] constexpr bool checkpoint_has_place(std::uint32_t kept,
                                                  std::uint32_t cached_device_images,
                                                  std::uint32_t host_slots) noexcept {
    return kept < cached_device_images + host_slots;
}

// Program-private logical StateImage ownership. Logical identity is independent from Device and
// Host replicas; published raw Tensor views are reconstructed only from an active Device binding.
class StateImageStore {
public:
    StateImageStore(qwen3_5::StateImageDevicePool& device, qwen3_5::HostStatePool* host,
                    std::uint32_t logical_capacity)
        : device_(&device), host_(host), objects_(logical_capacity),
          free_objects_(logical_capacity),
          free_device_slots_(static_cast<std::size_t>(device.slot_count())),
          free_object_count_(logical_capacity),
          free_device_count_(static_cast<std::uint32_t>(device.slot_count())) {
        if (logical_capacity == 0 || device.slot_count() <= 0 ||
            logical_capacity < static_cast<std::uint32_t>(device.slot_count()) ||
            (host != nullptr && logical_capacity < static_cast<std::uint32_t>(device.slot_count()) +
                                                       host->capacity())) {
            throw std::invalid_argument("StateImageStore capacity is inconsistent");
        }
        for (std::uint32_t index = 0; index < logical_capacity; ++index) {
            free_objects_[index] = logical_capacity - 1U - index;
        }
        for (std::uint32_t index = 0; index < free_device_slots_.size(); ++index) {
            free_device_slots_[index] =
                static_cast<std::int32_t>(free_device_slots_.size() - 1U - index);
        }
    }

    StateImageStore(const StateImageStore&)            = delete;
    StateImageStore& operator=(const StateImageStore&) = delete;
    StateImageStore(StateImageStore&&)                 = delete;
    StateImageStore& operator=(StateImageStore&&)      = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept {
        return static_cast<std::uint32_t>(objects_.size());
    }

    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return capacity() - free_object_count_;
    }

    [[nodiscard]] DeviceImages device_occupied() const noexcept {
        return {.count = static_cast<std::uint32_t>(free_device_slots_.size()) - free_device_count_,
                .ring_pages = device_->ring_pool_held()};
    }

    [[nodiscard]] DeviceImages device_capacity() const noexcept {
        return {.count      = static_cast<std::uint32_t>(free_device_slots_.size()),
                .ring_pages = device_->ring_pool_pages()};
    }

    [[nodiscard]] DeviceImages device_free() const noexcept {
        return DeviceImages::both(device_capacity(), device_occupied(),
                                  [](std::uint32_t all, std::uint32_t held) { return all - held; });
    }

    // The image of a sequence with `kv_pages` pages of positions.
    [[nodiscard]] DeviceImages image_for(std::uint32_t kv_pages) const noexcept {
        return {.count = 1, .ring_pages = device_->ring_pages_for(kv_pages)};
    }

    // Whether the pool has fewer ring pages than its images can hold: a sequence then takes them as
    // its text grows. Where it has them all, an image has what its request reserves from the start.
    [[nodiscard]] bool shares_rings() const noexcept {
        const DeviceImages whole = image_for(std::numeric_limits<std::uint32_t>::max());
        return device_capacity().ring_pages <
               std::uint64_t{whole.ring_pages} * device_capacity().count;
    }

    // What an image holds on Device: itself and its ring pages, or nothing.
    [[nodiscard]] DeviceImages device_images(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (!object.device_slot) { return {}; }
        return {.count = 1, .ring_pages = device_->ring_pages(*object.device_slot)};
    }

    // What a checkpoint takes of Device, whether it has an image there or not.
    [[nodiscard]] DeviceImages checkpoint_image(StateImageHandle handle) const {
        return image_for(pages_of_checkpoint(require(handle)));
    }

    // And on Host.
    [[nodiscard]] std::uint32_t host_images(StateImageHandle handle) const {
        return require(handle).host_slot ? 1U : 0U;
    }

    // Sizes the rings of an image on Device for `kv_pages` pages of positions. False, and nothing
    // changed, where the pool has not the pages.
    [[nodiscard]] bool resize_rings(StateImageHandle handle, std::uint32_t kv_pages) {
        const Object& object = require(handle);
        if (!object.device_slot || has_pending_replica(object)) {
            throw std::logic_error("StateImage rings are sized on Device, with no copy under way");
        }
        return device_->resize_rings(*object.device_slot, device_->ring_pages_for(kv_pages));
    }

    [[nodiscard]] std::uint32_t host_occupied() const noexcept {
        return host_ == nullptr ? 0U : host_->occupied();
    }

    // `kv_pages`: the pages of positions the image's rings are for (image_for).
    [[nodiscard]] std::optional<StateImageHandle> reserve_destination(std::uint32_t kv_pages) {
        return allocate(StateImageRole::ReservedDestination, kv_pages);
    }

    [[nodiscard]] std::optional<StateImageHandle> reserve_logical_destination() {
        return allocate(StateImageRole::ReservedDestination, std::nullopt);
    }

    [[nodiscard]] std::optional<StateImageHandle> reserve_reset(std::uint32_t kv_pages,
                                                                cudaStream_t stream) {
        std::optional<StateImageHandle> handle = allocate(StateImageRole::ActiveMutable, kv_pages);
        if (!handle) { return std::nullopt; }
        try {
            Object& object = require(*handle);
            device_->zero_slot(*object.device_slot, stream);
            object.content_epoch = next_epoch();
        } catch (...) {
            (void)release(*handle);
            throw;
        }
        return handle;
    }

    void activate_reset(StateImageHandle handle, cudaStream_t stream) {
        Object& object = require(handle);
        if (object.role != StateImageRole::ReservedDestination || !object.device_slot ||
            object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage reset reservation is not activatable");
        }
        device_->zero_slot(*object.device_slot, stream);
        object.content_epoch = next_epoch();
        object.role          = StateImageRole::ActiveMutable;
    }

    [[nodiscard]] bool valid(StateImageHandle handle) const noexcept {
        return handle.owner_ == this && handle.index_ < objects_.size() &&
               objects_[handle.index_].role != StateImageRole::Free &&
               objects_[handle.index_].generation == handle.generation_;
    }

    [[nodiscard]] std::uint32_t descriptor_index(StateImageHandle handle) const {
        (void)require(handle);
        return handle.index_;
    }

    [[nodiscard]] StateImageRole role(StateImageHandle handle) const {
        return require(handle).role;
    }

    [[nodiscard]] StateReplicaResidency residency(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (object.device_slot && object.host_slot) { return StateReplicaResidency::Both; }
        if (object.device_slot) { return StateReplicaResidency::DeviceOnly; }
        if (object.host_slot) { return StateReplicaResidency::HostOnly; }
        return StateReplicaResidency::None;
    }

    [[nodiscard]] std::uint64_t content_epoch(StateImageHandle handle) const {
        return require(handle).content_epoch;
    }

    [[nodiscard]] std::uint32_t source_pins(StateImageHandle handle) const {
        return require(handle).source_pins;
    }

    [[nodiscard]] std::uint32_t checkpoint_references(StateImageHandle handle) const {
        return require(handle).checkpoint_references;
    }

    void retain_checkpoint_reference(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable ||
            object.checkpoint_references == std::numeric_limits<std::uint32_t>::max()) {
            throw std::logic_error("StateImage checkpoint reference is not retainable");
        }
        ++object.checkpoint_references;
    }

    void release_checkpoint_reference(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable ||
            object.checkpoint_references == 0) {
            throw std::logic_error("StateImage checkpoint reference is not releasable");
        }
        --object.checkpoint_references;
    }

    [[nodiscard]] std::int32_t physical_slot(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (!object.device_slot) {
            throw std::logic_error("StateImage has no published Device replica");
        }
        return *object.device_slot;
    }

    void move_checkpoint_to_active(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
            object.checkpoint_references != 0 || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage checkpoint is not movable");
        }
        if (object.host_slot) {
            if (host_ == nullptr || !host_->release(*object.host_slot)) {
                throw std::logic_error("StateImage Host replica could not be consumed by Move");
            }
            object.host_slot.reset();
        }
        forget_copy_ahead(handle);
        object.role = StateImageRole::ActiveMutable;
    }

    // A request resumes from the checkpoint. A use is a step of one counter, never the same for two
    // of them (freeze is a checkpoint's first).
    void use(StateImageHandle handle) { require(handle).last_use = ++last_use_; }

    // The checkpoints whose Device image can be given up now, the one used longest ago first. Not
    // one a round reads (the source of a fork stays pinned until that round commits) or a transfer
    // copies. Whoever references a checkpoint keeps it: it moves to Host. Empty without a Host
    // tier.
    [[nodiscard]] std::vector<StateImageHandle> movable_checkpoints() const {
        return host_ == nullptr ? std::vector<StateImageHandle>{} : device_checkpoints();
    }

    // The checkpoints whose Device image could go now, those used longest ago first.
    [[nodiscard]] std::vector<StateImageHandle> device_checkpoints() const {
        std::vector<StateImageHandle> out;
        for (std::uint32_t index = 0; index < objects_.size(); ++index) {
            if (can_leave_device(objects_[index])) {
                out.push_back(StateImageHandle(this, index, objects_[index].generation));
            }
        }
        std::sort(out.begin(), out.end(), [&](StateImageHandle left, StateImageHandle right) {
            return std::pair{objects_[left.index_].last_use, left.index_} <
                   std::pair{objects_[right.index_].last_use, right.index_};
        });
        return out;
    }

    [[nodiscard]] bool drop_device_replica(StateImageHandle handle) noexcept {
        if (!valid(handle)) { return false; }
        Object& object = objects_[handle.index_];
        if (!can_leave_device(object) || !object.host_slot) { return false; }
        return_device_slot(*object.device_slot);
        object.device_slot.reset();
        return true;
    }

    [[nodiscard]] bool drop_host_replica(StateImageHandle handle) noexcept {
        if (!valid(handle)) { return false; }
        Object& object = objects_[handle.index_];
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.device_slot || !object.host_slot || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object) ||
            !host_->release(*object.host_slot)) {
            return false;
        }
        object.host_slot.reset();
        return true;
    }

    // Transfers the Device replica to a new logical identity while the old immutable identity
    // keeps its Host replica. This is the zero-copy preserving branch for a Both source.
    void split_device_replica_identity(StateImageHandle source, StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source == destination || source_object.role != StateImageRole::CheckpointImmutable ||
            !source_object.device_slot || !source_object.host_slot ||
            source_object.source_pins != 0 || source_object.destination_pinned ||
            has_pending_replica(source_object) ||
            destination_object.role != StateImageRole::ReservedDestination ||
            destination_object.device_slot || destination_object.host_slot ||
            has_pending_replica(destination_object) || destination_object.source_pins != 0 ||
            destination_object.destination_pinned) {
            throw std::logic_error("StateImage replica identity split is invalid");
        }
        destination_object.device_slot   = source_object.device_slot;
        destination_object.content_epoch = source_object.content_epoch;
        destination_object.role          = StateImageRole::ActiveMutable;
        source_object.device_slot.reset();
    }

    // The positions a checkpoint holds, as freeze() was told.
    [[nodiscard]] std::optional<std::uint64_t> frontier(StateImageHandle handle) const {
        return require(handle).frontier;
    }

    // `frontier`: the positions the checkpoint holds (0 .. frontier - 1), so its Host transfers
    // move only the rows of its rings a later call reads (StateImageDevicePool::copy_to_host);
    // omitted, every row. The rings keep their pages: a sequence that goes on in another image
    // takes those past the frontier along (begin_fork), and one that ends gives them back
    // (trim_rings).
    void freeze(StateImageHandle handle, std::optional<std::uint64_t> frontier = std::nullopt) {
        Object& object = require(handle);
        if (object.role != StateImageRole::ActiveMutable || !object.device_slot ||
            object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage active image is not freezable");
        }
        if (device_->owes_fold(*object.device_slot)) {
            throw std::logic_error("StateImage is frozen before its last round is folded");
        }
        object.content_epoch = next_epoch();
        object.frontier      = frontier;
        object.role          = StateImageRole::CheckpointImmutable;
        object.last_use      = ++last_use_;
    }

    // A checkpoint keeps the ring pages of its positions only.
    void trim_rings(StateImageHandle handle) {
        const Object& object = require(handle);
        if (!object.frontier || !resize_rings(handle, paged_positions(*object.frontier))) {
            throw std::logic_error("StateImage rings are not those of a checkpoint");
        }
    }

    void thaw(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
            object.checkpoint_references != 0 || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage checkpoint is not thawable");
        }
        forget_copy_ahead(handle);
        object.frontier.reset();
        object.role = StateImageRole::ActiveMutable;
    }

    [[nodiscard]] bool can_recycle_checkpoint_destination(StateImageHandle handle) const noexcept {
        if (!valid(handle)) { return false; }
        const Object& object = objects_[handle.index_];
        return object.role == StateImageRole::CheckpointImmutable &&
               object.device_slot.has_value() && !object.host_slot &&
               object.checkpoint_references == 1 && object.source_pins == 0 &&
               !object.destination_pinned && !has_pending_replica(object);
    }

    [[nodiscard]] std::uint64_t recycle_checkpoint_destination(StateImageHandle handle) {
        if (!can_recycle_checkpoint_destination(handle)) {
            throw std::logic_error("StateImage checkpoint is not recyclable as a destination");
        }
        forget_copy_ahead(handle);
        Object& object               = require(handle);
        const std::uint64_t epoch    = object.content_epoch;
        object.checkpoint_references = 0;
        object.role                  = StateImageRole::ReservedDestination;
        return epoch;
    }

    void restore_recycled_checkpoint(StateImageHandle handle, std::uint64_t content_epoch) {
        Object& object = require(handle);
        if (content_epoch == 0 || object.role != StateImageRole::ReservedDestination ||
            !object.device_slot || object.host_slot || object.checkpoint_references != 0 ||
            object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage recycled checkpoint is not restorable");
        }
        object.content_epoch         = content_epoch;
        object.checkpoint_references = 1;
        object.role                  = StateImageRole::CheckpointImmutable;
        if (object.frontier) { trim_rings(handle); }
    }

    [[nodiscard]] StateImageSelectors begin_fork(StateImageHandle source,
                                                 StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source == destination || source_object.role != StateImageRole::CheckpointImmutable ||
            !source_object.device_slot ||
            source_object.source_pins == std::numeric_limits<std::uint32_t>::max() ||
            destination_object.role != StateImageRole::ReservedDestination ||
            !destination_object.device_slot || destination_object.source_pins != 0 ||
            destination_object.destination_pinned || has_pending_replica(destination_object)) {
            throw std::logic_error("StateImage fork binding is invalid");
        }
        ++source_object.source_pins;
        destination_object.destination_pinned = true;
        destination_object.role               = StateImageRole::ActiveMutable;
        destination_object.content_epoch      = source_object.content_epoch;
        // A capture's: the sequence goes on with the pages past the checkpoint, and what the call
        // that ran past it has left there.
        destination_object.took_rings = device_->ring_pages(*source_object.device_slot) >
                                        device_->ring_pages(*destination_object.device_slot);
        device_->hand_over_rings(*source_object.device_slot, *destination_object.device_slot);
        return {.source      = *source_object.device_slot,
                .destination = *destination_object.device_slot};
    }

    void commit_fork(StateImageHandle source, StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source_object.role != StateImageRole::CheckpointImmutable ||
            source_object.source_pins == 0 ||
            destination_object.role != StateImageRole::ActiveMutable ||
            !destination_object.device_slot || !destination_object.destination_pinned) {
            throw std::logic_error("StateImage fork commit is invalid");
        }
        --source_object.source_pins;
        destination_object.destination_pinned = false;
        destination_object.took_rings         = false;
    }

    void abort_fork(StateImageHandle source, StateImageHandle destination) {
        if (!can_abort_fork(source, destination)) {
            throw std::logic_error("StateImage fork abort is invalid");
        }
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        --source_object.source_pins;
        destination_object.destination_pinned = false;
        destination_object.role               = StateImageRole::ReservedDestination;
        destination_object.content_epoch      = 0;
        if (std::exchange(destination_object.took_rings, false)) {
            device_->hand_over_rings(*destination_object.device_slot, *source_object.device_slot);
        }
    }

    [[nodiscard]] bool can_abort_fork(StateImageHandle source,
                                      StateImageHandle destination) const noexcept {
        if (!valid(source) || !valid(destination)) { return false; }
        const Object& source_object      = objects_[source.index_];
        const Object& destination_object = objects_[destination.index_];
        return source != destination && source_object.role == StateImageRole::CheckpointImmutable &&
               source_object.source_pins != 0 &&
               destination_object.role == StateImageRole::ActiveMutable &&
               destination_object.device_slot.has_value() && destination_object.destination_pinned;
    }

    [[nodiscard]] bool
    can_release_source_after_fork_abort(StateImageHandle source, StateImageHandle destination,
                                        std::uint32_t released_checkpoint_references) const {
        if (!can_abort_fork(source, destination)) { return false; }
        const Object& object = require(source);
        if (released_checkpoint_references > object.checkpoint_references) { return false; }
        if (object.checkpoint_references != released_checkpoint_references) { return true; }
        // abort_fork releases exactly the pin represented by this binding. Any other source pin
        // still protects the object and therefore prevents terminal owner settlement.
        if (object.source_pins != 1 || object.destination_pinned || has_pending_replica(object)) {
            return false;
        }
        if (object.host_slot) {
            if (host_ == nullptr) { return false; }
            (void)host_->view(*object.host_slot);
        }
        return true;
    }

    [[nodiscard]] bool
    can_release_destination_after_fork_abort(StateImageHandle source, StateImageHandle destination,
                                             std::uint32_t released_checkpoint_references) const {
        if (!can_abort_fork(source, destination)) { return false; }
        const Object& object = require(destination);
        if (object.checkpoint_references != released_checkpoint_references ||
            object.source_pins != 0 || has_pending_replica(object)) {
            return false;
        }
        if (object.host_slot) {
            if (host_ == nullptr) { return false; }
            (void)host_->view(*object.host_slot);
        }
        return true;
    }

    [[nodiscard]] StateImageSelectors selectors(StateImageHandle source,
                                                StateImageHandle destination) const {
        const Object& source_object      = require(source);
        const Object& destination_object = require(destination);
        const bool inplace               = source == destination;
        if (!source_object.device_slot || !destination_object.device_slot ||
            (inplace && (source_object.role != StateImageRole::ActiveMutable ||
                         source_object.source_pins != 0 || source_object.destination_pinned)) ||
            (!inplace && (source_object.role != StateImageRole::CheckpointImmutable ||
                          source_object.source_pins == 0 ||
                          destination_object.role != StateImageRole::ActiveMutable ||
                          !destination_object.destination_pinned))) {
            throw std::logic_error("StateImage execution binding is invalid");
        }
        return {.source      = *source_object.device_slot,
                .destination = *destination_object.device_slot};
    }

    [[nodiscard]] std::optional<StateImageTransfer>
    reserve_device_to_host(StateImageHandle source) {
        Object& object = require(source);
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.device_slot || object.host_slot || has_pending_replica(object) ||
            object.source_pins == std::numeric_limits<std::uint32_t>::max()) {
            return std::nullopt;
        }
        const auto copy  = find_copy_ahead(source);
        const bool ahead = copy != ahead_.end();
        if (ahead && !host_->count_spare(*copy->slot)) { return std::nullopt; }
        const std::optional<qwen3_5::HostStateSlotHandle> target =
            ahead ? copy->slot : host_->allocate();
        if (!target) { return std::nullopt; }
        object.pending_host_copy = ahead && !copy->complete ? copy->ended : nullptr;
        if (ahead) {
            copy->slot.reset();
            forget_copy_ahead(source);
        }
        const std::uint64_t transfer = next_transfer();
        object.pending_host_slot     = *target;
        object.pending_host_copied   = ahead;
        object.transfer_id           = transfer;
        object.destination_pinned    = true;
        ++object.source_pins;
        return StateImageTransfer(*this, transfer, StateTransferDirection::DeviceToHost, source,
                                  source);
    }

    // A checkpoint copied ahead has its copy: `stream` waits for its end where that still runs.
    void enqueue_device_to_host(const StateImageTransfer& transfer, cudaStream_t stream) {
        validate_transfer(transfer);
        Object& object = require(transfer.source_);
        if (transfer.direction_ != StateTransferDirection::DeviceToHost || host_ == nullptr ||
            !object.device_slot || !object.pending_host_slot) {
            throw std::logic_error("StateImage Device-to-Host transfer is not enqueueable");
        }
        if (object.pending_host_copied) {
            if (object.pending_host_copy != nullptr) { object.pending_host_copy->wait(stream); }
            return;
        }
        device_->copy_to_host(*object.device_slot, host_->writable_view(*object.pending_host_slot),
                              stream, object.frontier);
    }

    [[nodiscard]] std::optional<StateImageTransfer>
    begin_device_to_host(StateImageHandle source, cudaStream_t stream) {
        std::optional<StateImageTransfer> transfer = reserve_device_to_host(source);
        if (!transfer) { return std::nullopt; }
        try {
            enqueue_device_to_host(*transfer, stream);
        } catch (...) {
            abort_transfer(std::move(*transfer));
            throw;
        }
        return transfer;
    }

    // `kv_pages`: of the sequence that goes on in the image, no fewer than the checkpoint's.
    [[nodiscard]] std::optional<StateImageTransfer>
    begin_host_to_device(StateImageHandle source, std::uint32_t kv_pages, cudaStream_t stream) {
        Object& object = require(source);
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.host_slot || object.device_slot || has_pending_replica(object) ||
            object.source_pins == std::numeric_limits<std::uint32_t>::max()) {
            return std::nullopt;
        }
        const std::optional<std::int32_t> target = take_device_slot(kv_pages);
        if (!target) { return std::nullopt; }
        const std::uint64_t transfer = next_transfer();
        object.pending_device_slot   = *target;
        object.transfer_id           = transfer;
        object.destination_pinned    = true;
        ++object.source_pins;
        try {
            device_->copy_from_host(host_->view(*object.host_slot), *target, stream,
                                    object.frontier);
        } catch (...) {
            --object.source_pins;
            object.destination_pinned = false;
            object.transfer_id        = 0;
            object.pending_device_slot.reset();
            return_device_slot(*target);
            throw;
        }
        return StateImageTransfer(*this, transfer, StateTransferDirection::HostToDevice, source,
                                  source);
    }

    [[nodiscard]] std::optional<StateImageTransfer> begin_host_fork(StateImageHandle source,
                                                                    StateImageHandle destination,
                                                                    std::uint32_t kv_pages,
                                                                    cudaStream_t stream) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (host_ == nullptr || source == destination ||
            source_object.role != StateImageRole::CheckpointImmutable || !source_object.host_slot ||
            source_object.source_pins == std::numeric_limits<std::uint32_t>::max() ||
            destination_object.role != StateImageRole::ReservedDestination ||
            destination_object.device_slot || destination_object.host_slot ||
            has_pending_replica(destination_object) || destination_object.source_pins != 0 ||
            destination_object.destination_pinned) {
            return std::nullopt;
        }
        const std::optional<std::int32_t> target = take_device_slot(kv_pages);
        if (!target) { return std::nullopt; }
        const std::uint64_t transfer           = next_transfer();
        destination_object.pending_device_slot = *target;
        destination_object.transfer_id         = transfer;
        destination_object.destination_pinned  = true;
        destination_object.role                = StateImageRole::ActiveMutable;
        destination_object.content_epoch       = source_object.content_epoch;
        ++source_object.source_pins;
        try {
            device_->copy_from_host(host_->view(*source_object.host_slot), *target, stream,
                                    source_object.frontier);
        } catch (...) {
            --source_object.source_pins;
            destination_object.pending_device_slot.reset();
            destination_object.transfer_id        = 0;
            destination_object.destination_pinned = false;
            destination_object.role               = StateImageRole::ReservedDestination;
            destination_object.content_epoch      = 0;
            return_device_slot(*target);
            throw;
        }
        return StateImageTransfer(*this, transfer, StateTransferDirection::HostToFork, source,
                                  destination);
    }

    // `checkpoint`, on Host alone, gets a Device image too: a copy of `restored`, the sequence's
    // image that was just filled from it and is not written yet. False where no image is free.
    [[nodiscard]] bool keep_restored(StateImageHandle checkpoint, StateImageHandle restored,
                                     cudaStream_t stream) {
        Object& object      = require(checkpoint);
        const Object& image = require(restored);
        if (object.role != StateImageRole::CheckpointImmutable || object.device_slot ||
            !object.host_slot || has_pending_replica(object) || !image.device_slot ||
            has_pending_replica(image)) {
            throw std::logic_error("StateImage is not one that was just restored from Host");
        }
        const std::optional<std::int32_t> slot = take_device_slot(pages_of_checkpoint(object));
        if (!slot) { return false; }
        try {
            device_->copy_checkpoint(*image.device_slot, *slot, stream, object.frontier);
        } catch (...) {
            return_device_slot(*slot);
            throw;
        }
        object.device_slot = *slot;
        return true;
    }

    // The same with the image of `oldest`, whose copy ahead has ended, where the Host tier is full:
    // the two checkpoints change places. The caller has seen that the ring pages are enough
    // (checkpoint_image).
    void trade_places(StateImageHandle checkpoint, StateImageHandle restored,
                      StateImageHandle oldest, cudaStream_t stream) {
        Object& object      = require(checkpoint);
        Object& leaving     = require(oldest);
        const Object& image = require(restored);
        const auto copy     = find_copy_ahead(oldest);
        if (object.role != StateImageRole::CheckpointImmutable || object.device_slot ||
            !object.host_slot || has_pending_replica(object) || object.source_pins != 0 ||
            !image.device_slot || has_pending_replica(image) || !can_leave_device(leaving) ||
            leaving.host_slot || copy == ahead_.end() || !copy->complete) {
            throw std::logic_error("StateImages cannot change places");
        }
        if (!device_->resize_rings(*leaving.device_slot,
                                   device_->ring_pages_for(pages_of_checkpoint(object)))) {
            throw std::logic_error("StateImages change places without the ring pages for it");
        }
        device_->copy_checkpoint(*image.device_slot, *leaving.device_slot, stream, object.frontier);
        if (!host_->release(*object.host_slot) || !host_->count_spare(*copy->slot)) {
            throw std::logic_error("StateImage Host slot is not free for the copy made ahead");
        }
        object.host_slot.reset();
        object.device_slot = leaving.device_slot;
        leaving.device_slot.reset();
        leaving.host_slot = copy->slot;
        copy->slot.reset();
        forget_copy_ahead(oldest);
    }

    // Whether `handle` was used longer ago than `other`.
    [[nodiscard]] bool used_before(StateImageHandle handle, StateImageHandle other) const {
        return require(handle).last_use < require(other).last_use;
    }

    void publish_transfer(StateImageTransfer&& transfer, bool keep_source_replica) {
        validate_transfer(transfer);
        Object& source      = require(transfer.source_);
        Object& destination = require(transfer.destination_);
        switch (transfer.direction_) {
        case StateTransferDirection::DeviceToHost:
            source.host_slot = source.pending_host_slot;
            source.pending_host_slot.reset();
            source.pending_host_copied = false;
            if (!keep_source_replica) {
                return_device_slot(*source.device_slot);
                source.device_slot.reset();
            }
            --source.source_pins;
            source.destination_pinned = false;
            source.transfer_id        = 0;
            break;
        case StateTransferDirection::HostToDevice:
            source.device_slot = source.pending_device_slot;
            source.pending_device_slot.reset();
            if (!keep_source_replica) {
                if (host_ == nullptr || !host_->release(*source.host_slot)) {
                    throw std::logic_error("StateImage Host replica release failed at publication");
                }
                source.host_slot.reset();
            }
            --source.source_pins;
            source.destination_pinned = false;
            source.transfer_id        = 0;
            break;
        case StateTransferDirection::HostToFork:
            destination.device_slot = destination.pending_device_slot;
            destination.pending_device_slot.reset();
            --source.source_pins;
            destination.destination_pinned = false;
            destination.transfer_id        = 0;
            break;
        }
        consume(transfer);
    }

    void abort_transfer(StateImageTransfer&& transfer) noexcept {
        if (!valid_transfer(transfer)) {
            consume(transfer);
            return;
        }
        Object& source      = objects_[transfer.source_.index_];
        Object& destination = objects_[transfer.destination_.index_];
        if (source.source_pins != 0) { --source.source_pins; }
        if (transfer.direction_ == StateTransferDirection::DeviceToHost) {
            if (host_ != nullptr && source.pending_host_slot) {
                (void)host_->release(*source.pending_host_slot);
            }
            source.pending_host_slot.reset();
            source.pending_host_copied = false;
            source.destination_pinned  = false;
            source.transfer_id         = 0;
        } else {
            if (destination.pending_device_slot) {
                return_device_slot(*destination.pending_device_slot);
            }
            destination.pending_device_slot.reset();
            destination.destination_pinned = false;
            destination.transfer_id        = 0;
            if (transfer.direction_ == StateTransferDirection::HostToFork) {
                destination.role          = StateImageRole::ReservedDestination;
                destination.content_epoch = 0;
            }
        }
        consume(transfer);
    }

    // The copies of the checkpoints that move next, made before somebody waits for them (the rule
    // is above). They lie in the spare slots of the Host pool, which nothing counts: until a
    // checkpoint moves it is on Device alone to every plan (residency), and its move takes a Host
    // slot like any other. reserve_device_to_host then gives it the slot the copy lies in. The copy
    // of an image that is written again or given up is forgotten.
    //
    // The checkpoint to copy now: the first of those whose images the next `requests` need that has
    // no Host replica and is not copied yet, where there is a place for its copy.
    [[nodiscard]] std::optional<StateImageHandle>
    next_copy_ahead(std::uint32_t requests = 1) const {
        if (host_ == nullptr || host_->spares() == 0) { return std::nullopt; }
        DeviceImages wanted = image_for(std::numeric_limits<std::uint32_t>::max());
        wanted.count *= requests;
        wanted.ring_pages *= requests;
        DeviceImages free = device_free();
        if (wanted.within(free)) { return std::nullopt; }
        for (const StateImageHandle image : device_checkpoints()) {
            if (wanted.within(free)) { break; }
            const DeviceImages held = device_images(image);
            free.count += held.count;
            free.ring_pages += held.ring_pages;
            if (objects_[image.index_].host_slot || has_copy_ahead(image)) { continue; }
            return host_->spare_free() || replaceable_copy(image) != ahead_.end()
                       ? std::optional(image)
                       : std::nullopt;
        }
        return std::nullopt;
    }

    // `image`: next_copy_ahead's. After all that wrote it, as the caller orders `stream`. `ended`:
    // the event the caller records behind the copy, for a move on another stream to wait for.
    void begin_copy_ahead(StateImageHandle image, cudaStream_t stream,
                          const CudaCompletionEvent* ended = nullptr) {
        const Object& object = require(image);
        if (!can_leave_device(object) || object.host_slot || has_copy_ahead(image)) {
            throw std::logic_error("StateImage is not to be copied ahead");
        }
        if (!host_->spare_free()) {
            const auto later = replaceable_copy(image);
            if (later != ahead_.end()) { forget_copy_ahead(later->image); }
        }
        const std::optional<qwen3_5::HostStateSlotHandle> slot = host_->allocate_spare();
        if (!slot) { throw std::logic_error("the Host pool's spare slots are taken"); }
        ahead_.push_back({.image = image, .slot = slot, .ended = ended});
        device_->copy_to_host(*object.device_slot, host_->writable_view(*slot), stream,
                              object.frontier);
    }

    // The copies ahead that run, of images that may have gone since.
    [[nodiscard]] std::uint32_t copying_ahead() const noexcept {
        return static_cast<std::uint32_t>(std::count_if(
            ahead_.begin(), ahead_.end(), [](const CopyAhead& copy) { return !copy.complete; }));
    }

    // The one of them that began first has ended.
    void end_copy_ahead() noexcept {
        const auto copy = std::find_if(ahead_.begin(), ahead_.end(),
                                       [](const CopyAhead& item) { return !item.complete; });
        if (copy == ahead_.end()) { return; }
        copy->complete = true;
        if (!copy->image.valid()) { drop_copy_ahead(copy); }
    }

    // Whether the checkpoint's copy is made or runs.
    [[nodiscard]] bool has_copy_ahead(StateImageHandle handle) const noexcept {
        return find_copy_ahead(handle) != ahead_.end();
    }

    // Whether it runs.
    [[nodiscard]] bool copy_ahead_runs(StateImageHandle handle) const noexcept {
        const auto copy = find_copy_ahead(handle);
        return copy != ahead_.end() && !copy->complete;
    }

    [[nodiscard]] bool release(StateImageHandle handle) noexcept {
        if (!can_release(handle)) { return false; }
        forget_copy_ahead(handle);
        Object& object = objects_[handle.index_];
        if (object.host_slot) {
            if (host_ == nullptr || !host_->release(*object.host_slot)) { return false; }
            object.host_slot.reset();
        }
        if (object.device_slot) {
            return_device_slot(*object.device_slot);
            object.device_slot.reset();
        }
        object.role          = StateImageRole::Free;
        object.content_epoch = 0;
        if (++object.generation == 0) { ++object.generation; }
        free_objects_[free_object_count_++] = handle.index_;
        return true;
    }

    // Debug poison (--debug-poison): every Device slot returned to the free list is filled
    // with value on stream, after all work already ordered there, and the fill completes before
    // the slot is reusable. An owner that reads a slot before resetting or copying into it then
    // reads poison, not the previous owner's state.
    void enable_debug_poison(unsigned char value, cudaStream_t stream) noexcept {
        poison_value_  = value;
        poison_stream_ = stream;
        poison_        = true;
    }

    [[nodiscard]] bool can_release(StateImageHandle handle) const noexcept {
        if (!valid(handle)) { return false; }
        const Object& object = objects_[handle.index_];
        return object.checkpoint_references == 0 && object.source_pins == 0 &&
               !object.destination_pinned && !has_pending_replica(object);
    }

    [[nodiscard]] bool
    can_release_after_checkpoint_references(StateImageHandle handle,
                                            std::uint32_t released_references) const {
        const Object& object = require(handle);
        if (released_references > object.checkpoint_references) { return false; }
        if (object.checkpoint_references != released_references) { return true; }
        if (object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            return false;
        }
        if (object.host_slot) {
            if (host_ == nullptr) { return false; }
            (void)host_->view(*object.host_slot);
        }
        return true;
    }

private:
    struct Object {
        std::uint32_t generation    = 1;
        std::uint64_t content_epoch = 0;
        std::optional<std::uint64_t> frontier; // a checkpoint's positions (freeze)
        std::optional<std::int32_t> device_slot;
        std::optional<qwen3_5::HostStateSlotHandle> host_slot;
        std::optional<std::int32_t> pending_device_slot;
        std::optional<qwen3_5::HostStateSlotHandle> pending_host_slot;
        std::uint64_t transfer_id           = 0;
        std::uint64_t last_use              = 0; // movable_checkpoints' order
        std::uint32_t checkpoint_references = 0;
        std::uint32_t source_pins           = 0;
        bool destination_pinned             = false;
        bool pending_host_copied            = false; // ahead: there is nothing to enqueue
        const CudaCompletionEvent* pending_host_copy = nullptr; // but to wait for, if it still runs
        bool took_rings                     = false; // a fork's: pages of its source (begin_fork)
        StateImageRole role                 = StateImageRole::Free;
    };

    // A copy made ahead (next_copy_ahead), in the order they began.
    struct CopyAhead {
        // None once the image is written again, goes or moves: the copy that runs only has to end.
        StateImageHandle image;
        // None once it is the image's Host replica.
        std::optional<qwen3_5::HostStateSlotHandle> slot;
        const CudaCompletionEvent* ended = nullptr;
        bool complete                    = false;
    };

    [[nodiscard]] std::vector<CopyAhead>::iterator
    find_copy_ahead(StateImageHandle handle) noexcept {
        return !handle.valid() ? ahead_.end()
                               : std::find_if(ahead_.begin(), ahead_.end(), [&](const auto& copy) {
                                     return copy.image == handle;
                                 });
    }

    [[nodiscard]] std::vector<CopyAhead>::const_iterator
    find_copy_ahead(StateImageHandle handle) const noexcept {
        return !handle.valid() ? ahead_.end()
                               : std::find_if(ahead_.begin(), ahead_.end(), [&](const auto& copy) {
                                     return copy.image == handle;
                                 });
    }

    // The copy that gives way for one of `image`: of the checkpoint used last, where that one moves
    // behind it.
    [[nodiscard]] std::vector<CopyAhead>::const_iterator
    replaceable_copy(StateImageHandle image) const noexcept {
        auto out = ahead_.end();
        for (auto copy = ahead_.begin(); copy != ahead_.end(); ++copy) {
            if (!copy->complete || !copy->image.valid()) { continue; }
            const std::uint64_t use = objects_[copy->image.index_].last_use;
            if (use > objects_[image.index_].last_use &&
                (out == ahead_.end() || use > objects_[out->image.index_].last_use)) {
                out = copy;
            }
        }
        return out;
    }

    void drop_copy_ahead(std::vector<CopyAhead>::iterator copy) noexcept {
        if (copy->slot) { (void)host_->release(*copy->slot); }
        ahead_.erase(copy);
    }

    // The copy of an image that is written again, goes, or takes the slot with it. One that still
    // runs keeps its slot until it has ended.
    void forget_copy_ahead(StateImageHandle handle) noexcept {
        const auto copy = find_copy_ahead(handle);
        if (copy == ahead_.end()) { return; }
        copy->image = {};
        if (copy->complete) { drop_copy_ahead(copy); }
    }

    [[nodiscard]] static bool has_pending_replica(const Object& object) noexcept {
        return object.pending_device_slot.has_value() || object.pending_host_slot.has_value() ||
               object.transfer_id != 0;
    }

    // A checkpoint on Device that nothing reads, writes or copies.
    [[nodiscard]] static bool can_leave_device(const Object& object) noexcept {
        return object.role == StateImageRole::CheckpointImmutable &&
               object.device_slot.has_value() && object.source_pins == 0 &&
               !object.destination_pinned && !has_pending_replica(object);
    }

    [[nodiscard]] static std::uint32_t paged_positions(std::uint64_t positions) noexcept {
        return paged_kv_pages(static_cast<std::uint32_t>(positions));
    }

    // `kv_pages`: with a Device image, whose rings are for as many pages of positions.
    [[nodiscard]] std::optional<StateImageHandle> allocate(StateImageRole role,
                                                           std::optional<std::uint32_t> kv_pages) {
        if (free_object_count_ == 0 || role == StateImageRole::Free) { return std::nullopt; }
        std::optional<std::int32_t> slot;
        if (kv_pages) {
            slot = take_device_slot(*kv_pages);
            if (!slot) { return std::nullopt; }
        }
        const std::uint32_t index = free_objects_[--free_object_count_];
        Object& object            = objects_[index];
        object                    = Object{.generation = object.generation, .role = role};
        object.device_slot        = slot;
        return StateImageHandle(this, index, object.generation);
    }

    // The pages of positions a checkpoint's rings are for; every page where it has no frontier.
    [[nodiscard]] static std::uint32_t pages_of_checkpoint(const Object& checkpoint) noexcept {
        return checkpoint.frontier ? paged_positions(*checkpoint.frontier)
                                   : std::numeric_limits<std::uint32_t>::max();
    }

    // A Device slot and the ring pages for `kv_pages` pages of positions, both or none.
    [[nodiscard]] std::optional<std::int32_t> take_device_slot(std::uint32_t kv_pages) {
        if (free_device_count_ == 0) { return std::nullopt; }
        const std::int32_t slot = free_device_slots_[free_device_count_ - 1U];
        if (!device_->resize_rings(slot, device_->ring_pages_for(kv_pages))) {
            return std::nullopt;
        }
        --free_device_count_;
        return slot;
    }

    void return_device_slot(std::int32_t slot) noexcept {
        device_->forget_folds(slot);
        if (poison_) {
            try {
                device_->fill_slot(slot, poison_value_, poison_stream_);
                // The next owner may write the slot from another stream (a host restore on the
                // transfer stream) that is not ordered after this fill, so the fill must be
                // complete before the slot becomes reusable.
                const cudaError_t synced = cudaStreamSynchronize(poison_stream_);
                if (synced != cudaSuccess) {
                    throw std::runtime_error(cudaGetErrorString(synced));
                }
            } catch (const std::exception& error) {
                std::fprintf(stderr, "--debug-poison: poisoning StateImage slot %d failed: %s\n",
                             slot, error.what());
                std::abort();
            }
        }
        device_->drop_rings(slot);
        free_device_slots_[free_device_count_++] = slot;
    }

    [[nodiscard]] std::uint64_t next_epoch() noexcept {
        if (++next_content_epoch_ == 0) { ++next_content_epoch_; }
        return next_content_epoch_;
    }

    [[nodiscard]] std::uint64_t next_transfer() noexcept {
        if (++next_transfer_id_ == 0) { ++next_transfer_id_; }
        return next_transfer_id_;
    }

    [[nodiscard]] Object& require(StateImageHandle handle) {
        if (!valid(handle)) { throw std::invalid_argument("StateImage handle is stale"); }
        return objects_[handle.index_];
    }

    [[nodiscard]] const Object& require(StateImageHandle handle) const {
        if (!valid(handle)) { throw std::invalid_argument("StateImage handle is stale"); }
        return objects_[handle.index_];
    }

    [[nodiscard]] bool valid_transfer(const StateImageTransfer& transfer) const noexcept {
        if (transfer.owner_ != this || transfer.id_ == 0 || !valid(transfer.source_) ||
            !valid(transfer.destination_)) {
            return false;
        }
        const Object& destination = objects_[transfer.destination_.index_];
        return destination.transfer_id == transfer.id_;
    }

    void validate_transfer(const StateImageTransfer& transfer) const {
        if (!valid_transfer(transfer)) {
            throw std::logic_error("StateImage transfer capability is stale");
        }
    }

    static void consume(StateImageTransfer& transfer) noexcept {
        transfer.owner_ = nullptr;
        transfer.id_    = 0;
    }

    qwen3_5::StateImageDevicePool* device_ = nullptr;
    qwen3_5::HostStatePool* host_          = nullptr;
    std::vector<Object> objects_;
    std::vector<std::uint32_t> free_objects_;
    std::vector<std::int32_t> free_device_slots_;
    std::uint32_t free_object_count_  = 0;
    std::uint32_t free_device_count_  = 0;
    std::uint64_t next_content_epoch_ = 0;
    std::uint64_t last_use_           = 0;
    std::uint64_t next_transfer_id_   = 0;
    std::vector<CopyAhead> ahead_;
    cudaStream_t poison_stream_       = nullptr;
    unsigned char poison_value_       = 0;
    bool poison_                      = false;
};

inline StateImageTransfer::~StateImageTransfer() {
    if (owner_ != nullptr) { owner_->abort_transfer(std::move(*this)); }
}

enum class StateReadOwnership : std::uint8_t {
    // The primary binding owns the direct StateImage lifetime.
    Primary,
    // The same active lineage retains the source through an optional checkpoint reference.
    LineageCheckpoint,
    // A retained private or shared owner outside this active lineage retains the source.
    ExternalOwner,
};

struct ActiveStateBinding {
    StateImageHandle read;
    StateImageHandle write;
    bool fork_pending                 = false;
    StateReadOwnership read_ownership = StateReadOwnership::Primary;

    // A non-primary read source is pinned only for the pending Fork. Its allocation belongs to a
    // surviving same-lineage checkpoint or external owner, never to the primary binding.
    [[nodiscard]] bool borrows_read() const noexcept {
        return read_ownership != StateReadOwnership::Primary;
    }

    // An external owner can be a retained private endpoint whose lifetime has no StateImage
    // checkpoint reference, so refcount zero alone does not authorize this sequence to release it.
    [[nodiscard]] bool read_has_external_owner() const noexcept {
        return read_ownership == StateReadOwnership::ExternalOwner;
    }
};

} // namespace ninferno::models::qwen3_5::detail
