#include "core/device.h"
#include "models/qwen3_5/program/storage/host_kv_store.h"
#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/program/storage/state_store.h"

#include "models/qwen3_5/state/state_image.h"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <iostream>
#include <new>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace q36   = ninferno::models::qwen3_5;
namespace store = ninferno::models::qwen3_5::detail;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

std::vector<std::int32_t> read_block_table(const ninferno::KVExecutionTablePool& tables,
                                           std::int32_t row, std::size_t count) {
    const ninferno::Tensor source = tables.matrix().slice(1, row, 1).view(
        {static_cast<std::int32_t>(tables.logical_page_capacity())});
    std::vector<std::int32_t> values(count);
    CUDA_CHECK(cudaMemcpy(values.data(), source.data, values.size() * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    return values;
}

void test_state_store(ninferno::DeviceContext& device) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 1,
                .conv_channels  = 8,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 4,
                .slot_count     = 4,
                .conv_dtype     = ninferno::DType::BF16,
            },
        .hidden = 8,
        .dflash_local =
            q36::DFlashLocalStateSpec{.layers = 1, .capacity = 8, .kv_heads = 2, .head_dim = 4},
    };
    ninferno::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 2);
    store::StateImageStore images(
        physical, &host, static_cast<std::uint32_t>(physical.slot_count()) + host.capacity());

    const auto source = images.reserve_reset(0, device.stream);
    expect(source.has_value(), "state source allocation");
    const std::int32_t original_slot = images.physical_slot(*source);
    images.freeze(*source);
    images.move_checkpoint_to_active(*source);
    expect(images.physical_slot(*source) == original_slot &&
               images.role(*source) == store::StateImageRole::ActiveMutable,
           "private Move preserves the logical image and physical slot");
    images.freeze(*source);
    const auto destination = images.reserve_destination(0);
    expect(destination.has_value(), "state destination reservation");
    const store::StateImageSelectors selectors = images.begin_fork(*source, *destination);
    expect(selectors.source >= 0 && selectors.destination >= 0 &&
               selectors.source != selectors.destination,
           "fork resolves distinct physical selectors");
    expect(images.can_release_source_after_fork_abort(*source, *destination, 0) &&
               images.can_release_destination_after_fork_abort(*source, *destination, 0),
           "fork release preflight accounts for its source and destination pins");
    const auto concurrent_destination = images.reserve_destination(0);
    expect(concurrent_destination.has_value(), "concurrent fork destination reservation");
    (void)images.begin_fork(*source, *concurrent_destination);
    expect(!images.can_release_source_after_fork_abort(*source, *destination, 0),
           "fork release preflight preserves independent source pins");
    images.abort_fork(*source, *concurrent_destination);
    expect(images.release(*concurrent_destination), "concurrent fork destination release");
    expect(images.can_release_source_after_fork_abort(*source, *destination, 0),
           "fork release preflight accepts the final source pin");
    expect(!images.release(*source) && !images.release(*destination),
           "fork pins both logical images");
    images.commit_fork(*source, *destination);
    expect(images.role(*source) == store::StateImageRole::CheckpointImmutable &&
               images.role(*destination) == store::StateImageRole::ActiveMutable,
           "fork commit preserves source and activates destination");
    images.retain_checkpoint_reference(*source);
    const std::uint64_t rewrite_epoch = images.content_epoch(*source);
    images.freeze(*destination);
    const std::uint64_t recycled_epoch = images.recycle_checkpoint_destination(*source);
    const auto rotated_selectors       = images.begin_fork(*destination, *source);
    expect(rotated_selectors.source != rotated_selectors.destination && images.occupied() == 2,
           "rewrite rotation remains within two StateImages");
    images.abort_fork(*destination, *source);
    images.restore_recycled_checkpoint(*source, recycled_epoch);
    images.thaw(*destination);
    expect(images.content_epoch(*source) == rewrite_epoch &&
               images.checkpoint_references(*source) == 1,
           "aborted rewrite rotation restores the prior checkpoint identity");

    images.freeze(*destination);
    (void)images.recycle_checkpoint_destination(*source);
    (void)images.begin_fork(*destination, *source);
    images.commit_fork(*destination, *source);
    images.retain_checkpoint_reference(*destination);
    images.release_checkpoint_reference(*destination);
    expect(images.release(*destination) && images.release(*source) && images.occupied() == 0,
           "rotated state image ownership closes after release");
    expect(!images.valid(*source), "released state generation becomes stale");

    const auto reused = images.reserve_reset(0, device.stream);
    expect(reused.has_value() && *reused != *source, "state descriptor reuse advances generation");
    expect(images.release(*reused), "reused state image releases");

    const auto host_source = images.reserve_reset(0, device.stream);
    expect(host_source.has_value(), "Host state source allocation");
    device.synchronize();
    images.freeze(*host_source);
    auto d2h = images.begin_device_to_host(*host_source, device.transfer_stream);
    expect(d2h.has_value() &&
               images.residency(*host_source) == store::StateReplicaResidency::DeviceOnly,
           "incomplete State D2H does not publish a Host replica");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*d2h), true);
    expect(images.residency(*host_source) == store::StateReplicaResidency::Both,
           "State D2H backup publishes stable Both residency");

    const auto moved_device = images.reserve_logical_destination();
    expect(moved_device.has_value(), "State replica split destination allocation");
    images.split_device_replica_identity(*host_source, *moved_device);
    expect(images.residency(*host_source) == store::StateReplicaResidency::HostOnly &&
               images.residency(*moved_device) == store::StateReplicaResidency::DeviceOnly,
           "State replica identity split keeps old Host content and moves Device ownership");

    const auto fork_one = images.reserve_logical_destination();
    const auto fork_two = images.reserve_logical_destination();
    expect(fork_one && fork_two, "concurrent Host State forks reserve logical destinations");
    auto h2d_one = images.begin_host_fork(*host_source, *fork_one, 0, device.transfer_stream);
    auto h2d_two = images.begin_host_fork(*host_source, *fork_two, 0, device.transfer_stream);
    expect(h2d_one && h2d_two && images.source_pins(*host_source) == 2,
           "immutable Host State source supports multiple fork pins");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*h2d_one), true);
    images.publish_transfer(std::move(*h2d_two), true);
    expect(images.source_pins(*host_source) == 0 &&
               images.residency(*fork_one) == store::StateReplicaResidency::DeviceOnly &&
               images.residency(*fork_two) == store::StateReplicaResidency::DeviceOnly,
           "Host State forks publish independent Device destinations");
    expect(images.release(*host_source) && images.release(*moved_device) &&
               images.release(*fork_one) && images.release(*fork_two) && host.occupied() == 0,
           "State Host/Device replica ownership closes without leaked slots");

    // A request that finds no free Device image takes the one of the checkpoint used longest ago.
    const auto first  = images.reserve_reset(0, device.stream);
    const auto second = images.reserve_reset(0, device.stream);
    const auto third  = images.reserve_reset(0, device.stream);
    const auto reader = images.reserve_destination(0);
    expect(first && second && third && reader && images.device_free().count == 0,
           "a full Device pool");
    device.synchronize();
    expect(images.movable_checkpoints().empty(), "a running sequence keeps its own image");
    for (const auto& state : {first, second, third}) { images.freeze(*state); }
    (void)images.begin_fork(*first, *reader);
    expect(images.movable_checkpoints() == std::vector{*second, *third},
           "a checkpoint an open fork reads stays on the Device");
    images.commit_fork(*first, *reader);
    images.use(*first); // a request resumed from it
    // The end of a chat turn: the session's checkpoint and a shared prefix in one image.
    images.retain_checkpoint_reference(*second);
    images.retain_checkpoint_reference(*second);
    expect(images.movable_checkpoints() == std::vector{*second, *third, *first},
           "the checkpoint used longest ago moves first, whoever references it");
    auto moved = images.begin_device_to_host(*second, device.transfer_stream);
    expect(moved.has_value() && images.movable_checkpoints() == std::vector{*third, *first} &&
               !images.drop_device_replica(*second),
           "a checkpoint being copied keeps its Device image");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*moved), false);
    expect(images.residency(*second) == store::StateReplicaResidency::HostOnly &&
               images.checkpoint_references(*second) == 2 && images.device_free().count == 1,
           "a moved checkpoint lives on Host for all its owners and its Device image is free");
    images.release_checkpoint_reference(*second);
    images.release_checkpoint_reference(*second);
    expect(images.release(*first) && images.release(*second) && images.release(*third) &&
               images.release(*reader) && images.device_occupied().count == 0 &&
               host.occupied() == 0,
           "a moved checkpoint closes without leaked slots");
}

// Every byte of the image's Device replica, read back.
bool holds(const q36::StateImageDevicePool& pool, std::int32_t slot, unsigned char value) {
    for (const ninferno::Tensor& part :
         {pool.linear().conv_slot(0, slot), pool.linear().recurrent_slot(0, slot),
          pool.continuation_hidden_slot(slot)}) {
        std::vector<unsigned char> bytes(part.bytes());
        CUDA_CHECK(cudaMemcpy(bytes.data(), part.data, bytes.size(), cudaMemcpyDeviceToHost));
        if (std::any_of(bytes.begin(), bytes.end(), [&](unsigned char b) { return b != value; })) {
            return false;
        }
    }
    return true;
}

// The checkpoint that moves next is copied to Host ahead: no plan sees the copy, the move takes it
// and copies nothing, and the copy of an image that has changed is never used.
// A state that still owes a round's fold is neither copied nor frozen; settled, zeroed, or with
// another slot's fold in its place, it is copied. A slot given back owes nothing to its next owner.
void test_left_folds(ninferno::DeviceContext& device) {
    constexpr std::int32_t kChannels = 3 * 128;
    const q36::StateImageSpec spec{.linear = {.layers          = 2,
                                              .conv_channels   = kChannels,
                                              .conv_width      = 3,
                                              .value_heads     = 1,
                                              .value_head_dim  = 128,
                                              .key_head_dim    = 128,
                                              .slot_count      = 3,
                                              .conv_dtype      = ninferno::DType::BF16,
                                              .recurrent_dtype = ninferno::DType::FP16},
                                   .hidden = 8};
    ninferno::GdnReplayRecordSpec columns{.layers          = 2,
                                          .record_capacity = 1,
                                          .width           = 2,
                                          .conv_channels   = kChannels,
                                          .qk_heads        = 1,
                                          .value_heads     = 1,
                                          .key_dim         = 128,
                                          .value_dim       = 128};
    ninferno::LayoutBuilder builder;
    const auto layout   = q36::plan_state_image_device_pool(builder, spec);
    const auto recorded = ninferno::plan_gdn_replay_records(builder, columns);
    const auto owed     = ninferno::plan_gdn_owed_records(builder, columns, 3);
    ninferno::DeviceArena arena(builder.finish(256));
    const ninferno::DeviceSpan backing{arena.base(), arena.capacity()};
    CUDA_CHECK(cudaMemset(backing.data, 0, backing.bytes));
    q36::StateImageDevicePool pool(backing, layout);
    pool.leave_folds(backing, owed, device.stream);
    const ninferno::GdnReplayRecords records(backing, recorded);
    const auto owe = [&](std::int32_t slot) {
        const ninferno::ops::GdnReplayFoldRow row{slot, slot, 1};
        const std::int32_t place = 0;
        pool.owed_folds()->owe(records, {&row, 1}, {&place, 1}, device.stream);
    };
    const auto copies = [&](std::int32_t slot) {
        try {
            pool.copy_slot(slot, (slot + 1) % 3, device.stream);
            return true;
        } catch (const std::logic_error&) { return false; }
    };
    expect(copies(0), "a whole state is copied");
    owe(0);
    expect(!copies(0), "a state that owes a fold is copied");
    pool.settle_folds(0, device.stream);
    expect(copies(0), "a settled state is not copied");
    owe(0);
    pool.zero_slot(0, device.stream);
    expect(copies(0), "a zeroed state owes what it owed");
    owe(0);
    owe(1);
    expect(!copies(1) && copies(0), "two slots owe from one place");
    pool.settle_folds(1, device.stream);

    store::StateImageStore images(pool, nullptr, 3);
    const auto active       = images.reserve_reset(0, device.stream);
    const std::int32_t slot = images.physical_slot(*active);
    owe(slot);
    bool frozen = true;
    try {
        images.freeze(*active);
    } catch (const std::logic_error&) { frozen = false; }
    expect(!frozen, "a state that owes a fold becomes a checkpoint");
    expect(images.release(*active) && !pool.owed_folds()->owes(slot),
           "a slot given back owes what its sequence did");
    device.synchronize();
}

void test_copy_ahead(ninferno::DeviceContext& device) {
    const q36::StateImageSpec spec{
        .linear = {.layers         = 1,
                   .conv_channels  = 8,
                   .conv_width     = 3,
                   .value_heads    = 2,
                   .value_head_dim = 4,
                   .key_head_dim   = 4,
                   .slot_count     = 2,
                   .conv_dtype     = ninferno::DType::BF16},
        .hidden = 8,
    };
    ninferno::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 1, std::nullopt, /*spares=*/1);
    store::StateImageStore images(physical, &host, 3);
    const cudaStream_t copies = device.transfer_stream;
    const auto fill           = [&](store::StateImageHandle image, unsigned char value) {
        physical.fill_slot(images.physical_slot(image), value, device.stream);
        device.synchronize();
    };
    const auto checkpoint = [&](unsigned char value) {
        const auto image = images.reserve_reset(0, device.stream);
        if (!image) { throw std::runtime_error("no StateImage left for the test"); }
        fill(*image, value);
        images.freeze(*image);
        return *image;
    };
    const auto copy_ahead = [&](store::StateImageHandle image) {
        images.begin_copy_ahead(image, copies);
        CUDA_CHECK(cudaStreamSynchronize(copies));
        images.end_copy_ahead();
    };
    const auto move_to_host = [&](store::StateImageHandle image) {
        auto transfer = images.begin_device_to_host(image, copies);
        if (!transfer) { return false; }
        CUDA_CHECK(cudaStreamSynchronize(copies));
        images.publish_transfer(std::move(*transfer), false);
        return true;
    };
    // Whether the image on Host is `value`: read back through the free Device image.
    const auto on_host = [&](store::StateImageHandle image, unsigned char value) {
        auto transfer = images.begin_host_to_device(image, 0, copies);
        if (!transfer) { return false; }
        CUDA_CHECK(cudaStreamSynchronize(copies));
        images.publish_transfer(std::move(*transfer), true);
        return holds(physical, images.physical_slot(image), value) &&
               images.drop_device_replica(image);
    };

    const auto a = checkpoint(0x11);
    expect(!images.next_copy_ahead(), "nothing to copy while a Device image is free");
    const auto b = checkpoint(0x22);
    expect(images.next_copy_ahead() == a, "the checkpoint used longest ago is copied first");
    images.begin_copy_ahead(a, copies);
    expect(images.copying_ahead() && !images.next_copy_ahead(), "one copy at a time");
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.end_copy_ahead();
    expect(images.has_copy_ahead(a) && !images.next_copy_ahead(), "a copy is made once");
    expect(images.residency(a) == store::StateReplicaResidency::DeviceOnly &&
               host.occupied() == 0 && images.movable_checkpoints() == std::vector{a, b},
           "a checkpoint with a copy is on Device alone to every plan");
    // What is written here now would be on Host if the move copied the image again.
    fill(a, 0x99);
    expect(move_to_host(a) && host.occupied() == 1 && images.device_free().count == 1,
           "the move takes a Host slot and frees the Device image");
    expect(on_host(a, 0x11), "the move takes the copy that was made ahead");

    // The Host tier is full: the next copy still has its place, its move waits for a slot.
    const auto c = checkpoint(0x33);
    expect(images.next_copy_ahead() == b, "the next in turn");
    copy_ahead(b);
    expect(!move_to_host(b) && images.has_copy_ahead(b),
           "a full Host tier refuses the move, and the copy stays");
    expect(images.release(a) && move_to_host(b) && on_host(b, 0x22),
           "with a slot free the move takes it");

    // A request goes on from the checkpoint before it moves, and writes its image.
    const auto d = checkpoint(0x44);
    expect(images.next_copy_ahead() == c, "the next in turn again");
    copy_ahead(c);
    images.move_checkpoint_to_active(c);
    expect(!images.has_copy_ahead(c), "an image that is written has no copy");
    fill(c, 0x55);
    images.freeze(c);
    expect(images.release(b) && images.next_copy_ahead() == d, "it was used last now");

    // Its turn passes before its copy is taken, and it is given up while a copy runs: the slot of
    // that copy is free once it has ended, not before.
    copy_ahead(d);
    images.use(d);
    expect(images.next_copy_ahead() == c, "another is next: the copy made is of no use");
    images.begin_copy_ahead(c, copies);
    expect(!images.has_copy_ahead(d) && images.release(c) && images.copying_ahead(),
           "a copy outlives its image");
    const auto e = checkpoint(0x66);
    expect(!images.next_copy_ahead(), "and holds the slot until it has ended");
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.end_copy_ahead();
    expect(!images.copying_ahead() && images.next_copy_ahead() == d, "then the next has it");

    // A move that comes while the copy runs waits for that one.
    images.begin_copy_ahead(d, copies);
    auto transfer = images.begin_device_to_host(d, copies);
    expect(transfer.has_value() && images.copying_ahead() && host.occupied() == 1,
           "a move takes a copy that still runs");
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.publish_transfer(std::move(*transfer), false);
    images.end_copy_ahead();
    expect(host.occupied() == 1 && on_host(d, 0x44), "whose end leaves the slot to the image");

    // The other two ways an image is written again: a capture takes a checkpoint's image for the
    // one that replaces it, and a capture that is given up hands its image back to the sequence.
    const auto f = checkpoint(0x77);
    expect(images.release(d) && images.next_copy_ahead() == e, "the last in turn");
    copy_ahead(e);
    images.retain_checkpoint_reference(e);
    const std::uint64_t epoch = images.recycle_checkpoint_destination(e);
    expect(!images.has_copy_ahead(e), "an image that is recycled has no copy");
    images.restore_recycled_checkpoint(e, epoch);
    images.release_checkpoint_reference(e);
    expect(images.next_copy_ahead() == e, "nor has it one when it is back");
    copy_ahead(e);
    images.thaw(e);
    expect(!images.has_copy_ahead(e), "an image that is thawed has no copy");
    images.freeze(e);
    expect(images.release(e) && images.release(f) && host.occupied() == 0 &&
               images.device_occupied().count == 0 && images.occupied() == 0,
           "no slot is lost");
}

// The checkpoints that several requests will push out are copied one behind another, each into a
// spare slot of its own.
void test_copies_ahead(ninferno::DeviceContext& device) {
    const q36::StateImageSpec spec{
        .linear = {.layers         = 1,
                   .conv_channels  = 8,
                   .conv_width     = 3,
                   .value_heads    = 2,
                   .value_head_dim = 4,
                   .key_head_dim   = 4,
                   .slot_count     = 3,
                   .conv_dtype     = ninferno::DType::BF16},
        .hidden = 8,
    };
    ninferno::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 2, std::nullopt, /*spares=*/2);
    store::StateImageStore images(physical, &host, 5);
    const cudaStream_t copies = device.transfer_stream;
    const auto checkpoint     = [&](unsigned char value) {
        const auto image = images.reserve_reset(0, device.stream);
        if (!image) { throw std::runtime_error("no StateImage left for the test"); }
        physical.fill_slot(images.physical_slot(*image), value, device.stream);
        device.synchronize();
        images.freeze(*image);
        return *image;
    };
    const auto a = checkpoint(0x11), b = checkpoint(0x22);
    expect(!images.next_copy_ahead(1) && images.next_copy_ahead(2) == a,
           "a copy is made where the requests together lack an image");
    const auto c = checkpoint(0x33);
    images.begin_copy_ahead(a, copies);
    expect(!images.next_copy_ahead(1) && images.next_copy_ahead(2) == b,
           "a second request needs the next checkpoint's image");
    images.begin_copy_ahead(b, copies);
    expect(images.copying_ahead() == 2 && !images.next_copy_ahead(3),
           "no more copies than spare slots");
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.end_copy_ahead();
    expect(images.copying_ahead() == 1 && !images.copy_ahead_runs(a) && images.copy_ahead_runs(b),
           "the copies end in the order they began");
    images.end_copy_ahead();

    // The first is used again: its copy gives way to one of a checkpoint that goes before it.
    images.use(a);
    expect(images.next_copy_ahead(2) == c, "the order changed");
    images.begin_copy_ahead(c, copies);
    expect(!images.has_copy_ahead(a) && images.has_copy_ahead(b) && !images.next_copy_ahead(3),
           "and the copy of the one used last went");
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.end_copy_ahead();

    // Both move at one boundary, and nothing has to be copied for it.
    for (const auto& [image, value] : {std::pair{b, 0x22}, std::pair{c, 0x33}}) {
        physical.fill_slot(images.physical_slot(image), 0x99, device.stream);
        device.synchronize();
        auto transfer = images.begin_device_to_host(image, copies);
        if (!transfer) { throw std::runtime_error("a copied checkpoint does not move"); }
        images.publish_transfer(std::move(*transfer), false);
        auto back = images.begin_host_to_device(image, 0, copies);
        if (!back) { throw std::runtime_error("a moved checkpoint does not come back"); }
        CUDA_CHECK(cudaStreamSynchronize(copies));
        images.publish_transfer(std::move(*back), true);
        expect(holds(physical, images.physical_slot(image), static_cast<unsigned char>(value)) &&
                   images.drop_device_replica(image),
               "each move takes its own copy");
    }
    expect(host.occupied() == 2 && images.device_free().count == 2, "both are on Host alone");
    expect(images.release(b) && images.release(c), "both are given up");

    // A copy on a stream of its own, held back there: the move on the other stream waits for it.
    const ninferno::CudaStream own(device);
    ninferno::CudaCompletionEvent ended(device);
    std::atomic<bool> go{false};
    CUDA_CHECK(cudaLaunchHostFunc(
        own.get(),
        [](void* held) {
            while (!static_cast<std::atomic<bool>*>(held)->load()) { std::this_thread::yield(); }
        },
        &go));
    images.begin_copy_ahead(a, own.get(), &ended);
    ended.record(own.get());
    auto transfer = images.begin_device_to_host(a, copies);
    if (!transfer) { throw std::runtime_error("a checkpoint whose copy runs does not move"); }
    const bool waits = cudaStreamQuery(copies) == cudaErrorNotReady;
    go               = true;
    CUDA_CHECK(cudaStreamSynchronize(copies));
    expect(waits && ended.ready(), "the move ends with the copy it waited for");
    images.end_copy_ahead();
    images.publish_transfer(std::move(*transfer), false);
    expect(images.residency(a) == store::StateReplicaResidency::HostOnly && images.release(a) &&
               host.occupied() == 0 && images.occupied() == 0,
           "no slot is lost");
}

// A checkpoint on Host alone from which a sequence was just restored gets a Device image back: a
// free one, or with a full Host tier the one of a checkpoint that was copied ahead.
void test_keep_restored(ninferno::DeviceContext& device) {
    const q36::StateImageSpec spec{
        .linear = {.layers         = 1,
                   .conv_channels  = 8,
                   .conv_width     = 3,
                   .value_heads    = 2,
                   .value_head_dim = 4,
                   .key_head_dim   = 4,
                   .slot_count     = 2,
                   .conv_dtype     = ninferno::DType::BF16},
        .hidden = 8,
    };
    ninferno::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 1, std::nullopt, /*spares=*/1);
    store::StateImageStore images(physical, &host, 4);
    const cudaStream_t copies = device.transfer_stream;
    const auto checkpoint     = [&](unsigned char value) {
        const auto image = images.reserve_reset(0, device.stream);
        if (!image) { throw std::runtime_error("no StateImage left for the test"); }
        physical.fill_slot(images.physical_slot(*image), value, device.stream);
        device.synchronize();
        images.freeze(*image);
        return *image;
    };
    const auto restore = [&](store::StateImageHandle from) {
        const auto image = images.reserve_logical_destination();
        if (!image) { throw std::runtime_error("no StateImage left for the test"); }
        auto transfer = images.begin_host_fork(from, *image, 0, copies);
        if (!transfer) { throw std::runtime_error("a checkpoint on Host is not restored"); }
        CUDA_CHECK(cudaStreamSynchronize(copies));
        images.publish_transfer(std::move(*transfer), true);
        return *image;
    };
    const auto shared = checkpoint(0x11);
    auto move         = images.begin_device_to_host(shared, copies);
    if (!move) { throw std::runtime_error("a checkpoint does not move to Host"); }
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.publish_transfer(std::move(*move), false);

    const auto first = restore(shared);
    expect(images.residency(shared) == store::StateReplicaResidency::HostOnly &&
               images.keep_restored(shared, first, device.stream),
           "a free image takes the checkpoint in");
    device.synchronize();
    expect(images.residency(shared) == store::StateReplicaResidency::Both &&
               holds(physical, images.physical_slot(shared), 0x11),
           "it is on Device and on Host");
    expect(images.drop_device_replica(shared) && images.release(first),
           "and its image goes again without a copy");

    const auto oldest = checkpoint(0x22);
    images.use(shared);
    const auto second = restore(shared);
    expect(!images.keep_restored(shared, second, device.stream), "no image is free");
    expect(images.used_before(oldest, shared) && images.next_copy_ahead() == oldest,
           "the oldest is copied ahead");
    images.begin_copy_ahead(oldest, copies);
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.end_copy_ahead();
    expect(!images.begin_device_to_host(oldest, copies), "the Host tier is full");
    images.trade_places(shared, second, oldest, device.stream);
    device.synchronize();
    expect(images.residency(shared) == store::StateReplicaResidency::DeviceOnly &&
               images.residency(oldest) == store::StateReplicaResidency::HostOnly &&
               host.occupied() == 1 && holds(physical, images.physical_slot(shared), 0x11),
           "the two change places");
    expect(images.release(second), "the sequence ends");
    auto back = images.begin_host_to_device(oldest, 0, copies);
    if (!back) { throw std::runtime_error("the other does not come back"); }
    CUDA_CHECK(cudaStreamSynchronize(copies));
    images.publish_transfer(std::move(*back), false);
    expect(holds(physical, images.physical_slot(oldest), 0x22),
           "nor is the other one's state lost");
    expect(images.release(shared) && images.release(oldest) && host.occupied() == 0 &&
               images.device_occupied().count == 0 && images.occupied() == 0,
           "no slot is lost");
}

// Images that share a pool of ring pages: whatever takes, copies or gives an image takes and gives
// its pages with it, and at the end none is missing.
void test_shared_rings(ninferno::DeviceContext& device) {
    constexpr std::uint32_t kWhole = 4, kPool = 6;
    const q36::StateImageSpec spec{
        .linear = {.layers = 0, .slot_count = 3},
        .hidden = 8,
        .rings  = {{.layers       = 2,
                    .capacity     = kWhole * 64,
                    .kv_heads     = 2,
                    .head_dim     = 8,
                    .window       = 190,
                    .table_blocks = 32,
                    .pool_pages   = kPool}},
    };
    ninferno::LayoutBuilder builder;
    const q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool physical({arena.base(), arena.capacity()}, layout);
    physical.write_tables_on(device.stream);
    q36::HostStatePool host(layout.host, 1);
    store::StateImageStore images(physical, &host, 4);
    using Images     = store::DeviceImages;
    const auto freed = [&] { return images.device_free(); };
    const auto pages = [&](store::StateImageHandle image) {
        return images.device_images(image).ring_pages;
    };
    expect(images.shares_rings() && images.device_capacity() == Images{3, kPool} &&
               images.image_for(2) == Images{1, 2} && images.image_for(90) == Images{1, kWhole},
           "an image has the pages of its positions, a whole ring at most");

    // A sequence grows, and is refused what the pool has not, which changes nothing.
    const auto first  = images.reserve_reset(2, device.stream);
    const auto second = images.reserve_reset(3, device.stream);
    expect(first && second && freed() == Images{1, 1}, "two sequences and their pages");
    expect(!images.reserve_destination(2) && freed() == Images{1, 1},
           "a free slot without the pages is no image");
    expect(!images.resize_rings(*first, 4) && pages(*first) == 2 &&
               images.resize_rings(*first, 3) && pages(*first) == 3 && freed() == Images{1, 0},
           "a ring grows by what the pool has");
    expect(images.release(*second) && freed() == Images{2, 3} && images.resize_rings(*first, 90) &&
               pages(*first) == kWhole && freed() == Images{2, 2},
           "to a whole ring once another has gone");

    // A capture at position 100, two pages: the checkpoint keeps them, the sequence goes on with as
    // many as it had. Given up, everything is back.
    images.freeze(*first);
    const auto destination = images.reserve_destination(2);
    expect(destination && freed() == Images{1, 0}, "a capture takes the checkpoint's pages");
    (void)images.begin_fork(*first, *destination);
    expect(pages(*first) == 2 && pages(*destination) == kWhole && freed() == Images{1, 0},
           "the sequence takes its later pages along");
    images.abort_fork(*first, *destination);
    expect(pages(*first) == kWhole && pages(*destination) == 2, "a fork given up hands them back");
    (void)images.begin_fork(*first, *destination);
    images.commit_fork(*first, *destination);
    expect(images.movable_checkpoints() == std::vector{*first} && pages(*first) == 2,
           "the checkpoint can move with its two pages");

    // It moves to Host for a lease that is short of pages, and a request resumes from it there.
    device.synchronize();
    auto moved = images.begin_device_to_host(*first, device.transfer_stream);
    expect(moved.has_value(), "a checkpoint of a shared pool moves");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*moved), false);
    expect(freed() == Images{2, 2} && images.device_images(*first) == Images{},
           "its image and its pages are free");
    expect(!images.begin_host_to_device(*first, 3, device.transfer_stream) &&
               freed() == Images{2, 2},
           "a restore without the pages takes nothing");
    auto restored = images.begin_host_to_device(*first, 2, device.transfer_stream);
    expect(restored.has_value() && freed() == Images{1, 0}, "a restore takes the request's pages");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*restored), false);
    expect(pages(*first) == 2, "and keeps them");

    // An answer's end: the endpoint gives back what its positions do not reach.
    images.freeze(*destination, 150);
    images.trim_rings(*destination);
    expect(pages(*destination) == 3 && freed() == Images{1, 1}, "an endpoint keeps its positions'");
    expect(images.release(*first) && images.release(*destination) &&
               images.device_occupied() == Images{} && physical.ring_pool_held() == 0 &&
               host.occupied() == 0,
           "no image and no page is missing");

    // A request of a whole ring goes on from a checkpoint of two pages that is on Host alone. The
    // checkpoint comes back with its own two.
    const auto frozen = [&](std::uint32_t kv_pages, std::uint64_t frontier) {
        const auto image = images.reserve_reset(kv_pages, device.stream);
        if (!image) { throw std::runtime_error("no StateImage left for the test"); }
        device.synchronize();
        images.freeze(*image, frontier);
        return *image;
    };
    const auto shared = frozen(2, 100);
    auto leaves       = images.begin_device_to_host(shared, device.transfer_stream);
    if (!leaves) { throw std::runtime_error("a checkpoint does not move to Host"); }
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*leaves), false);
    const auto request = images.reserve_logical_destination();
    if (!request) { throw std::runtime_error("no StateImage left for the test"); }
    auto fork = images.begin_host_fork(shared, *request, kWhole, device.transfer_stream);
    if (!fork) { throw std::runtime_error("a checkpoint on Host is not restored"); }
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    images.publish_transfer(std::move(*fork), true);
    expect(images.checkpoint_image(shared) == Images{1, 2} && freed() == Images{2, 2},
           "the request has a whole ring, the checkpoint needs two pages");
    const auto other = frozen(1, 20);
    expect(freed() == Images{1, 1} && !images.keep_restored(shared, *request, device.stream) &&
               freed() == Images{1, 1},
           "a free image without the pages keeps nothing");
    expect(images.release(other) && images.keep_restored(shared, *request, device.stream) &&
               pages(shared) == 2 && pages(*request) == kWhole && freed() == Images{1, 0},
           "with them it does");
    device.synchronize();
    expect(images.release(*request) && images.release(shared) &&
               images.device_occupied() == Images{} && physical.ring_pool_held() == 0 &&
               host.occupied() == 0,
           "and again none is missing");
}

// Two conversations hold the pages of one Host extent. What only one of them held goes when it
// goes, and nothing else: not a page the other still holds, nor one that a copy reads until that
// copy is over.
void test_unreferenced_host_pages(ninferno::DeviceContext& device) {
    ninferno::LayoutBuilder builder;
    const ninferno::DeviceKVPagePoolSpec spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninferno::kPagedKVPageSize),
                .device_plane_order = ninferno::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninferno::DType::BF16, .leading_extent = 8, .head_extent = 2}},
            },
    };
    const auto page_layout = ninferno::plan_device_kv_page_pool(builder, spec);
    const auto table_layout =
        ninferno::plan_kv_execution_tables(builder, {.logical_page_capacity = 4, .table_rows = 2});
    ninferno::DeviceArena arena(builder.finish(256));
    const ninferno::DeviceSpan backing{arena.base(), arena.capacity()};
    ninferno::DeviceKVPagePool physical(backing, page_layout);
    ninferno::KVExecutionTablePool tables(backing, table_layout, physical);
    const std::array host_layouts{ninferno::plan_host_kv_page_layout(physical.geometry())};
    const std::size_t stride = host_layouts[0].page_stride;
    ninferno::HostKVArena host_arena(stride * 8, host_layouts);
    store::LogicalKVPageStore pages(physical, physical.capacity_pages() + 8U);
    store::HostKVExtentStore extents(host_arena, 8);
    store::KVAddressSpaceStore addresses(pages, tables, 4, 4);

    const auto one = addresses.create_active(3, 0, device.stream);
    addresses.ensure_mapped_to_tokens(*one, 192, device.stream);
    addresses.commit_frontier(*one, 192);
    addresses.deactivate(*one);
    const std::array held{addresses.logical_page(*one, 0), addresses.logical_page(*one, 1),
                          addresses.logical_page(*one, 2)};
    auto backup = extents.prepare(pages, held);
    physical.copy_to_host(extents.device_sources(*backup), extents.writable_view(*backup),
                          device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    (void)extents.publish(std::move(*backup));
    const auto other = addresses.create_inactive();
    addresses.commit_prefix_fork(addresses.prepare_prefix_fork(*one, *other, 128, 3, 0),
                                 device.stream);
    addresses.deactivate(*other);
    expect(extents.release_unreferenced() == 0 && host_arena.occupied_bytes() == 3 * stride,
           "every page is somebody's");
    expect(addresses.release(*one) && extents.release_unreferenced() == stride &&
               extents.release_unreferenced() == 0 && host_arena.occupied_bytes() == 2 * stride &&
               pages.host_resident(held[0]) && pages.host_resident(held[1]) &&
               !pages.valid(held[2]),
           "the page of one conversation goes with it, those of both stay");
    expect(addresses.release(*other), "the other conversation goes");
    pages.pin_source(held[0]);
    expect(extents.release_unreferenced() == stride && pages.host_resident(held[0]) &&
               !pages.valid(held[1]),
           "a page that is being read stays");
    pages.unpin_source(held[0]);
    expect(extents.release_unreferenced() == stride && host_arena.occupied_bytes() == 0 &&
               pages.occupied() == 0 && extents.occupied() == 0,
           "and goes once it is read");
}

void test_kv_store(ninferno::DeviceContext& device) {
    ninferno::LayoutBuilder builder;
    ninferno::DeviceKVPagePoolSpec page_spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninferno::kPagedKVPageSize),
                .device_plane_order = ninferno::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninferno::DType::BF16, .leading_extent = 8, .head_extent = 2}},
            },
    };
    const ninferno::DeviceKVPagePoolLayout page_layout =
        ninferno::plan_device_kv_page_pool(builder, page_spec);
    const ninferno::KVExecutionTableLayout table_layout =
        ninferno::plan_kv_execution_tables(builder, {.logical_page_capacity = 4, .table_rows = 2});
    ninferno::DeviceArena arena(builder.finish(256));
    const ninferno::DeviceSpan backing{arena.base(), arena.capacity()};
    ninferno::DeviceKVPagePool physical_pages(backing, page_layout);
    ninferno::KVExecutionTablePool physical_tables(backing, table_layout, physical_pages);
    const ninferno::HostKVPageLayout host_layout =
        ninferno::plan_host_kv_page_layout(physical_pages.geometry());
    const std::array host_layouts{host_layout};
    ninferno::HostKVArena host_arena(host_layout.page_stride * 8, host_layouts);
    store::LogicalKVPageStore pages(physical_pages, physical_pages.capacity_pages() + 8U);
    store::HostKVExtentStore extents(host_arena, 8);
    store::KVAddressSpaceStore addresses(pages, physical_tables, 4, 4);

    const auto address = addresses.create_active(3, 0, device.stream);
    expect(address.has_value(), "active KV address allocation");
    addresses.ensure_mapped_to_tokens(*address, 65, device.stream);
    device.synchronize();
    expect(addresses.mapped_pages(*address) == 2 && addresses.committed_frontier(*address) == 0,
           "physical KV append does not publish canonical coverage before commit");
    expect(read_block_table(physical_tables, 0, 2) == std::vector<std::int32_t>({0, 1}),
           "batched KV materialization publishes the exact execution mapping");
    addresses.commit_frontier(*address, 65);
    expect(addresses.mapped_pages(*address) == 2 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 65 && addresses.bound_row(*address) == 0,
           "KV address tracks mapped pages, entitlement, frontier, and execution row");
    expect(pages.active_address_references(addresses.logical_page(*address, 0)) == 1 &&
               pages.active_address_references(addresses.logical_page(*address, 1)) == 1,
           "active KV membership is counted on each logical page");
    addresses.ensure_mapped_to_tokens(*address, 129, device.stream);
    device.synchronize();
    expect(read_block_table(physical_tables, 0, 3) == std::vector<std::int32_t>({0, 1, 2}),
           "incremental KV materialization preserves the existing mapping prefix");
    addresses.destructive_truncate(*address, 65);
    expect(addresses.mapped_pages(*address) == 2 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 65,
           "same-frontier trim releases uncommitted materialized suffix pages");
    addresses.set_checkpoint_requirement(*address, 65);
    expect(pages.occupied() == 2 && addresses.mapped_pages(*address) == 2,
           "endpoint and rewrite requirements share one ordered page mapping");
    const std::uint64_t old_epoch = addresses.content_epoch(*address, 0);

    addresses.deactivate(*address);
    expect(addresses.bound_row(*address) == -1 && addresses.entitlement(*address) == 2,
           "catalogued KV address owns no execution row or growth reservation");

    const std::array logical_pages{addresses.logical_page(*address, 0),
                                   addresses.logical_page(*address, 1)};
    expect(pages.active_address_references(logical_pages[0]) == 0 &&
               pages.active_address_references(logical_pages[1]) == 0 &&
               !addresses.has_active_reference(logical_pages[0]),
           "KV deactivation clears logical-page active references");
    addresses.set_checkpoint_requirement(*address, 32);
    expect(pages.protected_columns(logical_pages[0]) == 32 &&
               pages.protected_columns(logical_pages[1]) == 0,
           "lowered checkpoint frontier releases stale suffix protection");
    addresses.set_checkpoint_requirement(*address, 65);
    auto host_backup = extents.prepare(pages, logical_pages);
    expect(host_backup.has_value(), "Host KV extent reservation");
    const std::vector<ninferno::DeviceKVPageHandle> sources = extents.device_sources(*host_backup);
    physical_pages.copy_to_host(sources, extents.writable_view(*host_backup),
                                device.transfer_stream);
    expect(!pages.host_resident(logical_pages[0]) && !pages.host_resident(logical_pages[1]),
           "incomplete KV D2H does not publish Host replicas");
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    auto host_extent = extents.publish(std::move(*host_backup));
    expect(pages.host_resident(logical_pages[0]) && pages.host_resident(logical_pages[1]),
           "KV extent publication attaches every logical Host replica");
    const std::array first_host_release{logical_pages[0]};
    expect(extents.release_page_replicas(pages, first_host_release),
           "first Host page release transaction");
    const auto retained_host_extent = pages.host_replica(logical_pages[1]).extent;
    expect(!extents.valid(host_extent) && !pages.host_resident(logical_pages[0]) &&
               extents.valid(retained_host_extent) &&
               pages.host_replica(logical_pages[1]).page_offset == 0,
           "partial Host release partitions an extent and republishes the retained run");
    const std::array second_host_release{logical_pages[1]};
    expect(extents.release_page_replicas(pages, second_host_release),
           "second Host page release transaction");
    expect(!pages.host_resident(logical_pages[1]) && host_arena.occupied_bytes() == 0,
           "partitioned Host replicas release while Device replicas survive");

    auto second_host_backup = extents.prepare(pages, logical_pages);
    expect(second_host_backup.has_value(), "second Host KV extent reservation");
    const std::vector<ninferno::DeviceKVPageHandle> second_sources =
        extents.device_sources(*second_host_backup);
    physical_pages.copy_to_host(second_sources, extents.writable_view(*second_host_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    const auto second_host_extent = extents.publish(std::move(*second_host_backup));
    expect(pages.drop_device_replica(logical_pages[0]) &&
               pages.drop_device_replica(logical_pages[1]) && !extents.release(second_host_extent),
           "Host-only KV pages remain valid and cannot lose their last replica");
    const std::array last_reference_release{store::HostKVPageReplicaRelease{
        .pages = &pages,
        .page  = logical_pages[1],
    }};
    const std::array seven_page_request{
        ninferno::HostKVAllocationRequest{.layout = &host_layout, .pages = 7}};
    const std::array eight_page_request{
        ninferno::HostKVAllocationRequest{.layout = &host_layout, .pages = 8}};
    expect(
        extents.can_allocate_after_page_releases({}, last_reference_release, seven_page_request) &&
            !extents.can_allocate_after_page_releases({}, last_reference_release,
                                                      eight_page_request),
        "last address-reference release contributes exact Host allocation credit");
    auto restore_reservation = physical_pages.reserve(2);
    expect(restore_reservation.has_value(), "KV Host restore Device reservation");
    const std::array restore_destinations{
        pages.reserve_device_replica(logical_pages[0], *restore_reservation),
        pages.reserve_device_replica(logical_pages[1], *restore_reservation)};
    physical_pages.copy_from_host(extents.view(second_host_extent), restore_destinations,
                                  device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    pages.publish_device_replica(logical_pages[0]);
    pages.publish_device_replica(logical_pages[1]);
    expect(extents.release(second_host_extent) && host_arena.occupied_bytes() == 0,
           "KV Host restore republishes Device replicas before releasing the extent");
    auto activation = addresses.prepare_activation(*address, 3, 1);
    expect(addresses.bound_row(*address) == -1 && addresses.entitlement(*address) == 2 &&
               physical_pages.reserved_pages() == 1,
           "prepared KV activation preserves the catalogued mapping until publication");
    addresses.commit_activation(std::move(activation), device.stream);
    expect(pages.active_address_references(logical_pages[0]) == 1 &&
               pages.active_address_references(logical_pages[1]) == 1,
           "KV reactivation republishes logical-page active references");
    addresses.destructive_truncate(*address, 32);
    expect(addresses.mapped_pages(*address) == 1 && addresses.entitlement(*address) == 3 &&
               addresses.committed_frontier(*address) == 32 &&
               addresses.content_epoch(*address, 0) != old_epoch,
           "destructive rewrite truncates coverage and advances content epoch");
    addresses.deactivate(*address);
    const std::array final_logical_page{addresses.logical_page(*address, 0)};
    auto final_host_backup = extents.prepare(pages, final_logical_page);
    expect(final_host_backup.has_value(), "final Host KV backup reservation");
    const auto final_sources = extents.device_sources(*final_host_backup);
    physical_pages.copy_to_host(final_sources, extents.writable_view(*final_host_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    (void)extents.publish(std::move(*final_host_backup));
    expect(addresses.release(*address), "catalogued KV address releases");
    expect(extents.release_unreferenced() == host_layout.page_stride &&
               host_arena.occupied_bytes() == 0,
           "address teardown reclaims its zero-reference Host extent");
    expect(!addresses.valid(*address) && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0 && physical_pages.reserved_pages() == 0,
           "KV release invalidates generations and closes physical ownership");

    // Verify crosses a page boundary, but the terminal commit consumes only its first column.
    const auto terminal = addresses.create_active(3, 0, device.stream);
    expect(terminal.has_value(), "terminal boundary KV address allocation");
    addresses.ensure_mapped_to_tokens(*terminal, 63, device.stream);
    addresses.commit_frontier(*terminal, 63);
    addresses.ensure_mapped_to_tokens(*terminal, 71, device.stream);
    device.synchronize();
    const auto terminal_mapping   = read_block_table(physical_tables, 0, 2);
    const auto unchanged_terminal = [&] {
        return addresses.mapped_pages(*terminal) == 2 &&
               addresses.committed_frontier(*terminal) == 63 &&
               addresses.entitlement(*terminal) == 3 && physical_pages.allocated_pages() == 2 &&
               physical_pages.reserved_pages() == 1 && physical_pages.available_pages() == 5 &&
               read_block_table(physical_tables, 0, 2) == terminal_mapping;
    };
    addresses.ensure_mapped_to_tokens(*terminal, 71, device.stream);
    addresses.ensure_mapped_to_tokens(*terminal, 64, device.stream);
    device.synchronize();
    expect(unchanged_terminal(), "covered KV requests preserve speculative mappings and ownership");
    bool exceeded = false;
    try {
        addresses.ensure_mapped_to_tokens(*terminal, 193, device.stream);
    } catch (const std::invalid_argument&) { exceeded = true; }
    expect(exceeded && unchanged_terminal(),
           "KV coverage beyond entitlement fails without mutation");
    addresses.commit_frontier(*terminal, 64);
    addresses.destructive_truncate(*terminal, 64);
    expect(addresses.mapped_pages(*terminal) == 1 &&
               addresses.committed_frontier(*terminal) == 64 &&
               addresses.entitlement(*terminal) == 3 && physical_pages.allocated_pages() == 1 &&
               physical_pages.reserved_pages() == 2 && physical_pages.available_pages() == 5,
           "terminal trim returns the uncommitted page to the same active reservation");
    addresses.deactivate(*terminal);
    expect(addresses.release(*terminal) && physical_pages.allocated_pages() == 0 &&
               physical_pages.reserved_pages() == 0 && physical_pages.available_pages() == 8,
           "terminal settlement releases both mappings and unused growth");

    const auto snapshot_source      = addresses.create_active(3, 0, device.stream);
    const auto snapshot_destination = addresses.create_inactive();
    expect(snapshot_source && snapshot_destination, "active KV snapshot endpoints allocate");
    addresses.ensure_mapped_to_tokens(*snapshot_source, 65, device.stream);
    addresses.commit_frontier(*snapshot_source, 65);
    const auto snapshot_full = addresses.logical_page(*snapshot_source, 0);
    const auto snapshot_tail = addresses.logical_page(*snapshot_source, 1);
    auto snapshot = addresses.prepare_active_snapshot(*snapshot_source, *snapshot_destination, 65);
    physical_pages.copy_page(addresses.active_snapshot_tail_source(snapshot),
                             addresses.active_snapshot_tail_destination(snapshot),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_active_snapshot(std::move(snapshot), device.stream);
    const auto snapshot_destination_tail = addresses.logical_page(*snapshot_destination, 1);
    expect(addresses.active(*snapshot_destination) && !addresses.active(*snapshot_source) &&
               pages.active_address_references(snapshot_full) == 1 &&
               pages.active_address_references(snapshot_tail) == 0 &&
               pages.active_address_references(snapshot_destination_tail) == 1,
           "active KV snapshot transfers active ownership without double-counting shared pages");
    addresses.deactivate(*snapshot_destination);
    expect(pages.active_address_references(snapshot_full) == 0 &&
               pages.active_address_references(snapshot_destination_tail) == 0 &&
               addresses.release(*snapshot_destination) && addresses.release(*snapshot_source) &&
               pages.occupied() == 0,
           "active KV snapshot references close with both address spaces");

    // A call that ran past a checkpoint's frontier filled pages behind it: the writer goes on with
    // them, the checkpoint has none.
    const auto passed_source      = addresses.create_active(4, 0, device.stream);
    const auto passed_destination = addresses.create_inactive();
    expect(passed_source && passed_destination, "passed KV snapshot endpoints allocate");
    addresses.ensure_mapped_to_tokens(*passed_source, 200, device.stream);
    addresses.commit_frontier(*passed_source, 70);
    const auto passed_page = addresses.logical_page(*passed_source, 2);
    const auto passed_last = addresses.logical_page(*passed_source, 3);
    auto passed = addresses.prepare_active_snapshot(*passed_source, *passed_destination, 70);
    physical_pages.copy_page(addresses.active_snapshot_tail_source(passed),
                             addresses.active_snapshot_tail_destination(passed),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_active_snapshot(std::move(passed), device.stream);
    expect(addresses.mapped_pages(*passed_source) == 2 &&
               addresses.mapped_pages(*passed_destination) == 4 &&
               addresses.entitlement(*passed_destination) == 4 &&
               addresses.logical_page(*passed_destination, 2) == passed_page &&
               addresses.logical_page(*passed_destination, 3) == passed_last &&
               pages.address_references(passed_last) == 1 &&
               pages.writer_references(passed_last) == 1 &&
               pages.active_address_references(passed_last) == 1,
           "an active KV snapshot leaves the writer its pages past the frontier");
    addresses.commit_frontier(*passed_destination, 200);
    expect(addresses.committed_frontier(*passed_destination) == 200 &&
               pages.committed_columns(passed_last) == 200 - 192,
           "the writer commits the rows a call left past the checkpoint");
    addresses.deactivate(*passed_destination);
    expect(addresses.release(*passed_destination) && addresses.release(*passed_source) &&
               pages.occupied() == 0,
           "passed KV snapshot pages close with both address spaces");

    // #314: a trim to the committed frontier keeps a full tail shared with a prefix and
    // releases only the speculative pages past it.
    const auto aligned_source      = addresses.create_active(3, 0, device.stream);
    const auto aligned_destination = addresses.create_inactive();
    expect(aligned_source && aligned_destination, "aligned KV snapshot endpoints allocate");
    addresses.ensure_mapped_to_tokens(*aligned_source, 64, device.stream);
    addresses.commit_frontier(*aligned_source, 64);
    const auto aligned_full = addresses.logical_page(*aligned_source, 0);
    addresses.commit_active_snapshot(
        addresses.prepare_active_snapshot(*aligned_source, *aligned_destination, 64),
        device.stream);
    addresses.ensure_mapped_to_tokens(*aligned_destination, 71, device.stream);
    expect(addresses.mapped_pages(*aligned_destination) == 2 &&
               addresses.logical_page(*aligned_destination, 0) == aligned_full &&
               pages.address_references(aligned_full) == 2,
           "aligned KV snapshot shares its full tail page");
    addresses.destructive_truncate(*aligned_destination, 64);
    expect(addresses.mapped_pages(*aligned_destination) == 1 &&
               addresses.committed_frontier(*aligned_destination) == 64 &&
               pages.address_references(aligned_full) == 2 &&
               pages.committed_columns(aligned_full) == 64,
           "trim to the committed frontier keeps a shared full tail");
    addresses.deactivate(*aligned_destination);
    expect(addresses.release(*aligned_destination) && addresses.release(*aligned_source) &&
               pages.occupied() == 0,
           "aligned KV snapshot closes with both address spaces");

    const auto alternating = addresses.create_active(4, 0, device.stream);
    expect(alternating.has_value(), "alternating Host release address allocation");
    addresses.ensure_mapped_to_tokens(*alternating, 193, device.stream);
    addresses.commit_frontier(*alternating, 193);
    addresses.deactivate(*alternating);
    const std::array alternating_pages{
        addresses.logical_page(*alternating, 0), addresses.logical_page(*alternating, 1),
        addresses.logical_page(*alternating, 2), addresses.logical_page(*alternating, 3)};
    auto alternating_backup = extents.prepare(pages, alternating_pages);
    expect(alternating_backup.has_value(), "alternating Host extent reservation");
    const auto alternating_sources = extents.device_sources(*alternating_backup);
    physical_pages.copy_to_host(alternating_sources, extents.writable_view(*alternating_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    const auto alternating_extent = extents.publish(std::move(*alternating_backup));
    const std::array alternating_release{alternating_pages[0], alternating_pages[2]};
    expect(extents.release_page_replicas(pages, alternating_release),
           "alternating Host page release transaction");
    expect(!extents.valid(alternating_extent) && !pages.host_resident(alternating_pages[0]) &&
               pages.host_resident(alternating_pages[1]) &&
               !pages.host_resident(alternating_pages[2]) &&
               pages.host_resident(alternating_pages[3]) &&
               pages.host_replica(alternating_pages[1]).extent !=
                   pages.host_replica(alternating_pages[3]).extent &&
               host_arena.occupied_bytes() == 2U * host_layout.page_stride,
           "one batch partitions alternating Host release and retained runs exactly once");
    const std::array alternating_retained{alternating_pages[1], alternating_pages[3]};
    expect(extents.release_page_replicas(pages, alternating_retained),
           "retained Host run release transaction");
    expect(host_arena.occupied_bytes() == 0 && addresses.release(*alternating) &&
               pages.occupied() == 0,
           "alternating Host extent partitions close without leaked descriptors");

    const auto shared = addresses.create_active(3, 0, device.stream);
    expect(shared.has_value(), "shared-prefix source address allocation");
    addresses.ensure_mapped_to_tokens(*shared, 65, device.stream);
    addresses.commit_frontier(*shared, 65);
    addresses.set_checkpoint_requirement(*shared, 65);
    addresses.deactivate(*shared);
    const auto shared_full = addresses.logical_page(*shared, 0);
    const auto shared_tail = addresses.logical_page(*shared, 1);

    const auto branch_one = addresses.create_inactive();
    expect(branch_one.has_value(), "first shared-prefix branch address allocation");
    auto first_fork = addresses.prepare_prefix_fork(*shared, *branch_one, 65, 3, 1);
    expect(first_fork.needs_tail_copy() && pages.address_references(shared_full) == 1,
           "prefix fork remains unpublished while its tail copy is pending");
    physical_pages.copy_page(addresses.prefix_fork_tail_source(first_fork),
                             addresses.prefix_fork_tail_destination(first_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(first_fork), device.stream);
    const auto branch_one_tail = addresses.logical_page(*branch_one, 1);
    expect(addresses.logical_page(*branch_one, 0) == shared_full &&
               branch_one_tail != shared_tail && pages.address_references(shared_full) == 2 &&
               pages.address_references(shared_tail) == 1,
           "shared branch references full pages and publishes a private partial tail");
    addresses.ensure_mapped_to_tokens(*branch_one, 66, device.stream);
    addresses.commit_frontier(*branch_one, 66);
    expect(pages.committed_columns(shared_tail) == 1 &&
               pages.committed_columns(branch_one_tail) == 2,
           "private branch writes do not extend the shared partial tail");
    addresses.deactivate(*branch_one);
    addresses.destructive_truncate_inactive(*branch_one, 65);
    expect(addresses.committed_frontier(*branch_one) == 65 &&
               pages.committed_columns(branch_one_tail) == 1 &&
               pages.address_references(shared_full) == 2,
           "private suffix truncation retains shared full-prefix pages");

    const auto branch_two = addresses.create_inactive();
    expect(branch_two.has_value(), "second shared-prefix branch address allocation");
    auto second_fork = addresses.prepare_prefix_fork(*shared, *branch_two, 65, 3, 1);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(second_fork),
                             addresses.prefix_fork_tail_destination(second_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(second_fork), device.stream);
    const auto branch_two_tail = addresses.logical_page(*branch_two, 1);
    expect(branch_two_tail != shared_tail && branch_two_tail != branch_one_tail &&
               pages.address_references(shared_full) == 3,
           "independent shared branches own distinct partial tails and one shared full page");
    addresses.deactivate(*branch_two);
    expect(addresses.release(*branch_one) && pages.address_references(shared_full) == 2 &&
               addresses.release(*branch_two) && pages.address_references(shared_full) == 1 &&
               addresses.release(*shared) && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0,
           "shared full-page occupancy survives until its final address reference releases");

    const auto mixed_source = addresses.create_active(4, 0, device.stream);
    expect(mixed_source.has_value(), "mixed snapshot retained-prefix source allocation");
    addresses.ensure_mapped_to_tokens(*mixed_source, 65, device.stream);
    addresses.commit_frontier(*mixed_source, 65);
    addresses.set_checkpoint_requirement(*mixed_source, 65);
    addresses.deactivate(*mixed_source);
    const auto mixed_shared_full = addresses.logical_page(*mixed_source, 0);

    const auto mixed_active = addresses.create_inactive();
    expect(mixed_active.has_value(), "mixed snapshot active branch allocation");
    auto mixed_fork = addresses.prepare_prefix_fork(*mixed_source, *mixed_active, 65, 4, 0);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(mixed_fork),
                             addresses.prefix_fork_tail_destination(mixed_fork),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_prefix_fork(std::move(mixed_fork), device.stream);
    addresses.ensure_mapped_to_tokens(*mixed_active, 130, device.stream);
    addresses.commit_frontier(*mixed_active, 130);
    const auto mixed_mutable_full = addresses.logical_page(*mixed_active, 1);
    const auto mixed_tail         = addresses.logical_page(*mixed_active, 2);
    const store::KVActiveSnapshotShape first_shape =
        addresses.active_snapshot_shape(*mixed_active, 130);
    expect(first_shape.full_pages == 2 && first_shape.immutable_full_pages == 1 &&
               first_shape.tail_columns == 2 && first_shape.copied_pages() == 1,
           "mixed snapshot analysis distinguishes aliased prefix, mutable suffix, and tail");

    const auto aborted_destination = addresses.create_inactive();
    expect(aborted_destination.has_value(), "mixed snapshot abort destination allocation");
    {
        auto aborted = addresses.prepare_active_snapshot(*mixed_active, *aborted_destination, 130);
        expect(pages.source_pins(mixed_shared_full) == 1 &&
                   pages.source_pins(mixed_mutable_full) == 1 && pages.source_pins(mixed_tail) == 1,
               "mixed snapshot preparation pins every source ownership class");
        addresses.abort_active_snapshot(aborted);
    }
    expect(addresses.active(*mixed_active) && pages.source_pins(mixed_shared_full) == 0 &&
               pages.source_pins(mixed_mutable_full) == 0 && pages.source_pins(mixed_tail) == 0 &&
               pages.writer_references(mixed_shared_full) == 0 &&
               pages.writer_references(mixed_mutable_full) == 1 &&
               pages.writer_references(mixed_tail) == 1 && addresses.release(*aborted_destination),
           "aborted mixed snapshot restores pins without changing page ownership");

    const auto first_snapshot_active = addresses.create_inactive();
    expect(first_snapshot_active.has_value(), "mixed snapshot destination allocation");
    auto first_mixed_snapshot =
        addresses.prepare_active_snapshot(*mixed_active, *first_snapshot_active, 130);
    physical_pages.copy_page(addresses.active_snapshot_tail_source(first_mixed_snapshot),
                             addresses.active_snapshot_tail_destination(first_mixed_snapshot),
                             device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    addresses.commit_active_snapshot(std::move(first_mixed_snapshot), device.stream);
    const auto first_snapshot_tail = addresses.logical_page(*first_snapshot_active, 2);
    expect(
        !addresses.active(*mixed_active) && addresses.active(*first_snapshot_active) &&
            addresses.logical_page(*first_snapshot_active, 0) == mixed_shared_full &&
            addresses.logical_page(*first_snapshot_active, 1) == mixed_mutable_full &&
            first_snapshot_tail != mixed_tail && pages.address_references(mixed_shared_full) == 3 &&
            pages.address_references(mixed_mutable_full) == 2 &&
            pages.writer_references(mixed_shared_full) == 0 &&
            pages.writer_references(mixed_mutable_full) == 0 &&
            pages.writer_references(mixed_tail) == 0 &&
            pages.writer_references(first_snapshot_tail) == 1,
        "mixed snapshot reuses immutable full pages, freezes mutable full pages, and copies tail");

    addresses.ensure_mapped_to_tokens(*first_snapshot_active, 192, device.stream);
    addresses.commit_frontier(*first_snapshot_active, 192);
    const store::KVActiveSnapshotShape aligned_shape =
        addresses.active_snapshot_shape(*first_snapshot_active, 192);
    expect(aligned_shape.full_pages == 3 && aligned_shape.immutable_full_pages == 2 &&
               aligned_shape.tail_columns == 0 && aligned_shape.copied_pages() == 0,
           "repeated aligned snapshot analysis preserves the immutable-to-mutable boundary");
    const auto aligned_active = addresses.create_inactive();
    expect(aligned_active.has_value(), "aligned mixed snapshot destination allocation");
    auto aligned_snapshot =
        addresses.prepare_active_snapshot(*first_snapshot_active, *aligned_active, 192);
    expect(!aligned_snapshot.needs_tail_copy(), "aligned mixed snapshot requires no KV copy");
    addresses.commit_active_snapshot(std::move(aligned_snapshot), device.stream);
    addresses.ensure_mapped_to_tokens(*aligned_active, 193, device.stream);
    addresses.commit_frontier(*aligned_active, 193);
    expect(addresses.active(*aligned_active) && addresses.mapped_pages(*aligned_active) == 4 &&
               pages.writer_references(addresses.logical_page(*aligned_active, 3)) == 1,
           "aligned snapshot continuation materializes a new mutable suffix page");

    addresses.deactivate(*aligned_active);
    expect(addresses.release(*aligned_active) && addresses.release(*first_snapshot_active) &&
               addresses.release(*mixed_active) && addresses.release(*mixed_source) &&
               pages.occupied() == 0 && physical_pages.allocated_pages() == 0,
           "repeated mixed snapshot ownership closes without leaked logical or physical pages");

    const auto filler = addresses.create_active(4, 0, device.stream);
    expect(filler.has_value(), "full-capacity staged-fork filler allocation");
    addresses.ensure_mapped_to_tokens(*filler, 193, device.stream);
    addresses.commit_frontier(*filler, 193);
    addresses.set_checkpoint_requirement(*filler, 193);
    addresses.deactivate(*filler);

    const auto retained = addresses.create_active(4, 0, device.stream);
    expect(retained.has_value(), "full-capacity retained source allocation");
    addresses.ensure_mapped_to_tokens(*retained, 65, device.stream);
    addresses.commit_frontier(*retained, 65);
    addresses.set_checkpoint_requirement(*retained, 65);
    addresses.deactivate(*retained);
    const auto staged_destination = addresses.create_inactive();
    expect(staged_destination.has_value(), "full-capacity staged-fork destination allocation");
    expect(physical_pages.allocated_pages() == 6 && physical_pages.available_pages() == 2,
           "full-capacity staged-fork fixture leaves only the transient tail headroom");

    bool ordinary_fork_rejected = false;
    try {
        auto ordinary = addresses.prepare_prefix_fork(*retained, *staged_destination, 65, 4, 1);
        (void)ordinary;
    } catch (const std::bad_alloc&) { ordinary_fork_rejected = true; }
    expect(ordinary_fork_rejected,
           "ordinary retained prefix fork cannot reserve the one-page-over capacity shape");

    auto staged = addresses.prepare_prefix_fork(*retained, *staged_destination, 65, 4, 1, true);
    const auto retained_tail = addresses.prefix_fork_tail_logical_source(staged);
    physical_pages.copy_page(addresses.prefix_fork_tail_source(staged),
                             addresses.prefix_fork_tail_destination(staged),
                             device.transfer_stream);
    const std::array retained_tail_membership{retained_tail};
    auto retained_tail_backup = extents.prepare(pages, retained_tail_membership);
    expect(retained_tail_backup.has_value(), "retained tail Host backup reservation");
    const auto retained_tail_sources = extents.device_sources(*retained_tail_backup);
    physical_pages.copy_to_host(retained_tail_sources, extents.writable_view(*retained_tail_backup),
                                device.transfer_stream);
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    (void)extents.publish(std::move(*retained_tail_backup));
    addresses.settle_prefix_fork_tail_source(staged);
    expect(pages.drop_device_replica(retained_tail),
           "retained tail Device replica releases after both copies complete");
    addresses.complete_prefix_fork_after_tail_release(staged);
    addresses.commit_prefix_fork(std::move(staged), device.stream);
    expect(!pages.device_resident(retained_tail) && pages.host_resident(retained_tail) &&
               addresses.entitlement(*staged_destination) == 4 &&
               physical_pages.allocated_pages() == 6 && physical_pages.reserved_pages() == 2,
           "staged retained fork transfers the old tail capacity to the active entitlement");

    addresses.deactivate(*staged_destination);
    expect(addresses.release(*staged_destination) && addresses.release(*retained) &&
               addresses.release(*filler) &&
               extents.release_unreferenced() == host_layout.page_stride && pages.occupied() == 0 &&
               physical_pages.allocated_pages() == 0 && physical_pages.reserved_pages() == 0,
           "staged retained fork closes Device and Host ownership without leaks");
}

} // namespace

void test_capture_placement() {
    struct Row {
        std::uint32_t free_images;
        std::uint32_t movable;
        std::uint32_t idle_lanes;
        std::uint32_t waiting;
        bool host_tier;
        bool recycles;
        bool device;
        std::string_view what;
    };

    constexpr std::array rows{
        Row{1, 0, 3, 0, true, false, true, "light load keeps the Device fork"},
        Row{3, 0, 3, 0, true, false, true, "idle lanes alone reserve nothing"},
        Row{3, 0, 3, 3, true, false, false, "first wave: three waiting take the three free images"},
        Row{2, 0, 3, 3, true, false, false, "fewer free images than waiting requests"},
        Row{4, 0, 3, 3, true, false, true, "an image beyond the waiting requests"},
        Row{2, 0, 1, 3, true, false, true, "waiting beyond idle lanes take only the idle lanes"},
        Row{1, 0, 1, 1, true, false, false, "one waiting request takes the last image"},
        Row{0, 0, 0, 0, true, false, false, "every image runs a request: to Host"},
        Row{0, 1, 0, 0, true, false, true, "an older checkpoint gives its image"},
        Row{0, 3, 3, 3, true, false, false, "the waiting requests move every older checkpoint"},
        Row{1, 3, 3, 3, true, false, true, "a free image besides those they move"},
        Row{0, 0, 3, 3, false, false, true, "no Host tier: the fork is the only placement"},
        Row{0, 0, 3, 3, true, true, true, "recycled Device checkpoint stays on Device"},
    };
    for (const Row& row : rows) {
        const std::vector<std::uint32_t> movable(row.movable, 0U);
        expect(store::capture_prefers_device({.count = 1}, {.count = row.free_images}, movable,
                                             row.idle_lanes, row.waiting, row.host_tier,
                                             row.recycles) == row.device,
               row.what);
    }

    // Images that share a pool of ring pages: what is short may be the pages.
    const std::vector<std::uint32_t> held{2, 1, 5};
    expect(store::checkpoints_to_move({1, 4}, {2, 4}, held) == 0 &&
               store::checkpoints_to_move({1, 4}, {0, 3}, held) == 1 &&
               store::checkpoints_to_move({1, 4}, {2, 1}, held) == 2 &&
               store::checkpoints_to_move({1, 9}, {2, 0}, held) == 3,
           "checkpoints move for an image, and until their ring pages are enough");
    expect(store::capture_prefers_device({1, 4}, {3, 0}, held, 0, 0, true, false) &&
               !store::capture_prefers_device({1, 9}, {3, 0}, held, 0, 0, true, false) &&
               !store::capture_prefers_device({1, 5}, {3, 0}, held, 2, 1, true, false),
           "a checkpoint stays on the Device where its ring pages and the next request's do");

    // Running requests keep checkpoints for as long as there is place: whatever they keep, every
    // idle lane finds an image, on the Device or by a move to Host.
    for (std::uint32_t lanes = 1; lanes <= 8; ++lanes) {
        for (const std::uint32_t cached : {0U, 1U, 8U}) {
            for (const std::uint32_t host : {1U, 8U, 16U}) {
                std::uint32_t kept = 0;
                while (store::checkpoint_has_place(kept, cached, host)) { ++kept; }
                bool room = kept != 0;
                for (std::uint32_t running = 1; running <= lanes; ++running) {
                    room = room && lanes + cached + host - running - kept >= lanes - running;
                }
                expect(room, "running requests' checkpoints leave an image for every idle lane");
            }
        }
    }
}

// A server with a Host tier played on the pool's rule alone: which requests find an image, which
// checkpoints stay on the Device, and how many are copied out.
struct ImagePool {
    std::uint32_t lanes;
    std::uint32_t running = 0;
    std::vector<int> checkpoints{}; // on the Device, the one used longest ago first
    int copied_out = 0;

    [[nodiscard]] std::uint32_t free_images() const {
        return lanes - running - static_cast<std::uint32_t>(checkpoints.size());
    }

    bool erase(int id) { return std::erase(checkpoints, id) != 0; }

    // An image for a request, or for the sequence that goes on after a capture.
    bool take_image() {
        const std::vector<std::uint32_t> movable(checkpoints.size(), 0U);
        const std::uint32_t moves =
            store::checkpoints_to_move({.count = 1}, {.count = free_images()}, movable);
        checkpoints.erase(checkpoints.begin(), checkpoints.begin() + moves);
        copied_out += static_cast<int>(moves);
        return free_images() != 0;
    }

    // False: the request waits for a running one to finish.
    bool admit() {
        if (!take_image()) { return false; }
        ++running;
        return true;
    }

    // Whether the checkpoint stays on the Device.
    bool capture(int id, std::uint32_t waiting) {
        const std::vector<std::uint32_t> movable(checkpoints.size(), 0U);
        if (!store::capture_prefers_device({.count = 1}, {.count = free_images()}, movable,
                                           lanes - running, waiting,
                                           /*host_tier=*/true, /*recycles=*/false)) {
            ++copied_out;
            return false;
        }
        const bool image = take_image();
        checkpoints.push_back(id);
        return image;
    }

    // The sequence's own image becomes its last checkpoint.
    void finish(int id) {
        --running;
        checkpoints.push_back(id);
    }
};

void test_image_pool() {
    {
        // A conversation alone on the server: each turn resumes from the last prompt's end, and
        // keeps an anchor before its message (the last two are kept), its prompt's end and its own
        // end. Older conversations left the pool full.
        ImagePool server{.lanes = 4};
        for (int old = 1; old <= 4; ++old) { server.checkpoints.push_back(-old); }
        const auto name = [](int turn, int kind) { return 3 * turn + kind; };
        bool kept       = true;
        for (int turn = 1; turn <= 10; ++turn) {
            (void)server.erase(name(turn - 1, 2)); // its image is the request's
            (void)server.admit();
            if (turn != 1) {
                kept = kept && server.erase(name(turn - 1, 1));
                server.checkpoints.push_back(name(turn - 1, 1)); // used now
                (void)server.capture(name(turn, 0), 0);
                (void)server.erase(name(turn - 2, 0));
            }
            (void)server.capture(name(turn, 1), 0);
            server.finish(name(turn, 2));
        }
        expect(kept, "a conversation alone on the server resumes every turn on the Device: the "
                     "older ones make room (#1639)");
    }
    {
        // Each request arrives while all the earlier ones run.
        ImagePool server{.lanes = 8};
        bool admitted = true;
        for (int request = 0; request < 8; ++request) {
            admitted = server.admit() && admitted;
            (void)server.capture(request, 0);
        }
        expect(admitted && server.running == server.lanes,
               "a late request takes a checkpoint's image and waits for no finish (#1633)");
    }
    {
        ImagePool server{.lanes = 8};
        bool admitted = true;
        for (int request = 0; request < 8; ++request) {
            admitted = server.admit() && admitted;
            expect(!server.capture(request, static_cast<std::uint32_t>(7 - request)),
                   "a burst's checkpoints go to Host at once: the next request takes the image");
        }
        expect(admitted, "a burst fills every lane");
    }
}

int main() {
    test_capture_placement();
    test_image_pool();
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return failures == 0 ? 77 : 1;
    }
    CUDA_CHECK(count_err);

    try {
        ninferno::DeviceContext device(0);
        test_state_store(device);
        test_left_folds(device);
        test_copy_ahead(device);
        test_copies_ahead(device);
        test_keep_restored(device);
        test_shared_rings(device);
        test_unreferenced_host_pages(device);
        test_kv_store(device);
        device.synchronize();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
