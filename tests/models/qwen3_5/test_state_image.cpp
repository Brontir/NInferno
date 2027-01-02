#include "core/arena.h"
#include "core/device.h"
#include "models/qwen3_5/state/state_image.h"
#include "ops/softmax_attention/gemma4/row_codec.h"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninferno::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

struct PlannedPool {
    q36::StateImageDeviceLayout layout;
    std::size_t bytes = 0;
};

PlannedPool plan_pool(bool dflash, std::int32_t slots = 4, bool dflash2 = false, bool rings = false,
                      bool linear = true, bool fp8_rings = false, bool windows = false) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = slots,
                .conv_dtype     = ninferno::DType::BF16,
            },
        .hidden = 7,
    };
    if (dflash) {
        spec.dflash_local = dflash2
                                ? q36::DFlashLocalStateSpec{.layers   = 5,
                                                            .capacity = 2048,
                                                            .kv_heads = 8,
                                                            .head_dim = 128}
                                : q36::DFlashLocalStateSpec{
                                      .layers = 2, .capacity = 17, .kv_heads = 2, .head_dim = 4};
    }
    if (!linear) { spec.linear = {.layers = 0, .slot_count = slots}; }
    if (rings) {
        // Two sliding groups of different geometry (a Gemma 4 shape in miniature).
        spec.rings = {{.layers = 3, .capacity = 19, .kv_heads = 2, .head_dim = 8},
                      {.layers = 1, .capacity = 5, .kv_heads = 1, .head_dim = 16}};
        for (auto& ring : spec.rings) { ring.fp8 = fp8_rings; }
        if (windows) {
            spec.rings[0].window = 6;
            spec.rings[1].window = 2;
        }
    }
    ninferno::LayoutBuilder builder;
    q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    return {.layout = std::move(layout), .bytes = builder.finish(256)};
}

// Seeds on the stream the pool operations under test run on. It is non-blocking, so a plain
// cudaMemset (legacy default stream, returns before the fill runs) is not ordered before them.
void set_bytes(const ninferno::Tensor& tensor, unsigned char value, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(tensor.data, value, tensor.bytes(), stream));
}

void expect_bytes(const ninferno::Tensor& tensor, unsigned char expected, std::string_view label) {
    std::vector<unsigned char> host(tensor.bytes());
    CUDA_CHECK(cudaMemcpy(host.data(), tensor.data, host.size(), cudaMemcpyDeviceToHost));
    for (const unsigned char value : host) {
        if (value != expected) {
            ++failures;
            std::cerr << "FAIL: " << label << " differs\n";
            return;
        }
    }
}

void fill_slot(q36::StateImageDevicePool& pool, std::int32_t slot, unsigned char base,
               cudaStream_t stream) {
    const std::uint32_t linear_layers = pool.has_linear() ? pool.linear().layer_count() : 0;
    for (std::uint32_t layer = 0; layer < linear_layers; ++layer) {
        set_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer),
                  stream);
        set_bytes(pool.linear().recurrent_slot(layer, slot),
                  static_cast<unsigned char>(base + 0x10 + layer), stream);
    }
    set_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20),
              stream);
    if (ninferno::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            set_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer),
                      stream);
            set_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer),
                      stream);
        }
    }
    for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
        for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
            const auto planes = pool.ring_planes(group, layer);
            const auto tag    = static_cast<unsigned char>(base + 0x50 + 8 * group + layer);
            set_bytes(planes.k.slice(3, slot, 1), tag, stream);
            set_bytes(planes.v.slice(3, slot, 1), static_cast<unsigned char>(tag + 0x40), stream);
            if (planes.k_scale.data != nullptr) {
                set_bytes(planes.k_scale.slice(3, slot, 1), static_cast<unsigned char>(tag + 0x80),
                          stream);
                set_bytes(planes.v_scale.slice(3, slot, 1), static_cast<unsigned char>(tag + 0xC0),
                          stream);
            }
        }
    }
}

void expect_slot(q36::StateImageDevicePool& pool, std::int32_t slot, unsigned char base,
                 std::string_view label) {
    const std::uint32_t linear_layers = pool.has_linear() ? pool.linear().layer_count() : 0;
    for (std::uint32_t layer = 0; layer < linear_layers; ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer),
                     label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot),
                     static_cast<unsigned char>(base + 0x10 + layer), label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20),
                 label);
    if (ninferno::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer),
                         label);
            expect_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer),
                         label);
        }
    }
    for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
        for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
            const auto planes = pool.ring_planes(group, layer);
            const auto tag    = static_cast<unsigned char>(base + 0x50 + 8 * group + layer);
            expect_bytes(planes.k.slice(3, slot, 1), tag, label);
            expect_bytes(planes.v.slice(3, slot, 1), static_cast<unsigned char>(tag + 0x40), label);
            if (planes.k_scale.data != nullptr) {
                expect_bytes(planes.k_scale.slice(3, slot, 1),
                             static_cast<unsigned char>(tag + 0x80), label);
                expect_bytes(planes.v_scale.slice(3, slot, 1),
                             static_cast<unsigned char>(tag + 0xC0), label);
            }
        }
    }
}

void expect_zero_slot(q36::StateImageDevicePool& pool, std::int32_t slot, std::string_view label) {
    const std::uint32_t linear_layers = pool.has_linear() ? pool.linear().layer_count() : 0;
    for (std::uint32_t layer = 0; layer < linear_layers; ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), 0, label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot), 0, label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), 0, label);
    if (ninferno::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), 0, label);
            expect_bytes(view.v.slice(3, slot, 1), 0, label);
        }
    }
    for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
        for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
            const auto planes = pool.ring_planes(group, layer);
            expect_bytes(planes.k.slice(3, slot, 1), 0, label);
            expect_bytes(planes.v.slice(3, slot, 1), 0, label);
            if (planes.k_scale.data != nullptr) {
                expect_bytes(planes.k_scale.slice(3, slot, 1), 0, label);
                expect_bytes(planes.v_scale.slice(3, slot, 1), 0, label);
            }
        }
    }
}

void test_linear_rows(ninferno::DeviceContext& device) {
    for (const std::uint32_t layers : {1U, 8U}) {
        auto plan = [&](int slots) {
            q36::StateImageSpec spec{.linear = {.layers          = layers,
                                                .conv_channels   = 65,
                                                .conv_width      = 3,
                                                .value_heads     = 1,
                                                .value_head_dim  = 1,
                                                .key_head_dim    = 1,
                                                .slot_count      = slots,
                                                .conv_dtype      = ninferno::DType::FP32,
                                                .recurrent_dtype = ninferno::DType::BF16},
                                     .hidden = 9};
            ninferno::LayoutBuilder builder;
            auto layout = q36::plan_state_image_device_pool(builder, spec);
            return PlannedPool{std::move(layout), builder.finish(256)};
        };
        auto from = plan(3), to = plan(5);
        ninferno::DeviceArena a(from.bytes), b(to.bytes);
        q36::StateImageDevicePool first({a.base(), a.capacity()}, from.layout);
        q36::StateImageDevicePool second({b.base(), b.capacity()}, to.layout);
        q36::HostStatePool host(from.layout.host, 1);
        const auto key = host.allocate().value();
        fill_slot(first, 2, 17, device.stream);
        fill_slot(first, 1, 93, device.stream);
        first.copy_to_host(2, host.writable_view(key), device.stream);
        first.zero_slot(2, device.stream);
        first.copy_from_host(host.view(key), 0, device.stream);
        second.linear().fill_slot(3, 43, device.stream);
        second.linear().copy_slot_from(first.linear(), 0, 4, device.stream);
        device.synchronize();
        expect_slot(first, 0, 17, "packed linear host round trip");
        expect_slot(first, 1, 93, "neighbor of restored linear slot");
        expect_zero_slot(first, 2, "cleared linear source slot");
        for (std::uint32_t i = 0; i < layers; ++i) {
            expect_bytes(second.linear().conv_slot(i, 4), 17 + i, "forked convolution row");
            expect_bytes(second.linear().recurrent_slot(i, 4), 33 + i, "forked recurrent row");
            expect_bytes(second.linear().conv_slot(i, 3), 43, "neighboring convolution row");
            expect_bytes(second.linear().recurrent_slot(i, 3), 43, "neighboring recurrent row");
        }
    }
}

void test_host_roundtrip(bool dflash, ninferno::DeviceContext& device, bool dflash2 = false,
                         bool rings = false, bool linear = true, bool fp8_rings = false) {
    PlannedPool planned = plan_pool(dflash, 2, dflash2, rings, linear, fp8_rings);
    if (dflash2) {
        expect(q36::dflash_local_transfer_work(planned.layout.host).payload_bytes ==
                   40ULL * 1024 * 1024,
               "DFlash2 local snapshot must transfer exactly 40 MiB");
    }
    ninferno::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    fill_slot(pool, 0, dflash ? 0x19 : 0x25, device.stream);
    pool.zero_slot(1, device.stream);

    q36::HostStatePool host(planned.layout.host, 1);
    const auto handle = host.allocate();
    expect(handle.has_value(), "HostStatePool allocates its fixed slot");
    expect(!host.allocate().has_value(), "HostStatePool reports capacity exhaustion");
    expect(host.occupied() == 1, "HostStatePool occupied count after allocation");

    pool.copy_to_host(0, host.writable_view(*handle), device.stream);
    device.synchronize();
    pool.copy_from_host(host.view(*handle), 1, device.stream);
    device.synchronize();
    expect_slot(pool, 1, dflash ? 0x19 : 0x25,
                dflash ? "DFlash Host roundtrip" : "common Host roundtrip");

    const q36::HostStateSlotHandle stale = *handle;
    expect(host.release(stale), "HostStatePool releases a live handle");
    expect(host.occupied() == 0, "HostStatePool occupied count after release");
    bool stale_view_rejected = false;
    try {
        (void)host.view(stale);
    } catch (const std::invalid_argument&) { stale_view_rejected = true; }
    expect(stale_view_rejected, "HostStatePool rejects a stale view");
    const auto reused = host.allocate();
    expect(reused && reused->index == stale.index && reused->generation != stale.generation,
           "HostStatePool reuse advances generation");
    expect(!host.release(stale), "HostStatePool rejects stale release");
    expect(host.release(*reused), "HostStatePool releases the reused slot");

    // Pins made beforehand (HostTierPins::states): the pool takes them and pins nothing new; a
    // backing of another size is refused (the pins the engine measured are the pool's size).
    const std::size_t image_bytes = planned.layout.host.image_bytes;
    const std::size_t pinned_base = ninferno::pinned_host_bytes();
    {
        std::optional<ninferno::PinnedHostBuffer> made(std::in_place, image_bytes * 2);
        void* const made_data = made->data();
        q36::HostStatePool backed(planned.layout.host, 2, std::move(made));
        expect(ninferno::pinned_host_bytes() == pinned_base + image_bytes * 2,
               "a backed HostStatePool pins nothing new");
        const auto slot              = backed.allocate();
        const std::byte* const first = static_cast<const std::byte*>(made_data);
        const std::byte* const data  = slot ? backed.writable_view(*slot).data : nullptr;
        expect(data != nullptr && data >= first && data < first + image_bytes * 2,
               "a backed HostStatePool serves slots inside the given pins");
    }
    expect(ninferno::pinned_host_bytes() == pinned_base,
           "a backed HostStatePool unpins its backing");
    bool wrong_size_refused = false;
    try {
        q36::HostStatePool wrong(
            planned.layout.host, 2,
            std::optional<ninferno::PinnedHostBuffer>(std::in_place, image_bytes * 2 + 4096));
    } catch (const std::logic_error&) { wrong_size_refused = true; }
    expect(wrong_size_refused, "a HostStatePool backing of another size throws std::logic_error");
    expect(ninferno::pinned_host_bytes() == pinned_base, "the refused backing is freed");

    // Room for one image more than it counts.
    expect(host.spares() == 0 && !host.allocate_spare(),
           "a HostStatePool has no spare slot unasked");
    q36::HostStatePool spared(planned.layout.host, 1, std::nullopt, /*spares=*/1);
    const auto spare   = spared.allocate_spare();
    const auto counted = spared.allocate();
    expect(spare && counted && spared.capacity() == 1 && spared.occupied() == 1 &&
               spared.writable_view(*spare).data != spared.writable_view(*counted).data,
           "the spare slot is one more, and is not counted");
    expect(!spared.allocate_spare() && !spared.allocate() && !spared.count_spare(*spare),
           "there is one, and a full pool does not count it");
    expect(spared.release(*counted) && spared.count_spare(*spare) && spared.occupied() == 1 &&
               !spared.allocate() && spared.allocate_spare().has_value(),
           "a counted one leaves the pool another");
    expect(spared.release(*spare) && spared.occupied() == 0, "and is released like any slot");
}

// A pool of sliding-window rings without linear state: every slot operation moves the rings, and
// the ring planes have the images layout the Gemma 4 attention reads.
void test_rings(ninferno::DeviceContext& device) {
    PlannedPool planned = plan_pool(false, 3, false, true, false);
    ninferno::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    expect(!pool.has_linear(), "ring pool has no linear state");
    bool linear_rejected = false;
    try {
        (void)pool.linear();
    } catch (const std::logic_error&) { linear_rejected = true; }
    expect(linear_rejected, "ring pool rejects a linear state request");
    expect(pool.slot_count() == 3 && pool.ring_groups() == 2, "ring pool geometry");
    const auto planes = pool.ring_planes(0, 2);
    expect(planes.k.dtype == ninferno::DType::BF16 && planes.k.ne[0] == 8 && planes.k.ne[1] == 19 &&
               planes.k.ne[2] == 2 && planes.k.ne[3] == 3 && planes.v.ne[1] == 19,
           "ring planes are [head_dim, capacity, kv_heads, slots]");
    expect(q36::state_image_transfer_work(planned.layout.host).payload_bytes ==
               7U * 2U + 2U * 3U * (8U * 19U * 2U * 2U) + 2U * (16U * 5U * 1U * 2U),
           "ring transfer payload counts hidden and every ring plane");

    fill_slot(pool, 0, 0x03, device.stream);
    fill_slot(pool, 1, 0x61, device.stream);
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_slot(pool, 2, 0x03, "ring pool D2D destination");
    expect_slot(pool, 1, 0x61, "ring pool D2D isolation");
    pool.zero_slot(2, device.stream);
    pool.copy_rings(1, 0, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 2, "ring pool zero");
    for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
        for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
            const auto tag = static_cast<unsigned char>(0x61 + 0x50 + 8 * group + layer);
            expect_bytes(pool.ring_planes(group, layer).k.slice(3, 0, 1), tag, "copy_rings K");
        }
    }
    expect_bytes(pool.continuation_hidden_slot(0), 0x03 + 0x20, "copy_rings leaves the hidden");
}

// FP8 rings: E4M3 code planes of the BF16 shape and FP32 scale planes [1, capacity, kv_heads,
// slots] beside them, and every slot operation (D2D copy, fork copy, zero, Host transfer) moves
// the scales with the codes.
void test_fp8_rings(ninferno::DeviceContext& device) {
    PlannedPool planned = plan_pool(false, 3, false, true, false, true);
    ninferno::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    const auto planes = pool.ring_planes(0, 2);
    // The one-byte row codec is the build's (row_codec.h: I8 on sm_75 to sm_88).
    expect(planes.k.dtype == ninferno::ops::kGemma4RowDtype && planes.k.ne[0] == 8 &&
               planes.k.ne[1] == 19 && planes.k.ne[2] == 2 && planes.k.ne[3] == 3,
           "FP8 ring planes are in the build's row codec [head_dim, capacity, kv_heads, slots]");
    expect(planes.k_scale.dtype == ninferno::DType::FP32 && planes.k_scale.ne[0] == 1 &&
               planes.k_scale.ne[1] == 19 && planes.k_scale.ne[2] == 2 &&
               planes.k_scale.ne[3] == 3 && planes.v_scale.ne[1] == 19,
           "FP8 ring scale planes are FP32 [1, capacity, kv_heads, slots]");
    expect(pool.ring_planes(1, 0).k_scale.ne[1] == 5, "second FP8 ring group has its own scales");
    expect(q36::state_image_transfer_work(planned.layout.host).payload_bytes ==
               7U * 2U + 2U * 3U * (8U * 19U * 2U + 19U * 2U * 4U) +
                   2U * (16U * 5U * 1U + 5U * 1U * 4U),
           "FP8 ring transfer payload counts codes and scales");
    expect(q36::state_image_transfer_work(planned.layout.host).copy_operations == 1U + 4U * 4U,
           "FP8 ring transfer copies four planes per layer");
    PlannedPool bf16 = plan_pool(false, 3, false, true, false, false);
    expect(planned.bytes < bf16.bytes, "FP8 rings take fewer bytes than BF16 rings");

    fill_slot(pool, 0, 0x05, device.stream);
    fill_slot(pool, 1, 0x33, device.stream);
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_slot(pool, 2, 0x05, "FP8 ring pool D2D destination");
    expect_slot(pool, 1, 0x33, "FP8 ring pool D2D isolation");
    pool.zero_slot(2, device.stream);
    pool.copy_rings(1, 0, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 2, "FP8 ring pool zero");
    for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
        for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
            const auto tag = static_cast<unsigned char>(0x33 + 0x50 + 8 * group + layer);
            expect_bytes(pool.ring_planes(group, layer).v_scale.slice(3, 0, 1),
                         static_cast<unsigned char>(tag + 0xC0), "copy_rings V scale");
        }
    }
}

// One slot's plane [inner, capacity, kv_heads]: the rows in `live` hold `inside`, every other row
// `outside`.
void expect_rows(const ninferno::Tensor& plane, std::uint32_t capacity,
                 const std::vector<std::uint32_t>& live, unsigned char inside,
                 unsigned char outside, std::string_view label) {
    std::vector<unsigned char> host(plane.bytes());
    CUDA_CHECK(cudaMemcpy(host.data(), plane.data, host.size(), cudaMemcpyDeviceToHost));
    const auto heads     = static_cast<std::size_t>(plane.ne[2]);
    const std::size_t row = host.size() / (capacity * heads);
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::uint32_t r = 0; r < capacity; ++r) {
            const bool in = std::find(live.begin(), live.end(), r) != live.end();
            for (std::size_t b = 0; b < row; ++b) {
                if (host[(head * capacity + r) * row + b] != (in ? inside : outside)) {
                    ++failures;
                    std::cerr << "FAIL: " << label << " row " << r << " head " << head << '\n';
                    return;
                }
            }
        }
    }
}

// A checkpoint's Host round trip with its frontier: a ring moves the rows of its last `window`
// positions (wrapping at the capacity; fewer at a short frontier) and leaves every other row of
// the destination as it was; the hidden moves whole.
void test_ring_live_rows(ninferno::DeviceContext& device, bool fp8) {
    PlannedPool planned = plan_pool(false, 2, false, true, false, fp8, true);
    ninferno::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    q36::HostStatePool host(planned.layout.host, 1);
    const auto handle = host.allocate();
    expect(handle.has_value(), "live-row Host slot");
    const auto work = q36::state_image_transfer_work(planned.layout.host);
    expect(work.payload_bytes == (fp8 ? 7U * 2U + 2U * 3U * (8U * 6U * 2U + 6U * 2U * 4U) +
                                            2U * (16U * 2U + 2U * 4U)
                                      : 7U * 2U + 2U * 3U * (8U * 6U * 2U * 2U) +
                                            2U * (16U * 2U * 2U)),
           "a windowed ring's transfer prices its window's rows");
    expect(work.copy_operations == 1U + (fp8 ? 4U : 2U) * 2U * (3U + 1U),
           "a windowed ring's transfer prices two copies a plane");
    // Group 0: capacity 19, window 6; group 1: capacity 5, window 2.
    const struct {
        std::uint64_t frontier;
        std::vector<std::uint32_t> rows[2];
    } cases[] = {
        {.frontier = 23, .rows = {{17, 18, 0, 1, 2, 3}, {1, 2}}}, // wraps in both groups
        {.frontier = 4, .rows = {{0, 1, 2, 3}, {2, 3}}},          // shorter than the window
        {.frontier = 12, .rows = {{6, 7, 8, 9, 10, 11}, {0, 1}}},
    };
    for (const auto& c : cases) {
        fill_slot(pool, 0, 0x11, device.stream);
        fill_slot(pool, 1, 0x47, device.stream);
        pool.copy_to_host(0, host.writable_view(*handle), device.stream, c.frontier);
        pool.copy_from_host(host.view(*handle), 1, device.stream, c.frontier);
        device.synchronize();
        const std::string label = "live rows at frontier " + std::to_string(c.frontier);
        expect_bytes(pool.continuation_hidden_slot(1), 0x11 + 0x20, label + ": hidden");
        for (std::size_t group = 0; group < pool.ring_groups(); ++group) {
            const std::uint32_t capacity = pool.ring_spec(group).capacity;
            for (std::uint32_t layer = 0; layer < pool.ring_spec(group).layers; ++layer) {
                const auto planes = pool.ring_planes(group, layer);
                const auto in     = static_cast<unsigned char>(0x11 + 0x50 + 8 * group + layer);
                const auto out    = static_cast<unsigned char>(0x47 + 0x50 + 8 * group + layer);
                expect_rows(planes.k.slice(3, 1, 1), capacity, c.rows[group], in, out,
                            label + ": K");
                expect_rows(planes.v.slice(3, 1, 1), capacity, c.rows[group],
                            static_cast<unsigned char>(in + 0x40),
                            static_cast<unsigned char>(out + 0x40), label + ": V");
                if (!fp8) { continue; }
                expect_rows(planes.k_scale.slice(3, 1, 1), capacity, c.rows[group],
                            static_cast<unsigned char>(in + 0x80),
                            static_cast<unsigned char>(out + 0x80), label + ": K scale");
                expect_rows(planes.v_scale.slice(3, 1, 1), capacity, c.rows[group],
                            static_cast<unsigned char>(in + 0xC0),
                            static_cast<unsigned char>(out + 0xC0), label + ": V scale");
            }
        }
    }
    // Without a frontier every row moves.
    fill_slot(pool, 0, 0x11, device.stream);
    fill_slot(pool, 1, 0x47, device.stream);
    pool.copy_to_host(0, host.writable_view(*handle), device.stream);
    pool.copy_from_host(host.view(*handle), 1, device.stream);
    device.synchronize();
    expect_slot(pool, 1, 0x11, "every row without a frontier");
}

// Rings in pages (KvRingSpec::table_blocks), written and read by position through their table as
// the attention does: what each slot operation and a call past a capture leave where it is looked
// for.
struct PagedRings {
    static constexpr std::uint32_t kWindow = 100, kRows = 192, kSpare = 2, kBlocks = 513;
    static constexpr std::int32_t kSlots = 3;

    PlannedPool planned;
    ninferno::DeviceArena arena;
    q36::StateImageDevicePool pool;
    ninferno::DeviceContext& device;

    static PlannedPool plan(bool fp8, std::uint32_t pool_pages, std::uint32_t rows) {
        q36::StateImageSpec spec{.linear = {.layers = 0, .slot_count = kSlots},
                                 .hidden = 7,
                                 .rings  = {{.layers       = 2,
                                             .capacity     = rows,
                                             .kv_heads     = 2,
                                             .head_dim     = 8,
                                             .fp8          = fp8,
                                             .window       = kWindow,
                                             .table_blocks = kBlocks,
                                             .pool_pages   = pool_pages,
                                             .spare_pages  = kSpare}}};
        ninferno::LayoutBuilder builder;
        q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
        return {.layout = std::move(layout), .bytes = builder.finish(256)};
    }

    PagedRings(ninferno::DeviceContext& context, bool fp8, std::uint32_t pool_pages,
               std::uint32_t rows = kRows)
        : planned(plan(fp8, pool_pages, rows)), arena(planned.bytes),
          pool({arena.base(), arena.capacity()}, planned.layout), device(context) {
        pool.zero_all(device.stream);
        pool.write_tables_on(device.stream);
    }

    // The pages of the slots' blocks, each of them once: none belongs to two slots.
    [[nodiscard]] bool apart() {
        std::vector<std::int32_t> all;
        for (std::int32_t slot = 0; slot < kSlots; ++slot) {
            if (pool.ring_pages(slot) == 0) { continue; }
            const std::vector<std::int32_t> blocks = table(slot);
            all.insert(all.end(), blocks.begin(), blocks.begin() + pool.ring_pages(slot));
        }
        std::sort(all.begin(), all.end());
        return std::adjacent_find(all.begin(), all.end()) == all.end() &&
               all.size() == pool.ring_pool_held();
    }

    [[nodiscard]] std::vector<std::int32_t> table(std::int32_t slot) {
        device.synchronize();
        std::vector<std::int32_t> out(kBlocks);
        CUDA_CHECK(cudaMemcpy(out.data(), pool.ring_table(0).slice(1, slot, 1).data,
                              out.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        return out;
    }

    // Each row [begin, end) of `slot` in every plane, layer and head: a byte of its own.
    template <class Visit>
    void visit(std::int32_t slot, std::uint32_t begin, std::uint32_t end, bool write,
               const Visit& row_bytes) {
        const std::vector<std::int32_t> blocks = table(slot);
        for (std::uint32_t layer = 0; layer < 2; ++layer) {
            const auto planes = pool.ring_planes(0, layer);
            int index         = 0;
            for (const ninferno::Tensor* plane :
                 {&planes.k, &planes.v, &planes.k_scale, &planes.v_scale}) {
                ++index;
                if (plane->data == nullptr) { continue; }
                std::vector<unsigned char> host(plane->bytes());
                CUDA_CHECK(
                    cudaMemcpy(host.data(), plane->data, host.size(), cudaMemcpyDeviceToHost));
                const std::size_t pages = plane->ne[2];
                const std::size_t row   = host.size() / (64 * pages * 2);
                for (std::size_t head = 0; head < 2; ++head) {
                    for (std::uint32_t p = begin; p < end; ++p) {
                        const std::size_t at = head * 64 * pages +
                                               static_cast<std::size_t>(blocks[p / 64]) * 64 +
                                               p % 64;
                        row_bytes(p, static_cast<unsigned>(p * 7 + layer * 31 + index * 57 + head),
                                  host.data() + at * row, row);
                    }
                }
                if (write) {
                    CUDA_CHECK(
                        cudaMemcpy(plane->data, host.data(), host.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaStreamSynchronize(nullptr));
                }
            }
        }
    }

    void write(std::int32_t slot, std::uint32_t begin, std::uint32_t end, unsigned tag = 0) {
        visit(slot, begin, end, true,
              [&](std::uint32_t, unsigned value, unsigned char* to, std::size_t n) {
                  std::fill(to, to + n, static_cast<unsigned char>(value + tag));
              });
    }

    void expect_held(std::int32_t slot, std::uint32_t begin, std::uint32_t end,
                     const std::string& label, unsigned tag = 0) {
        std::uint32_t wrong = 0, first = 0;
        visit(slot, begin, end, false,
              [&](std::uint32_t p, unsigned value, unsigned char* at, std::size_t n) {
                  for (std::size_t i = 0; i < n; ++i) {
                      if (at[i] == static_cast<unsigned char>(value + tag)) { continue; }
                      if (wrong++ == 0) { first = p; }
                      return;
                  }
              });
        expect(wrong == 0, label + ": " + std::to_string(wrong) + " rows differ, the first at " +
                               std::to_string(first));
    }
};

void test_scattered_pages(ninferno::DeviceContext& device, bool fp8) {
    PagedRings rings(device, fp8, 12, 256);
    for (std::uint32_t n = 1; n <= 4; ++n)
        for (int slot = 0; slot < 3; slot++) {
            expect(rings.pool.resize_rings(slot, n), "interleaved pages for all three slots");
        }
    rings.write(0, 0, 256);
    rings.write(1, 0, 256, 57);
    rings.write(2, 0, 256, 93);
    rings.pool.copy_rings(0, 1, device.stream);
    rings.expect_held(1, 0, 256, "all transferred pages");
    rings.pool.fill_slot(1, 0xa7, device.stream);
    bool filled = true;
    rings.visit(1, 0, 256, false, [&](std::uint32_t, unsigned, unsigned char* at, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) filled = filled && at[i] == 0xa7;
    });
    expect(filled, "every held code and scale byte set");
    rings.expect_held(0, 0, 256, "other pages after reset");
    rings.expect_held(2, 0, 256, "neighbour of each written page", 93);
}

void test_paged_rings(ninferno::DeviceContext& device, bool fp8) {
    PagedRings rings(device, fp8, 9);
    auto& pool = rings.pool;
    for (std::int32_t slot = 0; slot < PagedRings::kSlots; ++slot) {
        expect(pool.resize_rings(slot, 3), "a pool of whole rings has one for every slot");
        const std::vector<std::int32_t> blocks = rings.table(slot);
        for (std::uint32_t b = 0; b < PagedRings::kBlocks; ++b) {
            expect(blocks[b] == slot * 3 + static_cast<std::int32_t>(b % 3),
                   "a slot's blocks go round its own pages");
        }
    }
    const std::string kind = fp8 ? "FP8 pages" : "BF16 pages";
    // Two lanes that wrap at different places; a fork; a Host replica of the window.
    rings.write(0, 0, 400);
    rings.write(1, 0, 777, 99);
    rings.expect_held(0, 400 - 192, 400, kind + ": the last rows of a ring");
    pool.copy_slot(0, 2, device.stream);
    rings.expect_held(2, 400 - 192, 400, kind + ": a fork");
    rings.expect_held(1, 777 - 192, 777, kind + ": the neighbour of a fork", 99);
    q36::HostStatePool host(rings.planned.layout.host, 1);
    const auto handle = host.allocate();
    pool.copy_to_host(0, host.writable_view(*handle), device.stream, 400);
    pool.zero_slot(2, device.stream);
    rings.expect_held(0, 400 - 192, 400, kind + ": the neighbour of a cleared slot");
    pool.copy_from_host(host.view(*handle), 2, device.stream, 400);
    rings.expect_held(2, 300, 400, kind + ": the window from the Host");
    rings.expect_held(1, 777 - 192, 777, kind + ": the neighbour of a restored slot", 99);
    // A sequence that ran to 400 past its capture at 380 goes on with the rows after it.
    pool.zero_slot(2, device.stream);
    pool.copy_slot(0, 2, device.stream, 380);
    rings.expect_held(2, 400 - 192, 400, kind + ": a fork past its capture");
    // A checkpoint stays at its frontier: the window, and a slot with pages for it alone.
    pool.zero_slot(2, device.stream);
    pool.copy_checkpoint(0, 2, device.stream, 400);
    rings.expect_held(2, 300, 400, kind + ": the window within the card");
    rings.write(0, 0, 100);
    expect(pool.resize_rings(2, 2), "a smaller ring");
    pool.copy_checkpoint(0, 2, device.stream, 100);
    rings.expect_held(2, 0, 100, kind + ": a checkpoint of two pages from a ring of three");
    rings.expect_held(1, 777 - 192, 777, kind + ": the neighbour of both", 99);
    expect(pool.resize_rings(2, 3), "a whole ring again");
    rings.write(0, 0, 400);

    // A call of [380, 620) past captures at 400 and 470: its last block, [576, 620), has the place
    // of the oldest, read from 301 on.
    expect(pool.ring_rows(0, 0) == 192, "a ring keeps its capacity");
    pool.widen_rings(0, 400, 620);
    expect(pool.ring_rows(0, 0) == 620 - 301 && pool.ring_rows(0, 1) == 192,
           "a wide ring keeps the window below its first capture");
    rings.write(0, 380, 620);
    rings.expect_held(0, 301, 620, kind + ": a wide ring");
    rings.expect_held(1, 777 - 192, 777, kind + ": the neighbour of a wide ring", 99);
    // The capture takes the slot: another lane may fork from it before the first goes on.
    pool.copy_rings(0, 1, device.stream);
    rings.expect_held(1, 301, 400, kind + ": a fork of a capture");
    pool.copy_rings(0, 2, device.stream);
    pool.pass_wide_rings(0, 2);
    rings.expect_held(0, 301, 400, kind + ": the capture");
    rings.expect_held(2, 301, 620, kind + ": the fork that goes on");
    rings.write(0, 400, 450, 5); // a lane that goes on from the capture takes nothing from the fork
    rings.expect_held(2, 301, 620, kind + ": the fork beside a lane on its capture");
    pool.narrow_rings(2, 470);
    rings.expect_held(2, 371, 620, kind + ": at the second capture");
    pool.narrow_rings(2, 620);
    // (a block behind the window goes whole)
    rings.expect_held(2, 620 - PagedRings::kWindow, 620, kind + ": at the call's end");
    expect(pool.ring_rows(0, 2) == 192 && rings.apart(), "no page is lent");

    // Two lanes read prompts over captures in turn. While the first has stops to take the other's
    // calls pass none, so the lent pages stay its own: a call that asked for them is an error, and
    // changes nothing.
    const auto widens = [&](std::int32_t slot, std::uint64_t first, std::uint64_t end) {
        try {
            pool.widen_rings(slot, first, end);
        } catch (const std::logic_error&) { return false; }
        return true;
    };
    pool.zero_all(device.stream);
    rings.write(0, 0, 400);
    rings.write(1, 0, 500, 41);
    expect(widens(0, 420, 640), "the first lane's call past a capture");
    rings.write(0, 400, 640);
    expect(!widens(1, 520, 740), "no other lane takes the lent pages meanwhile");
    rings.write(1, 500, 520, 41); // the other lane's call ends at its capture
    rings.expect_held(0, 321, 640, kind + ": the first lane beside the other's call");
    pool.narrow_rings(0, 640);
    rings.expect_held(0, 640 - PagedRings::kWindow, 640, kind + ": the first lane's end");
    expect(widens(1, 540, 760), "then the other lane's call past a capture");
    rings.write(1, 520, 760, 41);
    rings.expect_held(1, 441, 760, kind + ": the other lane's rows", 41);
    pool.narrow_rings(1, 760);
    rings.expect_held(1, 760 - PagedRings::kWindow, 760, kind + ": the other lane's end", 41);
    rings.expect_held(0, 640 - PagedRings::kWindow, 640, kind + ": the first lane after it");

    // A request that ends at its capture gives them back, and what it read stays.
    rings.write(2, 0, 620);
    const std::vector<std::int32_t> before = rings.table(2);
    for (std::size_t i = 3; i < before.size(); ++i) {
        expect(before[i] == before[i % 3], "all periods up to the partial final block");
    }
    pool.widen_rings(2, 640, 820);
    rings.write(2, 620, 820);
    pool.release_wide_rings();
    expect(rings.table(2) == before, "a released ring's blocks are in place");
    rings.expect_held(2, 541, 640, kind + ": what a released ring had read");
    // A call its ring holds as it is.
    pool.widen_rings(2, 830, 850);
    expect(rings.table(2) == before && pool.ring_rows(0, 2) == 192,
           "a call that leaves little past a capture needs no lent page");
    expect(!widens(2, 830, 1100), "a call that needs more than the lent pages is refused");

    // The pages hold as many rows as they have wherever a capture falls in one.
    constexpr std::uint32_t kPast = PagedRings::kRows + PagedRings::kSpare * 64 - 99;
    bool fit                      = true;
    for (std::uint32_t first = 320; first < 384; ++first) {
        rings.write(2, first - 100, first);
        fit = fit && widens(2, first, first + kPast);
        rings.write(2, first, first + kPast);
        rings.expect_held(2, first - 99, first + kPast, kind + ": as wide as the pages");
        pool.narrow_rings(2, first + 1);
        rings.expect_held(2, first - 98, first + kPast, kind + ": a position further");
        pool.narrow_rings(2, first + kPast);
        rings.expect_held(2, first + kPast - PagedRings::kWindow, first + kPast,
                          kind + ": the end of a call as wide as the pages");
        pool.release_wide_rings();
        fit = fit && !widens(2, first, first + kPast + 1);
    }
    expect(fit && rings.apart(),
           "a call may leave that many columns past any capture, and no more");
    for (std::int32_t slot = 0; slot < PagedRings::kSlots; ++slot) { pool.drop_rings(slot); }
    expect(pool.ring_pool_held() == 0, "every page is back");
}

// Slots that share fewer pages than a whole ring each.
void test_shared_rings(ninferno::DeviceContext& device, bool fp8) {
    PagedRings rings(device, fp8, 5);
    auto& pool             = rings.pool;
    const std::string kind = fp8 ? "shared FP8 pages" : "shared BF16 pages";
    expect(pool.resize_rings(0, 1) && pool.resize_rings(1, 1) && pool.resize_rings(2, 1),
           "a page for each");
    rings.write(0, 0, 60);
    rings.write(1, 0, 64, 17);
    rings.write(2, 0, 10, 29);
    expect(pool.resize_rings(0, 2), "a ring grows");
    rings.write(0, 60, 128);
    rings.expect_held(0, 0, 128, kind + ": a ring that grew");
    expect(!pool.resize_rings(1, 3) && pool.ring_pages(1) == 1 && pool.ring_pool_held() == 4,
           "a ring that cannot have its pages gets none");
    bool refused = false;
    try {
        pool.widen_rings(0, 100, 140);
    } catch (const std::logic_error&) { refused = true; }
    expect(refused, "a prompt's call past its pages is an error");

    // A capture at 60: the first page goes to it, the sequence keeps its later one with its rows.
    pool.drop_rings(2);
    expect(pool.resize_rings(2, 1), "the capture's page");
    pool.hand_over_rings(0, 2);
    pool.copy_rings(0, 2, device.stream);
    expect(pool.ring_pages(0) == 1 && pool.ring_pages(2) == 2, "the later page changed hands");
    rings.expect_held(0, 0, 60, kind + ": the capture");
    rings.expect_held(2, 0, 128, kind + ": the sequence that goes on");
    rings.expect_held(1, 0, 64, kind + ": the neighbour", 17);
    pool.hand_over_rings(2, 0); // the capture is given up
    rings.expect_held(0, 0, 128, kind + ": a sequence whose capture was given up");

    // Whole at last, it goes round its pages, whatever their order.
    pool.drop_rings(2);
    pool.drop_rings(1);
    expect(pool.resize_rings(0, 3) && pool.resize_rings(1, 2), "the pages of those that left");
    rings.write(1, 0, 128, 53);
    rings.write(0, 128, 500);
    rings.expect_held(0, 500 - 192, 500, kind + ": a whole ring");
    rings.expect_held(1, 0, 128, kind + ": beside it", 53);
    expect(rings.apart(), "no page is of two slots");
    // Its lent pages take places in it, and what they replace is another's.
    pool.widen_rings(0, 520, 740);
    rings.write(0, 500, 740);
    pool.narrow_rings(0, 740);
    rings.expect_held(0, 740 - PagedRings::kWindow, 740, kind + ": after a wide call");
    rings.write(0, 740, 1000);
    rings.expect_held(0, 1000 - 192, 1000, kind + ": round the new pages");
    pool.drop_rings(1);
    expect(pool.resize_rings(2, 2), "the freed pages");
    rings.write(2, 0, 128, 71);
    rings.expect_held(2, 0, 128, kind + ": on the freed pages", 71);
    rings.expect_held(0, 1000 - 192, 1000, kind + ": the ring beside them");
    expect(rings.apart(), "nor after a wide call");
    pool.drop_rings(0);
    pool.drop_rings(2);
    expect(pool.ring_pool_held() == 0, "every page is back");
}

// A DFlash local ring moves the rows its sequence has written, over the card and through the Host,
// and leaves what the destination held past them; a full ring moves whole.
void test_dflash_live_rows(ninferno::DeviceContext& device, bool int8) {
    constexpr std::uint32_t kCapacity = 100;
    constexpr std::int32_t kHeads = 3, kDim = 128;
    ninferno::LayoutBuilder builder;
    const q36::StateImageSpec spec{.linear       = {.layers = 0, .slot_count = 3},
                                   .hidden       = 7,
                                   .dflash_local = q36::DFlashLocalStateSpec{.layers   = 2,
                                                                             .capacity = kCapacity,
                                                                             .kv_heads = kHeads,
                                                                             .head_dim = kDim,
                                                                             .int8     = int8}};
    const auto layout = q36::plan_state_image_device_pool(builder, spec);
    ninferno::DeviceArena arena(builder.finish(256));
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, layout);
    q36::HostStatePool host(layout.host, 1);
    const auto key          = host.allocate().value();
    // Exercise the middle slot, including unused rows and scales.
    fill_slot(pool, 0, 0x24, device.stream);
    fill_slot(pool, 2, 0x45, device.stream);
    pool.fill_slot(1, 0x97, device.stream);
    device.synchronize();
    for (std::uint32_t i = 0; i < pool.dflash_local()->layer_count(); i++) {
        const auto view = pool.dflash_local()->layer_view(i);
        expect_bytes(view.k.slice(3, 1, 1), 0x97, "DFlash local K reset");
        expect_bytes(view.v.slice(3, 1, 1), 0x97, "DFlash local V reset");
    }
    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 1, "DFlash slot cleared");
    expect_slot(pool, 0, 0x24, "DFlash preceding slot remains intact");
    expect_slot(pool, 2, 0x45, "DFlash following slot remains intact");
    for (const std::uint32_t frontier : {0U, 1U, 17U, 64U, 99U, 100U, 350U}) {
        // Three heads leave a fractional pitch for the int8 codes.
        const auto commands = frontier == 0 ? 0U : int8 && frontier < kCapacity ? 6U : 2U;
        expect(q36::state_image_transfer_work(layout.host, frontier).copy_operations ==
                   1U + commands,
               "DFlash local DMA count");
    }
    const std::size_t rows  = pool.dflash_local()->padded_capacity();
    const std::size_t codes = kDim * (int8 ? 1 : 2), scales = int8 ? kDim / 64 * 2 : 0;
    const auto check = [&](std::int32_t slot, std::uint32_t live, std::string_view label) {
        for (std::uint32_t layer = 0; layer < 2; ++layer) {
            const auto view = pool.dflash_local()->layer_view(layer);
            for (const auto& [plane, tag] : {std::pair(view.k, 0x30U), std::pair(view.v, 0x40U)}) {
                const ninferno::Tensor part = plane.slice(3, slot, 1);
                std::vector<unsigned char> bytes(part.bytes());
                CUDA_CHECK(
                    cudaMemcpy(bytes.data(), part.data, bytes.size(), cudaMemcpyDeviceToHost));
                bool same = bytes.size() == (codes + scales) * rows * kHeads;
                for (std::size_t i = 0; same && i < bytes.size(); ++i) {
                    const std::size_t head = codes * rows * kHeads;
                    const std::size_t row =
                        i < head ? i / codes % rows : (i - head) / scales % rows;
                    const unsigned want = live >= kCapacity || row < live ? 0x11U : 0x52U;
                    same                = bytes[i] == want + tag + layer;
                }
                expect(same, label);
            }
        }
    };
    for (const std::uint32_t frontier : {1U, 3U, 63U, 64U, 65U, 99U, 100U, 350U}) {
        const std::size_t moved =
            2U * 2U * (codes + scales) * kHeads * std::min(frontier, kCapacity);
        const auto whole = q36::state_image_transfer_work(layout.host).payload_bytes;
        const auto part  = q36::state_image_transfer_work(layout.host, frontier).payload_bytes;
        expect(frontier < kCapacity ? part >= moved && part < whole : part == whole,
               "a copy is priced by the rows it moves");
        fill_slot(pool, 0, 0x11, device.stream);
        fill_slot(pool, 1, 0x52, device.stream);
        fill_slot(pool, 2, 0x52, device.stream);
        pool.copy_slot(0, 1, device.stream, frontier);
        pool.copy_dflash_local(0, 2, device.stream, frontier);
        device.synchronize();
        check(1, frontier, "a DFlash ring copied with its state");
        check(2, frontier, "a DFlash ring copied alone");
        pool.copy_to_host(0, host.writable_view(key), device.stream, frontier);
        fill_slot(pool, 1, 0x52, device.stream);
        pool.copy_from_host(host.view(key), 1, device.stream, frontier);
        device.synchronize();
        check(1, frontier, "a DFlash ring through the Host");
        check(0, kCapacity, "the source of the copies");
    }
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);

    ninferno::DeviceContext device(0);
    PlannedPool planned = plan_pool(true);
    ninferno::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);

    expect(pool.slot_count() == 4, "StateImage slot count");
    expect(pool.linear().layer_count() == 2, "StateImage Linear Attention layer count");
    expect(pool.continuation_hidden_slot(0).dtype == ninferno::DType::BF16 &&
               pool.continuation_hidden_slot(0).ne[0] == 7,
           "StateImage continuation hidden geometry");
    expect(pool.dflash_local() != nullptr && pool.dflash_local()->layer_count() == 2 &&
               pool.dflash_local()->lane_capacity() == 4,
           "StateImage DFlash local geometry");
    expect(pool.has_linear() && pool.linear().layer_count() == 2 &&
               pool.continuation_hidden_slot(0).ne[0] == 7,
           "StateImage slot exposes every fixed component");

    fill_slot(pool, 0, 0x11, device.stream);
    fill_slot(pool, 1, 0x52, device.stream);
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_slot(pool, 0, 0x11, "StateImage D2D source isolation");
    expect_slot(pool, 2, 0x11, "StateImage D2D complete destination");

    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 1, "StateImage zero complete destination");
    expect_slot(pool, 0, 0x11, "StateImage zero source isolation");

    test_linear_rows(device);
    test_host_roundtrip(false, device);
    test_host_roundtrip(true, device);
    test_host_roundtrip(true, device, true);

    test_dflash_live_rows(device, false);
    test_dflash_live_rows(device, true);
    test_rings(device);
    test_host_roundtrip(false, device, false, true, false);
    test_host_roundtrip(true, device, false, true, true);
    test_fp8_rings(device);
    test_host_roundtrip(false, device, false, true, false, true);
    test_ring_live_rows(device, false);
    test_ring_live_rows(device, true);
    test_paged_rings(device, false);
    test_shared_rings(device, false);
    test_paged_rings(device, true);
    test_shared_rings(device, true);
    test_scattered_pages(device, false);
    test_scattered_pages(device, true);

    return failures == 0 ? 0 : 1;
}
