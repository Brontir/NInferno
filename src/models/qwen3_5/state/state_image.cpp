#include "models/qwen3_5/state/state_image.h"

#include "core/checked.h"
#include "core/device.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5 {
namespace {

constexpr std::size_t kStateImageAlignment = 256;

std::uint32_t padded_dflash_capacity(std::uint32_t capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("StateImage DFlash capacity must be positive");
    }
    constexpr std::uint64_t alignment = 128;
    const std::uint64_t padded =
        (static_cast<std::uint64_t>(capacity) + alignment - 1U) & ~(alignment - 1U);
    if (padded > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("StateImage DFlash padded capacity exceeds int32");
    }
    return static_cast<std::uint32_t>(padded);
}

bool same_linear_spec(const LinearAttentionStatePoolSpec& left,
                      const LinearAttentionStatePoolSpec& right) noexcept {
    return left.layers == right.layers && left.conv_channels == right.conv_channels &&
           left.conv_width == right.conv_width && left.value_heads == right.value_heads &&
           left.value_head_dim == right.value_head_dim && left.key_head_dim == right.key_head_dim &&
           left.slot_count == right.slot_count && left.conv_dtype == right.conv_dtype &&
           left.recurrent_dtype == right.recurrent_dtype;
}

bool same_dflash_spec(const std::optional<DFlashLocalStateSpec>& left,
                      const std::optional<DFlashLocalStateSpec>& right) noexcept {
    if (left.has_value() != right.has_value()) { return false; }
    if (!left) { return true; }
    return left->layers == right->layers && left->capacity == right->capacity &&
           left->kv_heads == right->kv_heads && left->head_dim == right->head_dim &&
           left->int8 == right->int8;
}

bool same_region(const LayoutRegion& left, const LayoutRegion& right) noexcept;

bool same_rings(const std::vector<KvRingHostLayout>& left,
                const std::vector<KvRingHostLayout>& right) noexcept {
    if (left.size() != right.size()) { return false; }
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!same_region(left[i].k, right[i].k) || !same_region(left[i].v, right[i].v) ||
            left[i].layer_bytes != right[i].layer_bytes ||
            !same_region(left[i].k_scale, right[i].k_scale) ||
            !same_region(left[i].v_scale, right[i].v_scale) ||
            left[i].scale_layer_bytes != right[i].scale_layer_bytes) {
            return false;
        }
    }
    return true;
}

bool same_region(const LayoutRegion& left, const LayoutRegion& right) noexcept {
    return left.offset == right.offset && left.bytes == right.bytes &&
           left.alignment == right.alignment;
}

bool same_optional_region(const std::optional<LayoutRegion>& left,
                          const std::optional<LayoutRegion>& right) noexcept {
    return left.has_value() == right.has_value() && (!left || same_region(*left, *right));
}

bool same_host_layout(const StateImageHostLayout& left,
                      const StateImageHostLayout& right) noexcept {
    return same_linear_spec(left.spec.linear, right.spec.linear) &&
           left.spec.hidden == right.spec.hidden &&
           same_dflash_spec(left.spec.dflash_local, right.spec.dflash_local) &&
           same_region(left.linear_conv, right.linear_conv) &&
           left.linear_conv_layer_bytes == right.linear_conv_layer_bytes &&
           same_region(left.linear_recurrent, right.linear_recurrent) &&
           left.linear_recurrent_layer_bytes == right.linear_recurrent_layer_bytes &&
           same_region(left.continuation_hidden, right.continuation_hidden) &&
           same_optional_region(left.dflash_local_k, right.dflash_local_k) &&
           same_optional_region(left.dflash_local_v, right.dflash_local_v) &&
           left.dflash_local_layer_bytes == right.dflash_local_layer_bytes &&
           left.spec.rings == right.spec.rings && same_rings(left.rings, right.rings) &&
           left.spec.history == right.spec.history &&
           same_optional_region(left.history, right.history) &&
           left.image_bytes == right.image_bytes;
}

// One slot of a ring layer: its K (or V) plane [head_dim, capacity, kv_heads].
Tensor ring_slot_shape(const KvRingSpec& ring) {
    return Tensor(nullptr, ring.fp8 ? ops::kGemma4RowDtype : DType::BF16,
                  {ring.head_dim, static_cast<std::int32_t>(ring.capacity), ring.kv_heads});
}

// One slot of an FP8 ring layer's K (or V) scale plane [1, capacity, kv_heads].
Tensor ring_scale_slot_shape(const KvRingSpec& ring) {
    return Tensor(nullptr, DType::FP32, {1, static_cast<std::int32_t>(ring.capacity), ring.kv_heads});
}

StateImageHostLayout plan_host_state_image(const StateImageSpec& spec) {
    if (spec.linear.slot_count <= 0 || spec.hidden <= 0 ||
        (spec.linear.layers != 0 &&
         (spec.linear.conv_channels <= 0 || spec.linear.conv_width <= 0 ||
          spec.linear.value_heads <= 0 || spec.linear.value_head_dim <= 0 ||
          spec.linear.key_head_dim <= 0 ||
          (spec.linear.conv_dtype != DType::BF16 && spec.linear.conv_dtype != DType::FP32) ||
          (spec.linear.recurrent_dtype != DType::BF16 &&
           spec.linear.recurrent_dtype != DType::FP16 &&
           spec.linear.recurrent_dtype != DType::FP32)))) {
        throw std::invalid_argument("StateImage host geometry is invalid");
    }
    for (const KvRingSpec& ring : spec.rings) {
        if (ring.layers == 0 || ring.kv_heads <= 0 || ring.head_dim <= 0 || ring.capacity == 0 ||
            ring.capacity > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("StateImage ring geometry is invalid");
        }
        if (ring.paged() ? ring.capacity % kPagedKVPageSize != 0 || ring.window == 0 ||
                               ring.window > ring.capacity
                         : ring.spare_pages != 0) {
            throw std::invalid_argument("StateImage ring pages are invalid");
        }
    }
    if (spec.dflash_local && (spec.dflash_local->layers == 0 || spec.dflash_local->kv_heads <= 0 ||
                              spec.dflash_local->head_dim <= 0)) {
        throw std::invalid_argument("StateImage host DFlash geometry is invalid");
    }
    if (spec.history && (spec.history->channels <= 0 || spec.history->rows <= 0)) {
        throw std::invalid_argument("StateImage history geometry is invalid");
    }

    LayoutBuilder builder;
    StateImageHostLayout host;
    host.spec = spec;
    if (spec.linear.layers != 0) {
        const Tensor conv_slot(nullptr, spec.linear.conv_dtype,
                               {spec.linear.conv_channels, spec.linear.conv_width});
        const Tensor recurrent_slot(
            nullptr, spec.linear.recurrent_dtype,
            {spec.linear.key_head_dim, spec.linear.value_head_dim, spec.linear.value_heads});
        host.linear_conv_layer_bytes = conv_slot.bytes();
        host.linear_conv = builder.add(checked_mul(host.linear_conv_layer_bytes, spec.linear.layers,
                                                   "StateImage host convolution bytes overflow"),
                                       kStateImageAlignment, "StateImage host convolution");
        host.linear_recurrent_layer_bytes = recurrent_slot.bytes();
        host.linear_recurrent =
            builder.add(checked_mul(host.linear_recurrent_layer_bytes, spec.linear.layers,
                                    "StateImage host recurrent bytes overflow"),
                        kStateImageAlignment, "StateImage host recurrent");
    }
    const Tensor hidden_slot(nullptr, DType::BF16, {spec.hidden});
    host.continuation_hidden = builder.add(hidden_slot.bytes(), kStateImageAlignment,
                                           "StateImage host continuation hidden");
    if (spec.dflash_local) {
        const bool int8 = spec.dflash_local->int8;
        const Tensor local_slot(
            nullptr, int8 ? DType::I8 : DType::BF16,
            {int8 ? cyclic_kv_int8_row_bytes(spec.dflash_local->head_dim)
                  : spec.dflash_local->head_dim,
             static_cast<std::int32_t>(padded_dflash_capacity(spec.dflash_local->capacity)),
             spec.dflash_local->kv_heads});
        host.dflash_local_layer_bytes = local_slot.bytes();
        const std::size_t component_bytes =
            checked_mul(host.dflash_local_layer_bytes, spec.dflash_local->layers,
                        "StateImage host DFlash local bytes overflow");
        host.dflash_local_k =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local K");
        host.dflash_local_v =
            builder.add(component_bytes, kStateImageAlignment, "StateImage host DFlash local V");
    }
    for (const KvRingSpec& ring : spec.rings) {
        KvRingHostLayout& out = host.rings.emplace_back();
        out.layer_bytes       = ring_slot_shape(ring).bytes();
        const std::size_t component_bytes =
            checked_mul(out.layer_bytes, ring.layers, "StateImage host ring bytes overflow");
        out.k = builder.add(component_bytes, kStateImageAlignment, "StateImage host ring K");
        out.v = builder.add(component_bytes, kStateImageAlignment, "StateImage host ring V");
        if (ring.fp8) {
            out.scale_layer_bytes = ring_scale_slot_shape(ring).bytes();
            const std::size_t scale_bytes = checked_mul(out.scale_layer_bytes, ring.layers,
                                                        "StateImage host ring scale bytes overflow");
            out.k_scale =
                builder.add(scale_bytes, kStateImageAlignment, "StateImage host ring K scale");
            out.v_scale =
                builder.add(scale_bytes, kStateImageAlignment, "StateImage host ring V scale");
        }
    }
    if (spec.history) {
        const Tensor history_slot(nullptr, DType::FP32,
                                  {spec.history->channels, spec.history->rows});
        host.history =
            builder.add(history_slot.bytes(), kStateImageAlignment, "StateImage host history");
    }
    host.image_bytes = builder.finish(kStateImageAlignment, "StateImage host image");
    return host;
}

std::byte* byte_offset(std::byte* base, std::size_t offset) noexcept { return base + offset; }

const std::byte* byte_offset(const std::byte* base, std::size_t offset) noexcept {
    return base + offset;
}

// A run of ring rows: rows first .. first + count - 1 of every head.
struct RowRun {
    std::size_t first = 0;
    std::size_t count = 0;
};

// The rows of a ring that a later call from `frontier` still reads: its last `window` positions,
// position p in row p % capacity, as one run or two (wrapping). Every row when the ring has no
// window or the frontier is not given.
std::vector<RowRun> live_rows(const KvRingSpec& spec, std::optional<std::uint64_t> frontier) {
    const std::uint64_t capacity = spec.capacity;
    if (!frontier || spec.window == 0 || spec.window >= capacity) {
        return {RowRun{.first = 0, .count = capacity}};
    }
    const std::uint64_t first = *frontier > spec.window ? *frontier - spec.window : 0;
    const std::uint64_t count = *frontier - first;
    if (count == 0) { return {}; }
    const std::uint64_t start = first % capacity;
    if (start + count <= capacity) { return {RowRun{.first = start, .count = count}}; }
    return {RowRun{.first = start, .count = capacity - start},
            RowRun{.first = 0, .count = start + count - capacity}};
}

// One slot's rows of a ring plane: `row` bytes a row, the capacity rows of a head side by side, the
// next head `pitch` bytes on.
struct SlotRows {
    std::byte* data   = nullptr;
    std::size_t row   = 0;
    std::size_t pitch = 0;
    std::size_t heads = 0;
};

SlotRows slot_rows(const KvRingSpec& spec, const Tensor& plane, std::int32_t slot) {
    const std::size_t row = static_cast<std::size_t>(plane.ne[0]) * dtype_size(plane.dtype);
    const auto heads      = static_cast<std::size_t>(spec.kv_heads);
    const std::size_t own = row * spec.capacity;
    auto* const base      = static_cast<std::byte*>(plane.data);
    if (spec.paged()) {
        return {base + static_cast<std::size_t>(slot) * own, row,
                row * static_cast<std::size_t>(plane.ne[1]) * static_cast<std::size_t>(plane.ne[2]),
                heads};
    }
    return {base + static_cast<std::size_t>(slot) * own * heads, row, own, heads};
}

// Copies the runs of rows of every head from one storage of a slot to another: one copy for a whole
// slot whose heads lie side by side in both, else a 2D copy a run.
void copy_ring_rows(const SlotRows& to, const SlotRows& from, std::uint32_t capacity,
                    const std::vector<RowRun>& runs, cudaMemcpyKind kind, cudaStream_t stream) {
    const std::size_t head = from.row * capacity;
    if (runs.size() == 1 && runs.front().first == 0 && runs.front().count == capacity &&
        to.pitch == head && from.pitch == head) {
        CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, head * from.heads, kind, stream));
        return;
    }
    for (const RowRun& run : runs) {
        const std::size_t at = run.first * from.row;
        CUDA_CHECK(cudaMemcpy2DAsync(to.data + at, to.pitch, from.data + at, from.pitch,
                                     run.count * from.row, from.heads, kind, stream));
    }
}

// The same rows of a plane in a Host image, whose heads lie side by side.
SlotRows host_rows(const SlotRows& like, std::byte* data, std::uint32_t capacity) {
    return {data, like.row, like.row * capacity, like.heads};
}

// A ring plane of the Host image, layer after layer, in RingGroup::planes' order.
struct HostPlane {
    std::size_t offset      = 0;
    std::size_t layer_bytes = 0;

    [[nodiscard]] std::size_t at(std::size_t layer) const { return offset + layer * layer_bytes; }
};

std::vector<HostPlane> host_planes(const KvRingHostLayout& host, const KvRingSpec& spec) {
    std::vector<HostPlane> out{{host.k.offset, host.layer_bytes},
                               {host.v.offset, host.layer_bytes}};
    if (spec.fp8) {
        out.push_back({host.k_scale.offset, host.scale_layer_bytes});
        out.push_back({host.v_scale.offset, host.scale_layer_bytes});
    }
    return out;
}

void validate_slot(std::int32_t slot, std::int32_t slot_count, const char* label) {
    if (slot < 0 || slot >= slot_count) { throw std::out_of_range(label); }
}

} // namespace

StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                    const StateImageSpec& spec) {
    if (spec.hidden <= 0) {
        throw std::invalid_argument("StateImage hidden width must be positive");
    }

    StateImageDeviceLayout out;
    if (spec.linear.layers != 0) {
        out.linear = plan_linear_attention_state_pool(builder, spec.linear);
    }
    out.continuation_hidden =
        builder.add_tensor(DType::BF16, {spec.hidden, spec.linear.slot_count}, kStateImageAlignment,
                           "StateImage continuation hidden");
    if (spec.dflash_local) {
        const DFlashLocalStateSpec& dflash = *spec.dflash_local;
        out.dflash_local =
            plan_cyclic_kv_cache(builder, dflash.layers, dflash.capacity, dflash.kv_heads,
                                 dflash.head_dim, spec.linear.slot_count, dflash.int8);
    }
    for (const KvRingSpec& ring : spec.rings) {
        KvRingDeviceLayout& group = out.rings.emplace_back();
        group.spec                = ring;
        const auto add_plane      = [&](DType dtype, std::int32_t width, const char* label) {
            if (!ring.paged()) {
                return builder.add_tensor(dtype,
                                               {width, static_cast<std::int32_t>(ring.capacity),
                                           ring.kv_heads, spec.linear.slot_count},
                                               kStateImageAlignment, label);
            }
            const std::uint64_t pages =
                static_cast<std::uint64_t>(spec.linear.slot_count) * ring.pages() +
                ring.spare_pages;
            if (pages > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                            kPagedKVPageSize) {
                throw std::overflow_error("StateImage ring pages exceed int32 rows");
            }
            return builder.add_tensor(
                dtype, {width, kPagedKVPageSize, static_cast<std::int32_t>(pages), ring.kv_heads},
                kStateImageAlignment, label);
        };
        for (std::uint32_t layer = 0; layer < ring.layers; ++layer) {
            for (auto* plane : {&group.k, &group.v}) {
                plane->push_back(add_plane(ring.fp8 ? ops::kGemma4RowDtype : DType::BF16,
                                           ring.head_dim, "StateImage ring plane"));
            }
            if (!ring.fp8) { continue; }
            for (auto* plane : {&group.k_scale, &group.v_scale}) {
                plane->push_back(add_plane(DType::FP32, 1, "StateImage ring scale plane"));
            }
        }
        if (ring.paged()) {
            group.table = builder.add_tensor(
                DType::I32, {static_cast<std::int32_t>(ring.table_blocks), spec.linear.slot_count},
                kStateImageAlignment, "StateImage ring table");
        }
    }

    if (spec.history) {
        out.history = builder.add_tensor(
            DType::FP32, {spec.history->channels, spec.history->rows, spec.linear.slot_count},
            kStateImageAlignment, "StateImage history plane");
    }
    out.host = plan_host_state_image(spec);
    return out;
}

TransferWork state_image_transfer_work(const StateImageHostLayout& layout) {
    std::size_t payload = checked_add(layout.linear_conv.bytes, layout.linear_recurrent.bytes,
                                      "StateImage transfer payload overflow");
    payload             = checked_add(payload, layout.continuation_hidden.bytes,
                                      "StateImage transfer payload overflow");
    if (layout.dflash_local_k) {
        if (!layout.spec.dflash_local || !layout.dflash_local_v) {
            throw std::invalid_argument("StateImage DFlash transfer layout is incomplete");
        }
        const std::size_t component_bytes =
            checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                        "StateImage transfer payload overflow");
        payload = checked_add(
            payload, checked_mul(component_bytes, 2U, "StateImage transfer payload overflow"),
            "StateImage transfer payload overflow");
    }
    // The device plan interleaves a convolution and recurrent plane
    // per layer. Count two DMA commands unless the layer stride exceeds
    // the 2-D transfer limit. Host plane rows have no alignment gaps.
    const std::uint64_t linear_commands = [&]() -> std::uint64_t {
        if (layout.spec.linear.layers == 0) { return 0; }
        const auto padded = [&](std::size_t row) {
            const auto bytes =
                checked_mul(row, static_cast<std::size_t>(layout.spec.linear.slot_count),
                            "StateImage linear pitch overflow");
            return checked_add(bytes, kStateImageAlignment - 1,
                               "StateImage linear pitch overflow") &
                   ~(kStateImageAlignment - 1);
        };
        const auto pitch = checked_add(padded(layout.linear_conv_layer_bytes),
                                       padded(layout.linear_recurrent_layer_bytes),
                                       "StateImage linear pitch overflow");
        if (pitch > std::numeric_limits<std::int32_t>::max()) {
            return 2ULL * layout.spec.linear.layers;
        }
        return 2;
    }();
    std::uint64_t operations =
        linear_commands + 1ULL +
        (layout.spec.dflash_local ? 2ULL * layout.spec.dflash_local->layers : 0ULL);
    if (layout.history) {
        payload =
            checked_add(payload, layout.history->bytes, "StateImage transfer payload overflow");
        ++operations;
    }
    // A checkpoint moves its rings' live window (copy_to_host with its frontier): window of the
    // capacity rows, in up to two copies a plane where the window wraps.
    for (std::size_t group = 0; group < layout.rings.size(); ++group) {
        const KvRingHostLayout& ring = layout.rings[group];
        const KvRingSpec& spec       = layout.spec.rings[group];
        const bool windowed          = spec.window != 0 && spec.window < spec.capacity;
        for (const std::size_t bytes : {ring.k.bytes, ring.v.bytes, ring.k_scale.bytes,
                                        ring.v_scale.bytes}) {
            payload = checked_add(payload, windowed ? bytes / spec.capacity * spec.window : bytes,
                                  "StateImage transfer payload overflow");
        }
        operations += (spec.fp8 ? 4ULL : 2ULL) * spec.layers * (windowed ? 2ULL : 1ULL);
    }
    if (operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage transfer operation count exceeds uint32");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(payload),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

TransferWork dflash_local_transfer_work(const StateImageHostLayout& layout) {
    if (!layout.spec.dflash_local || !layout.dflash_local_k || !layout.dflash_local_v) {
        throw std::invalid_argument("StateImage has no DFlash local component");
    }
    const std::size_t component_bytes =
        checked_mul(layout.dflash_local_layer_bytes, layout.spec.dflash_local->layers,
                    "StateImage DFlash transfer payload overflow");
    const std::uint64_t operations = 2ULL * layout.spec.dflash_local->layers;
    if (component_bytes > std::numeric_limits<std::uint64_t>::max() / 2U ||
        operations > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage DFlash transfer work exceeds its representation");
    }
    return TransferWork{.payload_bytes   = static_cast<std::uint64_t>(2U * component_bytes),
                        .copy_operations = static_cast<std::uint32_t>(operations)};
}

HostStatePool::HostStatePool(StateImageHostLayout layout, std::uint32_t capacity,
                             std::optional<PinnedHostBuffer> backing, bool spare)
    : layout_(std::move(layout)), capacity_(capacity) {
    if (!same_host_layout(layout_, plan_host_state_image(layout_.spec))) {
        throw std::invalid_argument("HostStatePool image layout is invalid");
    }
    const std::size_t bytes =
        checked_mul(layout_.image_bytes, capacity, "HostStatePool backing size overflow");
    if (backing) {
        // The pins the engine measured are exactly this pool's size: another size is a planning
        // bug, not a reason to pin a second time beside them. A pool of no bytes takes no pins.
        if (bytes == 0) { throw std::logic_error("HostStatePool of 0 bytes was given a backing"); }
        if (backing->size() != bytes) {
            throw std::logic_error("HostStatePool backing of " + std::to_string(backing->size()) +
                                   " bytes does not match its " + std::to_string(bytes) + " bytes");
        }
        backing_ = std::move(backing);
    } else if (bytes != 0) {
        backing_.emplace(bytes);
    }
    if (spare && bytes != 0) {
        try {
            spare_backing_.emplace(layout_.image_bytes);
        } catch (const PinnedHostError&) {} // a copy ahead of need is all it is for
    }
    slots_.resize(capacity + (spare_backing_ ? 1U : 0U));
    free_count_ = static_cast<std::uint32_t>(slots_.size());
    free_slots_.resize(slots_.size());
    for (std::uint32_t index = 0; index < free_count_; ++index) {
        free_slots_[index] = free_count_ - 1U - index;
    }
}

HostStateSlotHandle HostStatePool::take_slot(bool spare) noexcept {
    const std::uint32_t index = free_slots_[--free_count_];
    Slot& slot                = slots_[index];
    slot.occupied             = true;
    slot.spare                = spare;
    return HostStateSlotHandle{.index = index, .generation = slot.generation};
}

std::optional<HostStateSlotHandle> HostStatePool::allocate() noexcept {
    if (occupied_ == capacity_) { return std::nullopt; }
    ++occupied_;
    return take_slot(false);
}

std::optional<HostStateSlotHandle> HostStatePool::allocate_spare() noexcept {
    if (!spare_backing_ || spare_out_) { return std::nullopt; }
    spare_out_ = true;
    return take_slot(true);
}

bool HostStatePool::count_spare(HostStateSlotHandle handle) noexcept {
    if (!valid(handle) || !slots_[handle.index].spare || occupied_ == capacity_) { return false; }
    slots_[handle.index].spare = false;
    spare_out_                 = false;
    ++occupied_;
    return true;
}

bool HostStatePool::release(HostStateSlotHandle handle) noexcept {
    if (!valid(handle)) { return false; }
    Slot& slot    = slots_[handle.index];
    slot.occupied = false;
    if (++slot.generation == 0) { ++slot.generation; }
    free_slots_[free_count_++] = handle.index;
    if (slot.spare) {
        spare_out_ = false;
    } else {
        --occupied_;
    }
    return true;
}

HostStateImageView HostStatePool::writable_view(HostStateSlotHandle handle) {
    if (!valid(handle)) { throw std::invalid_argument("HostStatePool handle is stale"); }
    return {.data = slot_data(handle.index), .layout = &layout_};
}

HostStateImageConstView HostStatePool::view(HostStateSlotHandle handle) const {
    if (!valid(handle)) { throw std::invalid_argument("HostStatePool handle is stale"); }
    return {.data = slot_data(handle.index), .layout = &layout_};
}

bool HostStatePool::valid(HostStateSlotHandle handle) const noexcept {
    return handle.index < slots_.size() && slots_[handle.index].occupied &&
           slots_[handle.index].generation == handle.generation;
}

std::byte* HostStatePool::slot_data(std::uint32_t index) const noexcept {
    if (index == capacity_) { return static_cast<std::byte*>(spare_backing_->data()); }
    return static_cast<std::byte*>(backing_->data()) +
           static_cast<std::size_t>(index) * layout_.image_bytes;
}

StateImageDevicePool::StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout)
    : slot_count_(layout.host.spec.linear.slot_count),
      continuation_hidden_(layout.continuation_hidden.bind(backing)), host_layout_(layout.host) {
    if (layout.linear) { linear_.emplace(backing, *layout.linear); }
    if (layout.linear.has_value() != (host_layout_.spec.linear.layers != 0) ||
        (linear_ && linear_->slot_count() != slot_count_)) {
        throw std::invalid_argument("StateImage linear layout is inconsistent");
    }
    if (continuation_hidden_.dtype != DType::BF16 || !continuation_hidden_.is_contiguous() ||
        continuation_hidden_.ne[0] != host_layout_.spec.hidden ||
        continuation_hidden_.ne[1] != slot_count_) {
        throw std::invalid_argument("StateImage continuation hidden layout is inconsistent");
    }
    if (layout.dflash_local.has_value() != host_layout_.spec.dflash_local.has_value()) {
        throw std::invalid_argument("StateImage DFlash layout is inconsistent");
    }
    StateImageSpec device_spec{.linear =
                                   layout.linear ? layout.linear->spec : host_layout_.spec.linear,
                               .hidden = continuation_hidden_.ne[0]};
    if (layout.dflash_local) {
        device_spec.dflash_local = DFlashLocalStateSpec{
            .layers   = static_cast<std::uint32_t>(layout.dflash_local->k.size()),
            .capacity = layout.dflash_local->capacity,
            .kv_heads = layout.dflash_local->num_kv_heads,
            .head_dim = layout.dflash_local->head_dim,
            .int8     = layout.dflash_local->int8,
        };
    }
    for (const KvRingDeviceLayout& group : layout.rings) {
        device_spec.rings.push_back(group.spec);
        RingGroup& bound = rings_.emplace_back();
        bound.spec       = group.spec;
        const std::size_t scale_layers = group.spec.fp8 ? group.spec.layers : 0;
        if (group.k.size() != group.spec.layers || group.v.size() != group.spec.layers ||
            group.k_scale.size() != scale_layers || group.v_scale.size() != scale_layers) {
            throw std::invalid_argument("StateImage ring layout is inconsistent");
        }
        for (std::uint32_t layer = 0; layer < group.spec.layers; ++layer) {
            bound.k.push_back(group.k[layer].bind(backing));
            bound.v.push_back(group.v[layer].bind(backing));
            if (group.spec.fp8) {
                bound.k_scale.push_back(group.k_scale[layer].bind(backing));
                bound.v_scale.push_back(group.v_scale[layer].bind(backing));
            }
            for (const Tensor* plane : bound.planes(layer)) {
                const bool fits =
                    group.spec.paged()
                        ? plane->ne[1] == kPagedKVPageSize && plane->ne[3] == group.spec.kv_heads &&
                              static_cast<std::uint32_t>(plane->ne[2]) ==
                                  static_cast<std::uint32_t>(slot_count_) * group.spec.pages() +
                                      group.spec.spare_pages
                        : plane->ne[3] == slot_count_;
                if (!fits) {
                    throw std::invalid_argument("StateImage ring slots do not match the pool");
                }
            }
        }
        if (group.table.has_value() != group.spec.paged()) {
            throw std::invalid_argument("StateImage ring table does not match its rings");
        }
        if (group.table) {
            bound.table = group.table->bind(backing);
            std::vector<std::int32_t> table;
            table.reserve(static_cast<std::size_t>(slot_count_) * group.spec.table_blocks);
            for (std::int32_t slot = 0; slot < slot_count_; ++slot) {
                const auto row = places_of(bound, slot, 0, group.spec.table_blocks);
                table.insert(table.end(), row.begin(), row.end());
            }
            CUDA_CHECK(cudaMemcpy(bound.table.data, table.data(), bound.table.bytes(),
                                  cudaMemcpyHostToDevice));
            // A small copy may return before it lands, and no device stream waits for this one.
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
    }
    if (layout.history) {
        history_ = layout.history->bind(backing);
        if (history_.dtype != DType::FP32 || history_.ne[2] != slot_count_) {
            throw std::invalid_argument("StateImage history slots do not match the pool");
        }
        device_spec.history = HistoryPlaneSpec{.channels = history_.ne[0], .rows = history_.ne[1]};
    }
    if (!same_host_layout(host_layout_, plan_host_state_image(device_spec))) {
        throw std::invalid_argument("StateImage host layout does not match its device components");
    }
    if (layout.dflash_local) {
        if (layout.dflash_local->lane_capacity != slot_count_) {
            throw std::invalid_argument("StateImage components do not share one slot geometry");
        }
        dflash_local_.emplace(backing, *layout.dflash_local);
    }
}

LinearAttentionStatePool& StateImageDevicePool::linear() {
    if (!linear_) { throw std::logic_error("StateImage has no linear attention state"); }
    return *linear_;
}

const LinearAttentionStatePool& StateImageDevicePool::linear() const {
    if (!linear_) { throw std::logic_error("StateImage has no linear attention state"); }
    return *linear_;
}

const KvRingSpec& StateImageDevicePool::ring_spec(std::size_t group) const {
    return rings_.at(group).spec;
}

std::vector<const Tensor*> StateImageDevicePool::RingGroup::planes(std::size_t layer) const {
    std::vector<const Tensor*> out{&k.at(layer), &v.at(layer)};
    if (spec.fp8) {
        out.push_back(&k_scale.at(layer));
        out.push_back(&v_scale.at(layer));
    }
    return out;
}

StateImageDevicePool::RingPlanes StateImageDevicePool::ring_planes(std::size_t group,
                                                                   std::uint32_t layer) const {
    const RingGroup& ring = rings_.at(group);
    RingPlanes out{.k = ring.k.at(layer), .v = ring.v.at(layer)};
    if (ring.spec.fp8) {
        out.k_scale = ring.k_scale.at(layer);
        out.v_scale = ring.v_scale.at(layer);
    }
    return out;
}

const Tensor& StateImageDevicePool::ring_table(std::size_t group) const {
    return rings_.at(group).table;
}

std::uint32_t StateImageDevicePool::ring_rows(std::size_t group, std::int32_t slot) const {
    const KvRingSpec& spec = rings_.at(group).spec;
    return spec.paged() && wide_.slot == slot ? wide_.rows : spec.capacity;
}

std::int32_t StateImageDevicePool::RingGroup::page_of(std::int32_t slot,
                                                      std::uint32_t block) const {
    return slot * static_cast<std::int32_t>(spec.pages()) +
           static_cast<std::int32_t>(block % spec.pages());
}

void StateImageDevicePool::RingGroup::bind(std::int32_t slot, std::uint32_t first,
                                           const std::vector<std::int32_t>& pages,
                                           cudaStream_t stream) const {
    if (pages.empty()) { return; }
    auto* const row =
        static_cast<std::int32_t*>(table.data) + static_cast<std::size_t>(slot) * spec.table_blocks;
    CUDA_CHECK(cudaMemcpyAsync(row + first, pages.data(), pages.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
}

std::vector<std::int32_t> StateImageDevicePool::places_of(const RingGroup& ring, std::int32_t slot,
                                                          std::uint32_t first,
                                                          std::uint32_t count) const {
    std::vector<std::int32_t> out(count);
    for (std::uint32_t i = 0; i < count; ++i) { out[i] = ring.page_of(slot, first + i); }
    return out;
}

std::int32_t StateImageDevicePool::wide_page(const RingGroup& ring, std::int32_t slot,
                                             std::uint32_t at) const {
    const std::uint32_t own = ring.spec.pages();
    return at < own
               ? ring.page_of(slot, at)
               : slot_count_ * static_cast<std::int32_t>(own) + static_cast<std::int32_t>(at - own);
}

void StateImageDevicePool::bind_wide(std::int32_t slot, bool in_place, cudaStream_t stream) const {
    const RingGroup& ring           = rings_.front();
    const auto blocks               = static_cast<std::uint32_t>(wide_.at.size());
    std::vector<std::int32_t> pages = places_of(ring, slot, wide_.first_block, blocks);
    for (std::uint32_t i = 0; i < blocks && !in_place; ++i) {
        pages[i] = wide_page(ring, slot, wide_.at[i]);
    }
    ring.bind(slot, wide_.first_block, pages, stream);
}

void StateImageDevicePool::widen_rings(std::int32_t slot, std::uint64_t first, std::uint64_t end,
                                       cudaStream_t stream) {
    validate_slot(slot, slot_count(), "StateImage wide ring slot is out of range");
    // The rows past the frontier of the lane that holds them are read only on the spare pages.
    if (wide_.slot >= 0) { throw std::logic_error("the spare ring pages are another call's"); }
    for (const RingGroup& ring : rings_) {
        const KvRingSpec& spec = ring.spec;
        if (!spec.paged() || first >= end) { continue; }
        const std::uint64_t oldest = first >= spec.window ? first - spec.window + 1 : 0;
        const std::uint64_t rows   = end - oldest;
        if (rows <= spec.capacity) { continue; }
        if (rings_.size() != 1) { throw std::logic_error("only one group of rings widens"); }
        // From the block that takes the place of the oldest one read.
        const auto oldest_block = static_cast<std::uint32_t>(oldest / kPagedKVPageSize);
        const auto last         = static_cast<std::uint32_t>((end - 1) / kPagedKVPageSize);
        if (rows > spec.capacity + std::uint64_t{spec.spare_pages} * kPagedKVPageSize ||
            last >= spec.table_blocks) {
            throw std::logic_error("a prefill call past a capture needs more pages than are spare");
        }
        wide_ = {.slot        = slot,
                 .first_block = oldest_block + spec.pages(),
                 .rows        = static_cast<std::uint32_t>(rows)};
        for (std::uint32_t block = wide_.first_block; block <= last; ++block) {
            // So many rows touch a page more only where the last one ends before the row at which
            // the oldest is read.
            const std::uint32_t index = block - wide_.first_block;
            wide_.at.push_back(index < spec.spare_pages ? spec.pages() + index
                                                        : oldest_block % spec.pages());
        }
        bind_wide(slot, false, stream);
    }
}

std::size_t StateImageDevicePool::ring_page_bytes() const {
    if (rings_.empty() || !rings_.front().spec.paged()) { return 0; }
    const Tensor& plane = rings_.front().k.front();
    return plane.bytes() / static_cast<std::size_t>(plane.ne[2]);
}

void StateImageDevicePool::narrow_rings(std::int32_t slot, std::uint64_t frontier,
                                        DeviceSpan scratch, cudaStream_t stream) {
    if (wide_.slot != slot || slot < 0) { return; }
    const RingGroup& ring   = rings_.front();
    const std::uint32_t own = ring.spec.pages();
    // Page `from` of every plane to page `to`, and the other way round.
    const auto move = [&](std::int32_t from, std::int32_t to, bool swap) {
        if (swap && scratch.bytes < ring_page_bytes()) {
            throw std::logic_error("StateImage ring pages need room to change places");
        }
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            for (const Tensor* plane : ring.planes(layer)) {
                const auto heads       = static_cast<std::size_t>(plane->ne[3]);
                const std::size_t page = plane->bytes() / (plane->ne[2] * heads);
                const std::size_t pool = page * static_cast<std::size_t>(plane->ne[2]);
                auto* const base       = static_cast<std::byte*>(plane->data);
                const SlotRows a{base + from * page, page, pool, heads};
                const SlotRows b{base + to * page, page, pool, heads};
                const SlotRows kept{static_cast<std::byte*>(scratch.data), page, page, heads};
                const std::vector<RowRun> whole{{.first = 0, .count = 1}};
                if (swap) { copy_ring_rows(kept, b, 1, whole, cudaMemcpyDeviceToDevice, stream); }
                copy_ring_rows(b, a, 1, whole, cudaMemcpyDeviceToDevice, stream);
                if (swap) { copy_ring_rows(a, kept, 1, whole, cudaMemcpyDeviceToDevice, stream); }
            }
        }
    };
    // A block goes to its place once it holds a row below the frontier: the one it takes the place
    // of, a ring's worth before, is then behind the window. From the last on, so that the one that
    // lies in another's place has left it where it goes too.
    bool left = false;
    for (std::size_t i = wide_.at.size(); i-- > 0;) {
        const std::uint32_t block = wide_.first_block + static_cast<std::uint32_t>(i);
        if (std::uint64_t{block} * kPagedKVPageSize >= frontier) {
            left = true;
            continue;
        }
        const std::uint32_t place = block % own;
        if (wide_.at[i] == place) { continue; }
        const auto other = std::find(wide_.at.begin(), wide_.at.end(), place);
        move(wide_page(ring, slot, wide_.at[i]), wide_page(ring, slot, place),
             other != wide_.at.end());
        if (other != wide_.at.end()) { *other = wide_.at[i]; }
        wide_.at[i] = place;
    }
    bind_wide(slot, !left, stream);
    if (!left) { wide_ = {}; }
}

void StateImageDevicePool::release_wide_rings(cudaStream_t stream) {
    if (wide_.slot < 0) { return; }
    bind_wide(wide_.slot, true, stream);
    wide_ = {};
}

void StateImageDevicePool::copy_rings(std::int32_t source, std::int32_t destination,
                                      cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage ring copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage ring copy destination is out of range");
    if (source == destination) { return; }
    for (const RingGroup& ring : rings_) {
        const std::vector<RowRun> whole = live_rows(ring.spec, std::nullopt);
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            for (const Tensor* plane : ring.planes(layer)) {
                copy_ring_rows(slot_rows(ring.spec, *plane, destination),
                               slot_rows(ring.spec, *plane, source), ring.spec.capacity, whole,
                               cudaMemcpyDeviceToDevice, stream);
            }
        }
    }
    if (wide_.slot == destination) { release_wide_rings(stream); }
}

void StateImageDevicePool::pass_wide_rings(std::int32_t source, std::int32_t destination,
                                           cudaStream_t stream) {
    if (wide_.slot != source || source < 0) { return; }
    // The destination has the source's own pages as they are; the spare ones are its from now on.
    bind_wide(destination, false, stream);
    bind_wide(source, true, stream);
    wide_.slot = destination;
}

Tensor StateImageDevicePool::continuation_hidden_slot(std::int32_t slot) const {
    validate_slot(slot, slot_count(), "StateImage slot is out of range");
    return continuation_hidden_.slice(1, slot, 1).view({host_layout_.spec.hidden});
}

CyclicKVCache* StateImageDevicePool::dflash_local() noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

const CyclicKVCache* StateImageDevicePool::dflash_local() const noexcept {
    return dflash_local_ ? &*dflash_local_ : nullptr;
}

void StateImageDevicePool::zero_slot(std::int32_t slot, cudaStream_t stream) {
    fill_slot(slot, 0, stream);
}

void StateImageDevicePool::fill_slot(std::int32_t slot, unsigned char value, cudaStream_t stream) {
    validate_slot(slot, slot_count(), "StateImage fill slot is out of range");
    if (linear_) { linear_->fill_slot(slot, value, stream); }
    for (const RingGroup& ring : rings_) {
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            for (const Tensor* plane : ring.planes(layer)) {
                const SlotRows part = slot_rows(ring.spec, *plane, slot);
                CUDA_CHECK(cudaMemset2DAsync(part.data, part.pitch, value,
                                             part.row * ring.spec.capacity, part.heads, stream));
            }
        }
    }
    const Tensor hidden = continuation_hidden_slot(slot);
    CUDA_CHECK(cudaMemsetAsync(hidden.data, value, hidden.bytes(), stream));
    if (history_.data != nullptr) {
        const Tensor part = history_.slice(2, slot, 1);
        CUDA_CHECK(cudaMemsetAsync(part.data, value, part.bytes(), stream));
    }
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            const Tensor k                    = view.k.slice(3, slot, 1);
            const Tensor v                    = view.v.slice(3, slot, 1);
            CUDA_CHECK(cudaMemsetAsync(k.data, value, k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(v.data, value, v.bytes(), stream));
        }
    }
}

void StateImageDevicePool::zero_all(cudaStream_t stream) {
    if (linear_) { linear_->zero_all(stream); }
    for (const RingGroup& ring : rings_) {
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            for (const Tensor* plane : ring.planes(layer)) {
                CUDA_CHECK(cudaMemsetAsync(plane->data, 0, plane->bytes(), stream));
            }
        }
    }
    CUDA_CHECK(cudaMemsetAsync(continuation_hidden_.data, 0, continuation_hidden_.bytes(), stream));
    if (history_.data != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(history_.data, 0, history_.bytes(), stream));
    }
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            CUDA_CHECK(cudaMemsetAsync(view.k.data, 0, view.k.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(view.v.data, 0, view.v.bytes(), stream));
        }
    }
}

void StateImageDevicePool::copy_slot(std::int32_t source, std::int32_t destination,
                                     cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage copy destination is out of range");
    if (source == destination) { return; }
    if (linear_) { linear_->copy_slot(source, destination, stream); }
    copy_rings(source, destination, stream);
    const Tensor source_hidden      = continuation_hidden_slot(source);
    const Tensor destination_hidden = continuation_hidden_slot(destination);
    CUDA_CHECK(cudaMemcpyAsync(destination_hidden.data, source_hidden.data,
                               destination_hidden.bytes(), cudaMemcpyDeviceToDevice, stream));
    if (history_.data != nullptr) {
        const Tensor from = history_.slice(2, source, 1);
        const Tensor to   = history_.slice(2, destination, 1);
        CUDA_CHECK(
            cudaMemcpyAsync(to.data, from.data, to.bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    if (dflash_local_) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
}

void StateImageDevicePool::copy_dflash_local(std::int32_t source, std::int32_t destination,
                                             cudaStream_t stream) {
    validate_slot(source, slot_count(), "StateImage DFlash copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage DFlash copy destination is out of range");
    if (!dflash_local_) { throw std::logic_error("StateImage has no DFlash local component"); }
    if (source != destination) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream);
    }
}

void StateImageDevicePool::validate_host_layout(const StateImageHostLayout* layout,
                                                const std::byte* data) const {
    if (layout == nullptr || data == nullptr || !same_host_layout(*layout, host_layout_)) {
        throw std::invalid_argument("Host and device StateImage layouts do not match");
    }
}

void StateImageDevicePool::copy_to_host(std::int32_t source, HostStateImageView destination,
                                        cudaStream_t stream,
                                        std::optional<std::uint64_t> frontier) const {
    validate_slot(source, slot_count(), "StateImage copy-to-host source is out of range");
    validate_host_layout(destination.layout, destination.data);
    if (linear_) {
        linear_->conv_rows(source).copy_to(
            byte_offset(destination.data, host_layout_.linear_conv.offset),
            host_layout_.linear_conv_layer_bytes, cudaMemcpyDeviceToHost, stream);
        linear_->recurrent_rows(source).copy_to(
            byte_offset(destination.data, host_layout_.linear_recurrent.offset),
            host_layout_.linear_recurrent_layer_bytes, cudaMemcpyDeviceToHost, stream);
    }
    const Tensor hidden = continuation_hidden_slot(source);
    CUDA_CHECK(
        cudaMemcpyAsync(byte_offset(destination.data, host_layout_.continuation_hidden.offset),
                        hidden.data, hidden.bytes(), cudaMemcpyDeviceToHost, stream));
    if (history_.data != nullptr) {
        const Tensor part = history_.slice(2, source, 1);
        CUDA_CHECK(cudaMemcpyAsync(byte_offset(destination.data, host_layout_.history->offset),
                                   part.data, part.bytes(), cudaMemcpyDeviceToHost, stream));
    }
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            const Tensor k                    = view.k.slice(3, source, 1);
            const Tensor v                    = view.v.slice(3, source, 1);
            CUDA_CHECK(cudaMemcpyAsync(
                byte_offset(destination.data, host_layout_.dflash_local_k->offset +
                                                  layer * host_layout_.dflash_local_layer_bytes),
                k.data, k.bytes(), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                byte_offset(destination.data, host_layout_.dflash_local_v->offset +
                                                  layer * host_layout_.dflash_local_layer_bytes),
                v.data, v.bytes(), cudaMemcpyDeviceToHost, stream));
        }
    }
    for (std::size_t group = 0; group < rings_.size(); ++group) {
        const RingGroup& ring        = rings_[group];
        const KvRingHostLayout& host = host_layout_.rings[group];
        const std::vector<RowRun> runs = live_rows(ring.spec, frontier);
        const std::uint32_t capacity   = ring.spec.capacity;
        const std::vector<HostPlane> planes = host_planes(host, ring.spec);
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            const std::vector<const Tensor*> own = ring.planes(layer);
            for (std::size_t i = 0; i < own.size(); ++i) {
                const SlotRows from = slot_rows(ring.spec, *own[i], source);
                auto* const to      = byte_offset(destination.data, planes[i].at(layer));
                copy_ring_rows(host_rows(from, to, capacity), from, capacity, runs,
                               cudaMemcpyDeviceToHost, stream);
            }
        }
    }
}

void StateImageDevicePool::copy_from_host(HostStateImageConstView source, std::int32_t destination,
                                          cudaStream_t stream,
                                          std::optional<std::uint64_t> frontier) {
    validate_slot(destination, slot_count(),
                  "StateImage copy-from-host destination is out of range");
    validate_host_layout(source.layout, source.data);
    if (linear_) {
        linear_->conv_rows(destination)
            .copy_from(byte_offset(source.data, host_layout_.linear_conv.offset),
                       host_layout_.linear_conv_layer_bytes, cudaMemcpyHostToDevice, stream);
        linear_->recurrent_rows(destination)
            .copy_from(byte_offset(source.data, host_layout_.linear_recurrent.offset),
                       host_layout_.linear_recurrent_layer_bytes, cudaMemcpyHostToDevice, stream);
    }
    const Tensor hidden = continuation_hidden_slot(destination);
    CUDA_CHECK(cudaMemcpyAsync(hidden.data,
                               byte_offset(source.data, host_layout_.continuation_hidden.offset),
                               hidden.bytes(), cudaMemcpyHostToDevice, stream));
    if (history_.data != nullptr) {
        const Tensor part = history_.slice(2, destination, 1);
        CUDA_CHECK(cudaMemcpyAsync(part.data,
                                   byte_offset(source.data, host_layout_.history->offset),
                                   part.bytes(), cudaMemcpyHostToDevice, stream));
    }
    if (dflash_local_) {
        for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
            const Tensor k                    = view.k.slice(3, destination, 1);
            const Tensor v                    = view.v.slice(3, destination, 1);
            CUDA_CHECK(cudaMemcpyAsync(
                k.data,
                byte_offset(source.data, host_layout_.dflash_local_k->offset +
                                             layer * host_layout_.dflash_local_layer_bytes),
                k.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(
                v.data,
                byte_offset(source.data, host_layout_.dflash_local_v->offset +
                                             layer * host_layout_.dflash_local_layer_bytes),
                v.bytes(), cudaMemcpyHostToDevice, stream));
        }
    }
    for (std::size_t group = 0; group < rings_.size(); ++group) {
        const RingGroup& ring        = rings_[group];
        const KvRingHostLayout& host = host_layout_.rings[group];
        const std::vector<RowRun> runs = live_rows(ring.spec, frontier);
        const std::uint32_t capacity   = ring.spec.capacity;
        const std::vector<HostPlane> planes = host_planes(host, ring.spec);
        for (std::size_t layer = 0; layer < ring.k.size(); ++layer) {
            const std::vector<const Tensor*> own = ring.planes(layer);
            for (std::size_t i = 0; i < own.size(); ++i) {
                const SlotRows to = slot_rows(ring.spec, *own[i], destination);
                // (read only: the runs are copied from it)
                auto* const from =
                    const_cast<std::byte*>(byte_offset(source.data, planes[i].at(layer)));
                copy_ring_rows(to, host_rows(to, from, capacity), capacity, runs,
                               cudaMemcpyHostToDevice, stream);
            }
        }
    }
}

} // namespace ninferno::models::qwen3_5
