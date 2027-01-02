#include "models/qwen3_5/state/state_image.h"

#include "models/qwen3_5/state/ring_period.h"

#include "core/checked.h"
#include "core/device.h"
#include "models/qwen3_5/state/ring_pages.h"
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
        if (ring.paged()
                ? ring.capacity % kPagedKVPageSize != 0 || ring.window == 0 ||
                      ring.window > ring.capacity || ring.pool_pages < ring.pages() ||
                      ring.pool_pages > static_cast<std::uint64_t>(ring.pages()) *
                                            static_cast<std::uint32_t>(spec.linear.slot_count) ||
                      spec.rings.size() != 1
                : ring.spare_pages != 0 || ring.pool_pages != 0) {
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
// window or the frontier is not given. `held`: the rows the slot has, all of them or those of the
// positions below.
std::vector<RowRun> live_rows(const KvRingSpec& spec, std::optional<std::uint64_t> frontier,
                              std::uint64_t held) {
    const std::uint64_t capacity = spec.capacity;
    if (!frontier || spec.window == 0 || spec.window >= capacity) {
        return {RowRun{.first = 0, .count = held}};
    }
    const std::uint64_t first = *frontier > spec.window ? *frontier - spec.window : 0;
    const std::uint64_t count = *frontier - first;
    if (count == 0) { return {}; }
    const std::uint64_t start = first % capacity;
    if (start + count <= capacity) { return {RowRun{.first = start, .count = count}}; }
    return {RowRun{.first = start, .count = capacity - start},
            RowRun{.first = 0, .count = start + count - capacity}};
}

// Rows of every head from one storage of a slot's rings to another, by their rows there.
struct RowCopy {
    std::size_t to    = 0;
    std::size_t from  = 0;
    std::size_t count = 0;
};

// Where the runs of rows lie on two sides: on the pages of a list, or (null) as they are counted.
std::vector<RowCopy> row_copies(const std::vector<std::int32_t>* to,
                                const std::vector<std::int32_t>* from,
                                const std::vector<RowRun>& runs) {
    constexpr auto page = static_cast<std::size_t>(kPagedKVPageSize);
    const auto place    = [](const std::vector<std::int32_t>* pages, std::size_t row) {
        return pages == nullptr
                      ? row
                      : static_cast<std::size_t>(pages->at(row / page)) * page + row % page;
    };
    std::vector<RowCopy> out;
    for (const RowRun& run : runs) {
        for (std::size_t row = run.first, end = run.first + run.count; row < end;) {
            const std::size_t count = to == nullptr && from == nullptr
                                          ? end - row
                                          : std::min(end - row, page - row % page);
            const RowCopy next{.to = place(to, row), .from = place(from, row), .count = count};
            if (!out.empty() && out.back().to + out.back().count == next.to &&
                out.back().from + out.back().count == next.from) {
                out.back().count += count;
            } else {
                out.push_back(next);
            }
            row += count;
        }
    }
    return out;
}

// A ring plane as a slot's rows are counted in it: `row` bytes a row, `rows` of them a head (the
// slot's own, or the pool's where they lie in pages), the heads one after another; and as many
// layers of it, `stride` bytes apart.
struct SlotRows {
    std::byte* data    = nullptr;
    std::size_t row    = 0;
    std::size_t rows   = 0;
    std::size_t heads  = 0;
    std::size_t layers = 1;
    std::size_t stride = 0;

    [[nodiscard]] std::size_t head_bytes() const noexcept { return row * rows; }

    // A box of the bytes of rows [first, ...) of every head and layer.
    [[nodiscard]] cudaPitchedPtr box() const noexcept {
        return make_cudaPitchedPtr(data, head_bytes(), head_bytes(),
                                   layers == 1 ? heads : stride / head_bytes());
    }
};

SlotRows slot_rows(const KvRingSpec& spec, const Tensor& plane, std::int32_t slot) {
    const std::size_t row = static_cast<std::size_t>(plane.ne[0]) * dtype_size(plane.dtype);
    const auto heads      = static_cast<std::size_t>(spec.kv_heads);
    auto* const base      = static_cast<std::byte*>(plane.data);
    if (spec.paged()) {
        return {.data = base,
                .row  = row,
                .rows =
                    static_cast<std::size_t>(plane.ne[1]) * static_cast<std::size_t>(plane.ne[2]),
                .heads = heads};
    }
    return {.data  = base + static_cast<std::size_t>(slot) * row * spec.capacity * heads,
            .row   = row,
            .rows  = spec.capacity,
            .heads = heads};
}

// A plane of the rings, over all the layers where they lie a whole number of heads apart, else one.
struct RingPart {
    std::size_t plane = 0; // in RingGroup::planes' order
    std::size_t layer = 0; // the first
    SlotRows rows;
};

// `planes[plane][layer]`.
std::vector<RingPart> ring_parts(const KvRingSpec& spec,
                                 const std::vector<const std::vector<Tensor>*>& planes,
                                 std::int32_t slot) {
    std::vector<RingPart> out;
    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
        const std::vector<Tensor>& layers = *planes[plane];
        const auto data = [&](std::size_t i) { return static_cast<std::byte*>(layers[i].data); };
        SlotRows all    = slot_rows(spec, layers.front(), slot);
        all.layers      = layers.size();
        all.stride      = layers.size() > 1 ? static_cast<std::size_t>(data(1) - data(0)) : 0;
        bool even       = spec.paged() && all.stride % all.head_bytes() == 0;
        for (std::size_t i = 1; even && i < layers.size(); ++i) {
            even = data(i) == data(0) + i * all.stride;
        }
        if (even) {
            out.push_back({.plane = plane, .layer = 0, .rows = all});
            continue;
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            out.push_back({.plane = plane, .layer = i, .rows = slot_rows(spec, layers[i], slot)});
        }
    }
    return out;
}

// The page lists of two distinct slots are disjoint. Both name the same physical pool.
bool batch_ring_pages(const std::vector<RingPart>& parts, const std::vector<RowCopy>& copies,
                      bool clear, unsigned char value, cudaStream_t stream) {
    constexpr auto page = static_cast<std::size_t>(kPagedKVPageSize);
    static_assert(page == 64);
    if (copies.size() < 4 || (parts.size() != 4 && parts.size() != 2)) return false;
    const auto& base = parts.front().rows;
    if (base.row > 512 || base.row == 0 || base.heads == 0 || base.layers > 65535 / base.heads)
        return false;
    const auto rows      = static_cast<unsigned>(base.layers * base.heads);
    const auto row_bytes = 2 * (base.row + (parts.size() == 4 ? 4 : 0));
    // Keep long, bandwidth-limited runs on the runtime's pitched transfer path.
    const std::size_t max_rows = 1048576 / (rows * row_bytes);
    RingTiles t{};
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        const auto& a    = part.rows;
        if (part.plane != i || part.layer != 0 || a.heads != base.heads ||
            a.layers != base.layers || a.row != (i < 2 ? base.row : 4) || a.rows % page != 0 ||
            (a.layers > 1 && a.stride != a.head_bytes() * a.heads) ||
            reinterpret_cast<std::uintptr_t>(a.data) % 16 != 0)
            return false;
        t.plane[i] = reinterpret_cast<unsigned char*>(a.data);
        t.head[i]  = a.head_bytes();
    }
    unsigned n = 0;
    for (const auto& copy : copies) {
        if (copy.count > max_rows || copy.count % page || copy.from % page || copy.to % page)
            return false;
        for (std::size_t j = 0; j < copy.count; j += page) {
            if (n >= 96) return false;
            t.pages[n++] = {(copy.to + j) / page, (copy.from + j) / page};
        }
    }
    if (!n) return false;
    t.code  = static_cast<unsigned>(base.row * page / 16);
    t.scale = parts.size() == 4 ? static_cast<unsigned>(4 * page / 16) : 0;
    submit_ring_pages(t, rows, n, clear, value, stream);
    return true;
}

// One copy for whole heads that lie side by side in both, else one of a box for each run: a slot's
// pages may lie anywhere in the pool, and a call for every layer and plane of each of them would
// take longer than the bytes (17 pages, 40 layers, 4 planes).
void copy_ring_rows(const SlotRows& to, const SlotRows& from, const std::vector<RowCopy>& copies,
                    cudaMemcpyKind kind, cudaStream_t stream) {
    if (from.layers == 1 && copies.size() == 1 && copies.front().count == to.rows &&
        copies.front().count == from.rows) {
        CUDA_CHECK(
            cudaMemcpyAsync(to.data, from.data, from.head_bytes() * from.heads, kind, stream));
        return;
    }
    for (const RowCopy& copy : copies) {
        const cudaMemcpy3DParms box{
            .srcPos = make_cudaPos(copy.from * from.row, 0, 0),
            .srcPtr = from.box(),
            .dstPos = make_cudaPos(copy.to * to.row, 0, 0),
            .dstPtr = to.box(),
            .extent = make_cudaExtent(copy.count * from.row, from.heads, from.layers),
            .kind   = kind};
        CUDA_CHECK(cudaMemcpy3DAsync(&box, stream));
    }
}

// A ring plane of the Host image, layer after layer, in RingGroup::planes' order.
struct HostPlane {
    std::size_t offset      = 0;
    std::size_t layer_bytes = 0;

    // The rows of a part of the device's in it.
    [[nodiscard]] SlotRows rows_of(const RingPart& part, std::byte* image,
                                   std::uint32_t capacity) const {
        SlotRows out = part.rows;
        out.data     = image + offset + part.layer * layer_bytes;
        out.rows     = capacity;
        out.stride   = layer_bytes;
        return out;
    }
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
            const std::uint64_t pages = std::uint64_t{ring.pool_pages} + ring.spare_pages;
            if (pages > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                            kPagedKVPageSize) {
                throw std::overflow_error("StateImage ring pages exceed int32 rows");
            }
            return builder.add_tensor(
                dtype, {width, kPagedKVPageSize, static_cast<std::int32_t>(pages), ring.kv_heads},
                kStateImageAlignment, label);
        };
        const auto add_layers = [&](std::vector<TensorRegion>& plane, std::uint32_t layers) {
            const bool scale = &plane == &group.k_scale || &plane == &group.v_scale;
            for (std::uint32_t layer = 0; layer < layers; ++layer) {
                plane.push_back(scale ? add_plane(DType::FP32, 1, "StateImage ring scale plane")
                                      : add_plane(ring.fp8 ? ops::kGemma4RowDtype : DType::BF16,
                                                  ring.head_dim, "StateImage ring plane"));
            }
        };
        // Pages are copied over all the layers of a plane at once (copy_ring_rows): they lie side
        // by side.
        const std::uint32_t together = ring.paged() ? ring.layers : 1U;
        for (std::uint32_t layer = 0; layer < ring.layers; layer += together) {
            add_layers(group.k, together);
            add_layers(group.v, together);
            if (!ring.fp8) { continue; }
            add_layers(group.k_scale, together);
            add_layers(group.v_scale, together);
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

TransferWork state_image_transfer_work(const StateImageHostLayout& layout,
                                       std::optional<std::uint64_t> frontier) {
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
        const std::uint64_t capacity = layout.spec.dflash_local->capacity;
        const auto held = static_cast<std::size_t>(std::min(frontier.value_or(capacity), capacity));
        payload         = checked_add(payload,
                                      checked_mul(component_bytes / capacity * held, 2U,
                                                  "StateImage transfer payload overflow"),
                                      "StateImage transfer payload overflow");
        if (held == capacity) { payload += 2U * (component_bytes % capacity); }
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
    // Nominal host image commands for the regular interleaved
    // device layout. A partial integer plane has two independent
    // boxes, one for codes and one for the G64 scales.
    const std::uint64_t local_commands = [&]() -> std::uint64_t {
        if (!layout.spec.dflash_local || frontier == 0) return 0;
        const auto& d      = *layout.spec.dflash_local;
        const auto width   = layout.dflash_local_layer_bytes;
        const bool grouped = d.layers > 1 && width > 0 && layout.spec.linear.slot_count > 0 &&
                             width <= std::numeric_limits<std::int32_t>::max() /
                                          std::size_t(layout.spec.linear.slot_count);
        if (!d.int8 || !frontier || *frontier >= d.capacity) return grouped ? 2 : 2ULL * d.layers;
        const auto pitch    = std::size_t(padded_dflash_capacity(d.capacity)) * d.head_dim;
        const auto commands = [&](std::size_t row) {
            return grouped && row && width % row == 0 ? 2ULL : 2ULL * d.layers;
        };
        return commands(pitch) + commands(pitch / 32);
    }();
    std::uint64_t operations = linear_commands + 1ULL + local_commands;
    if (layout.history) {
        payload =
            checked_add(payload, layout.history->bytes, "StateImage transfer payload overflow");
        ++operations;
    }
    // A checkpoint moves its rings' live window (copy_to_host with its frontier): window of the
    // capacity rows, in up to two copies a plane where the window wraps. A ring in pages takes its
    // layers in one copy, and as a rule its pages in a few.
    for (std::size_t group = 0; group < layout.rings.size(); ++group) {
        const KvRingHostLayout& ring = layout.rings[group];
        const KvRingSpec& spec       = layout.spec.rings[group];
        const bool windowed          = spec.window != 0 && spec.window < spec.capacity;
        for (const std::size_t bytes : {ring.k.bytes, ring.v.bytes, ring.k_scale.bytes,
                                        ring.v_scale.bytes}) {
            payload = checked_add(payload, windowed ? bytes / spec.capacity * spec.window : bytes,
                                  "StateImage transfer payload overflow");
        }
        operations +=
            (spec.fp8 ? 4ULL : 2ULL) * (spec.paged() ? 1U : spec.layers) * (windowed ? 2ULL : 1ULL);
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
                             std::optional<PinnedHostBuffer> backing, std::uint32_t spares)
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
    if (spares != 0 && bytes != 0) {
        try {
            spare_backing_.emplace(
                checked_mul(layout_.image_bytes, spares, "HostStatePool spare size overflow"));
            spares_ = spares;
        } catch (const PinnedHostError&) {} // copies ahead of need are all they are for
    }
    slots_.resize(capacity + spares_);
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
    if (!spare_free()) { return std::nullopt; }
    ++spares_out_;
    return take_slot(true);
}

bool HostStatePool::count_spare(HostStateSlotHandle handle) noexcept {
    if (!valid(handle) || !slots_[handle.index].spare || occupied_ == capacity_) { return false; }
    slots_[handle.index].spare = false;
    --spares_out_;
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
        --spares_out_;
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
    if (index >= capacity_) {
        return static_cast<std::byte*>(spare_backing_->data()) +
               static_cast<std::size_t>(index - capacity_) * layout_.image_bytes;
    }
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
                const bool fits = group.spec.paged()
                                      ? plane->ne[1] == kPagedKVPageSize &&
                                            plane->ne[3] == group.spec.kv_heads &&
                                            static_cast<std::uint32_t>(plane->ne[2]) ==
                                                group.spec.pool_pages + group.spec.spare_pages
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
            slot_pages_.resize(static_cast<std::size_t>(slot_count_));
            page_free_.assign(group.spec.pool_pages + group.spec.spare_pages, true);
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

void StateImageDevicePool::forget_folds(std::int32_t slot) noexcept {
    if (folds_) { folds_->forget(slot); }
}

void StateImageDevicePool::require_settled(std::int32_t slot) const {
    if (owes_fold(slot)) {
        throw std::logic_error("StateImage is copied before its last round is folded");
    }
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

std::vector<const std::vector<Tensor>*> StateImageDevicePool::RingGroup::parts() const {
    std::vector<const std::vector<Tensor>*> out{&k, &v};
    if (spec.fp8) {
        out.push_back(&k_scale);
        out.push_back(&v_scale);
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

std::uint32_t StateImageDevicePool::held_rows(const RingGroup& ring, std::int32_t slot) const {
    return ring.spec.paged() ? ring_pages(slot) * static_cast<std::uint32_t>(kPagedKVPageSize)
                             : ring.spec.capacity;
}

const StateImageDevicePool::RingGroup* StateImageDevicePool::paged_rings() const noexcept {
    return !rings_.empty() && rings_.front().spec.paged() ? &rings_.front() : nullptr;
}

std::uint32_t StateImageDevicePool::ring_rows(std::size_t group, std::int32_t slot) const {
    const KvRingSpec& spec = rings_.at(group).spec;
    if (!spec.paged()) { return spec.capacity; }
    return wide_.slot == slot ? wide_.rows
                              : ring_pages(slot) * static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::uint32_t StateImageDevicePool::ring_pool_pages() const noexcept {
    const RingGroup* const ring = paged_rings();
    return ring == nullptr ? 0U : ring->spec.pool_pages;
}

std::uint32_t StateImageDevicePool::ring_pages_for(std::uint32_t kv_pages) const noexcept {
    const RingGroup* const ring = paged_rings();
    return ring == nullptr ? 0U : std::min(kv_pages, ring->spec.pages());
}

const std::vector<std::int32_t>* StateImageDevicePool::pages_of(std::int32_t slot) const {
    return slot_pages_.empty() ? nullptr : &slot_pages_.at(static_cast<std::size_t>(slot));
}

std::uint32_t StateImageDevicePool::ring_pages(std::int32_t slot) const {
    const std::vector<std::int32_t>* const pages = pages_of(slot);
    return pages == nullptr ? 0U : static_cast<std::uint32_t>(pages->size());
}

std::vector<std::int32_t> StateImageDevicePool::take_pages(std::uint32_t count) {
    std::vector<std::int32_t> out;
    const auto total = static_cast<std::int32_t>(page_free_.size());
    const auto take  = [&](std::int32_t page) {
        page_free_[static_cast<std::size_t>(page)] = false;
        out.push_back(page);
    };
    for (std::int32_t page = 0, run = 0; page < total && out.empty() && count != 0; ++page) {
        run = page_free_[static_cast<std::size_t>(page)] ? run + 1 : 0;
        if (run != static_cast<std::int32_t>(count)) { continue; }
        for (std::int32_t i = page - run + 1; i <= page; ++i) { take(i); }
    }
    for (std::int32_t page = 0; page < total && out.size() < count; ++page) {
        if (page_free_[static_cast<std::size_t>(page)]) { take(page); }
    }
    if (out.size() != count) { throw std::logic_error("the StateImage ring pool lost pages"); }
    return out;
}

void StateImageDevicePool::write_table(std::int32_t slot) const {
    const RingGroup& ring                = *paged_rings();
    const std::vector<std::int32_t>& own = *pages_of(slot);
    if (own.empty()) { return; }
    const bool loan = wide_.slot == slot;
    auto* out       = static_cast<int*>(ring.table.data) +
                static_cast<std::size_t>(slot) * ring.spec.table_blocks;
    if (write_periodic_table(
            own.data(), static_cast<unsigned>(own.size()), loan ? wide_.pages.data() : nullptr,
            loan ? static_cast<unsigned>(wide_.pages.size()) : 0U, loan ? wide_.first_block : 0U,
            loan ? wide_.last_place : -1, ring.spec.table_blocks, out, table_stream_))
        return;
    std::vector<std::int32_t> row(ring.spec.table_blocks);
    for (std::size_t block = 0; block < row.size(); ++block) {
        row[block] = own[block % own.size()];
    }
    if (wide_.slot == slot) {
        const auto after =
            std::copy(wide_.pages.begin(), wide_.pages.end(), row.begin() + wide_.first_block);
        if (wide_.last_place >= 0) { *after = own[static_cast<std::size_t>(wide_.last_place)]; }
    }
    CUDA_CHECK(cudaMemcpyAsync(
        static_cast<std::int32_t*>(ring.table.data) + static_cast<std::size_t>(slot) * row.size(),
        row.data(), row.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, table_stream_));
}

bool StateImageDevicePool::resize_rings(std::int32_t slot, std::uint32_t pages) {
    validate_slot(slot, slot_count(), "StateImage ring slot is out of range");
    const RingGroup* const ring = paged_rings();
    if (ring == nullptr) { return true; }
    if (pages > ring->spec.pages()) {
        throw std::logic_error("a slot's rings hold no more than a ring of pages");
    }
    std::vector<std::int32_t>& own = slot_pages_.at(static_cast<std::size_t>(slot));
    const auto held                = static_cast<std::uint32_t>(own.size());
    if (pages == held) { return true; }
    if (pages > held && pages - held > ring->spec.pool_pages - held_pages_) { return false; }
    if (pages > held) {
        const std::vector<std::int32_t> more = take_pages(pages - held);
        own.insert(own.end(), more.begin(), more.end());
    }
    for (; own.size() > pages; own.pop_back()) { give_page(own.back()); }
    held_pages_ = held_pages_ - held + pages;
    write_table(slot);
    return true;
}

void StateImageDevicePool::drop_rings(std::int32_t slot) noexcept {
    if (slot_pages_.empty()) { return; }
    // (without a table to write: nobody reads a free slot's)
    if (wide_.slot == slot) {
        for (const std::int32_t page : wide_.pages) { give_page(page); }
        wide_ = {};
    }
    std::vector<std::int32_t>& own = slot_pages_[static_cast<std::size_t>(slot)];
    for (const std::int32_t page : own) { give_page(page); }
    held_pages_ -= static_cast<std::uint32_t>(own.size());
    own.clear();
}

void StateImageDevicePool::hand_over_rings(std::int32_t source, std::int32_t destination) {
    if (paged_rings() == nullptr || source == destination) { return; }
    std::vector<std::int32_t>& from = slot_pages_.at(static_cast<std::size_t>(source));
    std::vector<std::int32_t>& to   = slot_pages_.at(static_cast<std::size_t>(destination));
    if (from.size() <= to.size()) { return; }
    const auto kept = static_cast<std::ptrdiff_t>(to.size());
    to.insert(to.end(), from.begin() + kept, from.end());
    from.resize(static_cast<std::size_t>(kept));
    write_table(source);
    write_table(destination);
}

void StateImageDevicePool::widen_rings(std::int32_t slot, std::uint64_t first, std::uint64_t end) {
    validate_slot(slot, slot_count(), "StateImage wide ring slot is out of range");
    // The rows past the frontier of the lane that holds them are read only on the lent pages.
    if (wide_.slot >= 0) { throw std::logic_error("the lent ring pages are another call's"); }
    const RingGroup* const ring = paged_rings();
    if (ring == nullptr || first >= end) { return; }
    const KvRingSpec& spec     = ring->spec;
    const std::uint32_t own    = ring_pages(slot);
    const std::uint64_t oldest = first >= spec.window ? first - spec.window + 1 : 0;
    if (end <= std::uint64_t{own} * kPagedKVPageSize || end - oldest <= spec.capacity) {
        if (own != spec.pages() && end > std::uint64_t{own} * kPagedKVPageSize) {
            throw std::logic_error("a prefill call runs past its sequence's ring pages");
        }
        return;
    }
    const auto from = static_cast<std::uint32_t>(oldest / kPagedKVPageSize) + spec.pages();
    const auto last = static_cast<std::uint32_t>((end - 1) / kPagedKVPageSize);
    const bool beside =
        last - from == spec.spare_pages && (end - 1) % kPagedKVPageSize < oldest % kPagedKVPageSize;
    if (own != spec.pages() || last < from ||
        last - from >= spec.spare_pages + (beside ? 1U : 0U) || last >= spec.table_blocks) {
        throw std::logic_error("a prefill call past a capture needs more ring pages than are lent");
    }
    wide_ = {.slot        = slot,
             .first_block = from,
             .rows        = static_cast<std::uint32_t>(end - oldest),
             .pages       = take_pages(last - from + (beside ? 0U : 1U)),
             .last_place  = beside ? static_cast<std::int32_t>(from % own) : -1};
    write_table(slot);
}

void StateImageDevicePool::narrow_rings(std::int32_t slot, std::uint64_t frontier) {
    if (wide_.slot != slot || slot < 0) { return; }
    const std::uint32_t window     = paged_rings()->spec.window;
    std::vector<std::int32_t>& own = slot_pages_.at(static_cast<std::size_t>(slot));
    const auto ring                = static_cast<std::uint32_t>(own.size());
    const std::uint64_t oldest     = frontier >= window ? frontier - window + 1 : 0;
    // The block a ring's worth below a lent one's is the one whose place it takes.
    while (!wide_.pages.empty() &&
           wide_.first_block - ring < oldest / static_cast<std::uint64_t>(kPagedKVPageSize)) {
        const std::uint32_t place = wide_.first_block % ring;
        if (static_cast<std::int32_t>(place) == wide_.last_place) {
            wide_.pages.push_back(own[place]); // the last block's alone now
            wide_.last_place = -1;
        } else {
            give_page(own[place]);
        }
        own[place] = wide_.pages.front();
        wide_.pages.erase(wide_.pages.begin());
        ++wide_.first_block;
    }
    write_table(slot);
    if (wide_.pages.empty()) { wide_ = {}; }
}

void StateImageDevicePool::release_wide_rings() {
    if (wide_.slot < 0) { return; }
    const std::int32_t slot = wide_.slot;
    for (const std::int32_t page : wide_.pages) { give_page(page); }
    wide_ = {};
    write_table(slot);
}

void StateImageDevicePool::pass_wide_rings(std::int32_t source, std::int32_t destination) {
    if (wide_.slot != source || source < 0) { return; }
    wide_.slot = destination;
    write_table(destination);
    write_table(source);
}

void StateImageDevicePool::copy_rings(std::int32_t source, std::int32_t destination,
                                      cudaStream_t stream, std::optional<std::uint64_t> frontier) {
    validate_slot(source, slot_count(), "StateImage ring copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage ring copy destination is out of range");
    if (source == destination) { return; }
    for (const RingGroup& ring : rings_) {
        const std::uint32_t own  = held_rows(ring, source);
        const std::uint32_t held = frontier ? std::min(own, held_rows(ring, destination)) : own;
        const std::vector<RowCopy> copies = row_copies(pages_of(destination), pages_of(source),
                                                       live_rows(ring.spec, frontier, held));
        const std::vector<RingPart> to   = ring_parts(ring.spec, ring.parts(), destination);
        if (ring.spec.paged() && batch_ring_pages(to, copies, false, 0, stream)) { continue; }
        const std::vector<RingPart> from = ring_parts(ring.spec, ring.parts(), source);
        for (std::size_t i = 0; i < to.size(); ++i) {
            copy_ring_rows(to[i].rows, from[i].rows, copies, cudaMemcpyDeviceToDevice, stream);
        }
    }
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

namespace {

struct LocalSpan {
    std::uint8_t* first;
    std::size_t width, pitch, layers;
};

// The ordinary DFlash layout interleaves K and V with equal
// slot widths. Prove the pitch from the actual views before
// grouping operations across all layers. Leave custom layouts alone.
std::optional<LocalSpan> local_span(const CyclicKVCache& cache, int slot) {
    const std::size_t layers = cache.layer_count();
    if (layers < 2) return std::nullopt;
    const auto plane = cache.layer_view(0).k;
    const auto pitch = plane.bytes();
    const auto first = plane.slice(3, slot, 1);
    const auto width = first.bytes();
    if (pitch > std::numeric_limits<std::int32_t>::max() || pitch < width) return std::nullopt;
    const auto begin = reinterpret_cast<std::uintptr_t>(plane.data);
    for (std::size_t i = 0; i < layers; i++) {
        const auto view = cache.layer_view(static_cast<std::uint32_t>(i));
        if (reinterpret_cast<std::uintptr_t>(view.k.data) != begin + 2 * i * pitch ||
            reinterpret_cast<std::uintptr_t>(view.v.data) != begin + (2 * i + 1) * pitch)
            return std::nullopt;
    }

    return LocalSpan{static_cast<std::uint8_t*>(first.data), width, pitch, layers};
}

bool fill_local_planes(const CyclicKVCache& cache, int slot, unsigned char value,
                       cudaStream_t stream) {
    const auto span = local_span(cache, slot);
    if (!span) return false;
    const auto [first, width, pitch, layers] = *span;
    if (width == pitch) {
        CUDA_CHECK(cudaMemsetAsync(first, value, width * 2 * layers, stream));
    } else {
        CUDA_CHECK(cudaMemset2DAsync(first, pitch, value, width, 2 * layers, stream));
    }
    return true;
}

// The device interleaves K and V at each layer. The host stacks
// every K layer, then every V. A pitched CUDA volume describes a
// box exactly iff both layer strides are whole rows. Int8 codes can
// fail this condition even when their separate scales satisfy it.
void transfer_local(const LocalSpan& span, const void* host_plane, bool value,
                    std::span<const CyclicKVCache::Box> boxes, cudaMemcpyKind kind,
                    cudaStream_t stream) {
    const auto [first, width, pitch, layers] = span;
    auto* device                             = first + (value ? pitch : 0);
    auto* host        = static_cast<std::uint8_t*>(const_cast<void*>(host_plane));
    const auto stride = 2 * pitch;
    const bool upload = kind == cudaMemcpyHostToDevice;
    for (const auto& box : boxes) {
        if (width % box.pitch || stride % box.pitch) {
            for (std::size_t i = 0; i < layers; ++i) {
                auto* d = device + i * stride;
                auto* h = host + i * width;
                copy_boxes(upload ? d : h, upload ? h : d, {&box, 1}, kind, stream);
            }
            continue;
        }
        const auto d =
            make_cudaPitchedPtr(device + box.offset, box.pitch, box.pitch, stride / box.pitch);
        const auto h =
            make_cudaPitchedPtr(host + box.offset, box.pitch, box.pitch, width / box.pitch);
        const cudaMemcpy3DParms params{.srcPtr = upload ? h : d,
                                       .dstPtr = upload ? d : h,
                                       .extent = make_cudaExtent(box.width, box.height, layers),
                                       .kind   = kind};
        CUDA_CHECK(cudaMemcpy3DAsync(&params, stream));
    }
}

} // namespace

void StateImageDevicePool::zero_slot(std::int32_t slot, cudaStream_t stream) {
    fill_slot(slot, 0, stream);
}

void StateImageDevicePool::fill_slot(std::int32_t slot, unsigned char value, cudaStream_t stream) {
    validate_slot(slot, slot_count(), "StateImage fill slot is out of range");
    forget_folds(slot);
    if (linear_) { linear_->fill_slot(slot, value, stream); }
    for (const RingGroup& ring : rings_) {
        const std::vector<RowCopy> held = row_copies(
            pages_of(slot), pages_of(slot), {RowRun{.first = 0, .count = held_rows(ring, slot)}});
        const auto parts = ring_parts(ring.spec, ring.parts(), slot);
        if (ring.spec.paged() && batch_ring_pages(parts, held, true, value, stream)) { continue; }
        for (const RingPart& part : parts) {
            for (const RowCopy& rows : held) {
                cudaPitchedPtr box = part.rows.box();
                box.ptr            = part.rows.data + rows.to * part.rows.row;
                CUDA_CHECK(cudaMemset3DAsync(
                    box, value,
                    make_cudaExtent(rows.count * part.rows.row, part.rows.heads, part.rows.layers),
                    stream));
            }
        }
    }
    const Tensor hidden = continuation_hidden_slot(slot);
    CUDA_CHECK(cudaMemsetAsync(hidden.data, value, hidden.bytes(), stream));
    if (history_.data != nullptr) {
        const Tensor part = history_.slice(2, slot, 1);
        CUDA_CHECK(cudaMemsetAsync(part.data, value, part.bytes(), stream));
    }
    if (dflash_local_ && !fill_local_planes(*dflash_local_, slot, value, stream)) {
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
    for (std::int32_t slot = 0; slot < slot_count(); ++slot) { forget_folds(slot); }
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
                                     cudaStream_t stream, std::optional<std::uint64_t> frontier) {
    copy_image(source, destination, stream, frontier, std::nullopt);
}

void StateImageDevicePool::copy_checkpoint(std::int32_t source, std::int32_t destination,
                                           cudaStream_t stream,
                                           std::optional<std::uint64_t> frontier) {
    copy_image(source, destination, stream, frontier, frontier);
}

void StateImageDevicePool::copy_image(std::int32_t source, std::int32_t destination,
                                      cudaStream_t stream, std::optional<std::uint64_t> frontier,
                                      std::optional<std::uint64_t> rings) {
    validate_slot(source, slot_count(), "StateImage copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage copy destination is out of range");
    if (source == destination) { return; }
    require_settled(source);
    forget_folds(destination);
    if (linear_) { linear_->copy_slot(source, destination, stream); }
    copy_rings(source, destination, stream, rings);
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
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream, frontier);
    }
}

void StateImageDevicePool::copy_dflash_local(std::int32_t source, std::int32_t destination,
                                             cudaStream_t stream,
                                             std::optional<std::uint64_t> frontier) {
    validate_slot(source, slot_count(), "StateImage DFlash copy source is out of range");
    validate_slot(destination, slot_count(), "StateImage DFlash copy destination is out of range");
    if (!dflash_local_) { throw std::logic_error("StateImage has no DFlash local component"); }
    if (source != destination) {
        dflash_local_->copy_slot_from(*dflash_local_, source, destination, stream, frontier);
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
    require_settled(source);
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
        const auto boxes = dflash_local_->live_boxes(frontier);
        const auto span  = local_span(*dflash_local_, source);
        if (span && span->width == host_layout_.dflash_local_layer_bytes) {
            const auto group = [&](const LayoutRegion& region, bool value) {
                transfer_local(*span, byte_offset(destination.data, region.offset), value, boxes,
                               cudaMemcpyDeviceToHost, stream);
            };
            group(*host_layout_.dflash_local_k, false);
            group(*host_layout_.dflash_local_v, true);
        } else {
            for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
                const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
                const auto keep = [&](const LayoutRegion& region, const Tensor& plane) {
                    copy_boxes(
                        byte_offset(destination.data,
                                    region.offset + layer * host_layout_.dflash_local_layer_bytes),
                        plane.slice(3, source, 1).data, boxes, cudaMemcpyDeviceToHost, stream);
                };
                keep(*host_layout_.dflash_local_k, view.k);
                keep(*host_layout_.dflash_local_v, view.v);
            }
        }
    }
    for (std::size_t group = 0; group < rings_.size(); ++group) {
        const RingGroup& ring        = rings_[group];
        const KvRingHostLayout& host = host_layout_.rings[group];
        const std::vector<RowCopy> copies = row_copies(
            nullptr, pages_of(source), live_rows(ring.spec, frontier, held_rows(ring, source)));
        const std::uint32_t capacity        = ring.spec.capacity;
        const std::vector<HostPlane> planes = host_planes(host, ring.spec);
        for (const RingPart& part : ring_parts(ring.spec, ring.parts(), source)) {
            copy_ring_rows(planes[part.plane].rows_of(part, destination.data, capacity), part.rows,
                           copies, cudaMemcpyDeviceToHost, stream);
        }
    }
}

void StateImageDevicePool::copy_from_host(HostStateImageConstView source, std::int32_t destination,
                                          cudaStream_t stream,
                                          std::optional<std::uint64_t> frontier) {
    validate_slot(destination, slot_count(),
                  "StateImage copy-from-host destination is out of range");
    validate_host_layout(source.layout, source.data);
    forget_folds(destination);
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
        const auto boxes = dflash_local_->live_boxes(frontier);
        const auto span  = local_span(*dflash_local_, destination);
        if (span && span->width == host_layout_.dflash_local_layer_bytes) {
            const auto group = [&](const LayoutRegion& region, bool value) {
                transfer_local(*span, byte_offset(source.data, region.offset), value, boxes,
                               cudaMemcpyHostToDevice, stream);
            };
            group(*host_layout_.dflash_local_k, false);
            group(*host_layout_.dflash_local_v, true);
        } else {
            for (std::uint32_t layer = 0; layer < dflash_local_->layer_count(); ++layer) {
                const CyclicKVCacheLayerView view = dflash_local_->layer_view(layer);
                const auto give = [&](const LayoutRegion& region, const Tensor& plane) {
                    copy_boxes(
                        plane.slice(3, destination, 1).data,
                        byte_offset(source.data,
                                    region.offset + layer * host_layout_.dflash_local_layer_bytes),
                        boxes, cudaMemcpyHostToDevice, stream);
                };
                give(*host_layout_.dflash_local_k, view.k);
                give(*host_layout_.dflash_local_v, view.v);
            }
        }
    }
    for (std::size_t group = 0; group < rings_.size(); ++group) {
        const RingGroup& ring        = rings_[group];
        const KvRingHostLayout& host = host_layout_.rings[group];
        const std::vector<RowCopy> copies =
            row_copies(pages_of(destination), nullptr,
                       live_rows(ring.spec, frontier, held_rows(ring, destination)));
        const std::uint32_t capacity        = ring.spec.capacity;
        const std::vector<HostPlane> planes = host_planes(host, ring.spec);
        // (read only: the runs are copied from it)
        auto* const image = const_cast<std::byte*>(source.data);
        for (const RingPart& part : ring_parts(ring.spec, ring.parts(), destination)) {
            copy_ring_rows(part.rows, planes[part.plane].rows_of(part, image, capacity), copies,
                           cudaMemcpyHostToDevice, stream);
        }
    }
}

} // namespace ninferno::models::qwen3_5
