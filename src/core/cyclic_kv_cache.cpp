#include "core/cyclic_kv_cache.h"

#include "core/device.h"
#include "core/cyclic_kv_copy.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno {
namespace {

constexpr std::size_t kArenaAlign = 256;

std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t alignment) {
    const std::uint64_t mask    = static_cast<std::uint64_t>(alignment) - 1U;
    const std::uint64_t aligned = (static_cast<std::uint64_t>(value) + mask) & ~mask;
    if (aligned > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Cyclic KV padded capacity is out of range");
    }
    return static_cast<std::uint32_t>(aligned);
}

} // namespace

CyclicKVCacheLayout plan_cyclic_kv_cache(LayoutBuilder& builder, std::uint32_t layers,
                                         std::uint32_t capacity, std::int32_t num_kv_heads,
                                         std::int32_t head_dim, std::int32_t lane_capacity,
                                         bool int8) {
    if (layers == 0 || capacity == 0 ||
        capacity > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        num_kv_heads <= 0 || head_dim <= 0 || lane_capacity <= 0 || (int8 && head_dim % 64 != 0)) {
        throw std::invalid_argument("Cyclic KV geometry is invalid");
    }

    CyclicKVCacheLayout layout;
    layout.capacity        = capacity;
    layout.padded_capacity = align_up_u32(capacity, 128);
    layout.num_kv_heads    = num_kv_heads;
    layout.head_dim        = head_dim;
    layout.lane_capacity   = lane_capacity;
    layout.int8            = int8;
    layout.k.reserve(layers);
    layout.v.reserve(layers);
    const auto padded = static_cast<std::int32_t>(layout.padded_capacity);
    const std::int32_t row = int8 ? cyclic_kv_int8_row_bytes(head_dim) : head_dim;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        layout.k.push_back(builder.add_tensor(int8 ? DType::I8 : DType::BF16,
                                              {row, padded, num_kv_heads, lane_capacity},
                                              kArenaAlign, "Cyclic KV K"));
        layout.v.push_back(builder.add_tensor(int8 ? DType::I8 : DType::FP16,
                                              {row, padded, num_kv_heads, lane_capacity},
                                              kArenaAlign, "Cyclic KV V"));
    }
    return layout;
}

std::size_t CyclicKVCacheLayout::payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const TensorRegion& region : k) { total += region.region.bytes; }
    for (const TensorRegion& region : v) { total += region.region.bytes; }
    return total;
}

CyclicKVCache::CyclicKVCache(DeviceSpan backing, const CyclicKVCacheLayout& layout)
    : capacity_(layout.capacity), padded_capacity_(layout.padded_capacity),
      num_kv_heads_(layout.num_kv_heads), head_dim_(layout.head_dim),
      lane_capacity_(layout.lane_capacity), int8_(layout.int8) {
    if (layout.k.empty() || layout.v.size() != layout.k.size() || capacity_ == 0 ||
        padded_capacity_ < capacity_ || num_kv_heads_ <= 0 || head_dim_ <= 0 ||
        lane_capacity_ <= 0) {
        throw std::invalid_argument("Cyclic KV layout is inconsistent");
    }
    const std::array<std::int32_t, 4> expected_shape{
        row_elements(), static_cast<std::int32_t>(padded_capacity_), num_kv_heads_, lane_capacity_};
    const DType k_dtype = int8_ ? DType::I8 : DType::BF16;
    const DType v_dtype = int8_ ? DType::I8 : DType::FP16;
    k_.reserve(layout.k.size());
    v_.reserve(layout.v.size());
    for (std::size_t layer = 0; layer < layout.k.size(); ++layer) {
        if (layout.k[layer].dtype != k_dtype || layout.v[layer].dtype != v_dtype ||
            layout.k[layer].shape != expected_shape || layout.v[layer].shape != expected_shape) {
            throw std::invalid_argument("Cyclic KV layer layout is inconsistent");
        }
        k_.push_back(layout.k[layer].bind(backing));
        v_.push_back(layout.v[layer].bind(backing));
    }
}

std::uint32_t CyclicKVCache::layer_count() const noexcept {
    return static_cast<std::uint32_t>(k_.size());
}

CyclicKVCacheLayerView CyclicKVCache::layer_view(std::uint32_t layer) const {
    if (layer >= layer_count()) { throw std::out_of_range("Cyclic KV layer is out of range"); }
    return {
        .k               = k_[layer],
        .v               = v_[layer],
        .capacity        = capacity_,
        .padded_capacity = padded_capacity_,
        .num_kv_heads    = num_kv_heads_,
        .head_dim        = head_dim_,
        .lane_capacity   = lane_capacity_,
        .int8            = int8_,
    };
}

void CyclicKVCache::copy_slot_from(const CyclicKVCache& source, std::int32_t source_slot,
                                   std::int32_t destination_slot, cudaStream_t stream,
                                   std::optional<std::uint64_t> frontier) {
    if (source.layer_count() != layer_count() || source.capacity_ != capacity_ ||
        source.padded_capacity_ != padded_capacity_ || source.num_kv_heads_ != num_kv_heads_ ||
        source.head_dim_ != head_dim_ || source.int8_ != int8_) {
        throw std::invalid_argument("Cyclic KV copy requires identical component geometry");
    }
    if (source_slot < 0 || source_slot >= source.lane_capacity_) {
        throw std::out_of_range("Cyclic KV source slot is out of range");
    }
    if (destination_slot < 0 || destination_slot >= lane_capacity_) {
        throw std::out_of_range("Cyclic KV destination slot is out of range");
    }
    if (&source == this && source_slot == destination_slot) { return; }
    const std::vector<Box> boxes = live_boxes(frontier);
    if (frontier && *frontier <= 64 && head_dim_ <= 256 &&
        detail::try_copy_cyclic_prefix(k_, v_, source.k_, source.v_, source_slot, destination_slot,
                                       boxes, stream)) {
        return;
    }
    for (const auto& [to, from] : {std::pair(&k_, &source.k_), std::pair(&v_, &source.v_)}) {
        for (std::size_t layer = 0; layer < to->size(); ++layer) {
            copy_boxes((*to)[layer].slice(3, destination_slot, 1).data,
                       (*from)[layer].slice(3, source_slot, 1).data, boxes,
                       cudaMemcpyDeviceToDevice, stream);
        }
    }
}

std::vector<CyclicKVCache::Box>
CyclicKVCache::live_boxes(std::optional<std::uint64_t> frontier) const {
    const std::size_t heads  = static_cast<std::size_t>(num_kv_heads_);
    const std::size_t plane  = k_.front().slice(3, 0, 1).bytes();
    const std::uint64_t rows = std::min<std::uint64_t>(frontier.value_or(capacity_), capacity_);
    if (rows == capacity_) { return {{.offset = 0, .pitch = plane, .width = plane, .height = 1}}; }
    if (rows == 0) { return {}; }
    const auto box = [&](std::size_t offset, std::size_t row) {
        return Box{.offset = offset,
                   .pitch  = row * padded_capacity_,
                   .width  = row * static_cast<std::size_t>(rows),
                   .height = heads};
    };
    const auto dim = static_cast<std::size_t>(head_dim_);
    if (!int8_) { return {box(0, 2 * dim)}; }
    return {box(0, dim), box(dim * padded_capacity_ * heads, 2 * (dim / 64))};
}

void copy_boxes(void* destination, const void* source, std::span<const CyclicKVCache::Box> boxes,
                cudaMemcpyKind kind, cudaStream_t stream) {
    for (const CyclicKVCache::Box& box : boxes) {
        auto* const to         = static_cast<std::byte*>(destination) + box.offset;
        const auto* const from = static_cast<const std::byte*>(source) + box.offset;
        if (box.height == 1) {
            CUDA_CHECK(cudaMemcpyAsync(to, from, box.width, kind, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(to, box.pitch, from, box.pitch, box.width, box.height,
                                         kind, stream));
        }
    }
}

} // namespace ninferno
