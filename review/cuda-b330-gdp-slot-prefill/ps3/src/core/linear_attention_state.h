#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninferno {

struct LinearAttentionStatePoolSpec {
    std::uint32_t layers        = 0;
    std::int32_t conv_channels  = 0;
    std::int32_t conv_width     = 0;
    std::int32_t value_heads    = 0;
    std::int32_t value_head_dim = 0;
    std::int32_t key_head_dim   = 0;
    std::int32_t slot_count     = 1;
    DType conv_dtype            = DType::BF16;
    // FP32, BF16 or FP16 (RecurrentStateStorage).
    DType recurrent_dtype = DType::FP32;
};

struct LinearAttentionStatePoolLayout {
    LinearAttentionStatePoolSpec spec;
    std::vector<LayoutRegion> conv;
    std::vector<LayoutRegion> recurrent;
};

struct LinearAttentionStateAllLayersView {
    Tensor conv_layer0;
    Tensor recurrent_layer0;
    std::int64_t conv_layer_stride_bytes      = 0;
    std::int64_t recurrent_layer_stride_bytes = 0;
    LinearAttentionStatePoolSpec spec;
};

// A single slot in all layers. Each row is contiguous and the pitch
// includes other slots, the other state component, and alignment gaps.
struct LinearAttentionSlotRows {
    void* data;
    std::size_t width;
    std::size_t pitch;
    std::uint32_t layers;

    void copy_to(void* destination, std::size_t stride, cudaMemcpyKind kind,
                 cudaStream_t stream) const;
    void copy_from(const void* source, std::size_t stride, cudaMemcpyKind kind,
                   cudaStream_t stream) const;
    void fill(unsigned char value, cudaStream_t stream) const;
};

struct LinearAttentionStateLayerView {
    Tensor conv;
    Tensor recurrent;
};

[[nodiscard]] LinearAttentionStatePoolLayout
plan_linear_attention_state_pool(LayoutBuilder& builder, const LinearAttentionStatePoolSpec& spec);

/**
 * Fixed-capacity physical storage for model-level Linear Attention state images.
 *
 * One logical slot selects the same frontier across every layer's convolution and recurrent
 * component. The pool owns no slot roles, validity, request metadata, allocation policy, or CUDA
 * stream. Construction binds caller-owned backing without mutating it.
 */
class LinearAttentionStatePool {
public:
    LinearAttentionStatePool(DeviceSpan backing, const LinearAttentionStatePoolLayout& layout);

    LinearAttentionStatePool(const LinearAttentionStatePool&)            = delete;
    LinearAttentionStatePool& operator=(const LinearAttentionStatePool&) = delete;
    LinearAttentionStatePool(LinearAttentionStatePool&&)                 = delete;
    LinearAttentionStatePool& operator=(LinearAttentionStatePool&&)      = delete;

    [[nodiscard]] const LinearAttentionStatePoolSpec& spec() const noexcept { return spec_; }

    [[nodiscard]] std::uint32_t layer_count() const noexcept;
    [[nodiscard]] std::int32_t slot_count() const noexcept;
    [[nodiscard]] LinearAttentionStateLayerView layer_view(std::uint32_t layer) const;
    [[nodiscard]] LinearAttentionStateAllLayersView all_layers_view() const;
    [[nodiscard]] Tensor conv_slot(std::uint32_t layer, std::int32_t slot) const;
    [[nodiscard]] Tensor recurrent_slot(std::uint32_t layer, std::int32_t slot) const;

    [[nodiscard]] LinearAttentionSlotRows conv_rows(std::int32_t slot) const;
    [[nodiscard]] LinearAttentionSlotRows recurrent_rows(std::int32_t slot) const;

    void copy_slot(std::int32_t src, std::int32_t dst, cudaStream_t stream);
    // Slot `src` of another pool of the same geometry into slot `dst` of this one.
    void copy_slot_from(const LinearAttentionStatePool& source, std::int32_t src, std::int32_t dst,
                        cudaStream_t stream);
    void zero_slot(std::int32_t slot, cudaStream_t stream);
    // Sets every byte of one slot (all layers) to value.
    void fill_slot(std::int32_t slot, unsigned char value, cudaStream_t stream);
    void zero_all(cudaStream_t stream);

private:
    std::vector<Tensor> conv_;
    std::vector<Tensor> recurrent_;
    LinearAttentionStatePoolSpec spec_;
    std::size_t conv_stride_      = 0;
    std::size_t recurrent_stride_ = 0;
};

} // namespace ninferno
