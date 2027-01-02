#include "ninferno/ops/scatter.h"

#include "core/device.h"
#include "ops/common/tensor_checks.h"
#include "ops/launcher/scatter.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops {

void scatter(const Tensor& src, const Tensor& indices, Tensor& dst, cudaStream_t stream) {
    if (src.dtype != DType::BF16 || dst.dtype != DType::BF16 || indices.dtype != DType::I32) {
        throw std::invalid_argument("scatter: src/dst must be BF16 and indices must be I32");
    }
    if (src.ne[2] != 1 || src.ne[3] != 1 || dst.ne[2] != 1 || dst.ne[3] != 1 ||
        indices.ne[1] != 1 || indices.ne[2] != 1 || indices.ne[3] != 1 || src.ne[0] != dst.ne[0] ||
        indices.ne[0] != src.ne[1]) {
        throw std::invalid_argument("scatter: expected src [D,V], indices [V], dst [D,T]");
    }
    if (src.ne[0] < 0 || src.ne[1] < 0 || dst.ne[1] < 0) {
        throw std::invalid_argument("scatter: negative dimension");
    }
    if (src.ne[0] == 0 || src.ne[1] == 0) { return; }
    if (!src.is_contiguous() || !indices.is_contiguous() || !dst.is_contiguous()) {
        throw std::invalid_argument("scatter: tensors must be contiguous");
    }
    if (src.data == nullptr || indices.data == nullptr || dst.data == nullptr) {
        throw std::invalid_argument("scatter: tensor data must be non-null");
    }
    detail::scatter_launch(src, indices, dst, stream);
}

bool try_scatter_copy(const Tensor& src, const Tensor& indices, Tensor& dst, Tensor& frame,
                      cudaStream_t stream) {
    const int d = src.ne[0], columns = src.ne[1];
    const auto plane = [&](const Tensor& x, int rows) {
        return x.dtype == DType::BF16 && x.ne[0] == d && x.ne[1] == rows && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data && x.is_contiguous();
    };
    if (d <= 0 || columns <= 0 || dst.ne[1] < columns || !plane(src, columns) ||
        !plane(frame, columns) || !plane(dst, dst.ne[1]) || indices.dtype != DType::I32 ||
        indices.ne[0] != columns || indices.ne[1] != 1 || indices.ne[2] != 1 ||
        indices.ne[3] != 1 || !indices.data || !indices.is_contiguous() ||
        !aligned_to(indices.data, 4) || overlaps(dst, src) || overlaps(dst, indices) ||
        overlaps(dst, frame) || overlaps(frame, src) || overlaps(frame, indices))
        return false;
    return detail::scatter_copy_launch(src, indices, dst, frame, stream);
}

void scatter_bf16_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                        Tensor& destination, cudaStream_t stream) {
    const std::int32_t width = source.ne[1];
    const std::int32_t batch = source.ne[2];
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16 ||
        lanes.dtype != DType::I32 || valid_columns.dtype != DType::I32 || source.ne[0] <= 0 ||
        (source.ne[0] % 8) != 0 || width <= 0 || batch <= 0 || source.ne[3] != 1 ||
        destination.ne[0] != source.ne[0] || destination.ne[1] != width || destination.ne[2] <= 0 ||
        destination.ne[3] != 1 || lanes.ne[0] != batch || valid_columns.ne[0] != batch ||
        lanes.ne[1] != 1 || valid_columns.ne[1] != 1 || lanes.ne[2] != 1 ||
        valid_columns.ne[2] != 1 || lanes.ne[3] != 1 || valid_columns.ne[3] != 1) {
        throw std::invalid_argument("scatter_bf16_batch: invalid [D,W,B] to [D,W,C] geometry");
    }
    if (!source.is_contiguous() || !lanes.is_contiguous() || !valid_columns.is_contiguous() ||
        source.data == nullptr || lanes.data == nullptr || valid_columns.data == nullptr ||
        destination.data == nullptr || destination.nb[0] != 2 ||
        (destination.nb[1] % static_cast<std::int64_t>(sizeof(uint4))) != 0 ||
        (destination.nb[2] % static_cast<std::int64_t>(sizeof(uint4))) != 0 ||
        ((reinterpret_cast<std::uintptr_t>(source.data) |
          reinterpret_cast<std::uintptr_t>(destination.data)) &
         15U) != 0U) {
        throw std::invalid_argument(
            "scatter_bf16_batch: tensors must have aligned dense-column storage");
    }
    detail::scatter_bf16_batch_launch(source, lanes, valid_columns, destination, stream);
}

void copy_bf16_rows(const Tensor& source, const Tensor& destination, cudaStream_t stream) {
    constexpr const char* op = "copy_bf16_rows";
    const std::size_t row    = static_cast<std::size_t>(source.ne[0]) * dtype_size(DType::BF16);
    for (const Tensor* t : {&source, &destination}) {
        if (t->dtype != DType::BF16 || t->data == nullptr || t->ne[0] <= 0 || t->ne[1] <= 0 ||
            t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] != source.ne[0] ||
            t->ne[1] != source.ne[1] || t->nb[0] != dtype_size(DType::BF16) || t->nb[1] < row) {
            throw std::invalid_argument(std::string(op) +
                                        ": two BF16 [R,T] views of dense rows, of one shape");
        }
    }
    if (source.data == destination.data) {
        throw std::invalid_argument(std::string(op) + ": the views must not overlap");
    }
    detail::copy_bf16_rows_launch(source, destination, stream);
}

void extract_bf16_columns(const Tensor& source, std::int32_t source_offset, Tensor& destination,
                          cudaStream_t stream) {
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16) {
        throw std::invalid_argument("extract_bf16_columns: tensors must be BF16");
    }
    if (source.ne[0] <= 0 || source.ne[1] <= 0 || destination.ne[0] <= 0 ||
        destination.ne[1] != source.ne[1] || source.ne[2] != 1 || source.ne[3] != 1 ||
        destination.ne[2] != 1 || destination.ne[3] != 1 || source_offset < 0 ||
        source_offset > source.ne[0] - destination.ne[0]) {
        throw std::invalid_argument("extract_bf16_columns: invalid rank-2 slice geometry");
    }
    if (!source.is_contiguous() || !destination.is_contiguous() || source.data == nullptr ||
        destination.data == nullptr) {
        throw std::invalid_argument(
            "extract_bf16_columns: tensors must be contiguous and non-null");
    }
    if (source.data == destination.data) {
        throw std::invalid_argument("extract_bf16_columns: source and destination must not alias");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width         = static_cast<std::size_t>(destination.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(source.ne[0]) * element_bytes;
    const std::size_t destination_pitch =
        static_cast<std::size_t>(destination.ne[0]) * element_bytes;
    const auto* source_ptr = static_cast<const unsigned char*>(source.data) +
                             static_cast<std::size_t>(source_offset) * element_bytes;
    CUDA_CHECK(cudaMemcpy2DAsync(destination.data, destination_pitch, source_ptr, source_pitch,
                                 width, static_cast<std::size_t>(destination.ne[1]),
                                 cudaMemcpyDeviceToDevice, stream));
}

void regroup_bf16_heads(const Tensor& source, std::int32_t groups, Tensor& destination,
                        cudaStream_t stream) {
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16) {
        throw std::invalid_argument("regroup_bf16_heads: tensors must be BF16");
    }
    for (int i = 0; i < 4; ++i) {
        if (source.ne[i] != destination.ne[i] || source.ne[i] <= 0) {
            throw std::invalid_argument("regroup_bf16_heads: shapes must match and be positive");
        }
    }
    if (source.ne[0] % 8 != 0 || groups <= 0 || source.ne[1] % groups != 0) {
        throw std::invalid_argument(
            "regroup_bf16_heads: D must be a multiple of eight and groups must divide H");
    }
    if (!source.is_contiguous() || !destination.is_contiguous() || source.data == nullptr ||
        destination.data == nullptr) {
        throw std::invalid_argument("regroup_bf16_heads: tensors must be contiguous and non-null");
    }
    if (((reinterpret_cast<std::uintptr_t>(source.data) |
          reinterpret_cast<std::uintptr_t>(destination.data)) &
         0xfU) != 0) {
        throw std::invalid_argument("regroup_bf16_heads: tensors must be 16-byte aligned");
    }
    if (source.data == destination.data) {
        throw std::invalid_argument("regroup_bf16_heads: source and destination must not alias");
    }
    detail::regroup_bf16_heads_launch(source, groups, destination, stream);
}

} // namespace ninferno::ops
