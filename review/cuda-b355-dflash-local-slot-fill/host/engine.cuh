#include <optional>
#include <span>
#include "core/device_class.h"
#include "core/cyclic_kv_cache.h"
#include <cuda_bf16.h>

#include "core/dtype.h"

#include <stdexcept>

namespace ninferno {

std::size_t dtype_size(DType dtype) {
    switch (dtype) {
    case DType::BF16:
        return 2;
    case DType::FP32:
        return 4;
    case DType::I32:
        return 4;
    case DType::U8:
        return 1;
    case DType::I64:
        return 8;
    case DType::I8:
        return 1;
    case DType::FP16:
        return 2;
    case DType::FP8_E4M3FN:
        return 1;
    }
    throw std::invalid_argument("invalid DType");
}

} // namespace ninferno

#include "core/tensor.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace ninferno {
namespace {

std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b) {
    if (a < 0 || b < 0) { throw std::invalid_argument("tensor dimensions must be positive"); }
    if (b != 0 && a > std::numeric_limits<std::int64_t>::max() / b) {
        throw std::overflow_error("tensor size overflows int64");
    }
    return a * b;
}

std::array<std::int32_t, 4> normalize_shape(std::initializer_list<std::int32_t> shape) {
    if (shape.size() == 0 || shape.size() > 4) {
        throw std::invalid_argument("tensor rank must be in [1,4]");
    }

    std::array<std::int32_t, 4> out{1, 1, 1, 1};
    std::size_t i = 0;
    for (std::int32_t dim : shape) {
        if (dim <= 0) { throw std::invalid_argument("tensor dimensions must be positive"); }
        out[i++] = dim;
    }
    return out;
}

std::int64_t shape_numel(const std::int32_t (&shape)[4]) {
    std::int64_t total = 1;
    for (std::int32_t dim : shape) {
        if (dim <= 0) { throw std::invalid_argument("tensor dimensions must be positive"); }
        total = checked_mul_i64(total, dim);
    }
    return total;
}

std::int64_t shape_numel(const std::array<std::int32_t, 4>& shape) {
    std::int64_t total = 1;
    for (std::int32_t dim : shape) {
        if (dim <= 0) { throw std::invalid_argument("tensor dimensions must be positive"); }
        total = checked_mul_i64(total, dim);
    }
    return total;
}

void set_contiguous_strides(Tensor& tensor) {
    std::int64_t stride = static_cast<std::int64_t>(dtype_size(tensor.dtype));
    tensor.nb[0]        = stride;
    for (int i = 1; i < 4; ++i) {
        stride       = checked_mul_i64(stride, tensor.ne[i - 1]);
        tensor.nb[i] = stride;
    }
}

} // namespace

Tensor::Tensor(void* data_in, DType dtype_in, std::initializer_list<std::int32_t> shape)
    : data(data_in), dtype(dtype_in) {
    const auto normalized = normalize_shape(shape);
    for (int i = 0; i < 4; ++i) { ne[i] = normalized[i]; }
    set_contiguous_strides(*this);
}

std::int64_t Tensor::numel() const { return shape_numel(ne); }

std::size_t Tensor::bytes() const {
    const std::int64_t elements = numel();
    const std::size_t elem_size = dtype_size(dtype);
    if (elements < 0 ||
        static_cast<unsigned long long>(elements) >
            static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("tensor element count overflows size_t");
    }
    const auto unsigned_elements = static_cast<std::size_t>(elements);
    if (elem_size != 0 && unsigned_elements > std::numeric_limits<std::size_t>::max() / elem_size) {
        throw std::overflow_error("tensor byte size overflows size_t");
    }
    return unsigned_elements * elem_size;
}

bool Tensor::is_contiguous() const {
    std::int64_t expected = static_cast<std::int64_t>(dtype_size(dtype));
    for (int i = 0; i < 4; ++i) {
        if (ne[i] <= 0) { return false; }
        if (ne[i] != 1 && nb[i] != expected) { return false; }
        if (i < 3 && ne[i] != 1) {
            try {
                expected = checked_mul_i64(expected, ne[i]);
            } catch (const std::overflow_error&) { return false; }
        }
    }
    return true;
}

Tensor Tensor::view(std::initializer_list<std::int32_t> shape) const {
    if (!is_contiguous()) { throw std::invalid_argument("view requires a contiguous tensor"); }

    const auto normalized = normalize_shape(shape);
    if (shape_numel(normalized) != numel()) {
        throw std::invalid_argument("view element count mismatch");
    }

    return Tensor(data, dtype, shape);
}

Tensor Tensor::reshape(std::initializer_list<std::int32_t> shape) const { return view(shape); }

Tensor Tensor::slice(int dim, std::int32_t start, std::int32_t len) const {
    if (dim < 0 || dim >= 4) { throw std::invalid_argument("slice dim out of range"); }
    if (start < 0 || len <= 0 || start > ne[dim] || len > ne[dim] - start) {
        throw std::invalid_argument("slice range out of bounds");
    }

    Tensor out                = *this;
    const std::int64_t offset = checked_mul_i64(static_cast<std::int64_t>(start), out.nb[dim]);
    auto* bytes_ptr           = static_cast<unsigned char*>(out.data);
    if (bytes_ptr != nullptr) { bytes_ptr += offset; }
    out.data    = bytes_ptr;
    out.ne[dim] = len;
    return out;
}

Tensor Tensor::permute(std::initializer_list<int> order) const {
    if (order.size() != 4) { throw std::invalid_argument("permute requires four dimensions"); }

    bool seen[4] = {false, false, false, false};
    int dims[4]  = {0, 1, 2, 3};
    int i        = 0;
    for (int dim : order) {
        if (dim < 0 || dim >= 4 || seen[dim]) {
            throw std::invalid_argument("invalid permutation");
        }
        seen[dim] = true;
        dims[i++] = dim;
    }

    Tensor out = *this;
    for (int j = 0; j < 4; ++j) {
        out.ne[j] = ne[dims[j]];
        out.nb[j] = nb[dims[j]];
    }
    return out;
}

bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    return overlaps(a.data, a.bytes(), b.data, b.bytes());
}

} // namespace ninferno

namespace ninferno::ops::detail::probe {
struct CacheView{
    std::vector<CyclicKVCacheLayerView> rows;
    auto layer_count()const{return rows.size();}
    auto layer_view(std::uint32_t i)const{return rows.at(i);}
};
void set_views(CacheView& cache,unsigned char* mem,int L,int H,int capacity,bool q8,int slots){
    for(int i=0;i<L;++i){
        auto tensor=[&](bool v){
            Tensor t(mem,q8?DType::I8:(v?DType::FP16:DType::BF16),{q8?132:128,capacity,H,slots});
            mem+=t.bytes();
            return t;
        };
        cache.rows.push_back({tensor(false),tensor(true)});
    }
}
}

namespace ninferno {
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


}
namespace ninferno::models::qwen3_5 {
using namespace ninferno::ops::detail::probe;
using Shape=CyclicKVCache::Box;
struct LocalSpan {
    std::uint8_t* first;
    std::size_t width, pitch, layers;
};

// The ordinary DFlash layout interleaves K and V with equal
// slot widths. Prove the pitch from the actual views before
// grouping operations across all layers. Leave custom layouts alone.
std::optional<LocalSpan> local_span(const CacheView& cache, int slot) {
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

bool fill_local_planes(const CacheView& cache, int slot, unsigned char value,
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
}
