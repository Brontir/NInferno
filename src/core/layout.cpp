#include "core/layout.h"

#include "core/checked.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno {
namespace {

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

// Tensor::bytes of a contiguous tensor of `shape`, without the tensor: a persistent layout has
// hundreds of regions, and a plan lays out hundreds of thousands of them. A shape the tensor
// refuses is refused by it.
std::size_t contiguous_bytes(DType dtype, std::initializer_list<std::int32_t> shape) {
    std::int64_t bytes = static_cast<std::int64_t>(dtype_size(dtype));
    bool fits          = shape.size() != 0 && shape.size() <= 4;
    for (const std::int32_t extent : shape) {
        fits = fits && extent > 0 && !mul_overflow(bytes, extent, &bytes);
    }
    return fits ? static_cast<std::size_t>(bytes) : Tensor(nullptr, dtype, shape).bytes();
}

} // namespace

DeviceSpan LayoutRegion::bind(DeviceSpan backing) const {
    if (backing.data == nullptr) { throw std::invalid_argument("layout backing is null"); }
    if (!is_power_of_two(alignment)) {
        throw std::logic_error("layout region has an invalid alignment");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(backing.data);
    if ((base + offset) % alignment != 0) {
        throw std::invalid_argument("layout backing does not satisfy region alignment");
    }
    if (offset > backing.bytes || bytes > backing.bytes - offset) {
        throw std::out_of_range("layout region exceeds its backing allocation");
    }
    return DeviceSpan{static_cast<unsigned char*>(backing.data) + offset, bytes, backing.page};
}

Tensor TensorRegion::bind(DeviceSpan backing) const {
    Tensor expected(nullptr, dtype, {shape[0], shape[1], shape[2], shape[3]});
    if (expected.bytes() != region.bytes) {
        throw std::logic_error("tensor layout has an inconsistent byte size");
    }
    return Tensor(region.bind(backing).data, dtype, {shape[0], shape[1], shape[2], shape[3]});
}

LayoutBuilder::Scope::Scope(LayoutBuilder& builder) noexcept
    : builder_(&builder), saved_cursor_(builder.cursor_) {}

LayoutBuilder::Scope::~Scope() noexcept {
    if (builder_ != nullptr) { builder_->cursor_ = saved_cursor_; }
}

LayoutBuilder::Scope::Scope(Scope&& other) noexcept
    : builder_(other.builder_), saved_cursor_(other.saved_cursor_) {
    other.builder_ = nullptr;
}

LayoutRegion LayoutBuilder::add(std::size_t bytes, std::size_t alignment, std::string_view label) {
    if (bytes == 0) { throw std::invalid_argument(std::string(label) + " must not be empty"); }
    const std::size_t offset = align_up(cursor_, alignment, label);
    cursor_                  = checked_add(offset, bytes, label);
    if (cursor_ > peak_) { peak_ = cursor_; }
    return LayoutRegion{offset, bytes, alignment};
}

TensorRegion LayoutBuilder::add_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                       std::size_t alignment, std::string_view label) {
    TensorRegion out;
    out.region = add(contiguous_bytes(dtype, shape), alignment, label);
    out.dtype  = dtype;
    std::copy(shape.begin(), shape.end(), out.shape.begin());
    return out;
}

LayoutBuilder::Scope LayoutBuilder::scope() noexcept { return Scope(*this); }

std::size_t LayoutBuilder::finish(std::size_t alignment, std::string_view label) const {
    return align_up(peak_, alignment, label);
}

WorkspaceLayoutBuilder::Scope::Scope(WorkspaceLayoutBuilder& builder) noexcept
    : builder_(&builder), saved_cursor_(builder.cursor_) {}

WorkspaceLayoutBuilder::Scope::~Scope() noexcept {
    if (builder_ != nullptr) { builder_->cursor_ = saved_cursor_; }
}

WorkspaceLayoutBuilder::Scope::Scope(Scope&& other) noexcept
    : builder_(other.builder_), saved_cursor_(other.saved_cursor_) {
    other.builder_ = nullptr;
}

Tensor WorkspaceLayoutBuilder::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                                     std::size_t alignment) {
    Tensor tensor(nullptr, dtype, shape);
    const std::size_t offset = align_up(cursor_, alignment, "workspace layout");
    cursor_                  = checked_add(offset, tensor.bytes(), "workspace layout");
    if (cursor_ > peak_) { peak_ = cursor_; }
    note(offset, tensor.bytes(), false);
    return tensor;
}

DeviceSpan WorkspaceLayoutBuilder::alloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) { return {}; }
    const std::size_t offset = align_up(cursor_, alignment, "workspace layout");
    cursor_                  = checked_add(offset, bytes, "workspace layout");
    if (cursor_ > peak_) { peak_ = cursor_; }
    note(offset, bytes, true);
    return DeviceSpan{nullptr, bytes};
}

void WorkspaceLayoutBuilder::note(std::size_t offset, std::size_t bytes, bool scratch) {
    if (sink_ != nullptr) { sink_->push_back({op_, offset, bytes, scratch}); }
}

WorkspaceLayoutBuilder::Scope WorkspaceLayoutBuilder::scope() noexcept { return Scope(*this); }

std::size_t WorkspaceLayoutBuilder::peak_bytes(std::size_t alignment) const {
    return align_up(peak_, alignment, "workspace layout");
}

} // namespace ninferno
