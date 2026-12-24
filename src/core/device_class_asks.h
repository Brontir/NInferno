#pragma once

#include <cstdint>

namespace ninferno {

// How often this thread has asked which board it is on, by device_class() or a PerDevice cache.
// Without a substitute each takes a call of the CUDA runtime, up to a microsecond. A test bounds
// what a plan asks (tests/test_plan_device_class.cpp).
[[nodiscard]] std::uint64_t device_class_asks() noexcept;

} // namespace ninferno
