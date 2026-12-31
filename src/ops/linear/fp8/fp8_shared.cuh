#pragma once
#include "core/per_device.h"
#include "ops/common/arch_limits.h"
#include "core/device.h"

#include <stdexcept>

namespace ninferno::ops::detail {
// The bytes a kernel here declares as an array; above them the launch asks for them. nvlink charges
// an array two entries name to the other entries of its link, over the limit where it is 48 KiB, and
// which entries share a link moves with every new source. From sm_89 on, where 48 KiB tiles are
// many, none is an array; below, nothing changes.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 89
inline constexpr int kFp8ArrayBytes = kStaticSharedBytesPerBlock - 1;
#else
inline constexpr int kFp8ArrayBytes = kStaticSharedBytesPerBlock;
#endif

// `Scale` keeps the kernels of the two scale words from naming one array.
template <int Bytes, class Scale>
__device__ __forceinline__ unsigned char* fp8_shared_storage() {
    // No upper bound here: a tile over the build's shared memory (Turing's 64 KiB) compiles, and
    // its launch is refused on the host (*_prepare_shared). NINFERNO-SPECIAL(arch:sm75)
    static_assert(Bytes > 0);
    if constexpr (Bytes > kFp8ArrayBytes) {
        extern __shared__ __align__(16) unsigned char shared_dynamic[];
        return shared_dynamic;
    } else {
        __shared__ __align__(16) unsigned char shared_static[Bytes];
        return shared_static;
    }
}

template <int Bytes, auto Kernel, bool Dynamic = false>
int fp8_prepare_shared() {
    if constexpr (Bytes > kMaxSharedBytesPerBlock) {
        // Routes take a fitting schedule (kFitsSharedLimit); a direct call is refused.
#ifdef NINFERNO_SHARED_AUDIT
        shared_limit_audit<Bytes, Kernel>();
#endif
        throw std::invalid_argument("FP8: schedule exceeds this build's shared memory");
    } else if constexpr (Bytes > kFp8ArrayBytes) {
        static ::ninferno::PerDevice<bool> status;
        ::ninferno::allow_dynamic_smem(status, Kernel, Bytes);
        return Bytes;
    } else {
        return Dynamic ? Bytes : 0;
    }
}

template <class Schedule, class Epilogue>
inline constexpr int fp8_mma_shared_bytes = [] {
    constexpr int extra = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 0;
    }();
    return Schedule::kSharedBytes > extra ? Schedule::kSharedBytes : extra;
}();
} // namespace ninferno::ops::detail
