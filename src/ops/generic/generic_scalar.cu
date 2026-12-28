// Generic A16 projection when the activation is not vector-aligned or K is off a tile step.
#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"

#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// One warp per (row, token). Resolve the codec once at launch so the K loop can
// address its planes directly. Unroll whole 128-column groups to overlap their
// loads without changing any lane's FMA order or the warp reduction.
template <WeightCodec Codec>
__global__ __launch_bounds__(256) void scalar_kernel(GemmArgs a, Epilogue epilogue) {
    const int lane  = threadIdx.x & 31;
    const auto warp = static_cast<std::int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (warp >= static_cast<std::int64_t>(a.rows) * a.tokens) return;
    const int l     = static_cast<int>(warp % a.rows);
    const int token = static_cast<int>(warp / a.rows);
    const auto* x =
        static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(token) * a.ldx;
    const int full  = a.k & ~127;
    const int sets  = epilogue == Epilogue::SwiGlu ? 2 : 1;
    float result[2] = {};
    for (int s = 0; s < sets; ++s) {
        const int row = a.row_begin + l + (s == 1 ? a.up_offset : 0);
        float sum     = 0.0F;
        for (int base = 0; base < full; base += 128) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = base + lane + i * 32;
                sum         = fmaf(decode_element(a, Codec, row, k), __bfloat162float(x[k]), sum);
            }
        }
        for (int i = lane; i < a.k - full; i += 32) {
            const int k = full + i;
            sum         = fmaf(decode_element(a, Codec, row, k), __bfloat162float(x[k]), sum);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, o);
        result[s] = sum;
    }
    if (lane != 0) return;
    if (epilogue == Epilogue::SwiGlu) {
        store_output<Epilogue::SwiGlu>(a, l, token, generic_gate(a, result[0]) * result[1]);
    } else if (epilogue == Epilogue::AddResidual) {
        store_output<Epilogue::AddResidual>(a, l, token, result[0]);
    } else {
        store_output<Epilogue::Store>(a, l, token, result[0]);
    }
}

template <std::size_t... I>
bool try_scalar(WeightCodec codec, Epilogue epilogue, const GemmArgs& args, unsigned blocks,
                cudaStream_t stream, std::index_sequence<I...>) {
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        if constexpr (entry.has_value()) {
            if (codec == *entry) {
                scalar_kernel<*entry><<<blocks, 256, 0, stream>>>(args, epilogue);
                return true;
            }
        }
        return false;
    };
    return (launch.template operator()<I>() || ...);
}
} // namespace

void launch_scalar(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                   cudaStream_t stream) {
    if (epilogue != Epilogue::Store && epilogue != Epilogue::AddResidual &&
        epilogue != Epilogue::SwiGlu) {
        throw std::invalid_argument("generic scalar: unknown epilogue");
    }
    const std::int64_t warps  = static_cast<std::int64_t>(args.rows) * args.tokens;
    const std::int64_t blocks = (warps + 7) / 8;
    if (blocks > 0x7fffffffLL) throw std::invalid_argument("generic scalar: problem too large");
    if (!try_scalar(codec, epilogue, args, static_cast<unsigned>(blocks), stream,
                    std::make_index_sequence<kFormatFacts.size()>{})) {
        throw std::invalid_argument("generic scalar: unknown codec");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
