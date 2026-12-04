#include "models/qwen3_5/execution/qwen4.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninferno::models::qwen3_5::execution {
namespace {

constexpr std::int32_t kChainRows      = 32;
constexpr std::int32_t kChainSequences = 8;

__global__ void gdn_gating_kernel(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g, float* beta, int heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * tokens) { return; }
    const int h          = i % heads;
    const int t          = i / heads;
    const float b        = __bfloat162float(ba[t * 2 * heads + h]);
    const float a        = __bfloat162float(ba[t * 2 * heads + heads + h]) + dt_bias[h];
    const float softplus = a > 20.0F ? a : log1pf(expf(a));
    g[i]                 = -expf(a_log[h]) * softplus;
    beta[i]              = 1.0F / (1.0F + expf(-b));
}

__global__ void move_slots_kernel(const std::int32_t* source, const std::int32_t* destination,
                                  float* conv, std::int64_t conv_stride, std::int32_t* tokens) {
    const int b = blockIdx.y;
    const int s = source[b];
    const int d = destination[b];
    if (s == d) { return; }
    const auto* from = reinterpret_cast<const float4*>(conv + s * conv_stride);
    auto* to         = reinterpret_cast<float4*>(conv + d * conv_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        to[i] = from[i];
    }
    if (blockIdx.x == 0 && threadIdx.x < 2) {
        tokens[2 * d + threadIdx.x] = tokens[2 * s + threadIdx.x];
    }
}

__global__ void advance_tokens_kernel(const std::int32_t* tokens, int rows, int sequences,
                                      const std::int32_t* slots, std::int32_t* history) {
    const int b = threadIdx.x;
    if (b >= sequences) { return; }
    std::int32_t* h         = history + 2 * slots[b];
    const std::int32_t last = tokens[rows * b + rows - 1];
    const std::int32_t prev = rows >= 2 ? tokens[rows * b + rows - 2] : h[0];
    h[0]                    = last;
    h[1]                    = prev;
}

__global__ void residual_bf16_kernel(const float4* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const float4 v = in[i];
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

} // namespace

void qwen4_residual_to_bf16(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    if (residual.dtype != DType::FP32 || out.dtype != DType::BF16 ||
        residual.numel() != out.numel() || residual.numel() % 4 != 0 || !residual.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("qwen4_residual_to_bf16: shapes or dtypes mismatch");
    }
    const std::int64_t quads = residual.numel() / 4;
    const int blocks         = static_cast<int>(std::min<std::int64_t>((quads + 255) / 256, 1024));
    residual_bf16_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float4*>(residual.data),
                                                     static_cast<__nv_bfloat162*>(out.data), quads);
    CUDA_CHECK(cudaGetLastError());
}

bool qwen4_qsa_available() noexcept { return true; }

Qwen4RuntimeState& qwen4_runtime_state() {
    static Qwen4RuntimeState state;
    return state;
}

void qwen4_bind_state(const Tensor& conv_history, std::int32_t qsa_layers,
                      std::int32_t table_rows) {
    auto& state = qwen4_runtime_state();
    if (conv_history.data == state.conv_history.data && state.storage.p != nullptr) { return; }
    if (conv_history.dtype != DType::FP32 || conv_history.ne[0] % 4 != 0) {
        throw std::invalid_argument("Qwen4 PLE history plane must be FP32 [channels, rows, slots]");
    }
    const auto align         = [](std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); };
    const std::int32_t slots = conv_history.ne[2];
    state.conv_history       = conv_history;
    const std::size_t token_bytes = std::size_t(2) * slots * sizeof(std::int32_t);
    const std::size_t parent_bytes =
        std::size_t(kChainRows) * kChainSequences * sizeof(std::int32_t);
    const std::size_t parent_offset = align(token_bytes);
    const std::size_t ones_offset   = parent_offset + align(parent_bytes);
    state.storage                   = DeviceBuffer(ones_offset + 256);
    const std::vector<std::int32_t> host(std::size_t(2) * slots, -1);
    state.storage.copy_from_host(host.data(), token_bytes);
    std::vector<std::int32_t> parents(std::size_t(kChainRows) * kChainSequences);
    for (int b = 0; b < kChainSequences; ++b) {
        for (int t = 0; t < kChainRows; ++t) { parents[std::size_t(b) * kChainRows + t] = t - 1; }
    }
    state.storage.copy_from_host(parents.data(), parent_bytes, parent_offset);
    const std::vector<std::int32_t> ones(32, 1);
    state.storage.copy_from_host(ones.data(), ones.size() * sizeof(std::int32_t), ones_offset);
    auto* base          = static_cast<std::byte*>(state.storage.p);
    state.token_history = Tensor(base, DType::I32, {2, slots});
    state.chain_parents = Tensor(base + parent_offset, DType::I32, {kChainRows, kChainSequences});
    state.ones          = Tensor(base + ones_offset, DType::I32, {32});
    // The QSA tails: per layer BF16 [128, 4, rows] then I32 [3, rows].
    const std::size_t key_bytes = align(std::size_t(128) * 4 * table_rows * 2);
    const std::size_t pos_bytes = align(std::size_t(3) * table_rows * 4);
    state.tail_keys.clear();
    state.tail_positions.clear();
    if (qsa_layers > 0 && table_rows > 0) {
        state.tail_storage = DeviceBuffer(std::size_t(qsa_layers) * (key_bytes + pos_bytes));
        state.tail_storage.fill(0);
        auto* tails = static_cast<std::byte*>(state.tail_storage.p);
        for (std::int32_t l = 0; l < qsa_layers; ++l) {
            auto* at = tails + std::size_t(l) * (key_bytes + pos_bytes);
            state.tail_keys.push_back(Tensor(at, DType::BF16, {128, 4, table_rows}));
            state.tail_positions.push_back(Tensor(at + key_bytes, DType::I32, {3, table_rows}));
        }
    }
}

void qwen4_gdn_gating(const Tensor& ba, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                      Tensor& beta, cudaStream_t stream) {
    const int heads  = g.ne[0];
    const int tokens = static_cast<int>(g.numel() / heads);
    if (ba.dtype != DType::BF16 || ba.ne[0] != 2 * heads || !ba.is_contiguous() ||
        g.dtype != DType::FP32 || beta.dtype != DType::FP32 || a_log.dtype != DType::FP32 ||
        dt_bias.dtype != DType::FP32 || a_log.numel() != heads || dt_bias.numel() != heads) {
        throw std::invalid_argument("qwen4_gdn_gating: shapes or dtypes mismatch");
    }
    const int n = heads * tokens;
    gdn_gating_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(ba.data), static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
        static_cast<float*>(beta.data), heads, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_move_slots(const std::int32_t* source, const std::int32_t* destination,
                          std::int32_t sequences, cudaStream_t stream) {
    auto& state = qwen4_runtime_state();
    if (state.conv_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is unbound");
    }
    const std::int64_t stride = std::int64_t(state.conv_history.ne[0]) * state.conv_history.ne[1];
    move_slots_kernel<<<dim3(16, sequences), 256, 0, stream>>>(
        source, destination, static_cast<float*>(state.conv_history.data), stride,
        static_cast<std::int32_t*>(state.token_history.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_advance_tokens(const std::int32_t* tokens, std::int32_t rows, std::int32_t sequences,
                              const std::int32_t* slots, cudaStream_t stream) {
    auto& state = qwen4_runtime_state();
    if (state.token_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is unbound");
    }
    advance_tokens_kernel<<<1, 32, 0, stream>>>(
        tokens, rows, sequences, slots, static_cast<std::int32_t*>(state.token_history.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
