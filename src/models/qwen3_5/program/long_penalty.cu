#include "models/qwen3_5/program/long_penalty.h"

#include "core/device.h"
#include "ninferno/ops/sampling.h"

namespace ninferno::models::qwen3_5 {
namespace {
__global__ void mark_warp(const TokenId* ids, int n, int prompt, int domain, std::int32_t* table) {
    const int i     = blockDim.x * blockIdx.x + threadIdx.x;
    const int token = i < n ? ids[i] : -1;
    // NINFERNO-SPECIAL(arch:sm70): group all lanes with the same token before updating it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned same    = __match_any_sync(0xffffffffu, token);
    const unsigned history = __ballot_sync(0xffffffffu, i < prompt);
    if (token < 0 || token >= domain || (threadIdx.x & 31) != unsigned(__ffs(same) - 1)) return;
    if (same & history)
        atomicOr(reinterpret_cast<unsigned int*>(table + token), unsigned(ops::kPromptTokenSeen));
    const int answers = __popc(same & ~history);
    if (answers) atomicAdd(table + token, answers);
#else
    if (token < 0 || token >= domain) return;
    if (i < prompt)
        atomicOr(reinterpret_cast<unsigned int*>(table + token), unsigned(ops::kPromptTokenSeen));
    else
        atomicAdd(table + token, 1);
#endif
}

void stage_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                          std::size_t prompt, TokenId* staging, cudaStream_t stream) {
    CUDA_CHECK(
        cudaMemcpyAsync(staging, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(std::int32_t), stream));
    mark_warp<<<(ids.size() + 255) / 256, 256, 0, stream>>>(staging, int(ids.size()), int(prompt),
                                                            domain, table);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool try_long_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                             std::size_t prompt, WorkspaceArena& work, cudaStream_t stream) {
    if (domain < 65536 || ids.size() <= 4096 || ids.size() > std::size_t(domain) / 4 ||
        prompt > ids.size())
        return false;
    // The marker and counts occupy disjoint bits even if the answer is one repeated token.
    static_assert(INT32_MAX / 4 < ops::kPromptTokenSeen);
    const auto available = work.capacity() - work.used();
    const auto padding   = (-work.used()) & std::size_t(255);
    if (padding > available || ids.size_bytes() > available - padding) return false;
    auto scope   = work.scope();
    auto scratch = work.alloc(DType::I32, {static_cast<int>(ids.size())});
    stage_penalty_counts(table, domain, ids, prompt, static_cast<TokenId*>(scratch.data), stream);
    return true;
}

} // namespace ninferno::models::qwen3_5
