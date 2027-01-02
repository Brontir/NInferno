#pragma once

#include "ops/generic/generic_shared_gate.h"

namespace ninferno::ops::detail::moe {

// Only a shared expert owns this scalar projection. Dense tuning calls
// continue to time the original full tile of each candidate schedule.
[[nodiscard]] bool try_single_row_bf16(int schedule, const generic::GemmArgs& args,
                                       cudaStream_t stream);

[[nodiscard]] bool try_single_row_staged(const generic::GemmArgs& args, cudaStream_t stream);

inline void shared_gate(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                        cudaStream_t stream) {
    generic::store_one_row(x, w, out, workspace, stream, try_single_row_bf16,
                           try_single_row_staged);
}

} // namespace ninferno::ops::detail::moe
