#pragma once

#include "ops/generic/generic_gemm.h"

namespace ninferno::ops::detail::generic {

// A one-row caller can supply a smaller implementation of a selected
// BF16 Store schedule. The regular kernel runs if it declines the call.
using SingleRowLaunch = bool (*)(int schedule, const GemmArgs& args, cudaStream_t stream);
// Staged schedules all use one unsplit K chain.
using StagedRowLaunch = bool (*)(const GemmArgs& args, cudaStream_t stream);
void store_one_row(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                   cudaStream_t stream, SingleRowLaunch launch, StagedRowLaunch staged);

} // namespace ninferno::ops::detail::generic
