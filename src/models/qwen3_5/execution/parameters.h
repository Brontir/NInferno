#pragma once

#include "core/arena.h"
#include "models/qwen3_5/execution/expert_cache.h"
#include "models/qwen3_5/execution/parameter_types.h"
#include "models/qwen3_5/model.h"
#include "ninferno/ops/weight_input.h"

#include <memory>
#include <optional>

namespace ninferno::models::qwen3_5::execution {

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source Model.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
// The forms are prepare_parameters' (prepare.h), which a plan without the weights prepares too.
class Parameters : public PreparedParameters {
public:
    explicit Parameters(const Model& source);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    // Expert offload (step 1a): the VRAM cache of the routed experts when they are held in mapped
    // host memory (NINFERNO_EXPERTS_MAPPED=1, its size NINFERNO_EXPERT_CACHE_MIB); null otherwise.
    std::unique_ptr<ExpertCache> expert_cache;

private:
    void attach_expert_cache();
    // Qwen4: the BF16 copies of its FP32 vectors that the Qwen 3.5 Ops read (attention q/k norms
    // as w - 1 for their unit offset, the GDN convolution and output norm).
    DeviceBuffer qwen4_converted_;
};

} // namespace ninferno::models::qwen3_5::execution
