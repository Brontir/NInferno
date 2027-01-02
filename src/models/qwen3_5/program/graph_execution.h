#pragma once
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/context.h"

#include "core/nvtx.h"

#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {

template <class Context, class Body>
void run_prepared(Context& state, DecodeGraphExecutable* executable, Body&& body) {
    if (executable != nullptr) {
        if (!executable->ready()) {
            throw std::logic_error("decode graph was not prepared at load time");
        }
        // Only ordinary MTP and DFlash acceptance mark this pair. Use the
        // actual ingress, after mask installation. A count pointer without
        // penalties is still updated by the live acceptance kernel.
        const auto rows     = executable->pair_rows();
        const auto& configs = state.host_ingress.sampling;
        bool raw            = rows > 0 && rows <= configs.size();
        for (std::uint32_t i = 0; raw && i < rows; ++i) {
            const auto& c = configs[i];
            raw           = c.temperature <= 0.0F && !c.token_mask && !c.logit_bias &&
                  c.presence_penalty == 0.0F && c.frequency_penalty == 0.0F &&
                  c.repetition_penalty == 1.0F;
        }
        executable->launch(state.execution.device.stream, raw);
    } else {
        nvtx::ScopedRange eager_range(nvtx::Name::DecodeEager, nvtx::Category::Decode);
        body();
    }
}

template <class Context, class Body>
void capture_graph(Context& state, DecodeGraphDefinition& definition, Body&& body) {
    state.execution.work.reset();
    definition.capture(state.execution.device.stream, body, state.execution.weight_walk);
}

} // namespace ninferno::models::qwen3_5::execution
