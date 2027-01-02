// ninferno::ops - sample wrapper: public api validation and dispatch.
#include "ninferno/ops/sampling.h"

#include "ops/common/sampling_workspace.h"
#include "ops/launcher/sampling.h" // detail::sample_batch_launch

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops {

std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain, std::int32_t min_lanes,
                                              std::int32_t max_lanes) {
    if (token_domain <= 0 || min_lanes <= 0 || max_lanes < min_lanes) {
        throw std::invalid_argument("sampling workspace: invalid profile or lane interval");
    }
    // A call of more than kSamplerMaxColumns lanes runs in slices of that many (sample()), each in
    // the workspace of one slice.
    if (token_domain <= kSamplerTileItems) { return 0; }
    return detail::sampling_workspace_exact_bytes(token_domain,
                                                  std::min(max_lanes, kSamplerMaxColumns));
}

void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, cudaStream_t stream) {
    if (logits.dtype != DType::BF16) { throw std::invalid_argument("sample: logits must be BF16"); }
    if (out.dtype != DType::I32) { throw std::invalid_argument("sample: out must be I32"); }
    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("sample: logits must be rank-2 [physical_rows,B]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("sample: out must be rank-1 [B]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("sample: physical rows must be positive");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0]) {
        throw std::invalid_argument("sample: token_domain must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) { throw std::invalid_argument("sample: out shape must be [B]"); }
    if (logical_positions.dtype != DType::I32 || logical_positions.ne[0] != logits.ne[1] ||
        logical_positions.ne[1] != 1 || logical_positions.ne[2] != 1 ||
        logical_positions.ne[3] != 1) {
        throw std::invalid_argument("sample: logical_positions must be I32 [logits.ne[1]]");
    }
    if (logits.ne[1] <= 0) { throw std::invalid_argument("sample: B must be positive"); }
    if (!logits.is_contiguous() || !out.is_contiguous() || !logical_positions.is_contiguous()) {
        throw std::invalid_argument("sample: logits/out/logical_positions must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr || logical_positions.data == nullptr) {
        throw std::invalid_argument("sample: tensor data must be non-null");
    }
    if (configs == nullptr) { throw std::invalid_argument("sample: configs must be non-null"); }

    auto scratch_scope = workspace.scope();
    const std::int32_t lanes = logits.ne[1];
    const std::size_t bytes  = sampling_workspace_capacity_bytes(token_domain, lanes, lanes);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    if (bytes == 0 || lanes <= kSamplerMaxColumns) {
        detail::sample_batch_launch(logits, out, token_domain, configs, logical_positions, purpose,
                                    scratch, stream);
        return;
    }
    // Past kSamplerMaxColumns lanes (a decode of more than sixty-four sequences) the multi-block
    // route runs slice by slice instead of the single-block fallback, whose register list holds
    // only 20 candidates: every lane keeps the whole top-kMaximumTopK domain. A lane's draw is
    // keyed by its seed, position and purpose, not by its index, so slicing changes no token.
    const std::int32_t rows = logits.ne[0];
    for (std::int32_t first = 0; first < lanes; first += kSamplerMaxColumns) {
        const std::int32_t n = std::min(kSamplerMaxColumns, lanes - first);
        const Tensor slice_logits(static_cast<std::uint16_t*>(logits.data) +
                                      static_cast<std::int64_t>(rows) * first,
                                  DType::BF16, {rows, n});
        Tensor slice_out(static_cast<std::int32_t*>(out.data) + first, DType::I32, {n});
        const Tensor slice_positions(static_cast<std::int32_t*>(logical_positions.data) + first,
                                     DType::I32, {n});
        detail::sample_batch_launch(slice_logits, slice_out, token_domain, configs + first,
                                    slice_positions, purpose, scratch, stream);
    }
}

namespace {

void check_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    const TokenLogprobs* out) {
    if (logits.dtype != DType::BF16 || logits.ne[2] != 1 || logits.ne[3] != 1 ||
        logits.ne[0] <= 0 || logits.ne[1] <= 0 || !logits.is_contiguous() ||
        logits.data == nullptr) {
        throw std::invalid_argument(
            "token_logprobs: logits must be contiguous BF16 [physical_rows,B]");
    }
    if (sampled.dtype != DType::I32 || sampled.ne[0] != logits.ne[1] || sampled.ne[1] != 1 ||
        sampled.ne[2] != 1 || sampled.ne[3] != 1 || !sampled.is_contiguous() ||
        sampled.data == nullptr) {
        throw std::invalid_argument("token_logprobs: sampled must be contiguous I32 [B]");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0] ||
        token_domain > kMaximumLogprobTokenDomain) {
        throw std::invalid_argument(
            "token_logprobs: token_domain must be in [1, min(logits.ne[0], 2^20)]");
    }
    if (out == nullptr) { throw std::invalid_argument("token_logprobs: out is required"); }
}

} // namespace

void sample_prefill_rows(const Tensor& logits, Tensor& drawn, std::int32_t token_domain,
                         const SamplingConfig* const* configs, const Tensor& positions,
                         TokenLogprobs* records, WorkspaceArena& workspace, cudaStream_t stream) {
    check_logprobs(logits, drawn, token_domain, records);
    const int count = logits.ne[1];
    if (!configs || positions.dtype != DType::I32 || positions.ne[0] != count ||
        positions.ne[1] != 1 || positions.ne[2] != 1 || positions.ne[3] != 1 || !positions.data ||
        !positions.is_contiguous())
        throw std::invalid_argument("sample_prefill_rows: invalid configs or positions");
    for (int i = 0; i < count; ++i)
        if (!configs[i]) throw std::invalid_argument("sample_prefill_rows: missing config");
    const auto available = workspace.capacity() - workspace.used();
    for (int start = 0; start < count;) {
        int n = 1;
        // The Program stores one dense config array in lane order. A hole
        // or a lane permutation ends a run, as does a tight prefill arena.
        while (n < count - start && n < kSamplerMaxColumns &&
               reinterpret_cast<std::uintptr_t>(configs[start + n]) ==
                   reinterpret_cast<std::uintptr_t>(configs[start]) + n * sizeof(SamplingConfig)) {
            const auto need = sampling_workspace_capacity_bytes(token_domain, n + 1, n + 1);
            // Reserve worst-case padding for WorkspaceArena::alloc_bytes.
            if (need && need + 255 > available) break;
            ++n;
        }
        Tensor slab   = logits.slice(1, start, n);
        Tensor tokens = drawn.slice(0, start, n);
        sample(slab, tokens, token_domain, configs[start], positions.slice(0, start, n),
               kSamplePurposePrefill, workspace, stream);
        token_logprobs(slab, tokens, token_domain, configs[start], records + start, stream);
        start += n;
    }
}

void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    const SamplingConfig* configs, TokenLogprobs* out, cudaStream_t stream) {
    check_logprobs(logits, sampled, token_domain, out);
    if (configs == nullptr) { throw std::invalid_argument("token_logprobs: configs are required"); }
    detail::token_logprobs_launch(logits, sampled, token_domain, configs, -1, out, stream);
}

void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    std::int32_t alternatives, TokenLogprobs* out, cudaStream_t stream) {
    check_logprobs(logits, sampled, token_domain, out);
    if (alternatives < 0) {
        throw std::invalid_argument("token_logprobs: alternatives must not be negative");
    }
    // Only host-known short lists fit the request record as temporary
    // storage. Leave broad grids on the one-block-per-column kernel.
    if (alternatives >= 2 && alternatives <= 5 && token_domain >= 65536 && logits.ne[1] <= 16) {
        detail::token_logprob_lists_launch(logits, sampled, token_domain, alternatives, out,
                                           stream);
        return;
    }
    detail::token_logprobs_launch(logits, sampled, token_domain, nullptr, alternatives, out,
                                  stream);
}

void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    const TokenLogprobWindow& window, TokenLogprobs* out, cudaStream_t stream) {
    check_logprobs(logits, sampled, token_domain, out);
    if (window.count <= 0 || window.count > TokenLogprobWindow::kCapacity ||
        logits.ne[1] % window.count != 0) {
        throw std::invalid_argument("token_logprobs: invalid verification window");
    }
    const auto width = logits.ne[1] / window.count;
    for (int i = 0; i < window.count; i++) {
        const auto& row = window.requests[i];
        if (row.alternatives < 0) continue;
        if (row.produced < 0 || row.produced > width ||
            (row.produced > 0 && (row.last_column < 0 || row.last_column >= width))) {
            throw std::invalid_argument(
                "token_logprobs: invalid produced count or terminal column");
        }
    }
    detail::token_logprobs_launch(logits, sampled, token_domain, window, out, stream);
}

void increment_token_counts(const Tensor& token_ids, Tensor& token_counts, cudaStream_t stream) {
    if (token_ids.dtype != DType::I32 || token_ids.ne[0] <= 0 || token_ids.ne[1] != 1 ||
        token_ids.ne[2] != 1 || token_ids.ne[3] != 1 || !token_ids.is_contiguous() ||
        token_ids.data == nullptr) {
        throw std::invalid_argument(
            "increment_token_counts: token_ids must be a contiguous non-empty I32 vector");
    }
    if (token_counts.dtype != DType::I32 || token_counts.ne[0] <= 0 || token_counts.ne[1] != 1 ||
        token_counts.ne[2] != 1 || token_counts.ne[3] != 1 || !token_counts.is_contiguous() ||
        token_counts.data == nullptr) {
        throw std::invalid_argument(
            "increment_token_counts: token_counts must be a contiguous non-empty I32 vector");
    }
    detail::increment_token_counts_launch(token_ids, token_counts, stream);
}

void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            const TokenCountRows& active, cudaStream_t stream) {
    const auto valid = [](const Tensor& x) {
        return x.dtype == DType::I32 && x.ne[0] > 0 && x.ne[1] > 0 && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data != nullptr && x.is_contiguous();
    };
    if (!valid(token_ids) || !valid(token_counts) || active.count < 0 ||
        active.count > TokenCountRows::kCapacity)
        throw std::invalid_argument("increment_token_counts: invalid matrices or active count");
    for (int i = 0; i < active.count; ++i) {
        const auto [row, lane] = active.entries[i];
        if (row < 0 || row >= token_ids.ne[1] || lane < 0 || lane >= token_counts.ne[1])
            throw std::invalid_argument("increment_token_counts: invalid row or lane");
        for (int j = 0; j < i; ++j) {
            if (row == active.entries[j].row || lane == active.entries[j].lane)
                throw std::invalid_argument("increment_token_counts: duplicate row or lane");
        }
    }
    if (!active.count) return;
    if (active.count == 1) {
        const auto [row, lane] = active.entries[0];
        Tensor counts          = token_counts.slice(1, lane, 1);
        increment_token_counts(token_ids.slice(1, row, 1), counts, stream);
        return;
    }
    detail::increment_token_rows_launch(token_ids, token_counts, active, stream);
}

} // namespace ninferno::ops
