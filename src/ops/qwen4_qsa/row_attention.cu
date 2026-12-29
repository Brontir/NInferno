// ninferno::ops - the launches of Qwen4 QSA's row kernel (row_attention.cuh).
#include "ops/qwen4_qsa/row_attention.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
#    include "ops/qwen4_qsa/row_attention.cuh"
#endif

#include <algorithm>
#include <stdexcept>

namespace ninferno::ops::detail::qsa {
namespace {

// The rows of a launch of split CTAs: their partials stay within 27 MiB (24 heads).
constexpr int kRowSplitRows = 64;

// The most rows a call runs with a CTA a split and a merge. More run a CTA a KV head of a row: its
// splits one after another take as long as about 5.5 waves of split CTAs, four on an SM.
int split_rows_limit(DeviceExecutionView execution) {
    return 22 * std::max(execution.multiprocessor_count, 1) / (kRowKvHeads * kRowSplits);
}

std::int32_t partial_rows(std::int32_t rows, DeviceExecutionView execution) {
    return std::min({rows, split_rows_limit(execution), kRowSplitRows});
}

// The fewest rows that share the copies of their blocks, four rows a CTA and a CTA an SM: fewer
// leave SMs without work.
int group_rows_floor(DeviceExecutionView execution) {
    return 16 * std::max(execution.multiprocessor_count, 1);
}

std::int32_t row_groups(std::int32_t width, std::int32_t batch) {
    return (width + kRowGroup - 1) / kRowGroup * batch;
}

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
// The longest context they do it over. A CTA a row waits for the L2, whose width goes by the memory
// bus; one of four rows for its steps, which grow with the union of their choices and are the
// longest, against that, on Blackwell.
int group_keys_limit(DeviceExecutionView execution) {
    const bool narrow = 3.3 * execution.multiprocessor_count > device_class().facts.memory_bus_bits;
    return NINFERNO_BUILD_ARCH < 120 || narrow ? 48 * 1024 : 20 * 1024;
}

template <class Launch>
void for_group(int heads, const Launch& launch) {
    if (heads == 8 * kRowKvHeads)
        launch.template operator()<8>();
    else if (heads == 12 * kRowKvHeads)
        launch.template operator()<12>();
    else
        throw std::invalid_argument("qwen4 QSA row attention: 16 or 24 query heads");
}
#endif

} // namespace

bool row_attention_takes(KvCacheStorage storage) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    return storage == KvCacheStorage::Int8Group64;
#else
    (void)storage;
    return false;
#endif
}

void row_attention_cached(const __nv_bfloat16* q, int heads, RowsView rows,
                          const std::uint32_t* row_blocks, int words,
                          const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                          const __nv_bfloat16* gate, __nv_bfloat16* out,
                          DeviceExecutionView execution) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    const RowCache view{static_cast<const std::int32_t*>(cache.block_tables.data),
                        static_cast<int>(cache.block_tables.ne[0]),
                        static_cast<const std::int8_t*>(cache.k_pages.data),
                        static_cast<const std::int8_t*>(cache.v_pages.data),
                        static_cast<const __half*>(cache.k_scale_pages.data),
                        static_cast<const __half*>(cache.v_scale_pages.data)};
    const int all             = rows.width * rows.batch;
    const float scale_l2      = 0.0625F * kLog2E;
    const cudaStream_t stream = execution.stream;
    if (all >= group_rows_floor(execution) && words * 32 * kPool <= group_keys_limit(execution)) {
        const int groups = row_groups(rows.width, rows.batch);
        auto* plans =
            static_cast<std::uint32_t*>(workspace.alloc(DType::I32, {kRowPlanWords, groups}).data);
        const auto launch = [&]<int Group>() {
            qsa_row_plan_kernel<Group><<<groups, 256, 0, stream>>>(view.tables, view.table_stride,
                                                                   rows, row_blocks, words, plans);
            CUDA_CHECK(cudaGetLastError());
            constexpr int bytes = sizeof(RowGroupShared<Group>);
            static_assert(bytes <= 99 * 1024);
            static constexpr auto kernel = qsa_row_group_kernel<Group>;
            static ::ninferno::PerDevice<bool> status;
            ::ninferno::allow_dynamic_smem(status, kernel, bytes);
            kernel<<<dim3(kRowKvHeads, groups), kRowGroup * 64, bytes, stream>>>(
                q, view, rows, plans, scale_l2, gate, out);
            CUDA_CHECK(cudaGetLastError());
        };
        return for_group(heads, launch);
    }
    const bool split  = all <= split_rows_limit(execution);
    const int at_once = split ? partial_rows(all, execution) : all;
    RowPartials partials{};
    if (split) {
        const std::int32_t n = at_once * kRowSplits * heads;
        partials = {static_cast<float*>(workspace.alloc(DType::FP32, {kRowDim, n}).data),
                    static_cast<float*>(workspace.alloc(DType::FP32, {n}).data),
                    static_cast<float*>(workspace.alloc(DType::FP32, {n}).data)};
    }
    const auto launch = [&]<int Group, bool Whole>() {
        constexpr int kSharedBytes = sizeof(RowShared<Group, Whole>);
        static_assert(4 * (kSharedBytes + 1024) <= 100 * 1024); // four CTAs an SM
        for (rows.first_group = 0; rows.first_group < all; rows.first_group += at_once) {
            const int count = std::min(at_once, all - rows.first_group);
            // A word has 32 bits and a split covers 32 selected pools.
            // Retain the full workspace stride for graph and row compatibility.
            static_assert(kRowSplitTiles * kRowTileBlocks == 32);
            const bool trim = !Whole && words <= 8 && count >= 4;
            const dim3 grid(kRowKvHeads, Whole ? 1 : (trim ? words : kRowSplits), count);
            auto kernel = qsa_row_kernel<Group, Whole>;
            if constexpr (!Whole) {
                if (words > 1 && words <= 32) kernel = qsa_row_kernel<Group, false, 1>;
                // Up to half a wave (four resident CTAs per SM), the bitmap
                // barriers are exposed. A larger grid hides them between CTAs.
                else if (words > 32 && words <= 64 &&
                         count * kRowKvHeads * kRowSplits <= 2 * execution.multiprocessor_count)
                    kernel = qsa_row_kernel<Group, false, 2>;
            }
            kernel<<<grid, kRowWarps<Whole> * 32, kSharedBytes, stream>>>(
                q, view, rows, row_blocks, words, partials, scale_l2, gate, out);
            CUDA_CHECK(cudaGetLastError());
            if constexpr (!Whole) {
                // Each word selects at most one split of 32 pools.
                if (trim)
                    qsa_live_row_merge_kernel<Group, true>
                        <<<(count * heads + 3) / 4, 128, 0, stream>>>(partials, rows, count,
                                                                      scale_l2, gate, out, words);
                else if (gate && words >= kRowSplits - 1)
                    qsa_gated_row_merge_kernel<Group>
                        <<<count * heads, 64, 0, stream>>>(partials, rows, scale_l2, gate, out);
                else if (gate || words <= 8)
                    qsa_live_row_merge_kernel<Group><<<(count * heads + 3) / 4, 128, 0, stream>>>(
                        partials, rows, count, scale_l2, gate, out);
                else
                    qsa_row_merge_kernel<Group><<<(count * heads + 3) / 4, 128, 0, stream>>>(
                        partials, rows, count, scale_l2, gate, out);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    };
    if (split)
        for_group(heads, [&]<int Group>() { launch.template operator()<Group, false>(); });
    else
        for_group(heads, [&]<int Group>() { launch.template operator()<Group, true>(); });
#else
    (void)q, (void)heads, (void)rows, (void)row_blocks, (void)words, (void)cache, (void)workspace,
        (void)gate, (void)out, (void)execution;
    throw std::logic_error("qwen4 QSA row attention needs sm_80");
#endif
}

std::size_t row_attention_cached_bytes(std::int32_t width, std::int32_t batch, std::int32_t heads,
                                       DeviceExecutionView execution) {
    const std::size_t n =
        std::size_t(partial_rows(width * batch, execution)) * kRowSplits * std::size_t(heads);
    const auto pad          = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const std::size_t plans = width * batch >= group_rows_floor(execution)
                                  ? std::size_t(row_groups(width, batch)) * kRowPlanWords * 4
                                  : 0;
    return std::max(pad(n * kRowDim * 4) + 2 * pad(n * 4), pad(plans));
}

} // namespace ninferno::ops::detail::qsa
