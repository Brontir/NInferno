#include "ops/softmax_attention/gemma4/narrow.cuh"

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/gemma4/launch_args.cuh"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

// The kernels take BF16 MMAs, stage with cp.async and wait on one another's memory: sm_80 on. False
// in the device pass of an older build alone: its host pass does not know what is compiled, so
// gemma4_narrow_takes asks the device's features.
constexpr bool kBuilt = NINFERNO_HAS_CP_ASYNC != 0;

// Up to so many keys, the least envelope of a decode graph, a call of one batch row stays with the
// prefill kernel where the second kernel here cannot start under the first: two launches cost more
// than that kernel's one CTA a KV head takes for them. ms a round of Gemma 4 12B, one request in
// short chats, by the prefill kernel / by the two / by this rule: RTX 3060 29.78 / 30.17 / 29.81,
// RTX 4070 Ti 20.52 / 20.61 / 20.50.
constexpr std::int32_t kFewKeys = 128;

// What a launch of `batch` batch rows has of everything.
struct NarrowShape {
    std::int32_t row_tiles = 0; // the most of a call
    std::int32_t key_tiles = 0; // the most of a row tile
    std::int32_t chunks    = 0;
    std::int64_t rows      = 0; // row tiles of the launch

    [[nodiscard]] std::size_t weight_bytes() const {
        return static_cast<std::size_t>(rows) * key_tiles * Gemma4StreamTile<true, 4>::RecordBytes;
    }

    [[nodiscard]] std::size_t signal_bytes() const {
        return static_cast<std::size_t>(rows) * chunks * 4 * sizeof(uint4);
    }

    // All of it in the workspace, the ticket and the three allocations' alignment too.
    [[nodiscard]] std::size_t bytes() const {
        return weight_bytes() + signal_bytes() + sizeof(uint4) + 3 * 256;
    }
};

NarrowShape shape_of(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t window,
                     std::int32_t visible_keys, std::int32_t tokens, std::int32_t batch) {
    const std::int32_t per = 16 / (q_heads / kv_heads); // tokens a row tile
    // Past the window a sliding call's key tiles start at the window of a prefill row block's first
    // token, so a call across two blocks may take a row tile more (Gemma4RowSpan).
    const bool moves        = window > 0 && visible_keys > window;
    const std::int32_t keys = moves ? std::min(visible_keys, window + 2 * per - 1) : visible_keys;
    NarrowShape s;
    s.row_tiles = moves ? (tokens + per - 2) / per + 1 : div_up(tokens, per);
    s.key_tiles = div_up(keys, 32);
    s.chunks    = div_up(s.key_tiles, 2); // of the smaller chunk (Gemma4WeighTile::Tiles)
    s.rows      = static_cast<std::int64_t>(batch) * kv_heads * s.row_tiles;
    return s;
}

// The CTAs of a tile the board's shared memory holds, four an SM at most: as many warps as keep its
// units fed.
int held_ctas(std::size_t bytes) {
    const DeviceClass& board = device_class();
    const auto per_sm        = static_cast<int>(board.smem_per_sm / (bytes + 1024));
    return board.sms * std::clamp(per_sm, 1, 4);
}

template <int D, bool Fp8, int Stages>
void launch_stream(const Gemma4AttentionArgs& args, const Gemma4NarrowMemory& mem,
                   cudaStream_t stream) {
    using Tile        = Gemma4StreamTile<Fp8, Stages>;
    const auto kernel = gemma4_stream_kernel<D, Fp8, Stages>;
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
    const dim3 grid(D / Tile::Dims, mem.row_tiles, mem.batch * args.kv_heads);
    CUDA_CHECK(
        pdl::launch_dependent({grid, dim3(Tile::Threads), Tile::Bytes, stream}, kernel, args, mem));
}

template <int D, bool Fp8>
void launch_pair(const Gemma4AttentionArgs& args, const Gemma4NarrowMemory& mem,
                 cudaStream_t stream) {
    using Tile        = Gemma4WeighTile<D, Fp8>;
    const auto kernel = gemma4_weigh_kernel<D, Fp8>;
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
    const std::int64_t units = static_cast<std::int64_t>(mem.batch) * args.kv_heads *
                               mem.row_tiles * div_up(mem.key_tiles, Tile::Tiles);
    const auto ctas = static_cast<unsigned>(std::min<std::int64_t>(units, held_ctas(Tile::Bytes)));
    kernel<<<ctas, Tile::Threads, Tile::Bytes, stream>>>(args, mem);
    CUDA_CHECK(cudaGetLastError());
    // Two steps further ahead where every chain has an SM of its own anyway.
    const std::int64_t chains = static_cast<std::int64_t>(mem.batch) * args.kv_heads *
                                mem.row_tiles * (D / Gemma4StreamTile<Fp8, 4>::Dims);
    if (chains <= device_class().sms) {
        launch_stream<D, Fp8, 6>(args, mem, stream);
    } else {
        launch_stream<D, Fp8, 4>(args, mem, stream);
    }
}

} // namespace

bool gemma4_narrow_takes(std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
                         std::int32_t tokens, bool block, bool sinks) {
    const std::int32_t group = q_heads / kv_heads;
    return device_class().features.mma_bf16_native && (head_dim == 256 || head_dim == 512) &&
           (group & (group - 1)) == 0 && group <= 16 && (kv_heads & (kv_heads - 1)) == 0 &&
           tokens <= kGemma4DecodeMaxTokens && !block && !sinks;
}

std::size_t gemma4_narrow_bytes(std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
                                std::int32_t window, std::int32_t visible_keys, std::int32_t tokens,
                                std::int32_t batch) {
    if (!gemma4_narrow_takes(head_dim, q_heads, kv_heads, tokens, false, false)) return 0;
    return shape_of(q_heads, kv_heads, window, visible_keys, tokens, batch).bytes();
}

std::size_t gemma4_narrow_signal_bytes(std::int32_t head_dim, std::int32_t q_heads,
                                       std::int32_t kv_heads, std::int32_t window,
                                       std::int32_t visible_keys, std::int32_t tokens,
                                       std::int32_t batch) {
    if (!gemma4_narrow_takes(head_dim, q_heads, kv_heads, tokens, false, false)) return 0;
    return shape_of(q_heads, kv_heads, window, visible_keys, tokens, batch).signal_bytes();
}

bool gemma4_narrow_launch(const Gemma4AttentionLaunch& launch, std::int32_t batch,
                          std::int32_t visible_keys, WorkspaceArena& workspace,
                          cudaStream_t stream) {
    if constexpr (kBuilt) {
        if (batch == 1 && visible_keys <= kFewKeys && !device_class().features.pdl) return false;
        const Gemma4AttentionArgs args = gemma4_attention_args(launch);
        const ArenaPage& page          = workspace.page();
        // The signals are the arena page's where it has as many, else set in the workspace before
        // the first kernel.
        const auto shape = [&](std::int32_t rows) {
            return shape_of(args.q_heads, args.kv_heads, args.window, visible_keys, args.tokens,
                            rows);
        };
        const auto own_signals = [&](std::int32_t rows) {
            return page.tickets == nullptr || page.signal_bytes < shape(rows).signal_bytes();
        };
        const std::size_t room =
            workspace.capacity() - std::min(workspace.capacity(), workspace.used());
        std::int32_t most = std::min<std::int32_t>(batch, kGemma4NarrowBatch);
        while (most > 0 && shape(most).bytes() > room) --most;
        if (most == 0) return false;

        for (std::int32_t b = 0; b < batch; b += most) {
            const std::int32_t rows = std::min(most, batch - b);
            const NarrowShape s     = shape(rows);
            auto scope              = workspace.scope();
            Gemma4NarrowMemory mem{
                .weights    = static_cast<uint4*>(workspace.alloc_bytes(s.weight_bytes()).data),
                .peaks      = static_cast<uint4*>(page.signals),
                .ticket     = page.tickets + arena_tickets::kGemma4Weigh,
                .key_tiles  = s.key_tiles,
                .chunks     = s.chunks,
                .row_tiles  = s.row_tiles,
                .batch      = rows,
                .rows_log2  = std::countr_zero(static_cast<unsigned>(args.q_heads / args.kv_heads)),
                .heads_log2 = std::countr_zero(static_cast<unsigned>(args.kv_heads))};
            if (own_signals(rows)) {
                mem.peaks  = static_cast<uint4*>(workspace.alloc_bytes(s.signal_bytes()).data);
                mem.ticket = static_cast<int*>(workspace.alloc_bytes(sizeof(uint4)).data);
                CUDA_CHECK(cudaMemsetAsync(mem.peaks, 0xff, s.signal_bytes(), stream));
                CUDA_CHECK(cudaMemsetAsync(mem.ticket, 0, sizeof(uint4), stream));
            }
            const Gemma4AttentionArgs row = gemma4_batch_row_args(args, b, launch.q.ne[0]);
            const bool fp8                = args.k_scale != nullptr;
            if (launch.q.ne[0] == 256) {
                fp8 ? launch_pair<256, true>(row, mem, stream)
                    : launch_pair<256, false>(row, mem, stream);
            } else {
                fp8 ? launch_pair<512, true>(row, mem, stream)
                    : launch_pair<512, false>(row, mem, stream);
            }
        }
        return true;
    }
    return false;
}

} // namespace ninferno::ops::detail
