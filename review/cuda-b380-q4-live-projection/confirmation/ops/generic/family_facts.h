#pragma once

// The tile, step and stage facts of the generic path's kernel families, one constexpr record per
// family (#619 step 3): the one spelling the price's Counted constants are read from
// (route_cost_constants.h) and each family's kernel template is static_asserted against
// (generic_gemm.cuh, generic_tiled.cuh, generic_staged.cuh, generic_w4a8.cuh, generic_i8.cu,
// ggml_mmq/ggml_mmq.cu), so the price never restates a kernel by hand: a K step, a stage or a tile
// that changes in the kernel and not here stops that kernel's build. route_resources hands the
// record of the route's family back with the kernel it describes (KernelResources::family).
//
// Geometry only. What ptxas made of a kernel (registers, stack, shared bytes) is the kernel-facts
// snapshots' (kernel_facts.h) or the driver's, per architecture; it is not here.
//
// Plain C++: no CUDA type, includable from host code and from .cu alike.

namespace ninferno::ops::detail::generic {

// A field a family has no such fact for is 0.
struct FamilyFacts {
    int mma_k             = 0; // K of one tensor MMA of the K loop
    int step_k            = 0; // K values one step of the K loop covers
    int stage_k           = 0; // K values one shared-memory pipeline stage holds
    int stage_row_bytes   = 0; // shared bytes a stage holds per weight row of the tile
    int stage_token_bytes = 0; // shared bytes a stage holds per token of the tile
    int stages            = 0; // pipeline stages, where the family fixes them
    int producer_stages   = 0; // the same, of its producer-warp form
    int tile_rows         = 0; // weight rows of every tile, where the family fixes them
    int column_step       = 0; // the granularity of a tile's token columns

    friend constexpr bool operator==(const FamilyFacts&, const FamilyFacts&) = default;
};

// RegisterMma (generic_gemm.cuh rmma_kernel): a K step is four lanes' runs of kRun values, J =
// kRun / 4 MMAs of m16n8k16 (Turing composes the k16 from two k8). step_k is the step of the
// 32-value-run decoders (every ggml block, the K-quants, the codebooks, U4Zp, MXFP4); a decoder
// of a shorter run steps four times its run (rmma_step_values). The kernel's assert pins mma_k
// through its own J formula (KStep = J x mma_k) only: nothing ties it to the mma.sync shape.
inline constexpr FamilyFacts kRegisterMmaFacts{.mma_k = 16, .step_k = 4 * 32};

// TiledMma (generic_tiled.cuh): a stage is a K tile of 64 values; the activation is staged as
// BF16, the weight as its codec's raw chunks (TiledShared::raw, kRawChunks x 16 bytes a row: the
// codec's, so no row bytes here) and decoded once per tile.
inline constexpr FamilyFacts kTiledMmaFacts{.stage_k = 64, .stage_token_bytes = 64 * 2};

// StagedMma (generic_staged.cuh): a stage is a K tile of 64 BF16 values of every weight row and
// token (StagedShared).
inline constexpr FamilyFacts kStagedMmaFacts{
    .stage_k = 64, .stage_row_bytes = 64 * 2, .stage_token_bytes = 64 * 2};

// W4a8Mma (generic_w4a8.cuh): a step is one K tile of four 32-value blocks, decoded to int8 codes
// in shared memory with two floats per block (scale and min, or scale and sum) for every row and
// token; two buffers, three stages in the producer-warp form (w4a8_ws_kernel).
inline constexpr FamilyFacts kW4a8MmaFacts{.step_k            = 4 * 32,
                                           .stage_k           = 4 * 32,
                                           .stage_row_bytes   = 4 * 32 + 4 * 2 * 4,
                                           .stage_token_bytes = 4 * 32 + 4 * 2 * 4,
                                           .stages            = 2,
                                           .producer_stages   = 3};

// I8Mma (generic_i8.cu I8Tile, generic_i8_schedules.h): a stage is one 64-value activation scale
// group: per token the int8 codes, an FP32 scale and an int32 sum; per row the low nibbles (a Q5 /
// Q6 tile adds its high plane, i8_high_bytes).
inline constexpr FamilyFacts kI8MmaFacts{
    .stage_k = 64, .stage_row_bytes = 64 / 2, .stage_token_bytes = 64 + 4 + 4};

// Fp8BlockMma (generic_fp8_block.cu, generic_fp8_row.cu): a stage is 128 values of E4M3 codes, one
// byte a value, for every weight row and token of the tile; three stages in the 128 x 128 tile (the
// other tiles: Fp8BlockScheduleInfo); the MMA is m16n8k32 E4M3, its K steps four a stage. The
// per-token activation scale is a float in global memory, read at the fold.
inline constexpr FamilyFacts kFp8BlockMmaFacts{.mma_k             = 32,
                                               .step_k            = 128,
                                               .stage_k           = 128,
                                               .stage_row_bytes   = 128,
                                               .stage_token_bytes = 128,
                                               .stages            = 3,
                                               .tile_rows         = 128};
// GgmlMmq (third_party ggml mul_mat_q): a step is MMQ_ITER_K values; every tile is I = 128 weight
// rows by J token columns, J a multiple of 8, in the config table the served architectures read
// (sm_75 and up: ggml's Ampere table, which Blackwell falls back to outside the native FP4 types;
// the Pascal tables, which use 64, are not served).
inline constexpr FamilyFacts kGgmlMmqFacts{.step_k = 256, .tile_rows = 128, .column_step = 8};

// RingMma (generic_ring.cuh): a stage is one 256-value superblock of K, the weight's raw block
// bytes the codec's, for every weight row and token column of the tile; a step (a unit) is two of
// them, one a half of the CTA, and the shared memory holds two steps. The columns come in eights.
inline constexpr FamilyFacts kRingMmaFacts{
    .step_k = 512, .stage_k = 256, .stages = 2, .column_step = 8};

// WideMma (generic_wide.cuh): no stages, both operands straight from global memory. A K step is one
// m16n8k16 MMA of 16 values; a superblock of 256 has a scale of its own. A unit has 32, 64 or 96
// tokens.
inline constexpr FamilyFacts kWideMmaFacts{
    .mma_k = 16, .step_k = 16, .stage_k = 256, .tile_rows = 256, .column_step = 32};

// The other families (R8, the FP4 tiles, ggml's vector kernel, scalar) export nothing yet: no
// price reads a counted fact of theirs.

} // namespace ninferno::ops::detail::generic
