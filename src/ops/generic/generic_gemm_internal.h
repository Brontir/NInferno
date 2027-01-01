#pragma once

// Private launch entry points of the generic projection path, one per compiled family and format.

#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_variant_rules.h"
#include "ops/generic/kernel_facts.h"

#include "core/cuda_stream.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace ninferno::ops::detail::generic {

// A launch described instead of run (#298, rmma_resources): while a KernelResources is installed on
// this thread, the register-MMA launch (launch_rmma_kernel) and the R8 launch (r8_launch_tokens)
// record the kernel they would run and its geometry there and launch nothing.
KernelResources* kernel_describe_target() noexcept;
class ScopedKernelDescribe {
public:
    explicit ScopedKernelDescribe(KernelResources& out) noexcept;
    ~ScopedKernelDescribe();
    ScopedKernelDescribe(const ScopedKernelDescribe&)            = delete;
    ScopedKernelDescribe& operator=(const ScopedKernelDescribe&) = delete;

private:
    KernelResources* previous_;
};

// A launch named instead of run (#613 PR-10): while an R8KernelKey is installed on this thread,
// the R8 launch (r8_launch_tokens) writes there the snapshot key of the kernel instance it would
// run (kernel_facts.h: its codec's decoder_name, schedule, token slots, epilogue, pre-quantized
// form) and launches nothing. It reads no GPU. r8_launch_key names a launch so; the selector reads
// the host's own key (r8_kernel_key), which ninferno_r8_law_test holds to the launch's.
kernel_facts::R8KernelKey* r8_key_target() noexcept;

class ScopedR8Key {
public:
    explicit ScopedR8Key(kernel_facts::R8KernelKey& out) noexcept;
    ~ScopedR8Key();
    ScopedR8Key(const ScopedR8Key&)            = delete;
    ScopedR8Key& operator=(const ScopedR8Key&) = delete;

private:
    kernel_facts::R8KernelKey* previous_;
};

// Tells the companion of the graph captured on `stream` (core/weight_walk.h) of a dense call it
// does not follow: of a kernel that leaves no marks.
void passes_companion(const Problem& problem, cudaStream_t stream);

struct Launch; // route_authorities.h
// Says of a call what run() says of its own, for a pair's launch that does its work: a start's
// rounds have the call to decide, the companion hears that its weight goes past, and the projection
// record holds it with `form` behind its name.
void stands_for(const Call& call, LinearPolicy policy, const Launch& launch, std::string_view form,
                cudaStream_t stream);

// The call's `count` tokens from `first` on: its activation and outputs (BF16) moved there.
[[nodiscard]] inline GemmArgs token_slice(GemmArgs args, int first, int count) {
    const auto skip = static_cast<std::ptrdiff_t>(first);
    args.x          = static_cast<const std::uint16_t*>(args.x) + skip * args.ldx;
    args.tokens     = count;
    for (int s = 0; s < args.segments; ++s) {
        args.out[s] = static_cast<std::uint16_t*>(args.out[s]) + skip * args.ld[s];
    }
    return args;
}

// A kernel's committed facts (kernel_facts.h, #612) as the register-MMA launch describes it. The
// block limit is the launch bounds' (Schedule::kThreads); the versions are the build's
// architecture. Host code (rmma_resources, generic_rmma_describe.cpp) describes from the facts the
// same way. Not noexcept: the K loop's counts (KernelResources::loop) copy a string, which may
// allocate; both callers already throw (rmma_resources, the launch's describe mode).
inline void describe_from_facts(KernelResources& out, const kernel_facts::KernelFacts& f,
                                unsigned grid_x, unsigned grid_y, unsigned grid_z, int threads,
                                std::size_t dynamic_smem, bool latency) {
    out.registers             = f.registers;
    out.local_bytes           = f.spill_bytes();
    out.static_smem           = f.static_shared_bytes;
    out.dynamic_smem          = dynamic_smem;
    out.threads               = threads;
    out.max_threads_per_block = threads;
    out.ptx_version           = NINFERNO_BUILD_ARCH;
    out.binary_version        = NINFERNO_BUILD_ARCH;
    out.grid_x                = grid_x;
    out.grid_y                = grid_y;
    out.grid_z                = grid_z;
    out.latency_variant       = latency;
    out.loop                  = f.loop;
}

#ifndef NINFERNO_HOST_ONLY // the launch describes a kernel; the selector does not
inline void describe_kernel(KernelResources& out, const cudaFuncAttributes& a, dim3 grid,
                            int threads, std::size_t dynamic_smem, bool latency) noexcept {
    out.registers             = a.numRegs;
    out.local_bytes           = a.localSizeBytes;
    out.static_smem           = a.sharedSizeBytes;
    out.dynamic_smem          = dynamic_smem;
    out.threads               = threads;
    out.max_threads_per_block = a.maxThreadsPerBlock;
    out.ptx_version           = a.ptxVersion;
    out.binary_version        = a.binaryVersion;
    out.grid_x                = grid.x;
    out.grid_y                = grid.y;
    out.grid_z                = grid.z;
    out.latency_variant       = latency;
}

inline void describe_kernel(KernelResources& out, const kernel_facts::KernelFacts& f, dim3 grid,
                            int threads, std::size_t dynamic_smem, bool latency) {
    describe_from_facts(out, f, grid.x, grid.y, grid.z, threads, dynamic_smem, latency);
}
#endif

// rmma_resources by running the register-MMA launch in describe mode (generic_describe.cpp): the
// selector's own rmma_resources reads the facts without a launch, and ninferno_rmma_describe_test
// holds the two equal.
[[nodiscard]] std::optional<KernelResources>
rmma_resources_by_launch(int schedule, const Weight& weight, Epilogue epilogue, std::int32_t tokens,
                         std::int32_t rows = 0);

// The register-MMA launch of `codec` (one of the launch_rmma_* below): run_route's, and
// rmma_resources_by_launch's described one.
void launch_rmma_codec(WeightCodec codec, int schedule, Epilogue epilogue, const GemmArgs& args,
                       cudaStream_t stream);

// out [K, T] BF16 = x [K, T] (leading dimension ldx) gathered by K int32 column indices.
void launch_gather_k(const void* x, int ldx, const void* order, int k, int tokens, void* out,
                     cudaStream_t stream);
void launch_rmma_bf16(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_fp8(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_nvfp4(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q4(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q5(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q6(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q3g128(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q3g64(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_q8(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_mxfp4(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_fp8_row_f32(int schedule, Epilogue epilogue, const GemmArgs& args,
                             cudaStream_t stream);
void launch_rmma_fp8_b128(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_u4zp(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);
void launch_rmma_u4zp_g32(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_u4zp_g64(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q4k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q5k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q6k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q3k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q2k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq4xs(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq3xxs(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq3s(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q40(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q41(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q50(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q51(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq4nl(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq2xxs(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq2xs(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq2s(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq1s(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_iq1m(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_tq10(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_tq20(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q10(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);
void launch_rmma_ggml_q20(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream);

void launch_scalar(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                   cudaStream_t stream);

// The DRAM bytes the device's bandwidth asks of each SM per cycle (MachineFacts: bandwidth over
// SMs times the reference clock); 0 when unknown. Once per device.
[[nodiscard]] double dram_bytes_per_sm_cycle();

// The DRAM bytes per SM cycle from which the K-quant register MMA of one token tile takes its
// latency variant (rmma_latency_pays, generic_gemm_launch.cuh, where the measurements are), for
// SwiGLU and for one row set.
inline constexpr double kRmmaLatencySwiGluBytes = 4.5;
inline constexpr double kRmmaLatencyOneSetBytes = 5.5;



// Volta's warp-per-row GEMV of the ggml Q4_K / Q5_K / Q6_K, Q8 G32 and BF16 formats at T <= 4
// (generic_volta_gemv.cu), in place of a lane-local register-MMA call; x in 16-byte words (ldx a
// multiple of 8, x on 16 bytes). run_route and rmma_resources both ask this one predicate.
bool volta_gemv_takes(WeightCodec codec, const GemmArgs& args);
void launch_volta_gemv(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                       cudaStream_t stream);

// Volta's tensor-core route of the decode and speculative-verify widths (generic_volta_hmma.cu):
// ggml's block formats, Q8 G32 and NVFP4 (NINFERNO_VOLTA_HMMA_CODECS) at kVoltaHmmaMinTokens to
// kVoltaHmmaMaxTokens tokens, in place of a lane-local register-MMA call (and of ggml's vector
// kernel, volta_hmma_route). From one token: a lane-local call of one
// token ran Volta's FP32 decode GEMV (generic_volta_gemv.cu) and the same token in a wider call the
// HMMA kernel, so an A16 projection's bytes depended on its call's width (an MoE's A16 shared
// expert at T = 1 + 3 against T = 4, test_moe); a call of one token keeps R8 or the vector kernel
// where an int8 route takes it (volta_hmma_route), as at two to four.
inline constexpr std::int32_t kVoltaHmmaMinTokens = 1;
// A tile has 32 columns at most: a wider call is several launches side by side. The tiled route
// reads the weights once, but writes them out as f16 first, which alone takes longer than four such
// launches (GV100, IQ2_XXS gate and up of 14336 x 5120: 2.1 ms at 32 columns against 0.23).
inline constexpr std::int32_t kVoltaHmmaColumns   = 32;
inline constexpr std::int32_t kVoltaHmmaMaxTokens = 128;
// The widest verify call of a BF16 matrix the register MMA keeps there (volta_bf16_route): the
// widest a round of eight requests has.
inline constexpr std::int32_t kVoltaBf16MaxTokens = 64;
// The register MMA's tiles of 16 rows by 8 columns that the board finishes while the tiled route
// waits for its chain of K, and while it writes and reads the copy of a row (volta_bf16_route).
inline constexpr double kVoltaBf16Tiles    = 550.0;
inline constexpr double kVoltaBf16RowTiles = 0.2;
// The widest call the HMMA kernel takes now: kVoltaHmmaMaxTokens under the speed profile (verify);
// 16 inside a prefill or the invariant profile, where a call of 17 tokens or more takes the tiled
// route so a prefill token's bytes do not depend on its chunk's width from 17 tokens on (the
// prefill width invariance the token-invariance tests hold; #1274).
[[nodiscard]] std::int32_t volta_hmma_max_tokens(bool speed = volta_speed_profile()) noexcept;
bool volta_hmma_codec(WeightCodec codec);
// The K multiple a row needs: whole superblocks, or for the formats of 32-value blocks and NVFP4
// whole 64-value runs.
int volta_hmma_k_multiple(WeightCodec codec);
bool volta_hmma_takes(WeightCodec codec, const GemmArgs& args);

// The tile of a launch of the route: its eight-token column groups (1, 2 or 4), and the teams of
// four warps that share a CTA's 32 rows. The figures: a GV100, ggml's formats and Q8.
constexpr int volta_hmma_groups(int tokens) { return tokens <= 8 ? 1 : tokens <= 16 ? 2 : 4; }

// A team a side of a SwiGLU, else a warp holds both: with 32 columns the registers of these formats
// do not suffice for that (IQ2_S and Q5_K 10 to 25 % less time so, Q3_K and Q6_K half).
constexpr bool volta_hmma_sides(WeightCodec codec, Epilogue epilogue, int groups) {
    return groups == 4 && epilogue == Epilogue::SwiGlu &&
           (codec == WeightCodec::GgmlIq2S || codec == WeightCodec::GgmlQ3K ||
            codec == WeightCodec::GgmlQ5K || codec == WeightCodec::GgmlQ6K);
}

// Up to eight columns: whether two teams take a half of K each (else one takes both), and whether
// each CTA converts the activation it reads (else a launch converts it once for all). By the call's
// CTAs an SM, volta_hmma_form.cpp; without room for a converted activation the CTAs convert it.
struct VoltaHmmaForm {
    bool halves = false;
    bool own    = false;
};

[[nodiscard]] VoltaHmmaForm volta_hmma_form(WeightCodec codec, Epilogue epilogue, int rows, int k,
                                            int tokens, int sms, bool room = true);

// The steps of a launch of up to kVoltaHmmaColumns columns in one form (past eight columns there is
// one, VoltaHmmaForm{}): the clocks of a sub-core that issues an instruction each, the launch that
// converts the activation with them. together: the CTAs of an SM go through their waves in step, so
// that they ask for the same superblocks of their rows at the same time and wait for all of them.
struct VoltaHmmaSteps {
    double steps  = 0;
    bool together = true;
};

// chain: a warp by itself takes no less than its own instructions and stalls. That is so at 32
// columns, where they pass the 1,300 steps; the choice of a form leaves it out, for up to eight it
// picks a little worse with it (1.6 % slower than the best form for 1.4). nullopt: the kernel's
// facts have no such tile.
[[nodiscard]] std::optional<VoltaHmmaSteps> volta_hmma_steps(WeightCodec codec, Epilogue epilogue,
                                                             int rows, int k, int tokens, int sms,
                                                             VoltaHmmaForm form, bool chain);
// The format's name in the kernel's rows of facts (compiled_codecs.h).
[[nodiscard]] std::string_view volta_hmma_format(WeightCodec codec);

// The workspace of a call's activation as the kernel stages it, a launch's columns at a time.
[[nodiscard]] std::size_t volta_hmma_room_bytes(int k, int tokens);
// room: those bytes, or null (the call then takes launches of eight columns, whose CTAs convert
// their own; the same bytes come out).
void launch_volta_hmma(WeightCodec codec, Epilogue epilogue, const GemmArgs& args, void* room,
                       cudaStream_t stream);

// Tiled A16 (generic_tiled.cu); the codec must be one tiled_supports() admits.
void launch_tiled(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                  cudaStream_t stream);

// Volta prefill on CUTLASS's sm_70 GEMM over weight rows decoded once to FP16
// (generic_volta_cutlass.cu; built for sm_70 alone). launch_volta_cutlass returns false, having
// launched nothing, when the build lacks it, the GEMM refuses the shape or the workspace left
// cannot hold one chunk; the tiled route then takes the call. volta_cutlass_compiled and the sizes
// below are host code (generic_volta_cutlass_sizes.cpp, with the selector), so a host-only build
// answers them as the device build does.
bool volta_cutlass_compiled() noexcept;
std::size_t volta_cutlass_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t tokens,
                                          bool swiglu);
// The bytes of the chunk launch_volta_cutlass takes from `free_bytes` of workspace (halved until
// it fits); 0 when it would launch nothing for want of room.
std::size_t volta_cutlass_chunk_bytes(std::int32_t n, std::int32_t k, std::int32_t tokens,
                                      bool swiglu, std::size_t free_bytes);
// `free_bytes`: the workspace the chunk is sized to (the call's aligned free space, as
// volta_cutlass_chunk_bytes takes it).
bool launch_volta_cutlass(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                          WorkspaceArena& workspace, std::size_t free_bytes, cudaStream_t stream);

// Staged register MMA (generic_staged.cu): BF16 weights only.
void launch_staged(int schedule, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);

// NVFP4 A16 in shared-memory activation tiles (generic_nvfp4_tiled.cu), summing in the order of
// the register MMA with WarpsK = classes (1, 4 or 8).
void launch_nvfp4_tiled(int classes, Epilogue epilogue, const GemmArgs& args, cudaStream_t stream);

// NVFP4 W4A4: quantize the activation into `codes`/`scales` (row-major, [T,K/2] and [T,K/16]),
// then run the schedule.
void launch_w4a4(int schedule, Epilogue epilogue, const GemmArgs& args, float input_divisor,
                 std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream);

// The W4A8 activation planes' row length: K rounded up to whole 128-value tiles (w4a8_act_ld).
inline int w4a8_ld(int k) { return (k + 127) / 128 * 128; }

// W4A8 (generic_w4a8.cu): quantize the activation into `codes` [T,ld] int8, `scales` [T,ld/32]
// (FP32 amax/127) and `sums` [T,ld/32] (the scale times the codes' sum; ld = w4a8_ld(K), the tail
// blocks zero), then run the schedule. The
// codec must be one w4a8_supports() admits. token_major: the grid order of the tiles
// (W4a8Activation::token_major).
void launch_w4a8(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 std::int8_t* codes, float* scales, float* sums, bool token_major,
                 cudaStream_t stream);
// The I8 route: quantize x per 64 values into [padded T][K] codes (k-permuted), [K/64][padded T]
// scales and sums, then the tile (generic_i8.cu).
void launch_i8(int schedule, int bits, Epilogue epilogue, const GemmArgs& args, std::int8_t* codes,
               float* scales, int* sums, cudaStream_t stream);
// The W4A8 activation quantizer alone (generic_w4a8.cu): args.tokens x args.k values into codes,
// scales and sums, rows of `ld` values (0: args.k; the blocks past args.k zero); `group` > 1 lays
// a row's blocks group-major, as R8's pre-quantized form reads them (r8_group_blocks, #1248).
void launch_w4a8_quantize(const GemmArgs& args, std::int8_t* codes, float* scales, float* sums,
                          cudaStream_t stream, int ld = 0, int group = 1);
// The register MMA's group-sums pre-pass (generic_group_sums.cu, #619): for each of args.tokens
// tokens, the sum of each group of args.group_sums_values BF16 values of x into `out` (rows of
// args.group_sums_ld floats; the groups past args.k zero), in one fixed order (a pairwise tree
// in index order, rmma_group_sum). K must be whole groups (refused otherwise). A described launch
// (kernel_describe_target) runs nothing.
void launch_rmma_group_sums(const GemmArgs& args, float* out, cudaStream_t stream);
// R8 (generic_r8.cu): W8A8 decode for T <= 8, the activation quantized inside the kernel, or, with
// `pre`, read from a pre-quantized activation (verify widths, r8_verify_supports formats). The
// codec must be one r8_supports() admits; the iq3/iq2/ggml4/kquant entries return false for
// other codecs.
void launch_r8(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
               cudaStream_t stream, W4a8Activation pre = {});
// The snapshot key of the R8 kernel instance a launch of `schedule` takes for `qtype`, `epilogue`
// and `tokens` (the in-kernel quantizer, or the pre-quantized verify form with `prequantized`):
// r8_kernel_key from the host's table of the R8 codecs (no CUDA: the selector's host build reads
// it), r8_launch_key named by the launch itself (ScopedR8Key, generic_describe.cpp). nullopt where
// the launch has no such instance (a codec R8 does not run, a form it does not compile, a width
// beyond the form's).
[[nodiscard]] std::optional<kernel_facts::R8KernelKey>
r8_kernel_key(int schedule, QType qtype, Epilogue epilogue, std::int32_t tokens, bool prequantized);
// The kernel-facts name of the W4A8 decoder type `codec` instantiates ("W4a8Q45K<4>"), which the
// W4A8 and R8 kernels share; "" for a codec without one (generic_select.cpp).
[[nodiscard]] std::string_view w4a8_decoder_name(WeightCodec codec);
[[nodiscard]] std::optional<kernel_facts::R8KernelKey>
r8_launch_key(int schedule, QType qtype, Epilogue epilogue, std::int32_t tokens, bool prequantized);
bool launch_r8_iq3(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                   cudaStream_t stream, W4a8Activation pre);
bool launch_r8_iq2(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                   cudaStream_t stream, W4a8Activation pre);
bool launch_r8_ggml4(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                     cudaStream_t stream, W4a8Activation pre);
bool launch_r8_kquant(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                      cudaStream_t stream, W4a8Activation pre);

// Family::GgmlMmq's epilogue: the FP32 plane [T][plane_rows] (SwiGlu: gate rows, then up rows from
// args.rows) to the call's BF16 segments.
void launch_mmq_epilogue(Epilogue epilogue, const GemmArgs& args, const float* plane,
                         int plane_rows, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
