// The generic path's kernels described instead of run (#298): the registers, shared memory and
// geometry of the kernel a route would launch for a call (rmma_resources, r8_resources,
// route_resources; generic_gemm.h).

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/tensor.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninferno::ops::detail::generic {

namespace {
thread_local KernelResources* t_describe     = nullptr;
thread_local kernel_facts::R8KernelKey* t_r8 = nullptr;
} // namespace

KernelResources* kernel_describe_target() noexcept { return t_describe; }

ScopedKernelDescribe::ScopedKernelDescribe(KernelResources& out) noexcept : previous_(t_describe) {
    t_describe = &out;
}
ScopedKernelDescribe::~ScopedKernelDescribe() { t_describe = previous_; }

kernel_facts::R8KernelKey* r8_key_target() noexcept { return t_r8; }

ScopedR8Key::ScopedR8Key(kernel_facts::R8KernelKey& out) noexcept : previous_(t_r8) { t_r8 = &out; }

ScopedR8Key::~ScopedR8Key() { t_r8 = previous_; }

std::optional<kernel_facts::R8KernelKey> r8_launch_key(int schedule, QType qtype, Epilogue epilogue,
                                                       std::int32_t tokens, bool prequantized) {
    const auto codec = format_facts(qtype).codec;
    if (!codec || schedule < 0 || schedule >= r8_schedule_count() || tokens < 1) {
        return std::nullopt;
    }
    GemmArgs args;
    args.tokens = tokens;
    // Never read: the named launch takes only their presence (the pre-quantized form).
    static const std::int8_t codes = 0;
    static const float planes      = 0.0F;
    const W4a8Activation pre =
        prequantized ? W4a8Activation{&codes, &planes, &planes} : W4a8Activation{};
    kernel_facts::R8KernelKey key;
    try {
        const ScopedR8Key named(key);
        launch_r8(schedule, *codec, epilogue, args, nullptr, pre);
    } catch (const std::invalid_argument&) { return std::nullopt; }
    // A codec without the pre-quantized form runs the in-kernel quantizer's instead: not asked for.
    if (key.codec.empty() || key.pre != prequantized) return std::nullopt;
    return key;
}

namespace {

// The register-MMA launch run in describe mode: `plane` gives the call a group-sums plane (a
// stand-in, never read; the described launch takes only its presence), as run_route does where
// resolve_route takes one (#619).
std::optional<KernelResources> rmma_described_by_launch(int schedule, const Weight& w,
                                                        Epilogue epilogue, std::int32_t tokens,
                                                        std::int32_t rows, bool plane) {
    if (schedule < 0 || schedule >= rmma_schedule_count() || !rmma_schedule_launchable(schedule) ||
        tokens < 1 || !supports(w)) {
        return std::nullopt;
    }
    const WeightCodec codec = codec_of(w);
    const auto s            = rmma_schedule_info(schedule);
    if (!rmma_tile_compiled(codec, s.m_tiles, s.n_tiles, w.k) || (w.k % k_multiple(codec)) != 0) {
        return std::nullopt;
    }
    GemmArgs args = weight_args(w);
    args.rows       = rows > 0 ? rows : (epilogue == Epilogue::SwiGlu ? w.n / 2 : w.n);
    args.tokens   = tokens;
    args.ldx      = w.k;
    args.lane_local = invariant_routes_active() ? 0 : 1;
    args.add_sums   = rmma_add_sums() ? 1 : 0;
    static const float plane_stand_in = 0.0F;
    if (plane) {
        args.group_sums        = &plane_stand_in;
        args.group_sums_values = rmma_group_sums_values(codec);
        args.group_sums_ld     = rmma_group_sums_ld(w.k, args.group_sums_values);
    }
    args.spread_smem =
        spread_smem(Route{Family::RegisterMma, static_cast<std::uint8_t>(schedule)}, codec, epilogue, args);
    // Without tensor mma.sync run_route hands such calls to Volta's own HMMA and GEMV kernels
    // (the call's x aligned as the engine passes it): no register-MMA kernel runs to describe.
    if (!current_features().mma_tensor &&
        (volta_hmma_takes(codec, args) || volta_gemv_takes(codec, args))) {
        return std::nullopt;
    }
    KernelResources out;
    const ScopedKernelDescribe describe(out);
    launch_rmma_codec(codec, schedule, epilogue, args, nullptr);
    if (out.threads == 0) return std::nullopt; // nothing described: no register-MMA launch ran
    return out;
}

} // namespace

// The register-MMA kernel a launch would run, found by running the launch in describe mode. The
// selector's rmma_resources (generic_rmma_describe.cpp) answers the same from the committed facts
// with no CUDA; ninferno_rmma_describe_test holds the two equal.
std::optional<KernelResources> rmma_resources_by_launch(int schedule, const Weight& w,
                                                        Epilogue epilogue, std::int32_t tokens,
                                                        std::int32_t rows) {
    return rmma_described_by_launch(schedule, w, epilogue, tokens, rows, false);
}

// Whether the call's launch, given a plane, takes the plane's instance (rmma_plane_admitted):
// asked by the device's launch in describe mode, as only the device path reads the plane.
bool rmma_plane_taken(int schedule, const Weight& w, Epilogue epilogue, std::int32_t tokens,
                      std::int32_t rows) {
    const auto plane = rmma_described_by_launch(schedule, w, epilogue, tokens, rows, true);
    return plane && plane->sums == 2; // RmmaSums::Plane
}

std::optional<R8Resources> r8_resources(int schedule, const Weight& w, Epilogue epilogue,
                                        std::int32_t tokens, std::int32_t rows_asked,
                                        std::optional<bool> prequantized) {
    const Route route{Family::R8Mma, static_cast<std::uint8_t>(schedule)};
    if (schedule < 0 || schedule >= r8_schedule_count() || tokens < 1 ||
        tokens > kR8VerifyTokens || !supports(w) || !route_admits(route, w, LinearPolicy::AllowA8)) {
        return std::nullopt;
    }
    const std::int32_t rows =
        rows_asked > 0 ? rows_asked : (epilogue == Epilogue::SwiGlu ? w.n / 2 : w.n);
    // The call as the engine passes it, with the workspace its pre-quantized form needs (none
    // where the in-kernel variant is asked for).
    std::optional<std::size_t> free = route_workspace_bytes(route, w.k, tokens);
    if (prequantized && !*prequantized) free = std::nullopt;
    const ResolvedRoute resolved = resolve_route(route, w,
                                                 CallLayout{.x_aligned16    = true,
                                                            .ldx            = w.k,
                                                            .tokens         = tokens,
                                                            .rows           = rows,
                                                            .segments       = 1,
                                                            .epilogue       = epilogue,
                                                            .workspace_free = free});
    if (!(resolved.executed == route)) return std::nullopt;
    if (prequantized && *prequantized != resolved.r8_prequantized) return std::nullopt;
    GemmArgs args = weight_args(w);
    args.rows     = rows;
    args.tokens   = tokens;
    args.ldx      = w.k;
    // Never read: the described launch takes only their presence (the pre-quantized form).
    static const std::int8_t codes = 0;
    static const float planes      = 0.0F;
    const W4a8Activation pre =
        resolved.r8_prequantized ? W4a8Activation{&codes, &planes, &planes} : W4a8Activation{};
    R8Resources out;
    out.prequantized = resolved.r8_prequantized;
    {
        const ScopedKernelDescribe describe(out.kernel);
        launch_r8(schedule, codec_of(w), epilogue, args, nullptr, pre);
    }
    if (out.kernel.threads == 0) return std::nullopt;
    return out;
}

namespace {

// ggml's matrix or vector kernel for the call, as run_route launches it: the matrix kernel on the
// first kMmqPrefillSlice tokens (a wider call repeats it), the vector kernel on the first
// kVecMaxColumns (likewise); the gate's product of a SwiGLU pair (the up's is the same kernel).
// The activation quantizers and the stream-K fixup are not described (ggml_mmq::ScopedDescribe).
std::optional<KernelResources> ggml_resources(Route route, const Weight& w, Epilogue epilogue,
                                              const GemmArgs& args) {
    const auto type = mmq_type(w);
    if (!type) return std::nullopt;
    const int bpr   = w.k / static_cast<int>(ggml_block_values(w.qtype));
    const auto rows = ggml_rows_at(args, w.qtype, bpr, 0);
    // Never read: a described launch takes only the pointers' presence.
    void* const stand_in = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    ggml_mmq::LaunchShape shape;
    {
        const ggml_mmq::ScopedDescribe describe(shape);
        if (route.family == Family::GgmlMmq) {
            const int slice = std::min(args.tokens, kMmqPrefillSlice);
            ggml_mmq::product(*type, rows, bpr, args.rows, w.k, stand_in, slice,
                              static_cast<float*>(stand_in), args.rows, stand_in, nullptr);
        } else {
            ggml_mmq::VecOut out;
            out.epilogue = epilogue == Epilogue::SwiGlu ? ggml_mmq::VecOut::Epilogue::SwiGlu
                           : epilogue == Epilogue::AddResidual
                               ? ggml_mmq::VecOut::Epilogue::AddResidual
                               : ggml_mmq::VecOut::Epilogue::Store;
            out.out[0]         = stand_in;
            out.segment_end[0] = args.rows;
            out.ld[0]          = args.rows;
            const auto up      = epilogue == Epilogue::SwiGlu
                                     ? ggml_rows_at(args, w.qtype, bpr, args.rows)
                                     : ggml_mmq::Planes{};
            (route.schedule == 1 ? ggml_mmq::vec_mma_product : ggml_mmq::vec_product)(
                *type, rows, up, bpr, args.rows, w.k, stand_in,
                std::min(args.tokens, ggml_mmq::kVecMaxColumns), out, nullptr);
        }
    }
    if (shape.threads == 0) return std::nullopt;
    KernelResources out;
    out.registers             = shape.registers;
    out.local_bytes           = shape.local_bytes;
    out.static_smem           = shape.static_smem;
    out.dynamic_smem          = shape.dynamic_smem;
    out.threads               = shape.threads;
    out.max_threads_per_block = shape.max_threads_per_block;
    out.ptx_version           = shape.ptx_version;
    out.binary_version        = shape.binary_version;
    out.grid_x                = shape.grid_x;
    out.grid_y                = shape.grid_y;
    out.grid_z                = shape.grid_z;
    return out;
}

// route_resources' kernel, before its family's record is added.
std::optional<KernelResources> described_route(Route route, const Weight& w, Epilogue epilogue,
                                               std::int32_t tokens, std::int32_t rows_asked,
                                               std::optional<bool> r8_prequantized,
                                               bool group_sums) {
    switch (route.family) {
    case Family::RegisterMma:
        // A call that reads the group-sums plane is described by the plane instance its launch
        // takes; any other by the price's instance (rmma_resources).
        if (group_sums) {
            return rmma_described_by_launch(route.schedule, w, epilogue, tokens, rows_asked, true);
        }
        return rmma_resources(route.schedule, w, epilogue, tokens, rows_asked);
    case Family::R8Mma: {
        const auto r8 =
            r8_resources(route.schedule, w, epilogue, tokens, rows_asked, r8_prequantized);
        return r8 ? std::optional<KernelResources>(r8->kernel) : std::nullopt;
    }
    case Family::TiledMma:
    case Family::StagedMma:
    case Family::W4a8Mma:
    case Family::I8Mma:
    case Family::Fp8BlockMma:
    case Family::RingMma:
    case Family::WideMma:
    case Family::W4a4Mma:
    case Family::Nvfp4TiledMma:
    case Family::GgmlMmq:
    case Family::GgmlVec: break;
    default: return std::nullopt;
    }
    // W4A4 computes A4 activations: the policy that admits it.
    const LinearPolicy policy =
        route.family == Family::W4a4Mma ? LinearPolicy::AllowA4 : LinearPolicy::AllowA8;
    if (tokens < 1 || !supports(w) || !route_admits(route, w, policy)) {
        return std::nullopt;
    }
    const std::int32_t rows =
        rows_asked > 0 ? rows_asked : (epilogue == Epilogue::SwiGlu ? w.n / 2 : w.n);
    const std::size_t workspace =
        executed_workspace_bytes(route, false, w.qtype, w.k, rows, epilogue, tokens);
    const ResolvedRoute resolved =
        resolve_route(route, w,
                      CallLayout{.x_aligned16    = true,
                                 .ldx            = w.k,
                                 .tokens         = tokens,
                                 .rows           = rows,
                                 .segments       = 1,
                                 .epilogue       = epilogue,
                                 .workspace_free = workspace});
    if (!(resolved.executed == route)) return std::nullopt;
    const WeightCodec codec = codec_of(w);
    if (route.family == Family::TiledMma &&
        (w.k % 64 != 0 || volta_cutlass_only(codec) ||
         volta_cutlass_runs(volta_cutlass_only(codec), tokens))) {
        // Scalar, or Volta's CUTLASS copy. Where the copy does not fit the call's workspace (or
        // there is none) run_route falls back to the tile kernel: described here as none, never
        // as another kernel.
        return std::nullopt;
    }
    GemmArgs args = weight_args(w);
    args.rows     = rows;
    args.tokens   = tokens;
    args.ldx      = w.k;
    if (route.family == Family::GgmlMmq || route.family == Family::GgmlVec) {
        return ggml_resources(route, w, epilogue, args);
    }
    KernelResources out;
    {
        const ScopedKernelDescribe describe(out);
        switch (route.family) {
        case Family::TiledMma: launch_tiled(route.schedule, codec, epilogue, args, nullptr); break;
        case Family::StagedMma: launch_staged(route.schedule, epilogue, args, nullptr); break;
        case Family::W4a8Mma:
            launch_w4a8(route.schedule, codec, epilogue, args, nullptr, nullptr, nullptr,
                        kW4a8TokenMajor, nullptr);
            break;
        case Family::I8Mma:
            launch_i8(route.schedule, i8_bits(w.qtype), epilogue, args, nullptr, nullptr, nullptr,
                      nullptr);
            break;
        case Family::Fp8BlockMma:
#ifndef NINFERNO_WITHOUT_NVFP4
            if (fp8_row_scaled(w.qtype)) {
                launch_fp8_row_a8(route.schedule, epilogue, args,
                                  w.qtype == QType::FP8_E4M3FN_ROW_F32, nullptr, nullptr);
                break;
            }
#endif
            launch_fp8_block_a8(epilogue, args, nullptr, nullptr);
            break;
        case Family::RingMma:
            launch_ring(route.schedule, codec, epilogue, args, nullptr, nullptr);
            break;
        case Family::WideMma:
            launch_wide(codec, epilogue, args, nullptr, nullptr);
            break;
#ifndef NINFERNO_WITHOUT_NVFP4
        case Family::W4a4Mma:
            launch_w4a4(route.schedule, epilogue, args, w.input_scale_divisor, nullptr, nullptr,
                        nullptr);
            break;
        case Family::Nvfp4TiledMma:
            launch_nvfp4_tiled(nvfp4_tiled_schedule_info(route.schedule).classes, epilogue, args,
                               nullptr);
            break;
#endif
        default: break;
        }
    }
    if (out.threads == 0) return std::nullopt;
    return out;
}

} // namespace

std::optional<KernelResources> route_resources(Route route, const Weight& w, Epilogue epilogue,
                                               std::int32_t tokens, std::int32_t rows_asked,
                                               std::optional<bool> r8_prequantized,
                                               bool group_sums) {
    std::optional<KernelResources> out =
        described_route(route, w, epilogue, tokens, rows_asked, r8_prequantized, group_sums);
    if (out) out->family = family_facts(route.family);
    return out;
}

} // namespace ninferno::ops::detail::generic
