#pragma once

namespace ninferno::ops {
struct Gemma4AttentionArgs;
} // namespace ninferno::ops

namespace ninferno::ops::detail {

using Gemma4AttentionKernel = void (*)(Gemma4AttentionArgs);

// Whether the build of architecture `Arch` launches a decode instance as the thin kernel of
// thin_decode.cu: the tiles of two warp rows of a full layer (D = 512) and a sliding one (256),
// where the weight walk runs beside the decode graphs (sm_89 on). Elsewhere the bound would only
// cost: on sm_86 5 to 10 % of a sliding layer's call, on sm_70 128 bytes of stack a thread.
template <class Geo, int WR, bool Partial, int Arch>
inline constexpr bool kGemma4ThinDecode =
    Partial && WR == 2 && (Geo::D == 512 || Geo::D == 256) && Arch >= 89;

// That instance (thin_decode.cu).
template <class Geo, int Bc, bool Fp8>
[[nodiscard]] Gemma4AttentionKernel gemma4_thin_decode_kernel();

} // namespace ninferno::ops::detail
