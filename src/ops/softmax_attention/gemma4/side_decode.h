#pragma once

namespace ninferno::ops {
struct Gemma4AttentionArgs;
} // namespace ninferno::ops

namespace ninferno::ops::detail {

// Whether a decode instance has a second kernel for the calls with columns beside the chain
// (gemma4_attention's places): at D <= 128 the compare costs the tile registers, so a call without
// such columns keeps the kernel without it. The wider heads' one kernel takes both.
template <class Geo, bool Partial>
inline constexpr bool kGemma4SideDecode = Partial && Geo::D <= 128;

// That instance (side_decode.cu).
template <class Geo, int WR, int Bc, bool Fp8>
[[nodiscard]] void (*gemma4_side_decode_kernel())(Gemma4AttentionArgs);

} // namespace ninferno::ops::detail
