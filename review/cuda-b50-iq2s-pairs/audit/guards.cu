#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2_down.cuh"
namespace ninferno::ops::detail::moe {
template<class B, int W> using Got = typename Iq2Steps<B>::template At<W>;
using XS = generic::GgmlIq2XsDecoder;
using S = generic::GgmlIq2SDecoder;
using SF = generic::GgmlIq2SFragDecoder;
static_assert(std::is_same_v<Got<XS,128>,Iq2Signs<XS,128>>);
static_assert(std::is_same_v<Got<XS,256>,Iq2Signs<XS,256>>);
#if NINFERNO_BUILD_ARCH >= 80
static_assert(std::is_same_v<Got<S,128>,Iq2SPairs<S,128>>);
static_assert(std::is_same_v<Got<SF,128>,Iq2SPairs<SF,128>>);
static_assert(std::is_same_v<Got<S,256>,Iq2SPairs<S,256>>);
static_assert(std::is_same_v<Got<SF,256>,Iq2SPairs<SF,256>>);
#else
static_assert(std::is_same_v<Got<S,128>,Iq2Signs<S,128>>);
static_assert(std::is_same_v<Got<SF,128>,Iq2Signs<SF,128>>);
static_assert(std::is_same_v<Got<S,256>,Iq2Signs<S,256>>);
static_assert(std::is_same_v<Got<SF,256>,Iq2Signs<SF,256>>);
#endif
}
