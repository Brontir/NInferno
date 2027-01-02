#pragma once

// ninferno::ops - route pins: a maintainer's test pin of a kernel family (--prefill-route,
// --decode-route, --moe-path; option_enums.h), so that an A/B run can check that the automatic
// selection takes the better family. Auto everywhere is the release's selection, untouched.
//
// A pin is process-wide, as the route tables are: an Engine sets it at construction while no other
// Engine of the process is alive (runtime/engine/engine.cpp), and the ops read it when they resolve
// a route, eagerly and inside graph captures alike. A pinned family takes every call of its band
// that it can compute; a call it cannot compute (another format, a K or alignment its tiles do not
// take, a width past its kernel, a policy without its activations) keeps the automatic route, and
// the ledger below records both, so that the startup refuses a pin that took no call and names the
// families that could (check_route_pin_coverage). The ledger notes a route when it is
// selected: the launch's own fallbacks still apply (ggml's kernels with a workspace short of them,
// an unaligned x: the register MMA or the scalar route, the ggml ones with a warning), and a gate
// asked while a plan is built notes it too. Nothing here times anything or reads the environment.

#include "ninferno/option_enums.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::ops {

struct RoutePins {
    PrefillRoute prefill = PrefillRoute::Auto;
    DecodeRoute decode   = DecodeRoute::Auto;
    MoePath moe          = MoePath::Auto;

    [[nodiscard]] bool any() const noexcept {
        return prefill != PrefillRoute::Auto || decode != DecodeRoute::Auto || moe != MoePath::Auto;
    }

    bool operator==(const RoutePins&) const = default;
};

// The bands: a prefill pin applies to calls of kPrefillPinMinTokens tokens or more (the prefill
// route profile's band, prefill_routes.h), a decode pin to calls of 1..kDecodePinMaxTokens (decode
// and speculative verify). The two bands are adjacent: the prefill band starts one past the widest
// speculative verify. This is the one definition of that width; generic_gemm.h
// (kPrefillBandMinTokens) and route_table.cpp (the first band a table may hold) take it from here.
inline constexpr std::int32_t kDecodePinMaxTokens  = 16;
inline constexpr std::int32_t kPrefillPinMinTokens = kDecodePinMaxTokens + 1;
static_assert(kPrefillPinMinTokens == 17);

// Sets the process's pins and clears the ledger.
void set_route_pins(const RoutePins& pins) noexcept;
// Clears the ledger alone (each Engine's model construction starts from an empty one). Another
// Engine of the process that keeps resolving routes meanwhile still adds to it.
void clear_route_pin_ledger() noexcept;
[[nodiscard]] RoutePins route_pins() noexcept;

// The selector's precedence over evidence (--route-policy, option_enums.h RoutePolicy; #614 F1):
// process-wide as the pins are, set by an Engine at construction (or by the route tuner for one
// A/B arm) and read once per call by the selector's Ask (route_authorities.h resolve_ask). The
// release's is kReleaseRoutePolicy (option_enums.h). set_route_pins leaves it as it is.
void set_route_policy(RoutePolicy policy) noexcept;
[[nodiscard]] RoutePolicy route_policy() noexcept;

// The policy for one scope, the previous one back at its end: a manifest's replay asks the
// selector under the policy the manifest records (runtime/engine/decision_routes.h). Process-wide,
// so not beside a live Engine of another policy.
class ScopedRoutePolicy {
public:
    explicit ScopedRoutePolicy(RoutePolicy policy) noexcept : previous_(route_policy()) {
        set_route_policy(policy);
    }

    ~ScopedRoutePolicy() { set_route_policy(previous_); }

    ScopedRoutePolicy(const ScopedRoutePolicy&)            = delete;
    ScopedRoutePolicy& operator=(const ScopedRoutePolicy&) = delete;

private:
    RoutePolicy previous_;
};

// The families a pin's band met since set_route_pins, as bit masks over the enum's values
// (bit 1 << static_cast<int>(family)): `seen` whether a call of the band was resolved, `took`
// whether the pinned family took one, `could` the families that could compute some call.
struct PinBand {
    bool seen           = false;
    bool took           = false;
    std::uint32_t could = 0;
};

struct RoutePinLedger {
    PinBand prefill;
    PinBand decode;
    // MoE layers whose family chose between its fused kernels and the generic MoE Op, and how
    // many of them could take the fused kernels.
    std::uint32_t moe_choices     = 0;
    std::uint32_t moe_fused_ready = 0;
};

[[nodiscard]] constexpr std::uint32_t family_bit(PrefillRoute f) noexcept {
    return 1U << static_cast<unsigned>(f);
}

[[nodiscard]] constexpr std::uint32_t family_bit(DecodeRoute f) noexcept {
    return 1U << static_cast<unsigned>(f);
}

// One call of a pinned band: whether the pinned family took it, and the families that could.
void note_prefill_pin(bool took, std::uint32_t could) noexcept;
void note_decode_pin(bool took, std::uint32_t could) noexcept;
// One MoE layer's choice under any pin (`fused_ready`: its fused kernels could run it).
void note_moe_choice(bool fused_ready) noexcept;
[[nodiscard]] RoutePinLedger route_pin_ledger() noexcept;

// The MoE path of one layer whose fused kernels can (`fused_ready`) or cannot run it: true for the
// fused kernels. Auto takes them where they can run (the release's choice); Generic never does;
// Fused refuses (std::invalid_argument naming `why_not`, what keeps the fused kernels out, and that
// the generic MoE runs it) a layer they cannot run. Notes the choice in the ledger (`note`; a plan
// without the weights asks the same choice and leaves the start's ledger alone).
[[nodiscard]] bool moe_takes_fused(bool fused_ready, const std::string& why_not, bool note = true);

// For a registered shape's own choice between BF16 activations and its quantized kernel at T
// tokens (NVFP4: A4; FP8: A8, which no pin names: `quantized` empty): the pin's answer, nullopt
// where no pin decides (Auto, a family the shape has no kernel of, a width outside the band).
[[nodiscard]] std::optional<bool>
pinned_shape_quantized(std::int32_t tokens, std::optional<PrefillRoute> quantized) noexcept;
// The ledger entry of such a call: `quantized` whether it ran its quantized kernel.
void note_shape_activations(std::int32_t tokens, std::optional<PrefillRoute> family,
                            bool quantized) noexcept;

// "a16, w4a8" for the families of a mask.
[[nodiscard]] std::string prefill_families(std::uint32_t mask);
[[nodiscard]] std::string decode_families(std::uint32_t mask);

// After the startup resolved its routes (the kernel warm-up's prefill widths and decode graphs,
// the served Program's graphs): throws std::invalid_argument when a pin's band had calls and the
// pin took none of them, naming the families that could compute them, or when --moe-path was given
// and no MoE layer chose a path. Returns one report line per pin given (what took it; a band no
// startup call reached says so).
[[nodiscard]] std::vector<std::string> check_route_pin_coverage(const RoutePins& pins);

} // namespace ninferno::ops
