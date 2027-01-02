#pragma once

// One speculative-decoding configuration, as the tuner measures it and a profile records it:
//
//   plain            no speculation
//   mtp:K            an autoregressive drafter (Qwen's built-in MTP head, Gemma 4's assistant),
//                    K drafts per round
//   dflash:K         a block drafter (DFlash), the first K drafts of its block verified
//   dflash2:K        DFlash2 (Qwen companion)
//   ngram:K          prompt lookup: drafts copied from an earlier occurrence of the context's
//                    suffix, at most K per round (no drafter model)
//
// A label optionally ends in "+head" (Qwen's optimized proposal head, --lm-head-draft).

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace ninferno::spec {

enum class Mode : std::uint8_t { None, Mtp, DFlash, DFlash2, Ngram };

// A set of modes, None (plain decode) among them.
class ModeSet {
public:
    [[nodiscard]] constexpr bool has(Mode mode) const noexcept { return (bits_ & bit(mode)) != 0; }

    constexpr void add(Mode mode) noexcept { bits_ |= bit(mode); }

    // Plain decode and every drafter.
    [[nodiscard]] static constexpr ModeSet every() noexcept {
        ModeSet out;
        for (const Mode mode : {Mode::None, Mode::Mtp, Mode::DFlash, Mode::DFlash2}) {
            out.add(mode);
        }
        return out;
    }

    friend bool operator==(const ModeSet&, const ModeSet&) = default;

private:
    [[nodiscard]] static constexpr std::uint32_t bit(Mode mode) noexcept {
        return 1U << static_cast<unsigned>(mode);
    }

    std::uint32_t bits_ = 0;
};

// A speculation configuration: a drafter's mode and its fixed draft depth k (with the proposal
// head or not). There is no adaptive depth: one that moves round by round with the drafts
// accepted (the removed "mtp:K:K0") gained only on synthetic text, never on real requests, so
// parse() refuses that form (AGENTS.md, Architecture invariants).
struct SpecConfig {
    Mode mode          = Mode::None;
    std::int32_t k     = 0;
    bool proposal_head = false;

    [[nodiscard]] constexpr bool enabled() const noexcept { return mode != Mode::None; }
    [[nodiscard]] std::string label() const;
    // Throws std::invalid_argument naming the text when it is not a label above.
    [[nodiscard]] static SpecConfig parse(std::string_view label);

    friend bool operator==(const SpecConfig&, const SpecConfig&) = default;
};

[[nodiscard]] const char* mode_name(Mode mode) noexcept;

// Whether a round of `mode` can verify side drafts: its drafter weighs several tokens for each
// place (the best tokens of an MTP step or of a DFlash column, DFlash2's candidates).
[[nodiscard]] constexpr bool drafts_beside_chains(Mode mode) noexcept {
    return mode == Mode::Mtp || mode == Mode::DFlash || mode == Mode::DFlash2;
}

} // namespace ninferno::spec
