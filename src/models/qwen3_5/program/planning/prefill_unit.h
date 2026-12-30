#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace ninferno::models::qwen3_5::runtime_support {

// The end a staged prefill unit sizes its calls toward: the next capture frontier inside the
// prompt, else the prompt end. A unit stops on that frontier (its offer is taken between units),
// and the admission plan projects ceil(segment / chunk) service units for every segment between
// frontiers. Calls sized toward the prompt end instead stop a few tokens short of the frontier
// when the family shortens a call before a narrow remainder, and the request runs one unit more
// than its plan: the Engine then fails it and every request in its batch.
[[nodiscard]] constexpr std::uint32_t
staged_prefill_unit_end(std::uint32_t cursor, std::uint32_t prompt_tokens,
                        std::optional<std::uint32_t> capture_frontier) noexcept {
    return capture_frontier && *capture_frontier > cursor && *capture_frontier < prompt_tokens
               ? *capture_frontier
               : prompt_tokens;
}

// What one prefill call may leave of a prompt past the first capture frontier it runs over: so many
// captures, and so many columns up to its end. Gemma 4's rings hold that many rows past any
// frontier, for one lane at a time (StateImageDevicePool::widen_rings), and the Program keeps a
// state for each stop (PrefillAheadLayout).
inline constexpr std::uint32_t kPassedCaptures = 2;
inline constexpr std::uint32_t kPassedColumns  = 255;

// One prefill call of a model whose calls run over the prompt's execution frontiers
// (ModelTraits::joined_prefill): what it is sized toward, and the first `passed` of the captures
// ahead of it, which it runs over. The sequence stands at each of them in turn for its offer, and
// then takes the rest.
struct JoinedPrefillCall {
    std::uint32_t end    = 0;
    std::uint32_t passed = 0;

    friend constexpr bool operator==(const JoinedPrefillCall&, const JoinedPrefillCall&) = default;
};

// `captures`: the frontiers past `cursor`, ascending, that will be captured. A call ends on a
// capture frontier or at the prompt's end, the farthest one a chunk reaches with no more left
// behind it than the limits above; the tokens between two captures of a turn, and the generation
// prompt behind the last, are few, and a call of their own would read every weight for them. Where
// a chunk reaches none, the call is sized toward the first and passes nothing, so that the calls
// and the steps after them stay within the admission plan's units: one a chunk of every segment
// between two captures.
[[nodiscard]] constexpr JoinedPrefillCall
joined_prefill_call(std::uint32_t chunk, std::uint32_t cursor, std::uint32_t prompt_tokens,
                    std::span<const std::uint32_t> captures) noexcept {
    std::uint32_t inside = 0; // the one at the prompt's end is offered after the first token
    while (inside < captures.size() && captures[inside] < prompt_tokens) { ++inside; }
    for (std::uint32_t passed = inside + 1; passed-- > 0;) {
        const std::uint32_t end = passed == inside ? prompt_tokens : captures[passed];
        if (end - cursor <= chunk && passed <= kPassedCaptures &&
            (passed == 0 || end - captures[0] <= kPassedColumns)) {
            return {.end = end, .passed = passed};
        }
    }
    return {.end = inside == 0 ? prompt_tokens : captures[0]};
}

} // namespace ninferno::models::qwen3_5::runtime_support
