#include "spec/chain_cuts.h"

#include <algorithm>
#include <cstddef>

namespace ninferno::spec {
namespace {

// A token of a request's text as the recorded rounds saw it.
struct Place {
    enum class Draft : std::uint8_t { None, Held, Broke } draft = Draft::None;
    double chance                                               = 1.0;
    // The chances of the drafts that followed one that broke: its chain went on, not knowing.
    std::span<const float> after;
};

std::vector<Place> places_of(std::span<const ChainRound> rounds) {
    std::vector<Place> out;
    for (const ChainRound& round : rounds) {
        const std::span<const float> chances(round.chances);
        const std::size_t held = std::min<std::size_t>(round.accepted, chances.size());
        for (std::size_t i = 0; i < held; ++i) {
            out.push_back({.draft = Place::Draft::Held, .chance = chances[i]});
        }
        if (held < chances.size()) {
            out.push_back({.draft  = Place::Draft::Broke,
                           .chance = chances[held],
                           .after  = chances.subspan(held + 1)});
        } else {
            out.push_back({});
        }
    }
    return out;
}

} // namespace

std::vector<ChainCut> chain_cuts(std::span<const ChainRound> rounds, std::int32_t most) {
    const std::vector<Place> places = places_of(rounds);
    const auto deepest = static_cast<std::size_t>(std::clamp(most, 1, kMostStoppedDrafts));
    std::vector<ChainCut> out;
    if (places.empty()) { return out; }
    for (const double floor : kChainFloors) {
        ChainCut cut{.floor = floor};
        for (std::size_t from = 0; from < places.size();) {
            double chance      = 1.0;
            std::size_t drafts = 0, held = 0;
            while (drafts < deepest && from + drafts < places.size()) {
                const Place& place = places[from + drafts];
                if (place.draft == Place::Draft::None) { break; }
                ++drafts;
                chance *= place.chance;
                if (place.draft == Place::Draft::Broke) {
                    for (const float next : place.after) {
                        if (drafts >= deepest || chance < floor) { break; }
                        ++drafts;
                        chance *= next;
                    }
                    break;
                }
                ++held;
                if (chance < floor) { break; }
            }
            // A chain has a draft at least: one was made at a place that recorded none, too.
            ++cut.rounds[std::max<std::size_t>(drafts, 1) - 1];
            cut.accepted += static_cast<std::int64_t>(held);
            from += held + 1;
        }
        out.push_back(cut);
    }
    return out;
}

void add_cuts(std::vector<ChainCut>& cuts, const std::vector<ChainCut>& more) {
    if (cuts.empty()) {
        cuts = more;
        return;
    }
    for (const ChainCut& add : more) {
        const auto same = std::find_if(cuts.begin(), cuts.end(),
                                       [&](const ChainCut& c) { return c.floor == add.floor; });
        if (same == cuts.end()) { continue; }
        for (std::size_t i = 0; i < add.rounds.size(); ++i) { same->rounds[i] += add.rounds[i]; }
        same->accepted += add.accepted;
    }
}

std::optional<ChainsAt> chains_at(const std::vector<ChainCut>& cuts, double floor) {
    const auto of = [](const ChainCut& cut) -> std::optional<ChainsAt> {
        std::int64_t rounds = 0;
        for (const std::int64_t n : cut.rounds) { rounds += n; }
        if (rounds <= 0) { return std::nullopt; }
        ChainsAt at{.tokens = 1.0 + double(cut.accepted) / double(rounds)};
        for (std::size_t i = 0; i < at.share.size(); ++i) {
            at.share[i] = double(cut.rounds[i]) / double(rounds);
        }
        return at;
    };
    if (cuts.empty()) { return std::nullopt; }
    const auto above =
        std::find_if(cuts.begin(), cuts.end(), [&](const ChainCut& c) { return c.floor >= floor; });
    if (above == cuts.end()) { return of(cuts.back()); }
    const auto high = of(*above);
    if (above == cuts.begin() || !high) { return high; }
    const ChainCut& below = *(above - 1);
    auto at               = of(below);
    if (!at) { return std::nullopt; }
    const double part = (floor - below.floor) / (above->floor - below.floor);
    at->tokens += part * (high->tokens - at->tokens);
    for (std::size_t i = 0; i < at->share.size(); ++i) {
        at->share[i] += part * (high->share[i] - at->share[i]);
    }
    return at;
}

} // namespace ninferno::spec
