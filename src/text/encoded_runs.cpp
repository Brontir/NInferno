#include "text/encoded_runs.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <utility>

namespace ninferno::text {

std::size_t EncodedRuns::Entry::bytes() const noexcept {
    return sizeof(Entry) + sizeof(EncodedRun) + text.size() + cuts.size() * sizeof(cuts[0]) +
           run->ids.size() * sizeof(run->ids[0]) + run->cuts.size() * sizeof(run->cuts[0]);
}

std::shared_ptr<const EncodedRun> EncodedRuns::find(std::string_view text, unsigned how,
                                                    std::span<const std::size_t> cuts) {
    if (text.size() < kShortest) { return nullptr; }
    const std::size_t hash = std::hash<std::string_view>{}(text);
    const std::lock_guard lock(mutex_);
    const auto [first, last] = by_hash_.equal_range(hash);
    for (auto at = first; at != last; ++at) {
        const auto entry = at->second;
        if (entry->how == how && std::ranges::equal(entry->cuts, cuts) && entry->text == text) {
            entries_.splice(entries_.begin(), entries_, entry);
            return entry->run;
        }
    }
    return nullptr;
}

void EncodedRuns::keep(std::string_view text, unsigned how, std::span<const std::size_t> cuts,
                       std::shared_ptr<const EncodedRun> run) {
    if (text.size() < kShortest) { return; }
    std::list<Entry> added;
    added.push_back(Entry{.hash = std::hash<std::string_view>{}(text),
                          .text = std::string(text),
                          .how  = how,
                          .cuts = {cuts.begin(), cuts.end()},
                          .run  = std::move(run)});
    const std::size_t bytes = added.front().bytes();
    if (bytes > max_bytes_) { return; }
    std::list<Entry> dropped; // freed after the lock
    const std::lock_guard lock(mutex_);
    while (bytes_ + bytes > max_bytes_) {
        const auto oldest        = std::prev(entries_.end());
        const auto [first, last] = by_hash_.equal_range(oldest->hash);
        by_hash_.erase(
            std::find_if(first, last, [&](const auto& found) { return found.second == oldest; }));
        bytes_ -= oldest->bytes();
        dropped.splice(dropped.begin(), entries_, oldest);
    }
    by_hash_.emplace(added.front().hash, added.begin());
    entries_.splice(entries_.begin(), added);
    bytes_ += bytes;
}

std::size_t EncodedRuns::bytes() const {
    const std::lock_guard lock(mutex_);
    return bytes_;
}

} // namespace ninferno::text
