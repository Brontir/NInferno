#pragma once

#include "ops/generic/route_authorities.h"

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace ninferno::ops::detail::generic {

// The Engine installs the lab's immutable table under its process options lease, before warmup.
// Pass the bound physical device when installing for an Engine. Lab callers may load without
// a device and rely on the per-call admission checks. No file I/O on the decision path.
//
// A ninferno-shortlist/2 table also names the dense kernel build that timed it
// (relative_kernel_digest) and may name the model it was prepared for. A table of another
// build is refused here. A ninferno-shortlist/1 table states neither and is bound to its
// board alone.
void load_shortlist(const std::filesystem::path& dir, const DeviceClass* device = nullptr);
// The source identity (artifact/source_identity.h) of the only model the installed table may
// serve. Empty when no table is installed or the table names no model.
[[nodiscard]] std::string shortlist_model();
// What the installed table is bound to, for the startup line.
[[nodiscard]] std::string shortlist_binding();
// Check the already installed bytes when another Engine shares the process options.
void validate_shortlist_device(const DeviceClass& device);
void clear_shortlist() noexcept;
[[nodiscard]] std::string shortlist_source();
[[nodiscard]] std::optional<Route> shortlist_route(const Ask& ask, const Problem& problem,
                                                   const Weight& weight);

// One Engine startup on the calling thread. Count distinct table keys actually launched
// or captured, ignoring inventory queries, Evidence fallbacks and graph replay counts.
class ShortlistCoverage {
public:
    ShortlistCoverage();
    ~ShortlistCoverage();
    ShortlistCoverage(const ShortlistCoverage&)            = delete;
    ShortlistCoverage& operator=(const ShortlistCoverage&) = delete;

    [[nodiscard]] std::size_t applied() const { return applied_.size(); }

    [[nodiscard]] std::size_t total() const { return total_; }

    static void record(const Problem& problem, int tokens, const RouteAnswer& answer,
                       Route executed);

private:
    ShortlistCoverage* previous_;
    std::size_t total_ = 0;
    std::set<std::tuple<QType, LinearPolicy, Epilogue, int, int, int>> applied_;
};

// Stable schedule order for a supported lab call. Each route is launch-admitted for the
// described call and can be installed from a local measurement, even when R cannot score it.
[[nodiscard]] std::vector<Route> shortlist_candidates(const Ask& ask, const Problem& problem,
                                                      const Weight& weight,
                                                      const DeviceClass& device,
                                                      std::optional<std::size_t> workspace_free);

} // namespace ninferno::ops::detail::generic
