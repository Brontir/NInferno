#pragma once

#include "ops/generic/route_authorities.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::ops::detail::generic {

// The Engine installs the lab's immutable table under its process options lease, before warmup.
// Routes and the decision source always refer to the same bytes. No file I/O on the decision path.
void load_shortlist(const std::filesystem::path& dir);
void clear_shortlist() noexcept;
[[nodiscard]] std::string shortlist_source();
[[nodiscard]] std::optional<Route> shortlist_route(const Ask& ask, const Problem& problem,
                                                   const Weight& weight);

// Stable schedule order for a supported lab call. Each route is launch-admitted for the
// described call and can be installed from a local measurement, even when R cannot score it.
[[nodiscard]] std::vector<Route> shortlist_candidates(const Ask& ask, const Problem& problem,
                                                      const Weight& weight,
                                                      const DeviceClass& device,
                                                      std::optional<std::size_t> workspace_free);

} // namespace ninferno::ops::detail::generic
