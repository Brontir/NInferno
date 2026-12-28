#pragma once

// The families' workspace queries for the plan without the weights (#302): each sizes the arena
// with the same functions a start sizes it with, over the model's facts in place of the bound
// weights. The engine library links the Ops these read; the plan's own library does not, so a
// program that plans registers them once (ninferno-serve, ninferno).

#include <filesystem>

namespace ninferno::runtime {

void register_plan_workspace_queries();

// Builds the tokenizer that a start of `artifact` loads and keeps it for that load, which waits for
// one still being built: a third of a second a start can spend beside its choice. Throws what the
// load would.
void build_start_tokenizer(const std::filesystem::path& artifact);

} // namespace ninferno::runtime
