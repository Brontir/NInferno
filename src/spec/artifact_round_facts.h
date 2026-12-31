#pragma once

// The round facts of a converted artifact (round_cost.h RoundFacts), read off its directory: what a
// speculation round's passes read, from the matrices the model computes (artifact::Use: a
// parameter's binding times an input), as the converter stored them. The registry's pairs carry
// the same facts from the source files' tensor tables (tools/spec/round_facts.py); this reads the
// artifact that runs, so a model the lab never measured is priced on its own weights (#1315).
//
//   target   every matrix whose input is the target component's: its layers and output head, its
//            routed experts apart (a parameter under ".../experts/<i>/"; the expert count and the
//            experts a token routes to from the component's config). The token embedding is read
//            by row, not computed, and has no use.
//   mtp      the MTP component's matrices per draft over one row, and the target's output head per
//            draft apart (spec/round_cost.h DraftFacts).
//   dflash   a DFlash (or DFlash2) component's matrices once a round, over the anchor and the
//   dflash2  drafts (the dense family's over its whole block, DraftFacts::rows), and the target's
//            output head once a round over the drafted rows.
//
// A matrix read by two uses (a DFlash layer's key over the block and over the context) counts
// once: the physical slices (object, element range) are summed, each at its tensor's bytes a
// value. A proposal head ("proposal/...") is no pass's: the round's head reads its rows' share of
// the output head (ProposalRows). Linears list the output head only, the one the price reads
// (round_cost.cpp head_over_rows: its rows and whether it is a GGUF block format).
//
// Drafter artifacts of their own (`separate`, attached beside the target), by their component's
// model_type: "dflash" (gpt-oss's, Muse's: its matrices once a round over its block, the target's
// head apart), "gemma4_assistant" (its layers and the shortlist head it stores, per draft: mode
// "mtp"), "nemotron_h_mtp" (its layers and experts per draft, the target's head per draft when it
// stores none: mode "mtp").

#include "artifact/schema.h"
#include "spec/round_cost.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninferno::spec {

// The registry's word for a stored format ("ggml_q4_k" as artifact::format_name spells it:
// "gguf:Q4_K"; any other its own name), which format_of_facts reads back.
[[nodiscard]] std::string facts_format(const std::string& stored);

// The model_type of the directory's target component ("": none).
[[nodiscard]] std::string target_model_type(const artifact::Directory& directory);

// nullopt when the directory has no target component with a matrix, or no drafter component.
[[nodiscard]] std::optional<RoundFacts>
artifact_round_facts(const artifact::Directory& directory,
                     std::span<const artifact::Directory* const> separate = {});

// The same read off the files: the artifact at `artifact` with the drafter artifacts at `separate`
// (one that does not read leaves its own kind unpriced, not the others). Throws where the artifact
// itself does not read.
[[nodiscard]] std::optional<RoundFacts>
artifact_round_facts(const std::filesystem::path& artifact,
                     const std::vector<std::filesystem::path>& separate);

} // namespace ninferno::spec
