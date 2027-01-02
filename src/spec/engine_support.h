#pragma once

// What the serving Engine (ninferno::Engine: ninferno-serve, the ninferno CLI) runs of a model
// type's speculation. A profile is tuned where the most configurations run (ninferno-gemma4's
// Session also runs DFlash for Gemma 4); a server can run only what its Engine family implements,
// so spec-tune also records the best of those (Profile::served) and the server's menu takes its
// choices from there. The Engine families check their own limits against this table
// (static_assert beside their constants), so it cannot drift from them.

#include "spec/config.h"

#include <cstdint>
#include <string_view>

namespace ninferno::spec {

struct EngineSupport {
    std::int32_t mtp_depth    = 0; // deepest MTP window (0: no MTP)
    std::int32_t dflash_depth = 0; // deepest DFlash / DFlash2 window (0: none)
    bool dflash2              = false;
    bool proposal_head        = false; // the optimized proposal head (+head)
    // A DFlash round drafts its drafter's whole block (DFlashDraftWidth::Block) as well as the
    // anchor and its K drafts only; without it, only the latter.
    bool dflash_block_width = false;
    // A round behind MTP or DFlash2 gives its verify columns to the likeliest places of its draft
    // tree, side drafts among them (choose_draft_columns; not under --activations exact).
    bool draft_columns = false;
    // The chains of an MTP round stop themselves where its launch has one row
    // (SpeculativeOptions::sure_chains).
    bool stops_chains = false;
    // How many rows of a BF16 output head stay behind its bound where its chats are sampled as the
    // model asks (head_kept_share): counted on a server, 0.03 for Gemma 4, whose chats draw from
    // the best 64 of logits that lie close together, a thousandth for Qwen 3.5 and gpt-oss
    // (DECISIONS 511), which no price shows. Not counted for the other families: taken as nought.
    double head_keeps = 0;

    // Prompt lookup runs in no Engine family.
    [[nodiscard]] constexpr bool runs(const SpecConfig& c) const noexcept {
        if (!c.enabled()) { return true; }
        if (c.k < 1 || (c.proposal_head && !proposal_head)) { return false; }
        switch (c.mode) {
        case Mode::Mtp:
            return c.k <= mtp_depth;
        case Mode::DFlash:
            return c.k <= dflash_depth;
        case Mode::DFlash2:
            return dflash2 && c.k <= dflash_depth;
        default:
            return false;
        }
    }
    [[nodiscard]] constexpr bool any() const noexcept { return mtp_depth > 0 || dflash_depth > 0; }
};

// The widest DFlash block the serving Program's round holds (its anchor and the drafts behind it);
// a round verifies at most one block's drafts.
inline constexpr std::int32_t kDFlashBlockColumns = 16;

// By the model_type an artifact's text component declares (runtime/engine/family_registry.cpp).
[[nodiscard]] constexpr EngineSupport engine_support(std::string_view model_type) noexcept {
    if (model_type == "qwen3_5_text" || model_type == "qwen3_5_moe_text") {
        return {.mtp_depth     = 5,
                .dflash_depth  = 15,
                .dflash2       = true,
                .proposal_head = true,
                .draft_columns = true,
                .stops_chains  = true};
    }
    if (model_type == "gemma4_text") {
        return {.mtp_depth = 15, .draft_columns = true, .stops_chains = true, .head_keeps = 0.03};
    }
    // Qwen4 runs in the Qwen 3.5 family's Program (its MTP block, a DFlash2 drafter reading the
    // row the layer after a tapped one reads); its MTP layer drafts through the ranked proposal
    // head a conversion builds (#1364, TextContext::proposal_argmax's Qwen4 branch).
    if (model_type == "qwen4_moe_text") {
        return {.mtp_depth     = 5,
                .dflash_depth  = 15,
                .dflash2       = true,
                .proposal_head = true,
                .stops_chains  = true};
    }
    // Mistral 5 (nemochonk) runs in the Nemotron-H Program with its MTP head in the artifact.
    if (model_type == "nemotron_h" || model_type == "nemochonk") { return {.mtp_depth = 7}; }
    // A dense or MoE decoder (gpt-oss) runs a DFlash drafter paired at load: at most a block's
    // drafts (the drafter's own block may be narrower, gpt-oss's holds 8; the Engine refuses a
    // deeper window). Both run DenseExecution's round, block width included, and a DFlash2 drafter
    // too (its convolutions and candidate selector: Muse Glimmer 1.5's, #1617), whose rounds choose
    // their columns.
    if (model_type == "dense_decoder" || model_type == "moe_decoder") {
        return {.dflash_depth       = kDFlashBlockColumns - 1,
                .dflash2            = true,
                .dflash_block_width = true,
                .draft_columns      = true};
    }
    // Inkling 2 runs its DFlash2 drafter in the same rounds (models/speculation/block_rounds.h).
    if (model_type == "inkling2_text") {
        return {
            .dflash_depth = kDFlashBlockColumns - 1, .dflash2 = true, .dflash_block_width = true};
    }
    return {};
}

// A registry engine family (spec/registry.h ModelEntry::engine) as the serving Engine runs it: its
// model types' support (the dense family's MoE decoder runs as its dense one).
[[nodiscard]] constexpr EngineSupport engine_family_support(std::string_view engine) noexcept {
    if (engine == "qwen3_5") { return engine_support("qwen3_5_text"); }
    if (engine == "qwen4") { return engine_support("qwen4_moe_text"); }
    if (engine == "gemma4") { return engine_support("gemma4_text"); }
    if (engine == "nemotron_h") { return engine_support("nemotron_h"); }
    if (engine == "dense") { return engine_support("dense_decoder"); }
    if (engine == "inkling2") { return engine_support("inkling2_text"); }
    return {};
}

// The registry engine family a model type serves in (engine_family_support's inverse; "" for a
// type no Engine family speculates in). The plan (product/plan/plan_speculation.cpp) names a
// model's family by this, the start by the artifact's architecture (spec::engine_for_architecture):
// the two agree for every type here; a family added there needs its model type here too.
[[nodiscard]] constexpr std::string_view engine_family_of(std::string_view model_type) noexcept {
    if (model_type == "qwen3_5_text" || model_type == "qwen3_5_moe_text") { return "qwen3_5"; }
    if (model_type == "qwen4_moe_text") { return "qwen4"; }
    if (model_type == "gemma4_text") { return "gemma4"; }
    if (model_type == "nemotron_h" || model_type == "nemochonk") { return "nemotron_h"; }
    if (model_type == "dense_decoder" || model_type == "moe_decoder") { return "dense"; }
    if (model_type == "inkling2_text") { return "inkling2"; }
    return {};
}

static_assert(
    [] {
        for (const std::string_view type :
             {"qwen3_5_text", "qwen3_5_moe_text", "qwen4_moe_text", "gemma4_text", "nemotron_h",
              "nemochonk", "dense_decoder", "moe_decoder", "inkling2_text"}) {
            const EngineSupport own    = engine_support(type);
            const EngineSupport family = engine_family_support(engine_family_of(type));
            if (own.mtp_depth != family.mtp_depth || own.dflash_depth != family.dflash_depth ||
                own.dflash2 != family.dflash2 || own.proposal_head != family.proposal_head ||
                own.dflash_block_width != family.dflash_block_width ||
                own.draft_columns != family.draft_columns ||
                own.stops_chains != family.stops_chains) {
                return false;
            }
        }
        return true;
    }(),
    "engine_family_of is engine_family_support's inverse for every model type an Engine runs");

// Whether an engine family serves a drafter of `kind` (the registry's kinds): a family's own
// format (Qwen's and NemoChonk's MTP layers inside the checkpoint, Gemma 4's assistant, NemotronH's
// published MTP block) on that family, a DFlash
// drafter (it reads any target's tapped layers) on any, and either only where the family's Engine
// runs its mode. The one answer to what a drafter serves with: the drafter plan fetches by it, the
// registry's entries and profiles are held to it, and the Engine families check this table
// against their own limits (static_assert beside their constants).
[[nodiscard]] constexpr bool engine_runs_kind(std::string_view engine,
                                              std::string_view kind) noexcept {
    const EngineSupport s = engine_family_support(engine);
    if (kind == "mtp") {
        return (engine == "qwen3_5" || engine == "qwen4" || engine == "nemotron_h") &&
               s.mtp_depth > 0;
    }
    if (kind == "gemma4_assistant") { return engine == "gemma4" && s.mtp_depth > 0; }
    if (kind == "nemotron_h_mtp") { return engine == "nemotron_h" && s.mtp_depth > 0; }
    if (kind == "dflash") { return s.dflash_depth > 0; }
    if (kind == "dflash2") { return s.dflash2 && s.dflash_depth > 0; }
    return false;
}

} // namespace ninferno::spec
