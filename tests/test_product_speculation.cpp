// The drafter a product finds for an explicit --spec without --drafter: the separate drafter
// artifact named in <artifact>.speculation.json whose kind drafts through that backend
// (product::model_drafter). No GPU; only the manifest is read. Also where load bounds move when
// their own graphs do not fit (product::snap_load_to_captured), and the pool rule's price of the
// MTP head over the benchmark's wave (product::pool_rule, #777) with its properties.

#include "models/qwen3_5/program/planning/copy_proposal.h"
#include "models/qwen3_5/program/planning/side_drafts.h"
#include "models/qwen3_5/program/planning/speculation_load.h"
#include "product/choice/choice.h"
#include "product/choice/choice_constants.h"
#include "product/speculation/speculation.h"
#include "artifact/fixture.h"
#include "spec/fingerprint.h"
#include "spec/manifest.h"
#include "spec/pairs.h"
#include "spec/profile.h"
#include "spec/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// A manifest beside `artifact` with one attached separate drafter of `kind` at `drafter`.
void write_manifest(const std::filesystem::path& artifact, const std::string& kind,
                    const std::string& drafter, const std::string& status = "attached") {
    const nlohmann::json doc = {
        {"schema", 1},
        {"target", {{"artifact_id", "0"}, {"engine", "nemotron_h"}}},
        {"source", "none"},
        {"drafters",
         nlohmann::json::array({{{"name", "mtp"},
                                 {"kind", kind},
                                 {"artifact", drafter},
                                 {"status", status}}})},
        {"profiles", nlohmann::json::array()}};
    std::ofstream(ninferno::spec::manifest_path(artifact)) << doc.dump(1) << '\n';
}

} // namespace

int main() {
    using ninferno::SpeculativeBackend;
    using ninferno::product::model_drafter;
    int failures   = 0;
    const auto dir =
        std::filesystem::temp_directory_path() /
        ("ninferno-product-speculation-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto target = dir / "target.ninferno";
    const auto mtp    = [&] { return model_drafter(target, SpeculativeBackend::Mtp); };
    const auto dflash = [&] { return model_drafter(target, SpeculativeBackend::DFlash); };

    failures += check(mtp().empty(), "no manifest: no drafter");
    // The head a backend drafts with (model_draft_head): each takes the artifact's head when it
    // serves that drafter; an asked-for head stays.
    {
        using ninferno::ProposalHead;
        using ninferno::product::model_draft_head;
        failures += check(model_draft_head(true, SpeculativeBackend::DFlash, ProposalHead::Full) ==
                              ProposalHead::Optimized,
                          "DFlash drafts with a head that serves it");
        failures += check(model_draft_head(false, SpeculativeBackend::DFlash, ProposalHead::Full) ==
                              ProposalHead::Full,
                          "DFlash keeps the full head without one");
        failures += check(model_draft_head(true, SpeculativeBackend::Mtp, ProposalHead::Full) ==
                              ProposalHead::Optimized,
                          "MTP drafts with a head that serves it");
        failures += check(model_draft_head(false, SpeculativeBackend::Mtp, ProposalHead::Full) ==
                              ProposalHead::Full,
                          "MTP keeps the full head without one");
        failures += check(model_draft_head(true, SpeculativeBackend::DFlash2, ProposalHead::Full) ==
                                  ProposalHead::Optimized &&
                              model_draft_head(false, SpeculativeBackend::DFlash2,
                                               ProposalHead::Full) == ProposalHead::Full,
                          "DFlash2 drafts with a head that serves it, else with the full one");
        failures += check(model_draft_head(true, SpeculativeBackend::None, ProposalHead::Full) ==
                              ProposalHead::Full,
                          "plain decode has no draft head");
        failures += check(model_draft_head(false, SpeculativeBackend::Mtp, ProposalHead::Optimized) ==
                              ProposalHead::Optimized,
                          "an asked-for head stays");
        failures += check(model_draft_head(target, SpeculativeBackend::DFlash,
                                           std::filesystem::path("drafter.ninferno"),
                                           ProposalHead::Full) == ProposalHead::Full,
                          "a separate DFlash drafter keeps the full head");
    }
    // A "+head" choice of a drafter binds the head only through that drafter's Use (Codex on
    // #170: DFlash + DFlash2 with a DFlash-only head chose dflash2:7+head).
    {
        using ninferno::product::proposal_head_drafters;
        namespace art = ninferno::artifact;
        art::Directory dir;
        dir.components["text"].proposal = art::Proposal{.indexed = true, .rows = 147456};
        dir.components["dflash"];
        dir.components["dflash2"];
        dir.components["mtp"];
        const auto use = [&](const std::string& input) {
            art::Use u;
            u.parameter = "proposal/head";
            u.input     = input;
            dir.uses.emplace(std::pair{u.parameter, u.input}, u);
        };
        use("dflash/final_hidden");
        failures += check(proposal_head_drafters(dir) == std::set<std::string>{"dflash"},
                          "a DFlash-only head serves DFlash alone");
        use("mtp/final_hidden");
        failures += check(proposal_head_drafters(dir) == std::set<std::string>{"dflash", "mtp"},
                          "a head serves the drafters it has a Use of");
        dir.components["text"].proposal.reset();
        failures += check(proposal_head_drafters(dir).empty(), "no proposal: no head");
    }
    // One mode of a published profile (no measurements): its fit fallback of that mode becomes its
    // choice, and the load table measured with the default's drafter gives way to one request at a
    // time (Codex on #117).
    {
        ninferno::product::SpeculationSubject subject;
        subject.support = ninferno::spec::engine_support("qwen3_5_text");
        ninferno::spec::ResolvedSpeculation resolved;
        resolved.source                       = "test";
        resolved.profile.overall.config       = ninferno::spec::SpecConfig::parse("dflash2:7");
        resolved.profile.thinking             = resolved.profile.overall;
        resolved.profile.non_thinking         = resolved.profile.overall;
        ninferno::spec::Choice fallback;
        fallback.config                       = ninferno::spec::SpecConfig::parse("mtp:3");
        resolved.profile.fit_fallback         = fallback;
        resolved.profile.load                 = {ninferno::spec::LoadBound{.lanes = 4, .depth = 3}};
        subject.resolved                      = resolved;
        const auto mtp = ninferno::product::subject_of_mode(subject, ninferno::spec::Mode::Mtp);
        failures += check(mtp.resolved->profile.overall.config.label() == "mtp:3" &&
                              !mtp.resolved->profile.fit_fallback &&
                              mtp.resolved->profile.load.size() == 1 &&
                              mtp.resolved->profile.load[0].lanes == 2 &&
                              mtp.resolved->profile.load[0].depth == 0,
                          "a published profile's MTP fit fallback as its MTP choice, one request at a time");
        const auto same = ninferno::product::subject_of_mode(subject, ninferno::spec::Mode::DFlash2);
        failures += check(same.resolved->profile.overall.config.label() == "dflash2:7" &&
                              same.resolved->profile.load.size() == 1 &&
                              same.resolved->profile.load[0].lanes == 4,
                          "its own mode: kept as it is");
    }
    // A load table derived from the facts (Profile::load_basis "facts") is derived again for the
    // choices one mode's reselection makes: the old table bounded the choices before it.
    {
        namespace sp = ninferno::spec;
        // Seconds per 100 tokens of each configuration on math, code, prose and thinking (plain
        // decode 1 s on each).
        const auto measured =
            [](std::initializer_list<std::pair<const char*, std::vector<double>>> rows) {
                std::vector<sp::Measurement> out;
                for (const char* family : {"math", "code", "prose", "thinking"}) {
                    out.push_back({.family = family, .tokens = 100, .seconds = 1.0});
                }
                for (const auto& [label, seconds] : rows) {
                    std::size_t i = 0;
                    for (const char* family : {"math", "code", "prose", "thinking"}) {
                        out.push_back({.config  = sp::SpecConfig::parse(label),
                                       .family  = family,
                                       .tokens  = 100,
                                       .seconds = seconds[i++]});
                    }
                }
                return out;
            };
        const auto subject_of = [](const sp::Profile& profile, const char* model_type) {
            ninferno::product::SpeculationSubject subject;
            subject.support = sp::engine_support(model_type);
            ninferno::spec::ResolvedSpeculation resolved;
            resolved.source  = "test";
            resolved.profile = profile;
            subject.resolved = resolved;
            return subject;
        };
        // (i) The same mode: overall and non-thinking mtp:3, thinking dflash:7, table 2:7,3:0.
        // MTP alone reselects the thinking choice as mtp:2, which loses at two streams
        // (1.667 x 0.4); every MTP choice gains at depth 1 (x 0.9), so the table is 2:1,3:0.
        {
            sp::Profile p;
            p.measurements = measured({{"mtp:3", {0.4, 0.4, 0.4, 0.9}},
                                       {"mtp:2", {0.5, 0.5, 0.5, 0.6}},
                                       {"mtp:1", {0.7, 0.7, 0.7, 0.7}},
                                       {"dflash:7", {0.95, 0.95, 0.95, 0.3}}});
            sp::select(p, {.served = sp::engine_support("qwen3_5_text")});
            p.joint_scale = {{"mtp:1", {{2, 0.9}}},
                             {"mtp:2", {{2, 0.4}}},
                             {"mtp:3", {{2, 0.6}}},
                             {"dflash:7", {{2, 0.8}}}};
            p.load        = sp::facts_load(p);
            p.load_basis  = "facts";
            failures += check(p.overall.config.label() == "mtp:3" &&
                                  p.thinking.config.label() == "dflash:7" &&
                                  sp::load_label(p.load) == "2:7,3:0",
                              "the profile: mtp:3 by default, dflash:7 thinking, table " +
                                  sp::load_label(p.load));
            const auto mtp =
                ninferno::product::subject_of_mode(subject_of(p, "qwen3_5_text"), sp::Mode::Mtp);
            const sp::Profile& q = mtp.resolved->profile;
            failures += check(q.thinking.config.label() == "mtp:2" &&
                                  sp::load_label(q.load) == "2:1,3:0" && q.load_basis == "facts",
                              "MTP alone: thinking " + q.thinking.config.label() +
                                  ", the table derived again: " + sp::load_label(q.load));
        }
        // (i') The depth the loads of a start for eight chose (depths_over_loads) is chosen so
        // again: mtp:2 leads mtp:3 by a hair at one request and loses a seventh at eight.
        for (const std::uint32_t streams : {1U, 8U}) {
            sp::Profile p;
            p.measurements = measured({{"mtp:2", {0.4, 0.4, 0.4, 0.4}},
                                       {"mtp:3", {0.401, 0.401, 0.401, 0.401}},
                                       {"dflash:7", {0.3, 0.3, 0.3, 0.3}}});
            sp::select(p, {.served = sp::engine_support("qwen3_5_text")});
            p.joint_scale   = {{"mtp:2", {{2, 0.9}, {4, 0.7}, {8, 0.6}}},
                               {"mtp:3", {{2, 0.9}, {4, 0.8}, {8, 0.7}}},
                               {"dflash:7", {{2, 0.9}, {4, 0.9}, {8, 0.9}}}};
            p.start_streams = streams;
            (void)sp::depths_over_loads(p, sp::engine_support("qwen3_5_text"));
            p.load       = sp::facts_load(p);
            p.load_basis = "facts";
            const auto mtp =
                ninferno::product::subject_of_mode(subject_of(p, "qwen3_5_text"), sp::Mode::Mtp);
            const std::string label = mtp.resolved->profile.overall.config.label();
            failures += check(label == (streams == 8 ? "mtp:3" : "mtp:2"),
                              "MTP alone in a start for " + std::to_string(streams) + ": " + label);
        }
        // (ii) Another mode than the profile's own choice: Gemma 4's Engine runs MTP only, so a
        // profile choosing dflash:7 serves mtp:3; its table (from the served choice, 2:3,3:0)
        // stays derived when MTP is chosen, not the flat 2:0 of a table measured with another
        // drafter.
        {
            sp::Profile p;
            p.measurements =
                measured({{"mtp:3", {0.4, 0.4, 0.4, 0.5}}, {"dflash:7", {0.2, 0.2, 0.2, 0.2}}});
            sp::select(p, {.served = sp::engine_support("gemma4_text")});
            p.joint_scale = {{"mtp:3", {{2, 0.6}}}, {"dflash:7", {{2, 0.8}}}};
            p.load        = sp::facts_load(p);
            p.load_basis  = "facts";
            failures +=
                check(p.overall.config.label() == "dflash:7" && p.served &&
                          p.served->overall.config.label() == "mtp:3" &&
                          sp::load_label(p.load) == "2:3,3:0",
                      "the profile: dflash:7, served mtp:3, table " + sp::load_label(p.load));
            const auto mtp =
                ninferno::product::subject_of_mode(subject_of(p, "gemma4_text"), sp::Mode::Mtp);
            const sp::Profile& q = mtp.resolved->profile;
            failures += check(q.overall.config.label() == "mtp:3" &&
                                  sp::load_label(q.load) == "2:3,3:0" && q.load_basis == "facts",
                              "MTP chosen: the served choice's derived table stays, " +
                                  sp::load_label(q.load) + " (" + q.load_basis + ")");
        }
    }
    // One table for the Engine's default without a per-request choice (#1350, served_load): a
    // thinking dflash:3 (x2.5 on the thinking section, x1.25 on the answers) beside a non-thinking
    // dflash:1 (x1.538 on the answers). Per request each runs its own depth: facts_load's 2:3. With
    // thinking on and no per-request choice the Engine runs dflash:3 for every request, its answers
    // too: under 3 they gain 1.25 x 0.8 = 1, so the bound is 1. With thinking off it runs dflash:1,
    // judged on the answers alone.
    {
        namespace nsp = ninferno::spec;
        ninferno::product::SpeculationSubject subject;
        subject.support = nsp::engine_support("qwen3_5_text");
        nsp::ResolvedSpeculation resolved;
        resolved.source            = "test";
        nsp::Profile& p            = resolved.profile;
        p.thinking.config          = nsp::SpecConfig::parse("dflash:3");
        p.thinking.drafter         = "dflash";
        p.thinking.tok_s           = 2.5;
        p.thinking.plain_tok_s     = 1.0;
        p.overall                  = p.thinking;
        p.overall.tok_s            = 2.0;
        p.non_thinking.config      = nsp::SpecConfig::parse("dflash:1");
        p.non_thinking.drafter     = "dflash";
        p.non_thinking.tok_s       = 1.0 / 0.65;
        p.non_thinking.plain_tok_s = 1.0;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back({.config  = p.thinking.config,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinking ? 0.4 : 0.8});
            p.measurements.push_back({.config  = p.non_thinking.config,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinking ? 0.6 : 0.65});
        }
        p.joint_scale["dflash:1"]   = {{2, 0.9}};
        p.joint_scale["dflash:3"]   = {{2, 0.8}};
        p.load                      = nsp::facts_load(p);
        p.load_basis                = "facts";
        resolved.drafters["dflash"] = "component:dflash";
        subject.components          = {"text", "dflash"};
        subject.resolved            = resolved;
        const auto label            = [](const ninferno::product::ServedSpeculation& s) {
            std::string out;
            for (const auto& b : s.engine.load) {
                out += (out.empty() ? "" : ",") + std::to_string(b.lanes) + ":" +
                       std::to_string(b.draft_tokens);
            }
            return out;
        };
        failures += check(nsp::load_label(p.load) == "2:3,3:0",
                          "facts_load: each choice its own depth, " + nsp::load_label(p.load));
        const auto each  = ninferno::product::served_speculation(subject, true, true);
        const auto one   = ninferno::product::served_speculation(subject, true, false);
        const auto plain = ninferno::product::served_speculation(subject, false, false);
        failures += check(each && label(*each) == "2:3,3:0" && !each->load_one_configuration,
                          "per request: the profile's table, " + (each ? label(*each) : ""));
        failures += check(one && one->menu.primary.config.label() == "dflash:3" &&
                              label(*one) == "2:1,3:0" && one->load_one_configuration,
                          "one configuration, thinking on: dflash:3 judged on its answers too, " +
                              (one ? label(*one) : ""));
        failures += check(plain && plain->menu.primary.config.label() == "dflash:1" &&
                              label(*plain) == "2:1,3:0" && plain->load_one_configuration,
                          "one configuration, thinking off: dflash:1 on the answers, " +
                              (plain ? label(*plain) : ""));
        // A table not priced from the facts stays as it is.
        auto measured                         = subject;
        measured.resolved->profile.load_basis = "measured";
        const auto kept = ninferno::product::served_speculation(measured, true, false);
        failures += check(kept && label(*kept) == "2:3,3:0" && !kept->load_one_configuration,
                          "a measured table stays, " + (kept ? label(*kept) : ""));
        // The configuration choice's drafter axis reads the same helper.
        const auto shared =
            ninferno::product::served_load(p, nsp::SpecConfig::parse("dflash:3"), false, true);
        failures += check(shared.one_configuration && nsp::load_label(shared.load) == "2:1,3:0",
                          "served_load: " + nsp::load_label(shared.load));
        // A configuration the profile measured on no section keeps the profile's table.
        const auto mtp =
            ninferno::product::served_load(p, nsp::SpecConfig::parse("mtp:3"), false, true);
        failures += check(!mtp.one_configuration && mtp.load == p.load,
                          "a configuration without a measurement keeps the profile's table");
        // A profile whose every choice is one configuration already (subject_of_mode's fit
        // fallback of another drafter, served_fit_fallback's profile) keeps its table on both
        // paths.
        nsp::Profile single = p;
        single.thinking = single.non_thinking = single.overall;
        single.load                           = nsp::facts_load(single);
        const auto kept_single =
            ninferno::product::served_load(single, single.overall.config, false, true);
        failures += check(!kept_single.one_configuration && kept_single.load == single.load,
                          "one configuration as every choice: its own table");
        auto fallback                           = subject;
        nsp::Choice fit                         = p.non_thinking;
        fallback.resolved->profile.fit_fallback = fit;
        const auto via_fit = ninferno::product::served_fit_fallback(fallback, false);
        failures += check(via_fit && !via_fit->load_one_configuration,
                          "the fit fallback's step keeps its table");
    }
    // Every step that serves a profile carries its table's basis (the plan reports it): the
    // profile's choice, its fit fallback and a shallower draft alike.
    {
        ninferno::product::SpeculationSubject subject;
        subject.support = ninferno::spec::engine_support("qwen3_5_text");
        ninferno::spec::ResolvedSpeculation resolved;
        resolved.source                  = "test";
        resolved.profile.overall.config  = ninferno::spec::SpecConfig::parse("mtp:3");
        resolved.profile.overall.drafter = "mtp";
        resolved.profile.thinking        = resolved.profile.overall;
        resolved.profile.non_thinking    = resolved.profile.overall;
        ninferno::spec::Choice fallback  = resolved.profile.overall;
        fallback.config                  = ninferno::spec::SpecConfig::parse("mtp:1");
        resolved.profile.fit_fallback    = fallback;
        resolved.profile.load            = {ninferno::spec::LoadBound{.lanes = 2, .depth = 1}};
        resolved.profile.load_basis      = "facts";
        resolved.drafters["mtp"]         = "component:mtp";
        subject.components               = {"text", "mtp"};
        subject.resolved                 = resolved;
        const auto served = ninferno::product::served_speculation(subject, false, false);
        failures += check(served && served->drafts() && served->load_basis == "facts",
                          "the profile's choice carries its table's basis");
        if (served) {
            using ninferno::product::FallbackStep;
            // The shallower draft steps down from the fit fallback where there is one (mtp:1 has
            // nothing shallower), so it is asked of the profile without it (from mtp:3).
            auto without_fallback = subject;
            without_fallback.resolved->profile.fit_fallback.reset();
            for (const FallbackStep wanted : {FallbackStep::FitFallback, FallbackStep::Shallower}) {
                std::string basis = "unserved";
                const auto taken  = ninferno::product::fit_fallbacks(
                    wanted == FallbackStep::Shallower ? without_fallback : subject, *served, false,
                    [&](const ninferno::product::ServedSpeculation& candidate, FallbackStep at) {
                        if (at != wanted) { return false; }
                        basis = candidate.load_basis;
                        return true;
                    });
                failures += check(taken && basis == "facts" && taken->load_basis == "facts",
                                  std::string(ninferno::product::fallback_step_name(wanted)) +
                                      " carries the profile's table basis: " + basis);
            }
        }
    }
    // A step taken for memory runs under a load table checked for what it runs (#713): a
    // shallower depth, the fit fallback and the model's own MTP head.
    {
        namespace sp = ninferno::spec;
        using ninferno::product::shallower_profile;
        // Each configuration's seconds per 100 tokens on every section (plain decode 1 s).
        const auto measured = [](std::initializer_list<std::pair<const char*, double>> rows) {
            std::vector<sp::Measurement> out;
            for (const char* family : {"math", "code", "prose", "thinking"}) {
                out.push_back({.family = family, .tokens = 100, .seconds = 1.0});
                for (const auto& [label, seconds] : rows) {
                    out.push_back({.config  = sp::SpecConfig::parse(label),
                                   .family  = family,
                                   .tokens  = 100,
                                   .seconds = seconds});
                }
            }
            return out;
        };
        const auto chosen = [](const char* label, const char* drafter, double gain) {
            sp::Choice c;
            c.config      = sp::SpecConfig::parse(label);
            c.drafter     = drafter;
            c.tok_s       = gain;
            c.plain_tok_s = 1.0;
            return c;
        };
        const auto subject_of = [](const sp::Profile& profile) {
            ninferno::product::SpeculationSubject subject;
            subject.support = sp::engine_support("qwen3_5_text");
            sp::ResolvedSpeculation resolved;
            resolved.source              = "test";
            resolved.profile             = profile;
            resolved.drafters["mtp"]     = "component:mtp";
            resolved.drafters["dflash"]  = "component:dflash";
            resolved.drafters["dflash2"] = "component:dflash2";
            subject.components           = {"text", "mtp", "dflash", "dflash2"};
            subject.resolved             = resolved;
            return subject;
        };
        // The engine's bounds as lanes:draft tokens.
        const auto engine_label = [](const ninferno::product::ServedSpeculation& served) {
            std::string out;
            for (const auto& bound : served.engine.load) {
                out += (out.empty() ? "" : ",") + std::to_string(bound.lanes) + ":" +
                       std::to_string(bound.draft_tokens);
            }
            return out;
        };
        // (i) A shallower depth of a table derived from the facts: derived again at that depth's
        // own one-request gain. mtp:3 gains x2 (x 0.6 = 1.2 at two streams), mtp:2 x1.2, mtp:1
        // x1.05 (x 0.9 < 1): the default's table is 2:3,3:0. At R_1 / R_2 = 0.7 mtp:2 loses (0.84)
        // and runs plainly from two streams, where it ran under the default's 3; at 0.9 it gains
        // (1.08) and keeps depth 2 there.
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("mtp:3", "mtp", 2.0);
            p.measurements  = measured({{"mtp:2", 1.0 / 1.2}, {"mtp:1", 1.0 / 1.05}});
            p.joint_scale   = {{"mtp:3", {{2, 0.6}}}, {"mtp:2", {{2, 0.7}}}, {"mtp:1", {{2, 0.9}}}};
            p.load          = sp::facts_load(p);
            p.load_basis    = "facts";
            const auto mtp3 = sp::SpecConfig::parse("mtp:3");
            failures += check(sp::load_label(p.load) == "2:3,3:0",
                              "the facts table of mtp:3: " + sp::load_label(p.load));
            const auto losing = shallower_profile(p, mtp3, 1.5);
            failures += check(losing && sp::load_label(losing->load) == "2:0" &&
                                  losing->load_basis == "facts",
                              "a shallower mtp:2 that loses at two streams decodes plainly there, "
                              "not under its parent's 3: " +
                                  (losing ? sp::load_label(losing->load) : std::string("none")));
            p.joint_scale["mtp:2"] = {{2, 0.9}};
            const auto gaining     = shallower_profile(p, mtp3, 1.5);
            failures += check(gaining && sp::load_label(gaining->load) == "2:2,3:0",
                              "a shallower mtp:2 that gains at two streams keeps depth 2 there: " +
                                  (gaining ? sp::load_label(gaining->load) : std::string("none")));
        }
        // (ii) A measured table: a bound stays while the shallower depth runs under it the depth
        // the table's choices ran; from a bound of its parent's depth or deeper nothing showed it
        // to gain, and it decodes plainly from there. A table so cut is no price (basis none); one
        // kept whole keeps its basis.
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("mtp:3", "mtp", 2.0);
            p.load_basis                            = "measured";
            const auto shallower_load               = [&](const char* table, const char* config) {
                p.load           = sp::parse_load(table);
                const auto lower = shallower_profile(p, sp::SpecConfig::parse(config), 1.5);
                return lower ? sp::load_label(lower->load) + "/" + lower->load_basis
                                           : std::string("none");
            };
            failures += check(shallower_load("2:3,4:2,6:0", "mtp:3") == "2:0/none",
                              "mtp:2 under a measured 2:3,4:2,6:0: plain from two streams, " +
                                  shallower_load("2:3,4:2,6:0", "mtp:3"));
            failures += check(shallower_load("2:2,4:1", "mtp:3") == "2:2,4:1/measured",
                              "mtp:2 under a measured 2:2,4:1 runs what it showed: " +
                                  shallower_load("2:2,4:1", "mtp:3"));
            failures += check(shallower_load("2:2,4:1", "mtp:2") == "2:0/none",
                              "mtp:1 under a measured 2:2,4:1: plain from two streams, " +
                                  shallower_load("2:2,4:1", "mtp:2"));
            failures += check(shallower_load("2:2,5:3", "mtp:3") == "2:2,5:0/none",
                              "a rising 2:2,5:3 is cut at its first unchecked bound: " +
                                  shallower_load("2:2,5:3", "mtp:3"));
        }
        // (iii) The fit fallback runs under a table of its own. From the facts: an mtp:1 at x1.2
        // (x 0.95 and x 0.9: 1.14 and 1.08) drafts at two and three streams and is unpriced at
        // four, whatever the default's 2:3,3:0.
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("mtp:3", "mtp", 2.0);
            p.fit_fallback                          = chosen("mtp:1", "mtp", 1.2);
            p.joint_scale = {{"mtp:3", {{2, 0.6}}}, {"mtp:1", {{2, 0.95}, {3, 0.9}}}};
            p.load        = sp::facts_load(p);
            p.load_basis  = "facts";
            failures += check(sp::load_label(p.load) == "2:3,3:0",
                              "the default's facts table: " + sp::load_label(p.load));
            const auto fallback = ninferno::product::served_fit_fallback(subject_of(p), false);
            failures += check(fallback && engine_label(*fallback) == "2:1,4:0" &&
                                  fallback->load_basis == "facts",
                              "the fit fallback's own facts table: " +
                                  (fallback ? engine_label(*fallback) : std::string("none")));
        }
        // Measured with the default's drafter (DFlash2): another drafter's (MTP) is not known
        // under load, so one request speculates and two or more decode plainly.
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("dflash2:7", "dflash2", 2.0);
            p.fit_fallback                          = chosen("mtp:3", "mtp", 1.6);
            p.load                                  = sp::parse_load("2:3");
            p.load_basis                            = "measured";
            const auto fallback = ninferno::product::served_fit_fallback(subject_of(p), false);
            failures += check(fallback && engine_label(*fallback) == "2:0" &&
                                  fallback->load_basis == "none",
                              "an MTP fit fallback beside a DFlash2 table measured: 2:0, " +
                                  (fallback ? engine_label(*fallback) + "/" + fallback->load_basis
                                            : std::string("none")));
        }
        // (iii b) A shallower depth of the fit fallback's drafter (the default drafts with
        // another): under the fallback's own table, not the default's.
        {
            const auto lower_load = [&](const sp::Profile& p, const char* config) {
                const auto lower = shallower_profile(p, sp::SpecConfig::parse(config), 1.5);
                return lower ? sp::load_label(lower->load) + "/" + lower->load_basis
                             : std::string("no profile");
            };
            // Measured with DFlash2 (2:3): the MTP fallback's own table is 2:0 (another drafter),
            // and its shallower mtp:2 runs under it.
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("dflash2:7", "dflash2", 2.0);
            p.fit_fallback                          = chosen("mtp:3", "mtp", 1.6);
            p.load                                  = sp::parse_load("2:3");
            p.load_basis                            = "measured";
            failures += check(lower_load(p, "mtp:3") == "2:0/none",
                              "the fallback's mtp:2 beside a DFlash2 table measured: " +
                                  lower_load(p, "mtp:3"));
            // No table: the fallback and its shallower depth stay unbounded, as the default.
            p.load.clear();
            failures +=
                check(lower_load(p, "mtp:3") == "none/measured",
                      "no table: the fallback's mtp:2 stays unbounded: " + lower_load(p, "mtp:3"));
            // From the facts. The fallback mtp:3 at x1.5 loses at two streams (x 0.6), mtp:1 at
            // x1.2 gains at two and three (x 0.95, x 0.9) and four is unpriced: the fallback's own
            // table is 2:1,4:0. Its mtp:2 is derived at its own gain: at x1.05 (x 0.9 = 0.945) it
            // loses, and the table is 2:1,4:0 too (at the fallback's x1.5 it would be 2:2,3:1,4:0).
            p.load_basis   = "facts";
            p.measurements = measured({{"mtp:2", 1.0 / 1.05}, {"mtp:1", 1.0 / 1.2}});
            p.joint_scale  = {
                {"mtp:3", {{2, 0.6}}}, {"mtp:2", {{2, 0.9}}}, {"mtp:1", {{2, 0.95}, {3, 0.9}}}};
            p.fit_fallback      = chosen("mtp:3", "mtp", 1.5);
            p.load              = sp::facts_load(p);
            const auto fallback = ninferno::product::served_fit_fallback(subject_of(p), false);
            failures += check(fallback && engine_label(*fallback) == "2:1,4:0",
                              "the fallback mtp:3's own facts table: " +
                                  (fallback ? engine_label(*fallback) : std::string("none")));
            failures += check(lower_load(p, "mtp:3") == "2:1,4:0/facts",
                              "the fallback's mtp:2 from the facts at its own gain: " +
                                  lower_load(p, "mtp:3"));
            // mtp:2 not measured: its gain is unknown, so the fallback's table holds while it runs
            // the depth the fallback ran under it (depth 1 from two streams), kept whole with its
            // basis; under the default's table (DFlash2's: another drafter) it would get 2:0.
            p.measurements = measured({{"mtp:1", 1.0 / 1.2}});
            failures += check(lower_load(p, "mtp:3") == "2:1,4:0/facts",
                              "the fallback's mtp:2 without its gain under the fallback's table: " +
                                  lower_load(p, "mtp:3"));
            // A fallback table the shallower depth would run deeper under is cut there,
            // unpriced: the fallback mtp:3 at x2 drafts 3 at two streams (x 0.6 = 1.2), then 1
            // (2:3,3:1,4:0); mtp:2 without its gain would run 2 where the fallback ran 3, which
            // nothing showed to gain, so 2:0.
            p.fit_fallback = chosen("mtp:3", "mtp", 2.0);
            p.load         = sp::facts_load(p);
            failures += check(lower_load(p, "mtp:3") == "2:0/none",
                              "the fallback's mtp:2 without its gain, its table cut: " +
                                  lower_load(p, "mtp:3"));
        }
        // (iii b') The derivation follows the root profile's basis, not the parent table's label
        // (#760). A facts profile whose default drafts with DFlash2 and whose fit fallback mtp:3
        // has no known gain (no tok_s, not measured): the fallback's table is cut from the
        // default's (another drafter: one request speculates, two or more decode plainly), a
        // unpriced 2:0. The fallback's shallower mtp:2, measured at x1.2 (x 0.95, x 0.9: 1.14 and
        // 1.08 at two and three streams), is derived from the facts at its own gain, 2:2,4:0;
        // before #760 it was cut again from the fallback's literal (2:0).
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("dflash2:7", "dflash2", 2.0);
            sp::Choice no_gain                      = chosen("mtp:3", "mtp", 1.0);
            no_gain.tok_s                           = 0;
            no_gain.plain_tok_s                     = 0;
            p.fit_fallback                          = no_gain;
            p.measurements                          = measured({{"mtp:2", 1.0 / 1.2}});
            p.joint_scale                           = {{"mtp:2", {{2, 0.95}, {3, 0.9}}}};
            p.load                                  = sp::parse_load("2:3");
            p.load_basis                            = "facts";
            const auto fallback = ninferno::product::served_fit_fallback(subject_of(p), false);
            failures += check(fallback && engine_label(*fallback) == "2:0" &&
                                  fallback->load_basis == "none",
                              "a fit fallback with no known gain, its table cut: " +
                                  (fallback ? engine_label(*fallback) + "/" + fallback->load_basis
                                            : std::string("none")));
            const auto lower = shallower_profile(p, sp::SpecConfig::parse("mtp:3"), 1.5);
            failures += check(lower && sp::load_label(lower->load) == "2:2,4:0" &&
                                  lower->load_basis == "facts",
                              "the no-gain fallback's mtp:2 from the facts at its own gain: " +
                                  (lower ? sp::load_label(lower->load) + "/" + lower->load_basis
                                         : std::string("no profile")));
        }
        // (iii c) A bound measured with the full head shows nothing for a proposal head (another
        // verify cost a round): the shallower mtp:2+head of a fit fallback mtp:3+head beside a
        // default mtp:5 measured at 2:2,4:1 decodes plainly from two streams; the default's own
        // shallower mtp:4 keeps the table.
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("mtp:5", "mtp", 2.0);
            p.fit_fallback                          = chosen("mtp:3+head", "mtp", 1.6);
            p.load                                  = sp::parse_load("2:2,4:1");
            p.load_basis                            = "measured";
            const auto lower_load                   = [&](const char* config) {
                const auto lower = shallower_profile(p, sp::SpecConfig::parse(config), 1.5);
                return lower ? lower->overall.config.label() + " " + sp::load_label(lower->load) +
                                   "/" + lower->load_basis
                                               : std::string("no profile");
            };
            failures += check(lower_load("mtp:3+head") == "mtp:2+head 2:0/none",
                              "a proposal head's shallower depth under a full head's table: " +
                                  lower_load("mtp:3+head"));
            failures +=
                check(lower_load("mtp:5") == "mtp:4 2:2,4:1/measured",
                      "the full head's shallower depth keeps its table: " + lower_load("mtp:5"));
        }
        // (iv) The model's own MTP head: from the facts where the profile prices its mtp:3 (x2,
        // x 0.6 at two streams), else unpriced (2:0, basis none).
        {
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("dflash:7", "dflash", 2.0);
            p.measurements                          = measured({{"mtp:3", 0.5}});
            p.joint_scale                           = {{"mtp:3", {{2, 0.6}}}};
            p.load_basis                            = "facts";
            const auto head = ninferno::product::served_head_fallback(subject_of(p), false);
            failures += check(
                head && engine_label(*head) == "2:3,3:0" && head->load_basis == "facts",
                "the head's table from the facts: " +
                    (head ? engine_label(*head) + "/" + head->load_basis : std::string("none")));
            // The same where the server chose the drafter's mode first (subject_of_mode): the
            // head's measurements are the profile's still.
            {
                namespace pr                 = ninferno::product;
                sp::Profile both             = p;
                both.measurements            = measured({{"mtp:3", 0.5}, {"dflash:7", 0.45}});
                both.joint_scale["dflash:7"] = {{2, 0.7}};
                const auto drafted = pr::subject_of_mode(subject_of(both), sp::Mode::DFlash);
                const auto beside  = pr::served_head_fallback(drafted, false, sp::Mode::DFlash);
                failures += check(beside && engine_label(*beside) == "2:3,3:0" &&
                                      beside->load_basis == "facts",
                                  "the head's table where the drafter's mode was chosen: " +
                                      (beside ? engine_label(*beside) + "/" + beside->load_basis
                                              : std::string("none")));
            }
            // The profile's own table measured (a class table where its DFlash choice is not
            // priced, #1321): it bounds the profile's choices, and the facts still price the head,
            // which runs alone.
            p.load_basis       = "measured";
            p.load             = sp::parse_load("2:0");
            const auto at_home = ninferno::product::served_head_fallback(subject_of(p), false);
            failures += check(at_home && engine_label(*at_home) == "2:3,3:0" &&
                                  at_home->load_basis == "facts",
                              "beside a measured table the facts do not price the head: " +
                                  (at_home ? engine_label(*at_home) + "/" + at_home->load_basis
                                           : std::string("none")));
            // MTP by default with a drafter for thinking (#1321, the 5070 Ti's Qwen3.8 27B): the
            // head stands in where the server built that drafter, not where it built the MTP.
            {
                namespace pr       = ninferno::product;
                sp::Profile mixed  = p;
                mixed.overall      = chosen("mtp:3", "mtp", 2.0);
                mixed.non_thinking = mixed.overall;
                mixed.thinking     = chosen("dflash2:7", "dflash2", 2.0);
                const auto subject = subject_of(mixed);
                failures +=
                    check(pr::served_head_fallback(subject, false, sp::Mode::DFlash2).has_value(),
                          "no head where the thinking drafter was built");
                failures += check(!pr::served_head_fallback(subject, false, sp::Mode::Mtp),
                                  "a head where the MTP was built");
                failures += check(!pr::served_head_fallback(subject, false),
                                  "a head beside a profile choosing MTP, nothing built");
                // The pool rule weighs the served drafter, but a head a fit fallback built is
                // priced again as the head (basis "builtin").
                pr::ServedSpeculation served;
                served.menu.mode = sp::Mode::Mtp;
                failures += check(pr::pool_running_mode(served) == sp::Mode::Mtp,
                                  "the served MTP is not the pool rule's running mode");
                served.basis = "builtin";
                failures += check(!pr::pool_running_mode(served),
                                  "a built-in head fallback is not priced again as the head");
            }
            p.load_basis = "facts";
            p.load.clear();
            p.joint_scale.clear();
            const auto literal = ninferno::product::served_head_fallback(subject_of(p), false);
            failures +=
                check(literal && engine_label(*literal) == "2:0" && literal->load_basis == "none",
                      "the head unpriced without the facts' price: " +
                          (literal ? engine_label(*literal) + "/" + literal->load_basis
                                   : std::string("none")));
        }
        // (v) The pool rule (#777) prices the head's pool against plain decode's over DECISIONS
        // 73's mix: 20 short requests as the user's chats (2048 + 512 tokens, held by KV tokens)
        // and, where the asked context holds a long one, 6 long requests at it (held by KV tokens
        // too: 24,576 + 512 at 32K). The profile of (iv): the head's facts table 2:3,3:0, its mtp:3
        // x2 (x 0.6 = 1.2 at two streams); a plain step of C streams costs 1 + 0.02 (C - 1)
        // one-stream steps.
        {
            namespace pr = ninferno::product;
            sp::Profile p;
            p.overall = p.thinking = p.non_thinking = chosen("dflash:7", "dflash", 2.0);
            p.measurements                          = measured({{"mtp:3", 0.5}});
            p.joint_scale                           = {{"mtp:3", {{2, 0.6}}}};
            p.load_basis                            = "facts";
            for (std::int32_t c = 2; c <= 8; ++c) { p.plain_step_scale[c] = 1.0 + 0.02 * (c - 1); }
            // DECISIONS 73's short request: 2048 + 512 tokens.
            const std::uint32_t chat = pr::choice::kRequestPrompt + pr::choice::kRequestAnswer;
            // Pools of whole contexts of `context` tokens (by default one chat's: a context a
            // stream, and no long request).
            const auto pool = [&](std::uint32_t contexts, std::uint32_t context) {
                return pr::PoolSize{.contexts = contexts,
                                    .tokens   = std::uint64_t{contexts} * context,
                                    .context  = context};
            };
            const auto rule = [&](const sp::Profile& profile, std::uint32_t with_drafter,
                                  std::uint32_t streams, std::uint32_t plain,
                                  std::optional<std::uint32_t> head, std::uint32_t context = 0) {
                const std::uint32_t at = context == 0 ? chat : context;
                return pr::pool_rule(
                    subject_of(profile), false, with_drafter, streams,
                    [&] { return pool(plain, at); },
                    [&](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                        if (!head) { return std::nullopt; }
                        return pool(*head, at);
                    });
            };
            // The drafter is the MTP itself (no head stands in): its own pool is priced as the
            // head's would be at the same sizes, and kept where that pays.
            if (const auto as_head = pr::served_head_fallback(subject_of(p), false)) {
                for (const std::uint32_t head_contexts : {2u, 3u}) {
                    const auto by_head = rule(p, head_contexts, 4, 4, head_contexts);
                    const auto by_mtp  = pr::pool_rule(
                        subject_of(p), false, head_contexts, 4, [&] { return pool(4, chat); },
                        [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                            return std::nullopt;
                        },
                        sp::Mode::Mtp, &*as_head, pool(head_contexts, chat));
                    failures += check((by_head.keep == pr::PoolKeep::Head) ==
                                              (by_mtp.keep == pr::PoolKeep::Drafter) &&
                                          by_mtp.head_price == by_head.head_price,
                                      "a running MTP's pool is not priced as the head's");
                }
                // A card near its line: both pools are one context, the drafter's of 1,024 tokens
                // (a survival rung) and plain decode's of 32,768 (#1597, RTX 5070 Ti gemma-4-26B
                // at 8 streams). Compared by the chats their tokens hold, plain decode's 8 against
                // the drafter's 1, the drafter is priced and gives way; the same two pools of
                // whole contexts' tokens alike keep it.
                {
                    const auto weigh = [&](std::uint64_t drafter_tokens) {
                        return pr::pool_rule(
                            subject_of(p), false, 1, 8,
                            [&] {
                                return pr::PoolSize{
                                    .contexts = 1, .tokens = 32768, .context = 32768};
                            },
                            [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                                return std::nullopt;
                            },
                            sp::Mode::Mtp, &*as_head,
                            pr::PoolSize{.contexts = 1,
                                         .tokens   = drafter_tokens,
                                         .context  = static_cast<std::uint32_t>(drafter_tokens)});
                    };
                    const auto starved = weigh(1024);
                    const auto even    = weigh(32768);
                    failures += check(starved.keep == pr::PoolKeep::Plain &&
                                          starved.weighed.find("1 contexts") != std::string::npos,
                                      "a one-context drafter pool of 1,024 tokens kept beside "
                                      "plain decode's 32,768");
                    failures += check(even.keep == pr::PoolKeep::Drafter,
                                      "a drafter pool holding as many chats as plain decode's "
                                      "gave way");
                    // Below the plan's context floor at an automatic context, beside plain
                    // decode's 11,072 tokens: plain decode, priced or not (RTX 2080 SUPER,
                    // gemma-4-12b Q4_K_M at 8 streams).
                    const auto floor_rule = [&](bool drafter_below, bool plain_below,
                                                std::uint32_t drafter_tokens = 1024) {
                        pr::PoolSize drafter{
                            .contexts = 1, .tokens = drafter_tokens, .context = drafter_tokens};
                        drafter.below_floor = drafter_below;
                        return pr::pool_rule(
                            subject_of(p), false, 1, 8,
                            [&] {
                                pr::PoolSize plain{
                                    .contexts = 1, .tokens = 11072, .context = 11072};
                                plain.below_floor = plain_below;
                                return plain;
                            },
                            [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                                return std::nullopt;
                            },
                            sp::Mode::Mtp, &*as_head, drafter);
                    };
                    const auto cut  = floor_rule(true, false);
                    const auto both = floor_rule(true, true);
                    failures += check(cut.keep == pr::PoolKeep::Plain && !cut.head_price &&
                                          cut.weighed.find("below the plan's context floor") !=
                                              std::string::npos,
                                      "a drafter below the context floor kept beside plain "
                                      "decode's floor: " +
                                          cut.weighed);
                    failures += check(both.weighed.find("context floor") == std::string::npos,
                                      "the floor decided where plain decode is below it too");
                    // Also where its pool holds several requests, each to its cut context, and
                    // so where it holds one for every stream: a longer prompt is refused
                    // whatever the speed (decision 353).
                    const auto several = floor_rule(true, false, 5760);
                    failures += check(several.keep == pr::PoolKeep::Plain && !several.head_price,
                                      "a drafter's 5,760 tokens kept beside plain decode's "
                                      "11,072: " +
                                          several.weighed);
                    for (const std::uint32_t streams : {1U, 2U}) {
                        pr::PoolSize cut_pool{
                            .contexts = streams, .tokens = 1024ULL * streams, .context = 1024};
                        const auto rule = [&](bool below) {
                            cut_pool.below_floor = below;
                            return pr::pool_rule(
                                subject_of(p), false, streams, streams,
                                [] {
                                    return pr::PoolSize{
                                        .contexts = 1, .tokens = 40640, .context = 40640};
                                },
                                [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                                    return std::nullopt;
                                },
                                sp::Mode::Mtp, &*as_head, cut_pool);
                        };
                        failures += check(rule(true).keep == pr::PoolKeep::Plain,
                                          "a cut context for every stream kept its drafter: " +
                                              rule(true).weighed);
                        failures += check(rule(false).keep == pr::PoolKeep::Drafter,
                                          "a whole context for every stream lost its drafter");
                    }
                }
            } else {
                failures += check(false, "no head to price the running MTP's pool as");
            }
            // Head and drafter both priced: the one that gains more over plain decode at the mix
            // stays. A DFlash2 of a greater gain keeps its place while its pool holds the chats
            // (RTX 5070 Ti, Qwen3.8 27B at 16K x 8: 714 tok/s in 4 contexts, the head's 695 in 6)
            // and gives it to the head where it holds one of them, or three of four: that gains
            // more over the loads and is 5 % slower at the four asked for (390).
            {
                sp::Profile both = p;
                both.overall = both.thinking = both.non_thinking =
                    chosen("dflash2:7", "dflash2", 2.6);
                both.measurements = measured({{"mtp:3", 0.5}, {"dflash2:7", 1.0 / 2.6}});
                both.load.clear();
                for (std::int32_t c = 2; c <= 8; ++c) {
                    both.joint_scale["mtp:3"][c]     = 0.9;
                    both.joint_scale["dflash2:7"][c] = 0.9;
                }
                const auto subject = pr::subject_of_mode(subject_of(both), sp::Mode::DFlash2);
                const auto drafter = pr::served_speculation(subject, false, false);
                const auto keep    = [&](std::uint32_t contexts) {
                    return pr::pool_rule(
                        subject, false, contexts, 4, [&] { return pool(4, chat); },
                        [&](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                            return pool(4, chat);
                        },
                        sp::Mode::DFlash2, &*drafter, pool(contexts, chat));
                };
                if (check(drafter && drafter->load_basis == "facts", "no priced DFlash2") == 0) {
                    const auto roomy = keep(4), tight = keep(3), starved = keep(1);
                    failures += check(roomy.keep == pr::PoolKeep::Drafter && !roomy.head,
                                      "the better drafter gave way to the head: " + roomy.weighed);
                    failures +=
                        check(tight.keep == pr::PoolKeep::Head,
                              "a drafter slower at the load asked for kept over the head: " +
                                  tight.weighed);
                    failures += check(starved.keep == pr::PoolKeep::Head && starved.head &&
                                          starved.priced == "the MTP head",
                                      "a drafter with one chat's pool kept over the head: " +
                                          starved.weighed);
                    // Below the plan's context floor the drafter gives way to a head that holds
                    // it, and where the head is below it too, to plain decode (decision 353).
                    const auto floor = [&](bool head_below) {
                        auto cut = pool(3, chat), kept = pool(4, chat);
                        cut.below_floor  = true;
                        kept.below_floor = head_below;
                        return pr::pool_rule(
                            subject, false, 3, 4, [&] { return pool(4, chat); },
                            [&](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                                return kept;
                            },
                            sp::Mode::DFlash2, &*drafter, cut);
                    };
                    failures +=
                        check(floor(false).keep == pr::PoolKeep::Head,
                              "a head that holds the floor is not served: " + floor(false).weighed);
                    failures += check(floor(true).keep == pr::PoolKeep::Plain,
                                      "a head below the floor is served: " + floor(true).weighed);
                } else {
                    ++failures;
                }
            }
            failures += check(pr::pool_slots(pool(4, 32768)) == 51 &&
                                  pr::pool_slots(pool(3, 1024)) == 3 && pr::pool_slots({}) == 0,
                              "a pool holds its tokens' chats, at least its contexts");
            // DECISIONS 73's long request at 32K: its 24,576-token prompt and 512-token answer,
            // 25,088 tokens, so 4 contexts of 32K hold 5 and 5 hold 6; at 8K it fills a context.
            {
                pr::choice::Task at;
                at.contexts                 = {32768};
                const std::uint64_t long32k = std::uint64_t{at.long_prompt()} + at.answer;
                at.contexts                 = {8192};
                const std::uint64_t long8k  = std::uint64_t{at.long_prompt()} + at.answer;
                failures += check(long32k == 25088 && long8k == 8192 &&
                                      pr::pool_slots(pool(4, 32768), long32k) == 5 &&
                                      pr::pool_slots(pool(5, 32768), long32k) == 6 &&
                                      pr::pool_slots(pool(4, 8192), long8k) == 4,
                                  "a pool holds its tokens' long requests, at least its contexts");
            }
            failures +=
                check(pr::mix_turns(8, 20) == std::vector<std::uint32_t>{8, 8, 4} &&
                          pr::mix_turns(3, 20) == std::vector<std::uint32_t>{3, 3, 3, 3, 3, 3, 2} &&
                          pr::mix_turns(4, 6) == std::vector<std::uint32_t>{4, 2} &&
                          pr::mix_turns(20, 20) == std::vector<std::uint32_t>{20} &&
                          pr::mix_turns(0, 20).empty(),
                      "the mix's turns: its requests in turns of the slots");
            const auto one_chat = pr::mix_parts(8, pool(4, chat), pool(5, chat));
            const auto at_32k   = pr::mix_parts(8, pool(4, 32768), pool(5, 32768));
            failures += check(
                one_chat.size() == 1 && one_chat[0].weight == 1.0 && one_chat[0].head == 4 &&
                    one_chat[0].plain == 5 && at_32k.size() == 2 && at_32k[0].requests == 20 &&
                    at_32k[0].head == 8 && at_32k[0].plain == 8 && at_32k[1].requests == 6 &&
                    at_32k[1].head == 5 && at_32k[1].plain == 6 &&
                    std::abs(at_32k[1].weight - 6.0 / 26.0) < 1e-15,
                "the mix's parts: both by KV tokens (chats 2560, long requests 25,088), 20 and 6");
            // The loads a server of C streams is priced at (#1389): 1, 2, 4, ... below C, and C.
            failures += check(pr::pool_loads(8) == std::vector<std::uint32_t>{1, 2, 4, 8} &&
                                  pr::pool_loads(6) == std::vector<std::uint32_t>{1, 2, 4, 6} &&
                                  pr::pool_loads(2) == std::vector<std::uint32_t>{1, 2} &&
                                  pr::pool_loads(1) == std::vector<std::uint32_t>{1} &&
                                  pr::pool_loads(0).empty(),
                              "the pool rule's loads: the doubling ones below C, and C");
            // The load asked for weighs half in ln, the lighter ones the other half between them
            // (choice::load_weight, 390): the head's speed over plain decode's is the loads'
            // geometric mean so weighed (the parts' weighted within each load). At one stream
            // the head decodes x2 (ratio 1 / 2), at two x1.2 on either pool (1 / 1.2), from three
            // plainly (depth 0): a tie wherever both pools serve the load's streams.
            // As many streams as plain decode at C = 4 (loads 1, 2, 4): kept, x(2 x 1.2)^(1/4).
            const auto same = rule(p, 3, 4, 5, 4);
            failures +=
                check(same.keep == pr::PoolKeep::Head && same.head && same.head_price &&
                          std::abs(*same.head_price - std::pow(2.0 * 1.2, 1.0 / 4.0)) < 1e-12,
                      "the head holding every stream asked: kept, its lighter loads won");
            // The issue's case: four of plain decode's five contexts at eight streams, at contexts
            // of one chat. At eight, five turns of four streams decoding plainly (5 x 1.06)
            // against four turns of five (4 x 1.08), x4.32 / 5.3; at 1, 2 and 4 both serve every
            // stream. Over the loads the server runs the head pays (#1389), but not at the eight
            // asked for, which it may not lose (390): plain decode.
            const auto fifths = rule(p, 3, 8, 5, 4);
            failures += check(fifths.keep == pr::PoolKeep::Plain && fifths.head_price &&
                                  std::abs(*fifths.head_price - std::pow(2.0 * 1.2, 1.0 / 6.0) *
                                                                    std::sqrt(4.32 / 5.3)) < 1e-12,
                              "four fifths of the contexts, lost at the load asked for: plain");
            // The same pools with a head that gains nothing at any load: ties at 1, 2 and 4, and
            // at eight 4.32 / 5.3, so plain decode at x(4.32 / 5.3)^(1/2).
            {
                const auto slower = pr::pool_head_price(
                    8, pool(4, chat), pool(5, chat),
                    [](std::uint32_t) { return std::optional<double>(1.0); },
                    [](std::uint32_t c) { return std::optional<double>(1.0 + 0.02 * (c - 1)); });
                failures += check(!slower.pays && slower.over_plain &&
                                      std::abs(*slower.over_plain - std::sqrt(4.32 / 5.3)) < 1e-12,
                                  "a head that gains nothing in fewer contexts: plain");
            }
            // #1531: a drafter on a survival rung (one context of 8192 tokens for eight streams,
            // prefilling in chunks of 128) against plain decode's eight contexts in chunks of 1024
            // (a 4070 Ti, Qwen3.6-35B-A3B UD-IQ2_XXS at 8K x 8: the drafter decoded x1.66 at one
            // request; on long prompts it served x0.38-0.70 and prefilled 55-66 % slower). By the
            // answers alone it does not lose over the loads; with the prompts' prefill at each
            // pool's chunk (a token at 128 twice the one at 1024 here) they do not.
            {
                const auto survival = pr::PoolSize{
                    .contexts = 1, .tokens = 8192, .context = 8192, .survival = true, .chunk = 128};
                const auto top =
                    pr::PoolSize{.contexts = 8, .tokens = 8 * 8192, .context = 8192, .chunk = 1024};
                const auto gain  = [](std::uint32_t) { return std::optional<double>(1.66); };
                const auto steps = [](std::uint32_t c) {
                    return std::optional<double>(1.0 + 0.02 * (c - 1));
                };
                const auto by_chunk = [](std::uint32_t chunk) -> std::optional<double> {
                    if (chunk == 128) { return 0.09; }
                    if (chunk == 1024) { return 0.045; }
                    return std::nullopt;
                };
                const auto answers = pr::pool_head_price(8, survival, top, gain, steps);
                const auto prompts = pr::pool_head_price(8, survival, top, gain, steps, by_chunk);
                failures += check(!answers.pays && answers.asked && *answers.asked < 0.99,
                                  "a survival rung by its answers alone: slower at the eight "
                                  "asked for");
                failures += check(!prompts.pays && prompts.over_plain && *prompts.over_plain < 1 &&
                                      *prompts.over_plain < *answers.over_plain,
                                  "a survival rung's chunk of 128 priced: plain decode, x" +
                                      std::to_string(prompts.over_plain.value_or(-1)));
                // One chunk the price does not know: the answers alone, as before.
                const auto top_2048 =
                    pr::PoolSize{.contexts = 8, .tokens = 8 * 8192, .context = 8192, .chunk = 2048};
                const auto unknown =
                    pr::pool_head_price(8, survival, top_2048, gain, steps, by_chunk);
                failures += check(unknown.pays == answers.pays && unknown.over_plain &&
                                      std::abs(*unknown.over_plain - *answers.over_plain) < 1e-12,
                                  "an unpriced chunk: the answers alone");
                // Both pools prefilling at the same chunk: the prompts cost both alike, and the
                // drafter keeps its lighter loads.
                auto wide  = survival;
                wide.chunk = 1024;
                const auto alike = pr::pool_head_price(8, wide, top, gain, steps, by_chunk);
                failures += check(alike.over_plain && *alike.over_plain > 1,
                                  "the same chunk on both pools: the answers decide");
            }
            // At four streams the six long requests run turns of 4 and 2 on either pool that holds
            // four: 1.06 + 1.02 / 1.2 on the head's (its last turn of two drafts), 1.06 + 1.02 on
            // plain decode's, the head's x(2.08 / 1.91) weighed 6 / 26.
            const double long_at_four = std::pow((1.06 + 1.02) / (1.06 + 1.02 / 1.2), 6.0 / 26.0);
            // The same pools of 32K contexts (the review's case): the chats (51 and 64) take every
            // load's streams on both; the long requests of 25,088 tokens run 5 on the head's 4
            // contexts against 6 on plain decode's 5, so at eight streams turns of 5 and 1 (1.08 +
            // 1 / 2) against one of 6 (1.10), weighed 6 / 26 (counted by whole contexts, 4 against
            // 5, the long part would have been turns of 4 and 2 against 5 and 1); at 1, 2 and 4
            // both pools hold every long request asked. The head pays over the loads and not at
            // the eight asked for: plain decode.
            const auto roomy = rule(p, 3, 8, 5, 4, 32768);
            failures +=
                check(roomy.keep == pr::PoolKeep::Plain && roomy.head_price &&
                          std::abs(*roomy.head_price -
                                   std::pow(2.0 * 1.2 * long_at_four, 1.0 / 6.0) *
                                       std::pow(1.10 / (1.08 + 1.0 / 2.0), 3.0 / 26.0)) < 1e-12,
                      "four of five 32K contexts: the long requests by pages, every load, x" +
                          std::to_string(roomy.head_price.value_or(-1)) + " " + roomy.weighed);
            // At 64K contexts the same 4 and 5 hold 10 and 13 long requests: both serve every
            // load's streams in either part (one turn of six at eight, a tie), and the head wins
            // its lighter loads.
            const auto wide = rule(p, 3, 8, 5, 4, 65536);
            failures +=
                check(wide.keep == pr::PoolKeep::Head && wide.head_price &&
                          std::abs(*wide.head_price -
                                   std::pow(2.0 * 1.2 * long_at_four, 1.0 / 6.0)) < 1e-12,
                      "four of five 64K contexts: every stream in both parts, x" +
                          std::to_string(wide.head_price.value_or(-1)) + " " + wide.weighed);
            // One context of two (loads 1 and 2): at two, twenty answers one at a time at x2 (10
            // steps) against ten turns of two plain streams (10 x 1.02); at one, x2: the head,
            // which four fifths refused, at x(2 x 1.02)^(1/2).
            const auto alone = rule(p, 1, 2, 2, 1);
            failures += check(alone.keep == pr::PoolKeep::Head && alone.head_price &&
                                  std::abs(*alone.head_price - std::sqrt(2.0 * 1.02)) < 1e-12,
                              "one stream at x2 against two plain: the head");
            // The same sizes with the MTP running itself (no head stands in): it stays.
            if (const auto mtp = pr::served_head_fallback(subject_of(p), false)) {
                const auto kept = pr::pool_rule(
                    subject_of(p), false, 1, 2, [&] { return pool(2, chat); },
                    [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                        return std::nullopt;
                    },
                    sp::Mode::Mtp, &*mtp, pool(1, chat));
                failures += check(kept.keep == pr::PoolKeep::Drafter && kept.head_price &&
                                      std::abs(*kept.head_price - std::sqrt(2.0 * 1.02)) < 1e-12,
                                  "a running MTP at x2 in one context of two goes plain");
            }
            failures += check(rule(p, 3, 4, 5, std::nullopt).keep == pr::PoolKeep::Plain &&
                                  !rule(p, 3, 4, 5, std::nullopt).head_price,
                              "the head does not fit: plain decode");
            // Nothing priced: the head's built-in table (8:2) drafts three at four streams,
            // where no joint verify is priced. The rule before #777 decides, a literal kept until
            // the facts exist: the head where it holds four fifths of plain decode's contexts (or
            // of every one served).
            sp::Profile unpriced = p;
            unpriced.joint_scale.clear();
            unpriced.plain_step_scale.clear();
            const auto bare = rule(unpriced, 3, 4, 5, 4);
            failures += check(bare.keep == pr::PoolKeep::Head && !bare.head_price,
                              "unpriced, 4 of plain decode's 5 at 4 streams: the head");
            failures += check(rule(unpriced, 3, 8, 5, 4).keep == pr::PoolKeep::Head &&
                                  rule(unpriced, 3, 8, 5, 4, 32768).keep == pr::PoolKeep::Head,
                              "unpriced, 4 of 5 at 8 streams: the head, four fifths");
            failures += check(rule(unpriced, 3, 4, 5, 3).keep == pr::PoolKeep::Plain &&
                                  rule(unpriced, 3, 4, 5, 3, 32768).keep == pr::PoolKeep::Plain,
                              "unpriced, 3 of 4 served: plain decode, below four fifths");
            // A gain priced below 1 with the step prices unknown is no price: four fifths decide.
            failures += check(pr::pool_head_price(
                                  2, pool(2, chat), pool(2, chat),
                                  [](std::uint32_t) { return std::optional<double>(0.9); },
                                  [](std::uint32_t c) {
                                      return c == 1 ? std::optional<double>(1.0) : std::nullopt;
                                  })
                                  .pays,
                              "unpriced: four fifths decide, whatever gain is known");
            // The step prices unknown, the gains priced: still no price of the trade.
            unpriced.joint_scale = {{"mtp:3", {{2, 0.6}}}};
            unpriced.load_basis  = "facts";
            const auto stepless  = rule(unpriced, 3, 4, 5, 4);
            failures += check(stepless.keep == pr::PoolKeep::Head && !stepless.head_price,
                              "no step prices: four fifths, the head");
            // Gains and step prices given, but the head's load table unpriced (a profile whose
            // table the facts did not price): its depths are no price, so four fifths decide
            // where the priced rule chose plain decode.
            sp::Profile literal = p;
            literal.load_basis  = "none";
            const auto by_rote  = rule(literal, 3, 8, 5, 4);
            failures += check(by_rote.keep == pr::PoolKeep::Head && !by_rote.head_price &&
                                  by_rote.head && by_rote.head->load_basis == "none",
                              "an unpriced head table: four fifths, the head");
            {
                const auto served              = pr::served_head_fallback(subject_of(p), false);
                pr::ServedSpeculation stand_in = served ? *served : pr::ServedSpeculation{};
                stand_in.load_basis            = "";
                failures += check(served && served->load_basis == "facts" &&
                                      pr::pool_head_gain(p, *served, 1).has_value() &&
                                      !pr::pool_head_gain(p, stand_in, 1).has_value() &&
                                      !pr::pool_head_gain(p, stand_in, 2).has_value(),
                                  "a stand-in head table is no price at any count");
                // The price over a server's loads (load_price, DECISIONS 117): every request held,
                // so at one stream the mix's 20 short requests run one after another (time ratio
                // 1 / g1) and at two streams in ten turns of two (1 / g2, the step prices the same
                // on both sides): over the loads 1 and 2, exp of minus the mean log ratio,
                // sqrt(g1 x g2). One stream: g1 alone. A stand-in table prices nothing.
                if (served) {
                    const auto g1 = pr::pool_head_gain(p, *served, 1);
                    const auto g2 = pr::pool_head_gain(p, *served, 2);
                    const auto c1 = pr::load_price(p, *served, 1).over_plain;
                    const auto c2 = pr::load_price(p, *served, 2).over_plain;
                    failures += check(g1 && g2 && c1 && c2 && std::abs(*c1 - *g1) < 1e-12 &&
                                          std::abs(*c2 - std::sqrt(*g1 * *g2)) < 1e-12 &&
                                          !pr::load_price(p, stand_in, 2).over_plain,
                                      "the price over loads 1 and 2: sqrt(g1 x g2)");
                }
            }
            // The head priced at the table its build runs (Codex on #791): a build that runs it
            // without bounds (--spec-load none) drafts three at four and five streams, whose joint
            // verify nobody priced, so four fifths decide where the facts table's price chose
            // plain decode; the head served carries that table.
            {
                const auto unbounded = pr::pool_rule(
                    subject_of(p), false, 3, 8, [&] { return pool(5, chat); },
                    [&](pr::ServedSpeculation& head) -> std::optional<pr::PoolSize> {
                        head.engine.load.clear();
                        return pool(4, chat);
                    });
                failures += check(unbounded.keep == pr::PoolKeep::Head && !unbounded.head_price &&
                                      unbounded.head && unbounded.head->engine.load.empty(),
                                  "the head priced at the table its build runs");
                // The same head on a survival rung is weighed as on any other (#1389: no literal
                // gives it way beside plain decode's floor-quality rung), and the log names it.
                const auto rung = [&](bool head_survival, bool plain_survival) {
                    return pr::pool_rule(
                        subject_of(p), false, 3, 8,
                        [&] {
                            pr::PoolSize plain = pool(5, chat);
                            plain.survival     = plain_survival;
                            return plain;
                        },
                        [&](pr::ServedSpeculation& head) -> std::optional<pr::PoolSize> {
                            head.engine.load.clear();
                            pr::PoolSize held = pool(4, chat);
                            held.survival     = head_survival;
                            return held;
                        });
                };
                const auto survival = rung(true, false);
                const auto both     = rung(true, true);
                const auto floor    = rung(false, false);
                failures +=
                    check(survival.keep == floor.keep && both.keep == floor.keep &&
                              survival.head_price == floor.head_price &&
                              survival.weighed.find("(a survival rung)") != std::string::npos &&
                              survival.weighed.find("gives way") == std::string::npos &&
                              floor.weighed.find("survival") == std::string::npos,
                          "a head on a survival rung: weighed as on any rung, " + survival.weighed +
                              " / " + floor.weighed);
            }
            // A separate drafter running (#1337: RTX 3060, Qwen3.5-9B at 32K x 8, dflash K=7 in
            // 4 of plain decode's 8 contexts; no head fits): its own pool is priced as the head's
            // would be, from the profile that measured DFlash, not only an MTP's.
            {
                sp::Profile d;
                d.overall = d.thinking = d.non_thinking = chosen("dflash:7", "dflash", 2.0);
                d.measurements                          = measured({{"dflash:7", 0.5}});
                d.load_basis                            = "facts";
                d.plain_step_scale                      = p.plain_step_scale;
                const auto served = pr::served_speculation(subject_of(d), false, false);
                failures += check(served && served->menu.mode == sp::Mode::DFlash &&
                                      pr::drafter_priced_profile(subject_of(d), sp::Mode::DFlash)
                                              .overall.config.label() == "dflash:7",
                                  "no served DFlash to price");
                const auto by_drafter = [&](const sp::Profile& profile, double scale) {
                    sp::Profile priced = profile;
                    for (std::int32_t c = 2; c <= 8; ++c) {
                        priced.joint_scale["dflash:7"][c] = scale;
                    }
                    auto drafted = *pr::served_speculation(subject_of(priced), false, false);
                    return pr::pool_rule(
                        subject_of(priced), false, 4, 8, [&] { return pool(8, 32768); },
                        [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                            return std::nullopt;
                        },
                        drafted.menu.mode, &drafted, pool(4, 32768));
                };
                if (served) {
                    // x2 a request, x1.2 at two streams and more: the chats run eight streams on
                    // either pool, the long requests 5 on the drafter's against 8: it pays.
                    const auto pays = by_drafter(d, 0.6);
                    failures +=
                        check(pays.keep == pr::PoolKeep::Drafter && pays.head_price &&
                                  *pays.head_price > 1.0 && pays.priced == "dflash:7",
                              "a priced DFlash that pays over the mix: kept, " + pays.weighed);
                    // The same drafter on a survival rung beside plain decode's floor-quality
                    // one: priced as on any rung, so kept (#1389: the RTX 3060's Qwen3.8-27B
                    // dflash2:3, priced x1.237 on its survival rung, measured 20-29 % faster at
                    // C 2-8 than the plain decode the literal served).
                    {
                        sp::Profile priced = d;
                        for (std::int32_t c = 2; c <= 8; ++c) {
                            priced.joint_scale["dflash:7"][c] = 0.6;
                        }
                        auto drafted = *pr::served_speculation(subject_of(priced), false, false);
                        pr::PoolSize rung   = pool(4, 32768);
                        rung.survival       = true;
                        const auto survival = pr::pool_rule(
                            subject_of(priced), false, 4, 8, [&] { return pool(8, 32768); },
                            [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                                return std::nullopt;
                            },
                            drafted.menu.mode, &drafted, rung);
                        failures += check(survival.keep == pr::PoolKeep::Drafter &&
                                              survival.head_price == pays.head_price &&
                                              survival.weighed.find("(a survival rung) pays") !=
                                                  std::string::npos,
                                          "a priced DFlash on a survival rung: kept as priced, " +
                                              survival.weighed);
                    }
                    // x0.8 at two streams and more: plain decode.
                    const auto loses = by_drafter(d, 0.4);
                    failures +=
                        check(loses.keep == pr::PoolKeep::Plain && loses.head_price &&
                                  *loses.head_price < 1.0,
                              "a priced DFlash slower than plain decode: plain, " + loses.weighed);
                    // Unpriced (no step prices): plain decode, even where the MTP head's four
                    // fifths would keep it (4 of 5 contexts at 5 streams): that literal is the
                    // head's, not a price of DFlash (Opus on #1341).
                    sp::Profile bare = d;
                    bare.plain_step_scale.clear();
                    const auto refused = by_drafter(bare, 0.6);
                    failures +=
                        check(refused.keep == pr::PoolKeep::Plain && !refused.head_price,
                              "an unpriced DFlash in 4 of 8 contexts: plain, " + refused.weighed);
                    auto unpriced     = *pr::served_speculation(subject_of(bare), false, false);
                    const auto fifths = pr::pool_rule(
                        subject_of(bare), false, 4, 5, [&] { return pool(5, 32768); },
                        [](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                            return std::nullopt;
                        },
                        unpriced.menu.mode, &unpriced, pool(4, 32768));
                    failures += check(fifths.keep == pr::PoolKeep::Plain && !fifths.head_price,
                                      "an unpriced DFlash in 4 of 5: plain, not four fifths, " +
                                          fifths.weighed);
                }
            }
        }
        // (vi) Properties of the pool rule's price over random tables (#777). The mix run as the
        // benchmark sends requests (`wave`: C clients, client k sending requests k, k + C, ... one
        // after another, a server admitting waiting requests in order while its pool has the KV
        // tokens for them): the 20 chats each taking 2048 + 512 tokens (at most a context's), the
        // 6 long requests each their long prompt and answer (25,088 tokens at 32K and beyond, a
        // whole context at 8K and below), the two weighted 20 : 6 in ln of their time where the
        // context holds a long request; the head's table a literal now and then, which is no price.
        // Where both pools are priced, a head the rule keeps is never slower than plain decode's
        // pool, and the rule keeps exactly the heads that are no slower; where either is not, the
        // rule is the one before #777 (four fifths of plain decode's whole contexts); a head that
        // gains more is never refused where one that gains less is kept.
        {
            namespace pr      = ninferno::product;
            const auto shorts = static_cast<std::uint32_t>(pr::choice::kMixShortRequests);
            const auto longs  = static_cast<std::uint32_t>(pr::choice::kMixLongRequests);
            const std::uint64_t chat_tokens =
                pr::choice::kRequestPrompt + pr::choice::kRequestAnswer;

            // A pool of `tokens` KV tokens at contexts of `context`.
            struct Pool {
                std::uint64_t context = 0, tokens = 0;
            };

            // A part's requests per unit of time and the most streams it ran at once.
            struct Wave {
                std::optional<double> rate;
                std::uint32_t peak = 0;
            };

            const auto wave = [&](std::uint32_t clients, Pool pool, std::uint32_t requests,
                                  std::uint64_t need, const pr::StreamPrice& rate) {
                Wave out;
                std::uint64_t held = 0; // the tokens the active requests hold
                std::vector<std::uint32_t> next(clients);
                std::vector<std::uint32_t> waiting; // clients whose request waits, in order
                for (std::uint32_t c = 0; c < clients; ++c) {
                    next[c] = c;
                    if (c < requests) { waiting.push_back(c); }
                }
                std::vector<std::pair<std::uint32_t, double>> active; // client, answer left
                double time        = 0;
                std::uint32_t done = 0;
                bool priced        = true;
                while (done < requests) {
                    while (held + need <= pool.tokens && !waiting.empty()) {
                        active.emplace_back(waiting.front(), 1.0);
                        waiting.erase(waiting.begin());
                        held += need;
                    }
                    if (active.empty()) { return Wave{}; } // no request fits the pool
                    out.peak     = std::max(out.peak, static_cast<std::uint32_t>(active.size()));
                    const auto r = rate(static_cast<std::uint32_t>(active.size()));
                    if (!r || !(*r > 0)) { priced = false; }
                    double least = 1.0;
                    for (const auto& a : active) { least = std::min(least, a.second); }
                    if (priced) { time += least / *r; }
                    std::vector<std::pair<std::uint32_t, double>> left;
                    for (auto& [client, answer] : active) {
                        answer -= least;
                        if (answer > 1e-12) {
                            left.emplace_back(client, answer);
                            continue;
                        }
                        ++done;
                        held -= need;
                        next[client] += clients;
                        if (next[client] < requests) { waiting.push_back(client); }
                    }
                    active = std::move(left);
                }
                if (priced) { out.rate = double(requests) / time; }
                return out;
            };

            // The mix on a pool: its parts' waves and their weights.
            struct Mix {
                std::vector<Wave> waves;
                std::vector<double> weights;
            };

            const auto mix = [&](std::uint32_t clients, Pool pool, const pr::StreamPrice& rate) {
                Mix out;
                pr::choice::Task task;
                task.contexts       = {static_cast<std::uint32_t>(pool.context)};
                const bool has_long = task.long_prompt() > 0;
                const double all    = has_long ? double(shorts + longs) : double(shorts);
                out.waves.push_back(
                    wave(clients, pool, shorts, std::min(chat_tokens, pool.context), rate));
                out.weights.push_back(shorts / all);
                if (has_long) {
                    // A long request holds its prompt's and answer's pages (25,088 tokens at
                    // 32K), not a whole context.
                    const std::uint64_t long_tokens =
                        std::uint64_t{task.long_prompt()} + task.answer;
                    out.waves.push_back(wave(clients, pool, longs, long_tokens, rate));
                    out.weights.push_back(longs / all);
                }
                return out;
            };
            // The head pool's speed over plain decode's at the mix; nullopt where a part is not
            // priced.
            const auto speed_over = [](const Mix& head, const Mix& plain) -> std::optional<double> {
                double log_ratio = 0;
                for (std::size_t i = 0; i < head.waves.size(); ++i) {
                    if (!head.waves[i].rate || !plain.waves[i].rate) { return std::nullopt; }
                    log_ratio +=
                        head.weights[i] * std::log(*head.waves[i].rate / *plain.waves[i].rate);
                }
                return std::exp(log_ratio);
            };
            std::mt19937 rng(777);
            const auto uniform = [&](double a, double b) {
                return std::uniform_real_distribution<double>(a, b)(rng);
            };
            const auto pick = [&](int a, int b) {
                return std::uniform_int_distribution<int>(a, b)(rng);
            };
            // A plain step's price at 1..8 streams: 1 at one, never falling, at most C times.
            const auto step_prices = [&] {
                std::map<std::int32_t, double> out;
                double price = 1.0;
                for (std::int32_t c = 2; c <= 8; ++c) {
                    price  = std::min(double(c), price + uniform(0.0, 0.4));
                    out[c] = price;
                }
                return out;
            };
            int kept = 0, refused = 0, unpriced_kept = 0, wrong = 0, unsound = 0, rising = 0;
            for (int trial = 0; trial < 4000; ++trial) {
                const int k = pick(1, 5);
                // The head's gains at depths 1..k, measured on every section.
                std::vector<double> seconds;
                for (int d = 1; d <= k; ++d) { seconds.push_back(1.0 / uniform(0.5, 3.0)); }
                const auto profile_of = [&](double faster) {
                    sp::Profile priced;
                    for (const char* family : {"math", "code", "prose", "thinking"}) {
                        priced.measurements.push_back(
                            {.family = family, .tokens = 100, .seconds = 1.0});
                        for (int d = 1; d <= k; ++d) {
                            priced.measurements.push_back(
                                {.config  = sp::SpecConfig::parse("mtp:" + std::to_string(d)),
                                 .family  = family,
                                 .tokens  = 100,
                                 .seconds = seconds[d - 1] / faster});
                        }
                    }
                    return priced;
                };
                sp::Profile priced = profile_of(1.0);
                for (int d = 1; d <= k; ++d) {
                    for (std::int32_t c = 2; c <= 8; ++c) {
                        if (uniform(0, 1) < 0.85) {
                            priced.joint_scale["mtp:" + std::to_string(d)][c] = uniform(0.2, 1.3);
                        }
                    }
                }
                if (uniform(0, 1) < 0.85) { priced.plain_step_scale = step_prices(); }
                // Any table: bounds by ascending lanes from 2, depths never rising, ending
                // anywhere (at plain decode or not).
                pr::ServedSpeculation head;
                head.menu.primary.config = sp::SpecConfig::parse("mtp:" + std::to_string(k));
                // Mostly a table the facts priced; now and then an unpriced one, which is no price.
                head.load_basis     = uniform(0, 1) < 0.9 ? "facts" : "none";
                std::uint32_t lanes = static_cast<std::uint32_t>(pick(2, 4));
                int depth           = k;
                for (int bounds = pick(0, 3); bounds > 0 && depth > 0; --bounds) {
                    depth = pick(0, depth);
                    head.engine.load.push_back(
                        {.lanes = lanes, .draft_tokens = static_cast<std::uint32_t>(depth)});
                    lanes += static_cast<std::uint32_t>(pick(1, 3));
                }
                const auto streams = static_cast<std::uint32_t>(pick(2, 8));
                // Pools of whole contexts, and up to a context's tokens beyond them.
                const std::uint64_t contexts[] = {1024, 2048, 2560, 4096, 8192, 32768, 65536};
                const std::uint64_t context    = contexts[pick(0, 6)];
                const auto pool_of             = [&](int whole) {
                    return Pool{.context = context,
                                            .tokens  = whole * context +
                                          static_cast<std::uint64_t>(pick(0, int(context) - 1))};
                };
                const Pool head_pool  = pool_of(pick(1, 9));
                const Pool plain_pool = pool_of(pick(1, 10));
                const auto size_of    = [](const Pool& pool) {
                    return pr::PoolSize{.contexts =
                                            static_cast<std::uint32_t>(pool.tokens / pool.context),
                                           .tokens  = pool.tokens,
                                           .context = static_cast<std::uint32_t>(pool.context)};
                };
                const pr::StreamPrice gain = [&](std::uint32_t c) {
                    return pr::pool_head_gain(priced, head, c);
                };
                const pr::StreamPrice step = [&](std::uint32_t c) {
                    return pr::plain_step_price(priced, c);
                };
                const pr::HeadPrice price = pr::pool_head_price(streams, size_of(head_pool),
                                                                size_of(plain_pool), gain, step);
                const auto rate_at        = [](const pr::StreamPrice& g, const pr::StreamPrice& s) {
                    return [g, s](std::uint32_t c) -> std::optional<double> {
                        const auto a = g(c);
                        const auto b = s(c);
                        return a && b ? std::optional<double>(*a / *b) : std::nullopt;
                    };
                };
                const pr::StreamPrice one = [](std::uint32_t) {
                    return std::optional<double>(1.0);
                };
                // The mix sent by each load's clients (#1389: the doubling loads below the
                // server's streams and its streams), the last for half of ln, the others for the
                // other half (390).
                const auto over_loads = [&]() -> std::optional<double> {
                    const std::vector<std::uint32_t> loads = pr::pool_loads(streams);
                    double log_ratio                       = 0;
                    for (const std::uint32_t load : loads) {
                        const auto at = speed_over(mix(load, head_pool, rate_at(gain, step)),
                                                   mix(load, plain_pool, rate_at(one, step)));
                        if (!at) { return std::nullopt; }
                        const double half = loads.size() == 1 ? 1.0 : 0.5;
                        log_ratio += std::log(*at) *
                                     (load == streams ? half : half / double(loads.size() - 1));
                    }
                    return std::exp(log_ratio);
                };
                (price.pays ? kept : refused) += 1;
                if (const auto ratio = over_loads()) {
                    // At the streams asked for alone the head may lose no more than 1 % (390).
                    const double asked = *speed_over(mix(streams, head_pool, rate_at(gain, step)),
                                                     mix(streams, plain_pool, rate_at(one, step)));
                    const bool holds   = std::log(asked) >= -sp::kAskedLoadLoss;
                    if (price.pays && *ratio < 1 - 1e-12) { ++unsound; }
                    if (std::abs(*ratio - 1) > 1e-9 && price.pays != (*ratio > 1 && holds)) {
                        ++wrong;
                    }
                    if (!price.asked || std::abs(*price.asked - asked) > 1e-9) { ++wrong; }
                    if (!price.over_plain || std::abs(*price.over_plain - *ratio) > 1e-9) {
                        ++wrong;
                    }
                } else {
                    // Unpriced: the rule before #777, unchanged (four fifths of plain decode's
                    // whole contexts, or of every one served), and no price reported.
                    if (price.pays) { ++unpriced_kept; }
                    const std::uint64_t head_contexts  = head_pool.tokens / head_pool.context;
                    const std::uint64_t plain_contexts = plain_pool.tokens / plain_pool.context;
                    const bool master =
                        5 * head_contexts >= 4 * std::min<std::uint64_t>(plain_contexts, streams);
                    if (price.pays != master || price.over_plain) { ++wrong; }
                }
                // Monotone in the head's gain: every depth faster by the same factor.
                const sp::Profile faster_profile = [&] {
                    sp::Profile out      = profile_of(uniform(1.0, 2.0));
                    out.joint_scale      = priced.joint_scale;
                    out.plain_step_scale = priced.plain_step_scale;
                    return out;
                }();
                const pr::HeadPrice faster = pr::pool_head_price(
                    streams, size_of(head_pool), size_of(plain_pool),
                    [&](std::uint32_t c) { return pr::pool_head_gain(faster_profile, head, c); },
                    [&](std::uint32_t c) { return pr::plain_step_price(faster_profile, c); });
                if (price.pays && !faster.pays) { ++rising; }
            }
            std::cout << "pool rule properties: " << kept << " kept (" << unpriced_kept
                      << " unpriced), " << refused << " refused\n";
            failures += check(kept > 400 && refused > 400 && unpriced_kept > 0,
                              "the random tables reach both answers and the unpriced case");
            failures += check(unsound == 0, "a kept head priced below plain decode at the mix: " +
                                                std::to_string(unsound));
            failures += check(wrong == 0, "the rule against the mix's own price, or unpriced "
                                          "against the rule before #777: " +
                                              std::to_string(wrong) + " disagree");
            failures += check(rising == 0, "a faster head refused where a slower one is kept: " +
                                               std::to_string(rising));
        }
    }
    // Per request, a default that decodes plainly loads the other flag's drafter: those requests
    // speculate, the default's decode plainly (Codex on #117).
    {
        ninferno::product::SpeculationSubject subject;
        subject.support = ninferno::spec::engine_support("qwen3_5_text");
        ninferno::spec::ResolvedSpeculation resolved;
        resolved.source                    = "test";
        resolved.profile.thinking.config     = ninferno::spec::SpecConfig::parse("mtp:4");
        resolved.profile.thinking.drafter    = "mtp";
        resolved.profile.overall           = resolved.profile.thinking;
        resolved.drafters["mtp"]           = "component:mtp";
        subject.components                 = {"text", "mtp"};
        subject.resolved                   = resolved;
        const auto fixed = ninferno::product::served_speculation(subject, false, false);
        const auto each  = ninferno::product::served_speculation(subject, false, true);
        failures += check(fixed && fixed->menu.mode == ninferno::spec::Mode::None,
                          "fixed at the plain default: no drafter");
        failures += check(each && each->menu.mode == ninferno::spec::Mode::Mtp &&
                              each->menu.thinking.config.enabled() &&
                              !each->menu.non_thinking.config.enabled(),
                          "per request: MTP loaded for thinking, the default plain");
    }
    // Nothing shallower than one draft, nothing for plain decode, nothing without a profile.
    {
        using ninferno::product::served_shallower;
        const auto dflash_at = [](std::int32_t k) {
            ninferno::spec::SpecConfig c;
            c.mode = ninferno::spec::Mode::DFlash;
            c.k    = k;
            return c;
        };
        const auto subject = ninferno::product::speculation_subject(target, 0);
        failures += check(!served_shallower(subject, true, dflash_at(1), 1.5) &&
                              !served_shallower(subject, true, ninferno::spec::SpecConfig{}, 0) &&
                              !served_shallower(subject, true, dflash_at(3), 1.5),
                          "served_shallower ran below depth 1, for plain, or without a profile");
    }
    // A server whose choice does not fit runs the deepest depth that fits, with the same drafter:
    // one draft shallower, then depth 1, then halving between them, and the depth it returns is the
    // one built last; nothing when depth 1 does not fit.
    {
        using ninferno::product::deepest_fitting_shallower;
        using ninferno::product::ServedSpeculation;
        std::vector<std::int32_t> offered;
        const auto shallower = [](const ninferno::spec::SpecConfig& config, double floor) {
            std::optional<ServedSpeculation> out;
            if (config.k <= 1) { return out; }
            out.emplace();
            out->menu.primary.config   = config;
            out->menu.primary.config.k = config.k - 1;
            out->menu.primary.floor    = floor;
            return out;
        };
        const auto fits_at_most = [&](std::int32_t depth) {
            return [&offered, depth](const ServedSpeculation& candidate) {
                offered.push_back(candidate.menu.primary.config.k);
                return candidate.menu.primary.config.k <= depth;
            };
        };
        ninferno::spec::MenuChoice tried;
        tried.config.mode = ninferno::spec::Mode::Mtp;
        tried.config.k    = 6;
        tried.floor       = 1.4;

        const auto three = deepest_fitting_shallower(tried, shallower, fits_at_most(3));
        failures += check(three && three->menu.primary.config.k == 3 &&
                              three->menu.primary.config.mode == ninferno::spec::Mode::Mtp &&
                              offered == std::vector<std::int32_t>{5, 1, 3, 4, 3},
                          "deepest_fitting_shallower: 5 no, 1 and 3 fit, 4 no, 3 built again");
        offered.clear();
        const auto five = deepest_fitting_shallower(tried, shallower, fits_at_most(5));
        failures += check(five && five->menu.primary.config.k == 5 &&
                              offered == std::vector<std::int32_t>{5},
                          "deepest_fitting_shallower: a near miss takes one build");
        offered.clear();
        failures += check(!deepest_fitting_shallower(tried, shallower, fits_at_most(0)) &&
                              offered == std::vector<std::int32_t>{5, 1},
                          "deepest_fitting_shallower: depth 1 refused, then nothing");
        // From a pick at depth 16 (mtp:15 + 1): a handful of builds, not one per depth.
        tried.config.k = 16;
        for (std::int32_t fitting = 1; fitting <= 15; ++fitting) {
            offered.clear();
            const auto deepest = deepest_fitting_shallower(tried, shallower, fits_at_most(fitting));
            failures += check(deepest && deepest->menu.primary.config.k == fitting &&
                                  offered.back() == fitting && offered.size() <= 7,
                              "deepest_fitting_shallower from depth 16: depth " +
                                  std::to_string(fitting) + " in at most 7 builds, built last");
        }
    }
    // One draft shallower than a depth that does not fit: the profile's drafter for that mode, and
    // a watchdog floor for the shallower depth from the floors measured around it.
    {
        using ninferno::product::shallower_floor;
        using ninferno::product::shallower_profile;
        const auto near = [](double a, double b) { return a > b - 1e-9 && a < b + 1e-9; };
        failures += check(near(shallower_floor({{2, 1.52}, {7, 2.14}}, 6), 1.52 + 0.8 * 0.62) &&
                              near(shallower_floor({{7, 2.14}, {6, 1.9}}, 6), 1.9) &&
                              near(shallower_floor({{7, 2.14}}, 6), 1.0 + 1.14 * 6.0 / 7.0) &&
                              near(shallower_floor({{2, 1.5}}, 4), 2.0) &&
                              shallower_floor({{7, 0.0}}, 6) == 0.0 &&
                              shallower_floor({{7, 1.0}}, 6) == 0.0 &&
                              near(shallower_floor({{2, 0.9}, {7, 2.14}}, 6),
                                   1.0 + 1.14 * 6.0 / 7.0) &&
                              shallower_floor({}, 6) == 0.0,
                          "shallower_floor: measured, interpolated, scaled, none; floors of 1 or "
                          "less are no measurement");

        // A request that names its own depth (ninferno.draft_tokens): the floor measured at that
        // depth, else interpolated; the menu's shallower depths as its step-down; 0 is plain.
        using ninferno::product::request_speculation_at;
        ninferno::spec::SpeculationMenu menu;
        menu.mode                   = ninferno::spec::Mode::Mtp;
        menu.primary.config         = {.mode = ninferno::spec::Mode::Mtp, .k = 5};
        menu.primary.floor          = 2.4;
        menu.thinking               = menu.primary;
        menu.overall.config         = {.mode = ninferno::spec::Mode::Mtp, .k = 2};
        menu.overall.floor          = 1.5;
        menu.non_thinking           = menu.overall;
        const auto at5              = request_speculation_at(menu, 5, 9.0);
        const auto at3              = request_speculation_at(menu, 3, 9.0);
        const auto at7              = request_speculation_at(menu, 7, 9.0);
        const auto at0              = request_speculation_at(menu, 0, 9.0);
        ninferno::spec::SpeculationMenu plain;
        const auto plain3           = request_speculation_at(plain, 3, 1.7);
        failures += check(at5.draft_tokens == 5 && near(at5.acceptance_floor, 2.4) &&
                              at5.step_down.size() == 1 && at5.step_down[0].draft_tokens == 2 &&
                              near(at5.step_down[0].acceptance_floor, 1.5),
                          "a menu depth keeps its own floor and steps down to the shallower one");
        failures += check(at3.draft_tokens == 3 &&
                              near(at3.acceptance_floor, shallower_floor({{5, 2.4}, {2, 1.5}}, 3)) &&
                              at3.acceptance_floor < at5.acceptance_floor &&
                              at3.step_down.size() == 1 && at3.step_down[0].draft_tokens == 2,
                          "a depth between menu depths takes the interpolated floor, not the "
                          "deeper choice's");
        failures += check(at7.draft_tokens == 7 && at7.acceptance_floor > at5.acceptance_floor &&
                              at7.step_down.size() == 2 && at7.step_down[0].draft_tokens == 5,
                          "a deeper depth scales the floor up and steps down through every menu depth");
        failures += check(at0.draft_tokens == 0 && at0.step_down.empty(), "depth 0 is plain decode");
        failures += check(plain3.draft_tokens == 3 && near(plain3.acceptance_floor, 1.7) &&
                              plain3.step_down.empty(),
                          "a plain menu (explicit --spec) gives the engine's floor");

        const auto choice = [](ninferno::spec::Mode mode, std::int32_t k, const char* drafter,
                               double floor) {
            ninferno::spec::Choice c;
            c.config.mode            = mode;
            c.config.k               = k;
            c.drafter                = drafter;
            c.floor_tokens_per_round = floor;
            return c;
        };
        using ninferno::spec::Mode;
        ninferno::spec::Profile profile;
        profile.overall = profile.non_thinking = choice(Mode::DFlash, 7, "dflash", 2.14);
        profile.thinking                       = choice(Mode::DFlash, 5, "dflash", 1.9);
        profile.fit_fallback                   = choice(Mode::Mtp, 2, "mtp", 1.3);
        profile.served                         = ninferno::spec::ServedChoices{};

        const ninferno::spec::SpecConfig tried = profile.overall.config;
        const auto dflash6                     = shallower_profile(profile, tried, 2.14);
        failures +=
            check(dflash6 && dflash6->overall.config.k == 6 &&
                      dflash6->overall.drafter == "dflash" &&
                      near(dflash6->overall.floor_tokens_per_round, 1.9 + 0.5 * 0.24) &&
                      dflash6->thinking.config.k == 6 && dflash6->non_thinking.config.k == 6 &&
                      !dflash6->fit_fallback && !dflash6->served,
                  "DFlash k7 serves k6 everywhere with the floor between k5 and k7");

        // The fit fallback's MTP at k3 serves k2 with the fallback's drafter and its measured
        // floor.
        const ninferno::spec::SpecConfig mtp3 = choice(Mode::Mtp, 3, "", 0).config;
        const auto mtp2                       = shallower_profile(profile, mtp3, 1.6);
        failures += check(mtp2 && mtp2->overall.config.mode == Mode::Mtp &&
                              mtp2->overall.config.k == 2 &&
                              mtp2->overall.drafter == "mtp" &&
                              near(mtp2->overall.floor_tokens_per_round, 1.3),
                          "MTP k3 serves k2 with the fallback's drafter and floor");
        failures += check(!shallower_profile(profile, choice(Mode::DFlash2, 4, "", 0).config, 2) &&
                              !shallower_profile(profile, choice(Mode::DFlash, 1, "", 0).config,
                                                 1.5) &&
                              !shallower_profile(profile, ninferno::spec::SpecConfig{}, 0),
                          "no shallower profile for a mode it lacks, depth 1, or plain decode");
    }

    for (const char* kind : {"nemotron_h_mtp", "gemma4_assistant"}) {
        write_manifest(target, kind, "/drafters/head.ninferno");
        failures += check(mtp() == "/drafters/head.ninferno",
                          std::string("an attached ") + kind + " drafter drafts for --spec mtp");
        failures += check(dflash().empty(),
                          std::string("an attached ") + kind + " drafter is no DFlash drafter");
    }
    write_manifest(target, "nemotron_h_mtp", "/drafters/head.ninferno", "incompatible: vocabulary");
    failures += check(mtp().empty(), "an incompatible drafter is not used");
    write_manifest(target, "dflash", "/drafters/dflash.ninferno");
    failures += check(dflash() == "/drafters/dflash.ninferno" && mtp().empty(),
                      "a dflash drafter drafts for --spec dflash only");

    // Load bounds at depths the menu does not capture move to captured ones when the Engine
    // cannot afford their graphs: the deepest within the bound, else the shallowest captured.
    {
        ninferno::SpeculativeOptions options;
        options.backend              = SpeculativeBackend::DFlash;
        options.draft_tokens         = 7;
        options.request_draft_tokens = {2, 5, 11};
        options.load                 = {{.lanes = 2, .draft_tokens = 3},
                                        {.lanes = 3, .draft_tokens = 0},
                                        {.lanes = 4, .draft_tokens = 1},
                                        {.lanes = 5, .draft_tokens = 7}};
        failures +=
            check(ninferno::product::snap_load_to_captured(options, 8), "uncaptured bounds move");
        const auto& load = options.load;
        failures += check(load[0].draft_tokens == 2 && load[1].draft_tokens == 0 &&
                              load[2].draft_tokens == 2 && load[3].draft_tokens == 7,
                          "bounds move to 2, stay plain, move up to 2, stay at 7");
        failures += check(!ninferno::product::snap_load_to_captured(options, 8),
                          "captured bounds do not move");

        // A bound wider than the server's concurrency plans no graphs: it stays, and nothing moved
        // means no retry of the Engine.
        options.load = {{.lanes = 2, .draft_tokens = 5}, {.lanes = 5, .draft_tokens = 3}};
        failures += check(!ninferno::product::snap_load_to_captured(options, 4) &&
                              options.load[1].draft_tokens == 3,
                          "a bound beyond max_concurrency moved");
        failures += check(ninferno::product::snap_load_to_captured(options, 5) &&
                              options.load[1].draft_tokens == 2,
                          "a bound within max_concurrency did not move");
    }

    // A profile's table on the Engine: depths clamped to the engine's window, none on a plain one.
    {
        using ninferno::product::engine_load;
        const std::vector<ninferno::spec::LoadBound> table{{2, 7}, {3, 3}, {5, 0}};
        const auto clamped = engine_load(table, 5);
        failures += check(clamped.size() == 3 && clamped[0].lanes == 2 &&
                              clamped[0].draft_tokens == 5 && clamped[1].draft_tokens == 3 &&
                              clamped[2].lanes == 5 && clamped[2].draft_tokens == 0,
                          "engine_load clamps depths to the window and keeps lanes");
        failures += check(engine_load(table, 0).empty(), "a plain engine takes no bounds");
        const auto widths = engine_load(ninferno::spec::parse_load("2:7:block,3:3:drafts,5:0"), 7);
        failures += check(widths.size() == 3 &&
                              widths[0].draft_width == ninferno::DFlashDraftWidth::Block &&
                              widths[1].draft_width == ninferno::DFlashDraftWidth::Drafts &&
                              widths[2].draft_width == ninferno::DFlashDraftWidth::Default,
                          "engine_load carries a bound's draft width");

        // --spec auto drops a width its speculation does not run, with a note, rather than refuse
        // (the Engine refuses a width on an MTP round, and Qwen 3.5 refuses block).
        using ninferno::DFlashDraftWidth;
        using ninferno::product::fit_draft_widths;
        const auto named = [](SpeculativeBackend backend) {
            ninferno::SpeculativeOptions options;
            options.backend     = backend;
            options.draft_width = DFlashDraftWidth::Block;
            options.load = engine_load(ninferno::spec::parse_load("2:3:block,4:2:drafts"), 7);
            return options;
        };
        using ninferno::spec::engine_support;
        const ninferno::spec::EngineSupport dense_family = engine_support("dense_decoder");
        const ninferno::spec::EngineSupport qwen_family  = engine_support("qwen3_5_text");

        auto kept = named(SpeculativeBackend::DFlash);
        failures += check(dense_family.dflash_block_width &&
                              fit_draft_widths(kept, dense_family).empty() &&
                              kept.draft_width == DFlashDraftWidth::Block &&
                              kept.load[0].draft_width == DFlashDraftWidth::Block &&
                              kept.load[1].draft_width == DFlashDraftWidth::Drafts,
                          "a dense DFlash drafter runs both widths");
        auto qwen_block       = named(SpeculativeBackend::DFlash2);
        const auto qwen_notes = fit_draft_widths(qwen_block, qwen_family);
        failures += check(!qwen_family.dflash_block_width && qwen_notes.size() == 2 &&
                              qwen_block.draft_width == DFlashDraftWidth::Default &&
                              qwen_block.load[0].draft_width == DFlashDraftWidth::Default &&
                              qwen_block.load[1].draft_width == DFlashDraftWidth::Drafts &&
                              qwen_block.load[0].draft_tokens == 3,
                          "Qwen 3.5 drops block and keeps drafts, with notes");
        auto mtp_options = named(SpeculativeBackend::Mtp);
        failures += check(fit_draft_widths(mtp_options, dense_family).size() == 2 &&
                              mtp_options.draft_width == DFlashDraftWidth::Default &&
                              !ninferno::models::qwen3_5::detail::names_draft_width(mtp_options),
                          "an MTP pick or fit fallback drops every width");

        // A published table plain from three requests (Muse Glimmer 30B's gb203 table until
        // 2026-09-29) reaches SpeculativeOptions::load: two rows speculate at the profile's depth,
        // three and more decode plainly, and no speculative launch is planned wider than two rows.
        const std::vector<ninferno::spec::LoadBound> muse{{.lanes = 3, .depth = 0}};
        ninferno::SpeculativeOptions options;
        options.backend      = SpeculativeBackend::DFlash;
        options.draft_tokens = 3;
        options.load         = engine_load(muse, ninferno::product::speculative_window(options));
        namespace plan       = ninferno::models::qwen3_5::detail;
        failures += check(options.load.size() == 1 && options.load[0].lanes == 3 &&
                              options.load[0].draft_tokens == 0 &&
                              plan::speculation_load_valid(options),
                          "the Muse table reaches SpeculativeOptions::load as 3:0");
        constexpr auto unbounded = std::numeric_limits<std::uint32_t>::max();
        failures += check(plan::speculation_load_bound(options.load, 1) == unbounded &&
                              plan::speculation_load_bound(options.load, 2) == unbounded &&
                              plan::speculation_load_bound(options.load, 3) == 0 &&
                              plan::speculation_load_bound(options.load, 8) == 0,
                          "Muse: below the first entry no bound, from three rows plain");
        failures += check(plan::speculative_batch_limit(options.load, 8) == 2 &&
                              plan::speculative_batch_limit(options.load, 2) == 2 &&
                              plan::speculative_batch_limit({}, 8) == 8,
                          "no speculative launch from a bound of 0's lanes on");
        options.load = {{.lanes = 2, .draft_tokens = 3}, {.lanes = 4, .draft_tokens = 0}};
        failures += check(plan::speculation_load_bound(options.load, 3) == 3 &&
                              plan::speculation_load_valid(options),
                          "a step between two entries takes the lower one's bound");
        // The DFlash drafter's width per round: the whole block for one row, K + 1 columns from
        // two, unless a load bound or the options name one.
        const auto width = [&](DFlashDraftWidth forced, std::size_t rows) {
            return plan::dflash_draft_width(forced, options.load, rows);
        };
        failures += check(width(DFlashDraftWidth::Default, 1) == DFlashDraftWidth::Block &&
                              width(DFlashDraftWidth::Default, 2) == DFlashDraftWidth::Drafts &&
                              width(DFlashDraftWidth::Default, 8) == DFlashDraftWidth::Drafts &&
                              !plan::names_draft_width(options),
                          "the default draft width: block at one row, drafts from two");
        options.load = {{.lanes = 2, .draft_tokens = 3, .draft_width = DFlashDraftWidth::Block},
                        {.lanes = 4, .draft_tokens = 3}};
        failures +=
            check(width(DFlashDraftWidth::Default, 1) == DFlashDraftWidth::Block &&
                      width(DFlashDraftWidth::Default, 3) == DFlashDraftWidth::Block &&
                      width(DFlashDraftWidth::Default, 4) == DFlashDraftWidth::Drafts &&
                      width(DFlashDraftWidth::Drafts, 1) == DFlashDraftWidth::Drafts &&
                      width(DFlashDraftWidth::Block, 8) == DFlashDraftWidth::Block &&
                      plan::names_draft_width(options) && plan::speculation_load_valid(options),
                  "a bound's draft width applies to its rows; the options' to every round");
        options.load        = {};
        options.draft_width = DFlashDraftWidth::Drafts;
        failures += check(plan::names_draft_width(options), "a forced draft width is named");
        options.draft_width = DFlashDraftWidth::Default;
        for (const std::vector<ninferno::SpeculationLoad>& bad :
             {std::vector<ninferno::SpeculationLoad>{{.lanes = 1, .draft_tokens = 2}},
              std::vector<ninferno::SpeculationLoad>{{.lanes = 2, .draft_tokens = 0},
                                                   {.lanes = 3, .draft_tokens = 2}},
              std::vector<ninferno::SpeculationLoad>{{.lanes = 2, .draft_tokens = 4}}}) {
            options.load = bad;
            failures += check(!plan::speculation_load_valid(options),
                              "one-lane, after-plain and wider-than-window bounds are refused");
        }

        // The batches each launch window runs: Qwen3.6 on gb203, menu 2,5,7,11 with 2:3 at C=8
        // (depth 3 from two lanes). The deeper windows run one row only; 2 every batch, 3 from 2.
        const auto batches = [](std::initializer_list<std::uint32_t> list) {
            std::uint32_t mask = 0;
            for (const std::uint32_t batch : list) { mask |= 1U << (batch - 1U); }
            return mask;
        };
        // Windows of chains alone: each its drafts and the smallest batch its graphs cover.
        const auto chains =
            [](std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> list) {
                std::vector<plan::LaunchWindowShape> out;
                for (const auto& [drafts, first] : list) {
                    out.push_back({.drafts = drafts, .min_batch = first});
                }
                return out;
            };
        const std::vector<std::uint32_t> qwen =
            plan::launch_window_batches(chains({{2, 1}, {3, 2}, {5, 1}, {7, 1}, {11, 1}}),
                                        {{.lanes = 2, .draft_tokens = 3}}, 8, 8);
        failures += check(qwen == std::vector<std::uint32_t>{batches({1, 2, 3, 4, 5, 6, 7, 8}),
                                                             batches({2, 3, 4, 5, 6, 7, 8}),
                                                             batches({1}), batches({1}),
                                                             batches({1})},
                          "2:3 at C=8: windows 5, 7 and 11 run one row only");
        // Unbounded: every window every batch from its own first.
        const std::vector<std::uint32_t> unbounded_masks =
            plan::launch_window_batches(chains({{2, 1}, {5, 1}}), {}, 4, 4);
        failures += check(unbounded_masks == std::vector<std::uint32_t>{batches({1, 2, 3, 4}),
                                                                        batches({1, 2, 3, 4})},
                          "without bounds every window runs every batch");
        // Gemma 4 31B on gb202 (2:7,3:3,5:5, menu 3,7): a launch of 3 or 4 rows in a step of 5
        // rows or more runs depth 5, whose graphs start at 5 rows, so it takes window 7; a bound
        // of 0 at 7 lanes ends every window at 6 rows.
        const std::vector<std::uint32_t> gemma =
            plan::launch_window_batches(chains({{3, 1}, {5, 5}, {7, 1}}),
                                        {{.lanes = 2, .draft_tokens = 7},
                                         {.lanes = 3, .draft_tokens = 3},
                                         {.lanes = 5, .draft_tokens = 5},
                                         {.lanes = 7, .draft_tokens = 0}},
                                        8, 6);
        failures += check(gemma == std::vector<std::uint32_t>{batches({1, 2, 3, 4, 5, 6}),
                                                              batches({5, 6}),
                                                              batches({1, 2, 3, 4})},
                          "a non-monotone table keeps the windows its bounds reach at each batch");
        // The copy window (15 drafts) runs one row to four, the launches' load bound
        // notwithstanding (#1559), and that of one row's copy alone the batch of one: the same 2:3
        // table at C=8 with copy rounds.
        std::vector<plan::LaunchWindowShape> with_copies = chains({{2, 1}, {3, 2}, {15, 1}});
        with_copies.back().rows                          = batches({1, 2, 3, 4});
        with_copies.back().copies                        = true;
        with_copies.push_back({.drafts = 63, .rows = 1U, .copies = true, .alone = true});
        const std::vector<std::uint32_t> copying =
            plan::launch_window_batches(with_copies, {{.lanes = 2, .draft_tokens = 3}}, 8, 8);
        failures +=
            check(copying == std::vector<std::uint32_t>{batches({1, 2, 3, 4, 5, 6, 7, 8}),
                                                        batches({2, 3, 4, 5, 6, 7, 8}),
                                                        batches({1, 2, 3, 4}), batches({1})},
                  "the copy window runs up to four rows, a copy alone one row's");
        failures += check(plan::window_runs_batch(batches({2}), 2) &&
                              !plan::window_runs_batch(batches({2}), 1) &&
                              !plan::window_runs_batch(batches({2}), 0),
                          "a window mask holds its batches only");

        // Every speculative launch the decode step can make finds its window, and that window's
        // mask holds the launch's batch (launch_mtp throws otherwise): menus x load tables x
        // concurrency, each step of `rows` rows launching `batch` of them (the rest plain) at
        // every depth up to the step's bound (the engine's window when unbounded). The window is
        // checked against its definition, not against launch_window_of's own loop: windows
        // ascend, it covers the depth and the batch, and no narrower one does; it verifies as many
        // side drafts as its depth has at that batch. The layouts do not depend on the backend
        // (the options below say MTP), so the launches hold for MTP and DFlash alike.
        const auto covers = [](const plan::LaunchWindowShape& shape, std::uint32_t depth,
                               std::uint32_t batch) {
            return shape.drafts - shape.sides >= depth && shape.min_batch <= batch &&
                   ((shape.rows >> (batch - 1U)) & 1U) != 0;
        };
        const auto launches_hold = [&](const ninferno::SpeculativeOptions& speculative,
                                       std::uint32_t concurrency) {
            const auto shapes = plan::launch_window_shapes(speculative, concurrency);
            std::uint32_t deepest = 0; // the last window's chain
            std::uint32_t rows_of = 0; // the batches of the windows so far of that chain
            std::uint32_t sides   = 0;
            for (const plan::LaunchWindowShape& shape : shapes) {
                const std::uint32_t chain = shape.drafts - shape.sides;
                if (chain < deepest) { return -1; }
                // One chain's windows differ in their side drafts and share no batch.
                if (chain == deepest && ((rows_of & shape.rows) != 0 || shape.sides <= sides)) {
                    return -1;
                }
                rows_of = chain == deepest ? rows_of | shape.rows : shape.rows;
                deepest = chain;
                sides   = shape.sides;
            }
            // The window a launch takes, by its definition.
            const auto narrowest = [&](std::size_t w, std::uint32_t depth, std::uint32_t batch) {
                bool ok = covers(shapes[w], depth, batch);
                for (std::size_t v = 0; v < w; ++v) { ok = ok && !covers(shapes[v], depth, batch); }
                return ok;
            };
            const std::uint32_t limit =
                shapes.empty() ? 0U : plan::speculative_batch_limit(speculative.load, concurrency);
            const auto masks =
                plan::launch_window_batches(shapes, speculative.load, concurrency, limit);
            std::uint32_t launches = 0;
            for (std::uint32_t rows = 1; rows <= concurrency; ++rows) {
                const std::uint32_t bound =
                    shapes.empty()
                        ? 0U
                        : std::min(plan::speculation_load_bound(speculative.load, rows), deepest);
                for (std::uint32_t batch = 1; batch <= std::min(rows, limit); ++batch) {
                    for (std::uint32_t depth = 1; depth <= bound; ++depth) {
                        const auto w = plan::launch_window_of(shapes, depth, batch);
                        if (!w || !narrowest(*w, depth, batch) ||
                            !plan::window_runs_batch(masks.at(*w), batch) ||
                            shapes[*w].sides !=
                                plan::side_draft_columns(
                                    speculative, shapes[*w].drafts - shapes[*w].sides, batch)) {
                            return -1;
                        }
                        ++launches;
                    }
                }
            }
            return static_cast<int>(launches);
        };
        using Load                    = std::vector<ninferno::SpeculationLoad>;
        const std::vector<Load> loads = {
            {},
            {{.lanes = 2, .draft_tokens = 3}},
            {{.lanes = 2, .draft_tokens = 3}, {.lanes = 3, .draft_tokens = 0}},
            {{.lanes = 2, .draft_tokens = 7},
             {.lanes = 3, .draft_tokens = 3},
             {.lanes = 5, .draft_tokens = 5},
             {.lanes = 7, .draft_tokens = 0}},
            {{.lanes = 3, .draft_tokens = 1},
             {.lanes = 4, .draft_tokens = 2},
             {.lanes = 6, .draft_tokens = 0}},
            {{.lanes = 2, .draft_tokens = 0}},
            {{.lanes = 2, .draft_tokens = 5}, {.lanes = 4, .draft_tokens = 2}},
            {{.lanes = 3, .draft_tokens = 3}, {.lanes = 5, .draft_tokens = 4}}};
        const std::vector<std::vector<std::uint32_t>> menus = {{7}, {2, 5, 7, 11}, {3, 7}, {1, 4}};
        // Side drafts: none; at one row only; falling with the rows, at depths of a menu and of a
        // bound; the same at every batch.
        using Sides                     = std::vector<ninferno::SideDrafts>;
        const std::vector<Sides> beside = {{},
                                           {{.draft_tokens = 7, .rows = 1, .columns = 8}},
                                           {{.draft_tokens = 5, .rows = 1, .columns = 10},
                                            {.draft_tokens = 5, .rows = 2, .columns = 2},
                                            {.draft_tokens = 5, .rows = 3, .columns = 2},
                                            {.draft_tokens = 3, .rows = 2, .columns = 4},
                                            {.draft_tokens = 3, .rows = 4, .columns = 1}},
                                           {{.draft_tokens = 4, .rows = 1, .columns = 3},
                                            {.draft_tokens = 4, .rows = 2, .columns = 3}}};
        int walked                      = 0;
        bool held                       = true;
        for (const auto& menu : menus) {
            for (const Load& load : loads) {
                for (const Sides& sides : beside) {
                    for (std::uint32_t concurrency = 1; concurrency <= 8; ++concurrency) {
                        ninferno::SpeculativeOptions speculative;
                        speculative.request_draft_tokens.assign(menu.begin(), menu.end() - 1);
                        speculative.backend      = SpeculativeBackend::Mtp;
                        speculative.draft_tokens = menu.back();
                        speculative.load         = load;
                        speculative.side_drafts  = sides;
                        if (!plan::speculation_load_valid(speculative)) { continue; }
                        const int launches = launches_hold(speculative, concurrency);
                        held               = held && launches >= 0;
                        walked += launches > 0 ? 1 : 0;
                    }
                }
            }
        }
        failures += check(held && walked > 400, "a launch's window does not run its batch (" +
                                                    std::to_string(walked) + " layouts walked)");
        // A depth one bound asks, between two that ask for more, has graphs for its own lanes only:
        // four chains of depth 3 fill a tile of 16 columns, five of depth 4 pay again (Gemma 4 26B,
        // RTX 4070 Ti SUPER). Past them a launch takes the next wider window.
        ninferno::SpeculativeOptions dipping;
        dipping.backend      = SpeculativeBackend::Mtp;
        dipping.draft_tokens = 4;
        dipping.load         = {{.lanes = 4, .draft_tokens = 3}, {.lanes = 5, .draft_tokens = 4}};
        const auto dipping_shapes = plan::launch_window_shapes(dipping, 8);
        failures += check(
            dipping_shapes.size() == 2 && dipping_shapes[0].drafts == 3 &&
                dipping_shapes[0].min_batch == 4 &&
                plan::launch_window_batches(dipping_shapes, dipping.load, 8, 8) ==
                    std::vector<std::uint32_t>{batches({4}), batches({1, 2, 3, 4, 5, 6, 7, 8})} &&
                plan::launch_window_of(dipping_shapes, 3, 4) == 0U &&
                plan::launch_window_of(dipping_shapes, 3, 5) == 1U,
            "a bound's depth is captured for the lanes it holds for");
        // One request: every depth from one row, every window runs batch 1 only.
        ninferno::SpeculativeOptions single;
        single.backend              = SpeculativeBackend::DFlash;
        single.draft_tokens         = 7;
        single.request_draft_tokens = {3};
        single.load                 = {{.lanes = 2, .draft_tokens = 3}};
        failures += check(
            launches_hold(single, 1) == 7 && plan::launch_window_shapes(single, 1).size() == 2 &&
                plan::launch_window_batches(chains({{3, 1}, {7, 1}}), single.load, 1, 1) ==
                    std::vector<std::uint32_t>{batches({1}), batches({1})},
            "C=1: both windows run one row, every depth finds one");
        // Plain decode: no windows, no masks, no launch.
        const ninferno::SpeculativeOptions none;
        failures +=
            check(plan::launch_window_shapes(none, 4).empty() &&
                      plan::launch_window_batches({}, {}, 4, 4).empty() &&
                      !plan::launch_window_of(std::vector<plan::LaunchWindowShape>{}, 1, 1) &&
                      launches_hold(none, 4) == 0,
                  "an empty window list plans and finds nothing");

        // Stopped rows ride at the width of the window the launch takes: menu 3,7 with 4:5 at C=8
        // (depth 5 captured from four rows). A drafting row at depth 5 in a launch of three rows
        // takes window 7 (width 8), in one of four window 5 (width 6).
        ninferno::SpeculativeOptions riding;
        riding.backend              = SpeculativeBackend::Mtp;
        riding.draft_tokens         = 7;
        riding.request_draft_tokens = {3};
        riding.load                 = {{.lanes = 4, .draft_tokens = 5}};
        const auto shapes           = plan::launch_window_shapes(riding, 8);
        const auto three            = plan::launch_window_of(shapes, 5, 3);
        const auto four             = plan::launch_window_of(shapes, 5, 4);
        failures += check(shapes.size() == 3 && shapes[1].drafts == 5 &&
                              shapes[1].min_batch == 4 && three == 2U && four == 1U &&
                              !plan::launch_window_of(shapes, 8, 4),
                          "depth 5 takes window 7 below four rows and window 5 from four");
        failures += check(plan::stopped_rows_ride(shapes, *three, 2, 16) &&
                              !plan::stopped_rows_ride(shapes, *three, 2, 15) &&
                              plan::stopped_rows_ride(shapes, *four, 2, 12) &&
                              !plan::stopped_rows_ride(shapes, *four, 3, 16),
                          "stopped rows ride within the columns of the launch's own window");

        // Copy rounds (ngram_draft_tokens): MTP 3 at C=4 with 2:2 adds the copy window 15 last,
        // from one row; a depth-3 row still takes window 3, a 15-token copy the copy window. Under
        // the bound of 2 from two rows only batch 1 runs the copy window. DFlash has no copy
        // window.
        ninferno::SpeculativeOptions copies;
        copies.backend            = SpeculativeBackend::Mtp;
        copies.draft_tokens       = 3;
        copies.load               = {{.lanes = 2, .draft_tokens = 2}};
        copies.ngram_draft_tokens = 15;
        const auto copy_shapes    = plan::launch_window_shapes(copies, 4);
        failures += check(copy_shapes.size() == 3 && copy_shapes[0].drafts == 2 &&
                              copy_shapes[1].drafts == 3 && copy_shapes[2].drafts == 15 &&
                              copy_shapes[2].min_batch == 1 &&
                              plan::launch_window_of(copy_shapes, 3, 1) == 1U &&
                              plan::launch_window_of(copy_shapes, 15, 1) == 2U,
                          "the copy window comes last, from one row");
        failures += check(plan::launch_window_batches(copy_shapes, copies.load, 4, 4).back() ==
                              batches({1, 2, 3, 4}),
                          "a load bound below the copy window does not keep rows from it");
        failures += check(
            plan::launch_window_batches(plan::launch_window_shapes(copies, 8), copies.load, 8, 8)
                    .back() == batches({1, 2, 3, 4}),
            "past four rows no start keeps the copy window's graphs");
        // Past fifteen drafts a copy is one row's alone: a window more, after the tree's, that no
        // depth takes and whose columns one row finds in the frames of all of them.
        ninferno::SpeculativeOptions longer = copies;
        longer.ngram_draft_tokens           = 63;
        const auto alone_shapes             = plan::launch_window_shapes(longer, 4);
        failures += check(
            alone_shapes.size() == 4 && alone_shapes[2].drafts == 15 && !alone_shapes[2].alone &&
                alone_shapes[3].drafts == 63 && alone_shapes[3].alone && alone_shapes[3].copies &&
                plan::window_chain(alone_shapes[3]) == 63 &&
                plan::launch_window_of(alone_shapes, 15, 1) == 2U &&
                !plan::launch_window_of(alone_shapes, 16, 1) &&
                plan::launch_window_batches(alone_shapes, copies.load, 4, 4).back() == batches({1}),
            "one row's copy alone has the last window");
        ninferno::SpeculativeOptions dflash_copies = copies;
        dflash_copies.backend                    = SpeculativeBackend::DFlash;
        failures += check(plan::launch_window_shapes(dflash_copies, 4).back().drafts == 3,
                          "a DFlash engine has no copy window");
        // A DFlash2 drafter drafts the deepest depth in it, beside its copies; the depths and the
        // batches of the other windows are what they are without it.
        dflash_copies.backend      = SpeculativeBackend::DFlash2;
        const auto dflash2_shapes  = plan::launch_window_shapes(dflash_copies, 4);
        const auto dflash2_batches = plan::launch_window_batches(dflash2_shapes, copies.load, 4, 4);
        failures += check(
            dflash2_shapes.size() == 3 && dflash2_shapes[2].drafts == 15 &&
                plan::window_chain(dflash2_shapes[2]) == 3 && dflash2_shapes[2].min_batch == 1 &&
                plan::launch_window_of(dflash2_shapes, 3, 1) == 1U &&
                dflash2_batches[0] == batches({2, 3, 4}) && dflash2_batches[1] == batches({1}) &&
                dflash2_batches[2] == batches({1, 2, 3, 4}),
            "a DFlash2 engine's copy window runs up to four rows beside its depths");
        // Without side drafts its rounds choose no columns: one row's copy alone, at any length.
        dflash_copies.side_draft_tokens = 0;
        for (const std::uint32_t copied : {8U, 63U}) {
            dflash_copies.ngram_draft_tokens = copied;
            const auto chains                = plan::launch_window_shapes(dflash_copies, 4);
            failures += check(chains.size() == 3 && chains[1].drafts == 3 && !chains[1].copies &&
                                  chains[2].drafts == copied && chains[2].alone &&
                                  chains[2].copies && plan::window_chain(chains[2]) == copied &&
                                  plan::launch_window_batches(chains, copies.load, 4, 4).back() ==
                                      batches({1}),
                              "a DFlash2 engine without side drafts verifies a copy alone");
        }

        // Side drafts (SpeculativeOptions::side_drafts): MTP 5 at C=4 with ten of them for one
        // row, two for two and three, and copy rounds. Depth 5 has a window for each number of
        // them, fewest first; a launch takes its batch's. The copy window follows, chains only.
        ninferno::SpeculativeOptions beside_chains;
        beside_chains.backend            = SpeculativeBackend::Mtp;
        beside_chains.draft_tokens       = 5;
        beside_chains.ngram_draft_tokens = 15;
        beside_chains.side_drafts        = {{.draft_tokens = 5, .rows = 1, .columns = 10},
                                            {.draft_tokens = 5, .rows = 2, .columns = 2},
                                            {.draft_tokens = 5, .rows = 3, .columns = 2}};
        const auto side_shapes           = plan::launch_window_shapes(beside_chains, 4);
        const auto shaped = [&](std::size_t w, std::uint32_t drafts, std::uint32_t sides,
                                std::uint32_t first, std::uint32_t rows) {
            return side_shapes[w].drafts == drafts && side_shapes[w].sides == sides &&
                   side_shapes[w].min_batch == first && side_shapes[w].rows == rows;
        };
        failures += check(side_shapes.size() == 4 && shaped(0, 5, 0, 4, batches({4})) &&
                              shaped(1, 7, 2, 2, batches({2, 3})) &&
                              shaped(2, 15, 10, 1, batches({1})) && side_shapes[3].drafts == 15 &&
                              side_shapes[3].sides == 0 && side_shapes[3].min_batch == 1,
                          "a depth has a window for each number of side drafts");
        failures += check(plan::launch_window_of(side_shapes, 5, 1) == 2U &&
                              plan::launch_window_of(side_shapes, 4, 1) == 2U &&
                              plan::launch_window_of(side_shapes, 5, 3) == 1U &&
                              plan::launch_window_of(side_shapes, 1, 4) == 0U &&
                              plan::launch_window_of(side_shapes, 6, 1) == 3U,
                          "a launch takes its batch's window, a longer chain the copy window");
        failures += check(plan::launch_window_batches(side_shapes, {}, 4, 4) ==
                              std::vector<std::uint32_t>{batches({4}), batches({2, 3}),
                                                         batches({1}), batches({1, 2, 3, 4})},
                          "each window runs its own batches, the copy window up to four rows");
        // A count asked for goes to every depth and batch, as much of it as fits; a DFlash engine
        // has none, nor has a depth of 15.
        ninferno::SpeculativeOptions counted = beside_chains;
        counted.side_draft_tokens            = 12;
        counted.load                         = {{.lanes = 3, .draft_tokens = 2}};
        const auto counted_shapes            = plan::launch_window_shapes(counted, 4);
        failures +=
            check(counted_shapes.size() == 3 && counted_shapes[0].drafts == 14 &&
                      counted_shapes[0].sides == 12 && counted_shapes[0].min_batch == 3 &&
                      counted_shapes[1].drafts == 15 && counted_shapes[1].sides == 10 &&
                      counted_shapes[2].sides == 0 && plan::side_draft_columns(counted, 15, 1) == 0,
                  "a count of side drafts holds at every depth and batch");
        counted.side_draft_tokens = 0;
        failures += check(plan::launch_window_shapes(counted, 4)[1].drafts == 5,
                          "--side-drafts off beats what the products chose");
        ninferno::SpeculativeOptions masked = beside_chains;
        masked.backend                      = SpeculativeBackend::DFlash;
        failures += check(plan::launch_window_shapes(masked, 4).size() == 1 &&
                              plan::launch_window_shapes(masked, 4)[0].drafts == 5,
                          "side drafts are MTP's");

        // Chains that stop themselves (SpeculativeOptions::sure_chains): one row's launches have a
        // window for every depth to the entry's most, beside the load bound's for more rows; the
        // rows of an entry past the engine's count for nothing.
        ninferno::SpeculativeOptions stopping;
        stopping.backend            = SpeculativeBackend::Mtp;
        stopping.draft_tokens       = 3;
        stopping.load               = {{.lanes = 2, .draft_tokens = 2}};
        stopping.ngram_draft_tokens = 0;
        stopping.side_draft_tokens  = 0;
        stopping.sure_chains        = {{.rows = 1, .most = 5, .floor = 0.7F},
                                       {.rows = 8, .most = 5, .floor = 0.7F}};
        const auto stop_shapes      = plan::launch_window_shapes(stopping, 4);
        const auto stop_batches =
            plan::launch_window_batches(stop_shapes, stopping.load, 4, 4, stopping.sure_chains);
        failures +=
            check(stop_shapes.size() == 5 && plan::launch_window_of(stop_shapes, 1, 1) == 0U &&
                      plan::launch_window_of(stop_shapes, 2, 1) == 1U &&
                      plan::launch_window_of(stop_shapes, 5, 1) == 4U &&
                      plan::launch_window_of(stop_shapes, 1, 2) == 1U &&
                      stop_batches ==
                          std::vector<std::uint32_t>{batches({1}), batches({1, 2, 3, 4}),
                                                     batches({1}), batches({1}), batches({1})},
                  "a chain that stops itself has a window for each of its depths");
        failures += check(plan::sure_chains_of(stopping.sure_chains, 1)->most == 5 &&
                              plan::sure_chains_of(stopping.sure_chains, 2) == nullptr,
                          "only the rows an entry names stop their chains");
        ninferno::SpeculativeOptions filled = stopping;
        filled.side_draft_tokens            = ninferno::SpeculativeOptions::kSideDraftsAuto;
        filled.sure_chains[0] = {.rows = 1, .most = 9, .floor = 0.7F, .sides = {2, 0, 1}};
        filled.side_drafts    = {{.draft_tokens = 2, .rows = 1, .columns = 4},
                                 {.draft_tokens = 2, .rows = 2, .columns = 3},
                                 {.draft_tokens = 11, .rows = 1, .columns = 9}};
        failures += check(plan::side_draft_columns(filled, 1, 1) == 2 &&
                              plan::side_draft_columns(filled, 2, 1) == 0 &&
                              plan::side_draft_columns(filled, 3, 1) == 1 &&
                              plan::side_draft_columns(filled, 9, 1) == 0,
                          "a chain that stopped itself has the side drafts of its own length");
        failures += check(plan::side_draft_columns(filled, 2, 2) == 3 &&
                              plan::side_draft_columns(filled, 11, 1) == 4,
                          "a chain as deep as its launch has those of the launch, to 15 drafts");
        filled.side_draft_tokens = 3;
        failures += check(plan::side_draft_columns(filled, 1, 1) == 3,
                          "a number that was asked for goes before the price's");
        failures += check(ninferno::product::snap_load_to_captured(stopping, 4) &&
                              stopping.sure_chains.empty() &&
                              plan::launch_window_shapes(stopping, 4).size() == 1,
                          "a start short of graph memory drafts at its one depth");

        // Which places a row's columns hold: the likeliest to bring a token, a place's chance being
        // that the target takes every draft before it and then it (choose_draft_columns).
        {
            using plan::DraftStepChoices;
            using plan::SideDraft;
            std::array<ninferno::TokenId, plan::kMaximumRowDrafts> chain_out{};
            const auto choose_draft_columns =
                [&](const std::vector<DraftStepChoices>& of, std::uint32_t columns,
                    std::array<SideDraft, plan::kMaximumRowDrafts>& to,
                    const plan::CopyDrafts& copy = {}, bool beside = true) {
                    return plan::choose_draft_columns(of, copy, columns, beside, to, chain_out);
                };
            const std::vector<DraftStepChoices> steps{
                {{10, 11, 12, 13, 14, 15, 16, 17}, {0.5F, 0.25F, 0.125F, 0.0625F, 0, 0, 0, 0}},
                {{20, 21, 22, 23, 24, 25, 26, 27}, {0.5F, 0.5F, 0, 0, 0, 0, 0, 0}},
                {{30, 31, 32, 33, 34, 35, 36, 37}, {0.25F, 0.25F, 0.25F, 0.125F, 0.125F, 0, 0, 0}}};
            // The shares to the power 0.7, over their sum, times 0.93: 10 is taken in 0.42 rounds,
            // 11 in 0.26, 12 in 0.16, 13 in 0.10; 20 and 21 each in 0.42 x 0.465 = 0.194, the
            // chain's own first; 30, 31 and 32 in 0.194 x 0.22 = 0.043, 33 and 34 in 0.026; the
            // rest are impossible.
            const std::vector<SideDraft> expected{{11, 0}, {21, 1}, {12, 0}, {13, 0},
                                                  {31, 2}, {32, 2}, {33, 2}, {34, 2}};
            std::array<SideDraft, plan::kMaximumRowDrafts> out{};
            // Columns, and the drafts of the chain and beside it that take them.
            for (const auto& [columns, chain, sides] : {std::array{0U, 0U, 0U},
                                                        {1U, 1U, 0U},
                                                        {2U, 1U, 1U},
                                                        {3U, 2U, 1U},
                                                        {4U, 2U, 2U},
                                                        {6U, 2U, 4U},
                                                        {7U, 3U, 4U},
                                                        {9U, 3U, 6U},
                                                        {15U, 3U, 8U},
                                                        {40U, 3U, 8U}}) {
                out.fill({});
                const plan::DraftColumns got = choose_draft_columns(steps, columns, out);
                failures +=
                    check(got.chain == chain && got.sides == sides &&
                              std::equal(out.begin(), out.begin() + got.sides, expected.begin()),
                          "a row's columns hold the likeliest places of its draft tree");
            }
            // A sure drafter's chain keeps its columns; one step names one place.
            std::vector<DraftStepChoices> sure = steps;
            for (DraftStepChoices& step : sure) {
                step.probabilities = {0.999F, 0.001F, 0, 0, 0, 0, 0, 0};
            }
            failures += check(choose_draft_columns(sure, 3, out).chain == 3 &&
                                  choose_draft_columns({}, 15, out).chain == 0 &&
                                  choose_draft_columns({}, 15, out).sides == 0,
                              "a chain the drafter is sure of keeps its columns");
            std::vector<DraftStepChoices> unknown = steps;
            unknown[0].probabilities.fill(std::numeric_limits<float>::quiet_NaN());
            failures += check(choose_draft_columns(unknown, 15, out).chain == 3 &&
                                  choose_draft_columns(unknown, 15, out).sides == 0 &&
                                  choose_draft_columns(unknown, 2, out).chain == 2,
                              "a step without probabilities leaves the chain whole");
            // A copy is a second chain. Agreeing with a sure drafter it goes on past the
            // drafter's last step; where the drafter wavers and the copy has long held, the chain
            // is the copy's and the drafter's token stands beside it; a copy behind few equal
            // tokens of a request whose copies missed is at most a side draft; without side
            // drafts the likelier chain alone.
            const std::vector<ninferno::TokenId> agreeing{10, 20, 30, 41, 42, 43};
            const std::vector<ninferno::TokenId> leaving{10, 99, 98, 97, 96, 95};
            const auto verified = [&] {
                return std::vector<ninferno::TokenId>(chain_out.begin(), chain_out.begin() + 6);
            };
            plan::DraftColumns got = choose_draft_columns(sure, 6, out, {agreeing, 32, 0.1F});
            failures +=
                check(got.chain == 6 && got.sides == 0 && got.copied == 3 && verified() == agreeing,
                      "a copy goes on past the drafter's chain");
            std::vector<DraftStepChoices> wavers = steps;
            wavers[1].probabilities              = {0.5F, 0.3F, 0.2F, 0, 0, 0, 0, 0};
            got = choose_draft_columns(wavers, 7, out, {leaving, 32, 0.1F});
            failures += check(got.chain == 6 && got.sides == 1 && got.copied == 5 &&
                                  verified() == leaving && out[0] == SideDraft{20, 1},
                              "a copy that held takes the chain from a drafter that wavers");
            got = choose_draft_columns(sure, 6, out, {leaving, 3, 3.0F});
            failures += check(got.chain == 3 && got.copied == 0 && chain_out[1] == 20,
                              "a doubtful copy leaves a sure drafter its chain");
            got = choose_draft_columns(steps, 15, out, {leaving, 32, 0.1F}, false);
            failures += check(got.chain == 6 && got.sides == 0 && verified() == leaving,
                              "a row without side drafts takes the likelier chain alone");
            got = choose_draft_columns({}, 15, out, {leaving, 32, 0.1F});
            failures += check(got.chain == 6 && got.copied == 6 && verified() == leaving,
                              "a copy is a chain without a drafter");
            // What a request's copies did decides how far the next is believed.
            plan::CopyRecord record;
            const float fresh = record.miss();
            record.learn(agreeing, 32, agreeing);
            const float held = record.miss();
            record.learn(leaving, 32, agreeing);
            failures += check(fresh == plan::kCopyMiss && held < fresh && record.miss() > held &&
                                  record.missed == 1.0F,
                              "a request's copies are believed by what they did");
            const auto copied = [&](float miss) {
                const plan::CopyDrafts copy{agreeing, 32, miss};
                return plan::copy_tokens(copy, 15) - plan::copy_tokens(copy, 3);
            };
            failures += check(copied(0.0F) > 2.99F && copied(0.0F) <= 3.0F && copied(1.0F) < 2.9F &&
                                  plan::copy_tokens({agreeing, 32, 0.0F}, 0) == 1.0F,
                              "a copy promises the tokens past the launch's drafts");
            // Alone where it brings enough past the tree and past what a drafter brings anyway.
            const std::vector<ninferno::TokenId> passage(63, 7);
            const auto alone = [&](std::size_t length, std::uint32_t match, float miss) {
                return plan::copy_alone_pays({std::span(passage).first(length), match, miss}, 15,
                                             63);
            };
            failures += check(alone(63, 32, 0.1F) && alone(45, 32, 0.1F) && !alone(30, 32, 0.1F) &&
                                  !alone(5, 32, 0.0F) && !alone(63, 3, plan::kCopyMiss),
                              "a copy goes alone where it is long and holds");

            // Room: the launch's columns, within the places of the row's KV cache.
            using plan::draft_columns_room;
            failures += check(
                draft_columns_room(15, 100, 4096) == 15 && draft_columns_room(5, 100, 4096) == 5 &&
                    draft_columns_room(15, 240, 256) == 15 &&
                    draft_columns_room(15, 249, 256) == 6 &&
                    draft_columns_room(15, 254, 256) == 1 &&
                    draft_columns_room(15, 255, 256) == 0 && draft_columns_room(15, 300, 256) == 0,
                "a row's columns keep within the pages the request may map");
        }

        // The copy proposal: the continuation of the most recent occurrence of the longest
        // recurring suffix, at most `limit` tokens; nothing below the minimum match.
        {
            using ninferno::models::qwen3_5::detail::copy_proposal;
            using ninferno::models::qwen3_5::detail::copy_window_cost;
            // Nobody priced the round: a token and a half at one row, else rows^2 / 2 (#1559).
            failures +=
                check(copy_window_cost({}, 3, 1) == 1.5F && copy_window_cost({}, 3, 2) == 2.0F &&
                          copy_window_cost({}, 3, 4) == 8.0F && copy_window_cost({}, 3, 8) == 32.0F,
                      "copies of a round without a price follow the fixed rule");
            // Priced: the entry of the launch's rows and depth, of the nearest shallower depth for
            // a chain that went deeper, the fixed rule where no entry is as shallow or for its
            // rows.
            const std::vector<ninferno::CopyCosts> costs{{2, 1, 4.0F}, {4, 1, 2.5F}, {2, 2, 9.5F}};
            failures += check(
                copy_window_cost(costs, 2, 1) == 4.0F && copy_window_cost(costs, 3, 1) == 4.0F &&
                    copy_window_cost(costs, 9, 1) == 2.5F &&
                    copy_window_cost(costs, 2, 2) == 9.5F &&
                    copy_window_cost(costs, 1, 1) == 1.5F && copy_window_cost(costs, 2, 3) == 4.5F,
                "a launch takes the copy window where its copies pay for it");
            std::int32_t out[16] = {};
            // 1 2 3 4 5 6 | 9 | 1 2 3 4 5 6 | 7 8 | 3 4 5 6: suffix 3 4 5 6 recurs twice; the
            // most recent occurrence of the longest match (4) continues with 7 8 3 4 5 6.
            const std::vector<std::int32_t> h{1, 2, 3, 4, 5, 6, 9, 1, 2, 3,
                                              4, 5, 6, 7, 8, 3, 4, 5, 6};
            const auto n = copy_proposal(h, 3, 4, out);
            failures += check(n.tokens == 4 && n.match == 4 && out[0] == 7 && out[1] == 8 &&
                                  out[2] == 3 && out[3] == 4,
                              "a copy proposal follows the most recent longest match");
            // A longer match earlier wins over a shorter recent one: x 1 2 3 4 a | 4 b | 1 2 3 4.
            const std::vector<std::int32_t> l{0, 1, 2, 3, 4, 50, 4, 60, 1, 2, 3, 4};
            failures += check(copy_proposal(l, 2, 3, out).tokens == 3 && out[0] == 50 &&
                                  out[1] == 4 && out[2] == 60,
                              "the longest recurring suffix decides the copy");
            failures +=
                check(copy_proposal(l, 5, 3, out).tokens == 0 &&
                          copy_proposal(l, 2, 0, out).tokens == 0 &&
                          copy_proposal(std::vector<std::int32_t>{7}, 1, 3, out).tokens == 0,
                      "no copy below the minimum match, without a limit or a history");
        }
    }

    // A converted model without its speculation.json: the note on the missing manifest is kept
    // only when nothing resolves a profile.
    {
        namespace sp = ninferno::spec;
        namespace fx = ninferno::test::artifact_fixture;
        const sp::GpuKey gpu{{"gb202:170sm", "gb202", "sm120", "*"}, 31ULL << 30};
        const auto missing_note = [](const sp::ResolvedSpeculation& r) {
            return std::any_of(r.notes.begin(), r.notes.end(), [](const std::string& note) {
                return note.starts_with("no model.ninferno.speculation.json beside the artifact");
            });
        };
        // An artifact of `config` (no tokenizer: no vocabulary fingerprint) with an MTP head.
        const auto artifact_of = [](fx::Fixture& fixture, const nlohmann::json& config) {
            fixture.root["components"]["text"] = {{"config", config}};
            fixture.root["components"]["mtp"]  = {{"config", nlohmann::json::object()}};
            fixture.write();
            return fixture.entry;
        };
        // No registry entry of its shape: the built-in MTP drafter's default serves, and the
        // note is dropped; the resolution alone (spec) keeps it.
        {
            fx::Fixture fixture;
            const auto artifact = artifact_of(fixture, nlohmann::json::object());
            const auto alone =
                sp::resolve_speculation(artifact, sp::artifact_id_hex(artifact), gpu);
            failures +=
                check(!alone.found() && missing_note(alone) &&
                          alone.missing_manifest.find("no registry entry") != std::string::npos,
                      "nothing resolved: the missing manifest is not noted");
            const auto served = ninferno::product::speculation_subject(artifact, gpu).resolved;
            failures += check(served && served->basis == "builtin" && !missing_note(*served),
                              "the built-in drafter's default serves: the note is not dropped");
        }
        // A registry entry of its exact shape with a profile here: resolved, no note.
        bool entry_served = false;
        for (const sp::ModelEntry& entry : sp::Registry::builtin().models()) {
            const bool has_mtp =
                std::any_of(entry.drafters.begin(), entry.drafters.end(),
                            [](const sp::DrafterDecl& d) { return d.kind == "mtp"; });
            if (entry.engine != "qwen3_5" || !has_mtp || entry.geometry.hidden_size == 0 ||
                entry.geometry.num_hidden_layers == 0 || entry.geometry.vocab_size == 0) {
                continue;
            }
            fx::Fixture fixture;
            const auto artifact = artifact_of(
                fixture,
                {{"architectures", nlohmann::json::array({"Qwen3_5ForConditionalGeneration"})},
                 {"hidden_size", entry.geometry.hidden_size},
                 {"num_hidden_layers", entry.geometry.num_hidden_layers},
                 {"vocab_size", entry.geometry.vocab_size}});
            const auto r = sp::resolve_speculation(artifact, sp::artifact_id_hex(artifact), gpu);
            if (!r.found()) { continue; }
            entry_served = true;
            failures += check(!missing_note(r) && r.missing_manifest.empty(),
                              "a registry entry served: the missing manifest is still noted");
            break;
        }
        failures += check(entry_served, "no registry entry of an MTP shape resolved a profile");

        // A hub start's artifact (its directory names the repository and commit) without its
        // manifest, a quantization the lab did not measure: a sibling quantization of the same
        // repository answers, for the drafter this artifact carries (the built-in MTP; the DFlash2
        // measured beside it is not here). The repository arrives with its "@commit" from the
        // artifact's path (#1508).
        const auto* qwen = sp::Registry::builtin().by_id("qwen3.8-27b");
        if (qwen != nullptr) {
            const std::string commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502";
            fx::Fixture fixture;
            const std::filesystem::path root = fixture.directory;
            fixture.directory = root / "models--unsloth--Qwen3.8-27B-GGUF" / "ninferno" / commit;
            std::filesystem::create_directories(fixture.directory);
            fixture.entry = fixture.directory / "Qwen3.8-27B-UD-IQ4_XS.qwen3_5_bf16.ninferno";
            fixture.root["provenance"]["quant"] = "UD-IQ4_XS";
            const auto artifact                 = artifact_of(
                fixture,
                {{"architectures", nlohmann::json::array({"Qwen3_5ForConditionalGeneration"})},
                                 {"hidden_size", qwen->geometry.hidden_size},
                                 {"num_hidden_layers", qwen->geometry.num_hidden_layers},
                                 {"vocab_size", qwen->geometry.vocab_size}});
            sp::GpuKey ti{{"gb203:70sm", "gb203", "sm120", "*"}, 16ULL << 30};
            ti.own_keys  = 3;
            ti.streams   = 1;
            const auto r = sp::resolve_speculation(artifact, sp::artifact_id_hex(artifact), ti);
            failures += check(
                r.found() && r.source.starts_with("registry sibling unsloth/Qwen3.8-27B-GGUF") &&
                    r.profile.overall.config.mode == sp::Mode::Mtp,
                "a hub artifact without its manifest: its repository's sibling "
                "quantization, the MTP it carries (" +
                    r.profile.overall.config.label() + " from " + r.source + ")");
            std::error_code ec;
            std::filesystem::remove_all(fixture.directory, ec);
            fixture.directory = root;
        }
        // The same hub layout, UD-IQ3_XXS with its MTP head and DFlash2 drafter built in and no
        // manifest, at 8 streams (#1517): the lab's record of the model answers. Without the
        // repository the lookup skipped it and fell to another class's profile, plain decode at 8
        // streams.
        if (qwen != nullptr) {
            const std::string commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502";
            fx::Fixture fixture;
            const std::filesystem::path root = fixture.directory;
            fixture.directory = root / "models--unsloth--Qwen3.8-27B-GGUF" / "ninferno" / commit;
            std::filesystem::create_directories(fixture.directory);
            fixture.entry = fixture.directory / "Qwen3.8-27B-UD-IQ3_XXS.qwen3_5_bf16.ninferno";
            fixture.root["provenance"]["quant"]   = "UD-IQ3_XXS";
            fixture.root["components"]["dflash2"] = {{"config", nlohmann::json::object()}};
            const auto artifact                   = artifact_of(
                fixture,
                {{"architectures", nlohmann::json::array({"Qwen3_5ForConditionalGeneration"})},
                                   {"hidden_size", qwen->geometry.hidden_size},
                                   {"num_hidden_layers", qwen->geometry.num_hidden_layers},
                                   {"vocab_size", qwen->geometry.vocab_size}});
            sp::GpuKey ti{{"gb203:70sm", "gb203", "sm120", "*"}, 16ULL << 30};
            ti.own_keys  = 3;
            ti.streams   = 8;
            const auto r = sp::resolve_speculation(artifact, sp::artifact_id_hex(artifact), ti);
            failures += check(
                r.found() && r.source.starts_with("registry sibling unsloth/Qwen3.8-27B-GGUF ") &&
                    sp::drafting_modes(r.profile).contains(sp::Mode::DFlash2),
                "a hub artifact without its manifest at 8 streams: its "
                "model's record (" +
                    r.profile.overall.config.label() + " from " + r.source + ")");
            std::error_code ec;
            std::filesystem::remove_all(fixture.directory, ec);
            fixture.directory = root;
        }
    }

    std::filesystem::remove_all(dir);
    if (failures == 0) { std::cout << "product speculation: ok\n"; }
    return failures == 0 ? 0 : 1;
}
