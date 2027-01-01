// The configuration choice weighs every drafter a target carries (spec::ResolvedSpeculation::
// other_kinds), on the shipped registry's lab pairs but for one model's (kWithoutDFlash2): the
// Qwen3.8-27B GGUF's siblings measured with their MTP layers alone, the DFlash2 drafter the target
// carries resolves by itself, the drafter axis offers both, and the chosen one serves from its own
// resolution. Rounds priced as a start prices them (spec/analyzer_price.h). CPU.

#include "convert/drafters.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "product/plan/plan_speculation.h"
#include "product/speculation/speculation.h"
#include "runtime/engine/kv_capacity.h"
#include "spec/analyzer_price.h"
#include "spec/pairs.h"
#include "spec/profile.h"
#include "spec/registry.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace pr   = ninferno::product;
namespace spec = ninferno::spec;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

bool drafts_with(const spec::Profile& profile, spec::Mode mode) {
    return spec::drafting_modes(profile).contains(mode);
}

// The drafter axis's MTP option; nullopt when it offers none.
std::optional<pr::choice::DrafterOption> mtp_option_of(const pr::DrafterAxis& axis) {
    for (const auto& o : axis.options) {
        if (o.label.rfind("mtp:", 0) == 0) { return o; }
    }
    return std::nullopt;
}

void test_every_kind_carried() {
    pr::PlanSourceFacts facts;
    facts.model.model_type        = "qwen3_5_text";
    facts.model.architecture      = "qwen35";
    facts.model.hidden            = 5120;
    facts.shape.hidden_size       = 5120;
    facts.shape.num_hidden_layers = 64;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    const spec::GpuKey gpu = pr::gpu_key_of(
        pr::plan_device_of_stats("NVIDIA GeForce RTX 4090", 24ULL << 30, 8, 9, false, 0x2684, 128));
    const pr::SpeculationSubject subject = pr::planned_subject(
        pr::PlannedTarget{.repo          = "unsloth/Qwen3.8-27B-GGUF",
                          .facts         = facts,
                          .gguf          = true,
                          .with_drafters = true,
                          .quant         = "UD-Q4_K_M",
                          .commit        = "4ca720788d1e01f1bff70c033e0d0028fd02e502"},
        gpu);
    check(subject.resolved && subject.resolved->source.find("registry sibling") == 0 &&
              drafts_with(subject.resolved->profile, spec::Mode::Mtp) &&
              !drafts_with(subject.resolved->profile, spec::Mode::DFlash2),
          "the sibling's pair, measured with the MTP layers alone (" +
              (subject.resolved ? subject.resolved->source : std::string("unresolved")) + ")");
    const bool dflash2 =
        subject.resolved &&
        std::any_of(subject.resolved->other_kinds.begin(), subject.resolved->other_kinds.end(),
                    [](const auto& other) { return drafts_with(other.profile, spec::Mode::DFlash2); });
    check(dflash2, "the DFlash2 drafter it carries, resolved alone");

    const pr::DrafterAxis axis = pr::drafter_axis(subject, pr::SpeculationAsk{});
    std::string offered;
    for (const auto& o : axis.options) { offered += " " + o.label; }
    const auto offers = [&](const char* label) { return offered.find(label) != std::string::npos; };
    check(offers(" mtp:") && offers(" dflash2:"),
          "the drafter axis offers MTP and DFlash2 (offers:" + offered + ")");

    // The joint verify's scales follow the load table's depth in force (#303): bounds "2:1,3:k"
    // run depth 1 at two streams and the configuration's depth k at three (the last bound at or
    // below, not the least), each priced at its own configuration; streams below the first bound
    // run k, and a scale the profile lacks leaves its streams unpriced.
    {
        pr::SpeculationSubject bounded = subject;
        spec::Profile& profile         = bounded.resolved->profile;
        const spec::SpecConfig config  = spec::pick(profile, true).config;
        check(config.enabled() && config.k >= 2, "the sibling pair drafts MTP at depth 2 or more");
        spec::SpecConfig shallow = config;
        shallow.k                = 1;
        profile.load             = {spec::LoadBound{.lanes = 2, .depth = 1},
                                    spec::LoadBound{.lanes = 3, .depth = config.k}};
        // A table given as measured: one derived from the facts would be derived again for the
        // mode (subject_of_mode), from the scales below.
        profile.load_basis = "measured";
        profile.joint_scale.clear();
        profile.joint_scale[shallow.label()] = {{2, 0.5}, {3, 0.7}};
        profile.joint_scale[config.label()]  = {{2, 0.9}, {3, 0.25}, {4, 0.2}};
        const pr::DrafterAxis with_bounds    = pr::drafter_axis(bounded, pr::SpeculationAsk{});
        const auto mtp_option =
            std::find_if(with_bounds.options.begin(), with_bounds.options.end(),
                         [](const auto& o) { return o.label.rfind("mtp:", 0) == 0; });
        check(mtp_option != with_bounds.options.end(), "the bounded profile offers MTP");
        if (mtp_option != with_bounds.options.end()) {
            const auto& joint = mtp_option->joint;
            check(
                joint.size() == 3 && joint[0].streams == 2 && joint[0].scale == 0.5 &&
                    joint[1].streams == 3 && joint[1].scale == 0.25 && joint[2].streams == 4 &&
                    joint[2].scale == 0.2,
                "the scale of each streams count is its depth in force's: 1 at two, k from three");
        }
    }
    // A default the Engine cannot run: here it runs MTP one draft shallower than the pair's
    // choice, so the profile's served choice replaces it (Profile::served). The option is what
    // runs: its gain, its load bound's depth and gain and its joint price are the served
    // configuration's, never the rejected default's; a served choice published without its
    // speeds is not measured (and not priced), whatever the rejected default measured.
    {
        pr::SpeculationSubject restricted     = subject;
        spec::Profile& profile                = restricted.resolved->profile;
        const spec::SpecConfig rejected       = spec::pick(profile, true).config;
        restricted.support.mtp_depth          = rejected.k - 1;
        const pr::SpeculationSubject mtp_only = pr::subject_of_mode(restricted, spec::Mode::Mtp);
        const spec::Choice served =
            spec::pick(pr::served_choices(mtp_only.resolved->profile), true);
        check(served.config.mode == spec::Mode::Mtp && served.config.k >= 1 &&
                  served.config.k < rejected.k && served.tok_s > 0 && served.plain_tok_s > 0,
              "the Engine's MTP window below the pair's choice serves a measured shallower one (" +
                  served.config.label() + " for " + rejected.label() + ")");
        profile.load       = {spec::LoadBound{.lanes = 2, .depth = rejected.k}};
        profile.load_basis = "measured"; // given, not derived again for the mode
        profile.joint_scale.clear();
        profile.joint_scale[rejected.label()]      = {{2, 0.3}};
        profile.joint_scale[served.config.label()] = {{2, 0.6}};
        const auto option = mtp_option_of(pr::drafter_axis(restricted, pr::SpeculationAsk{}));
        check(option && option->label == served.config.label(),
              "the option names the served configuration");
        if (option) {
            check(option->measured && option->speedup == std::max(1.0, served.speedup()),
                  "the option's gain is the served configuration's (" +
                      std::to_string(option->speedup) + " for " + std::to_string(served.speedup()) +
                      ")");
            check(option->load.size() == 1 && option->load[0].streams == 2 &&
                      option->load[0].depth == static_cast<std::uint32_t>(served.config.k) &&
                      !option->load[0].bounded && option->load[0].speedup == option->speedup,
                  "a bound at the rejected default's depth runs the served depth, at its gain");
            check(option->joint.size() == 1 && option->joint[0].streams == 2 &&
                      option->joint[0].scale == 0.6,
                  "the joint price is the served configuration's, not the rejected default's");
        }
        // Published without measurements: the served choice carries no speeds.
        spec::Choice unmeasured = served;
        unmeasured.tok_s = unmeasured.plain_tok_s = 0;
        profile.measurements.clear();
        profile.served       = spec::ServedChoices{unmeasured, unmeasured, unmeasured};
        const auto published = mtp_option_of(pr::drafter_axis(restricted, pr::SpeculationAsk{}));
        check(published && published->label == served.config.label() && !published->measured &&
                  published->speedup == 1.0 && published->joint.empty(),
              "a served choice without speeds: not measured, not priced, no borrowed gain");
    }
    const pr::SpeculationSubject chosen = pr::subject_of_mode(subject, spec::Mode::DFlash2);
    check(chosen.resolved && drafts_with(chosen.resolved->profile, spec::Mode::DFlash2) &&
              chosen.resolved->source.find("sibling") == std::string::npos,
          "DFlash2 chosen: its own resolution serves");
    const pr::SpeculationSubject mtp = pr::subject_of_mode(subject, spec::Mode::Mtp);
    check(mtp.resolved && mtp.resolved->source == subject.resolved->source,
          "MTP chosen: the sibling's pair serves");
}

// The plan JSON's drafter gain note says where the joint verify's price comes from (#303): priced
// at exactly the task's streams, the round cost's; at more streams than the last priced count, held
// from the price there (the gain does not climb with load), with that count named.
void test_gain_note_names_where_the_price_is_held_from() {
    const auto note_at =
        [](std::uint32_t streams,
           std::vector<pr::choice::DrafterOption::JointScale> joint = {{.streams = 2,
                                                                        .scale   = 0.45}},
           std::vector<pr::choice::DrafterOption::LoadGain> load = {}, bool measured = true) {
            pr::ServedChoice served;
            pr::choice::DrafterOption option;
            option.label    = "mtp:3";
            option.speedup  = 2.0;
            option.measured = measured;
            option.joint    = std::move(joint);
            option.load     = std::move(load);
            served.drafter_options.push_back(option);
            served.task.concurrency = streams;
            pr::choice::Scored scored;
            scored.candidate.drafter = 1;
            scored.drafter           = "mtp:3";
            served.choice.scored.push_back(scored);
            served.choice.chosen = 0;
            return pr::choice_json(served)["chosen"]["drafter_gain"];
        };
    const auto priced = note_at(2);
    check(priced["joint_verify_scale"] == 0.45 && !priced.contains("joint_priced_at_streams") &&
              priced["note"].get<std::string>().find("priced for the streams' rows") !=
                  std::string::npos,
          "priced at exactly the streams: the priced note");
    const auto held = note_at(3);
    check(held["joint_verify_scale"] == 0.45 && held.value("joint_priced_at_streams", 0) == 2 &&
              held["note"].get<std::string>().find("held from the price at 2 streams") !=
                  std::string::npos,
          "priced only at fewer streams: the note says it is held from that count");
    // Priced at 2 (0.5) and at 4 (0.9): the gain at 4 is held to 2's lower price, and the note
    // names 2, not the priced count 4.
    const auto least = note_at(4, {{.streams = 2, .scale = 0.5}, {.streams = 4, .scale = 0.9}});
    check(least.value("joint_priced_at_streams", 0) == 2 &&
              least["note"].get<std::string>().find("held from the price at 2 streams") !=
                  std::string::npos,
          "a count priced above a smaller count's price: the note names the smaller count");
    // An unmeasured bound at 2 streams holds a placeholder: the gain at 4 is 4's own price, and
    // the note says so (speedup_at skips it alike).
    const auto unmeasured =
        note_at(4, {{.streams = 2, .scale = 0.9}, {.streams = 4, .scale = 0.8}},
                {{.streams = 2, .speedup = 1.0, .depth = 1, .bounded = true, .measured = false},
                 {.streams = 4, .speedup = 1.6, .depth = 3, .bounded = true}});
    check(!unmeasured.contains("joint_priced_at_streams") &&
              unmeasured["note"].get<std::string>().find("priced for the streams' rows") !=
                  std::string::npos,
          "an unmeasured smaller bound: the note names this count's own price");
    // Only an unmeasured bound's placeholder below the streams, none at them: the gain is the
    // ceiling, and no joint scale is claimed.
    const auto only_placeholder =
        note_at(3, {{.streams = 2, .scale = 0.9}},
                {{.streams = 2, .speedup = 1.0, .depth = 1, .bounded = true, .measured = false}});
    check(!only_placeholder.contains("joint_verify_scale") &&
              !only_placeholder.contains("joint_priced_at_streams") &&
              only_placeholder["note"].get<std::string>().find("a ceiling") != std::string::npos,
          "only a placeholder below the streams: a ceiling, no joint_verify_scale");
    // A price at the placeholder bound's own count: the estimate counts none there (the drafter
    // is not counted), and the JSON claims none, at 2 and at 3 streams (the 2 bound holds to 3).
    const std::vector<pr::choice::DrafterOption::LoadGain> placeholder = {
        {.streams = 2, .speedup = 1.0, .depth = 2, .bounded = true, .measured = false}};
    for (const std::uint32_t streams : {2U, 3U}) {
        const auto at = note_at(
            streams, {{.streams = 2, .scale = 0.9}, {.streams = 3, .scale = 0.8}}, placeholder);
        check(at["at_concurrency"] == 1.0 && !at.contains("joint_verify_scale") &&
                  !at.contains("joint_priced_at_streams") &&
                  at["note"].get<std::string>().find("a ceiling") != std::string::npos,
              "a price at an unmeasured bound's own count: no price claimed at " +
                  std::to_string(streams) + " streams");
    }
    // An option nobody measured is not priced: the gain stays the ceiling at its own counts.
    for (const std::uint32_t streams : {2U, 3U}) {
        const auto at = note_at(streams, {{.streams = 2, .scale = 0.45}}, {}, false);
        check(at["at_concurrency"] == 2.0 && !at.contains("joint_verify_scale") &&
                  at["note"].get<std::string>().find("a ceiling") != std::string::npos,
              "an unmeasured option: no price claimed at " + std::to_string(streams) + " streams");
    }
    // The scale reported is the supplying count's own: bounds 2 (gain 1.5, depth 2) and 4 (gain
    // 1.2, depth 1), priced at 2 only: at 4 streams the gain is held from 2's 0.5 (0.75), not the
    // 0.625 that gain over the bound's own one-request gain would give.
    const auto held_scale = note_at(4, {{.streams = 2, .scale = 0.5}},
                                    {{.streams = 2, .speedup = 1.5, .depth = 2, .bounded = true},
                                     {.streams = 4, .speedup = 1.2, .depth = 1, .bounded = true}});
    check(held_scale["at_concurrency"] == 0.75 && held_scale["joint_verify_scale"] == 0.5 &&
              held_scale.value("joint_priced_at_streams", 0) == 2,
          "the scale of the count the gain is held from");
    // A scale above 1 is clamped: it is no price, and the JSON does not say it is one.
    const auto over = note_at(2, {{.streams = 2, .scale = 1.05}});
    check(over["at_concurrency"] == 2.0 && !over.contains("joint_verify_scale") &&
              over["note"].get<std::string>().find("a ceiling") != std::string::npos,
          "a scale above 1 is not reported as a price");
    // Priced at 2 (0.8) and at 3 (0.9): the gain at 3 is held from 2, and the note says this
    // count is priced, no lower, not that it is not priced. A tie (0.8 at both) is held from 2
    // alike: "no lower" is true of both, "higher" would be false of the tie.
    for (const double at_three : {0.9, 0.8}) {
        const auto held =
            note_at(3, {{.streams = 2, .scale = 0.8}, {.streams = 3, .scale = at_three}});
        check(held.value("joint_priced_at_streams", 0) == 2 && held["joint_verify_scale"] == 0.8 &&
                  held["note"].get<std::string>().find("held from the price at 2 streams") !=
                      std::string::npos &&
                  held["note"].get<std::string>().find("priced no lower") != std::string::npos &&
                  held["note"].get<std::string>().find("not priced") == std::string::npos,
              at_three > 0.8
                  ? "a count priced above the held price: the note says priced no lower"
                  : "a count priced equal to the held price: held from the smaller count, "
                    "priced no lower");
    }
    const auto unpriced_here = note_at(3);
    check(unpriced_here["note"].get<std::string>().find("this count is not priced") !=
              std::string::npos,
          "a count with no price of its own: the note says not priced");
}

// The 27B GGUF's facts, as test_every_kind_carried plans it.
pr::PlanSourceFacts qwen27b_facts() {
    pr::PlanSourceFacts facts;
    facts.model.model_type        = "qwen3_5_text";
    facts.model.architecture      = "qwen35";
    facts.model.hidden            = 5120;
    facts.shape.hidden_size       = 5120;
    facts.shape.num_hidden_layers = 64;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    return facts;
}

const std::string kQwen27bCommit = "4ca720788d1e01f1bff70c033e0d0028fd02e502";

// The 27B GGUF's subject on a named board: a quantization of the repository revision the lab's
// UD-Q4_K_S pair was measured at (its MTP layers on an RTX 5070 Ti), with its DFlash2 drafter.
pr::SpeculationSubject
qwen27b_on(const char* board,
           ninferno::ActivationMode activations = ninferno::kDefaultActivationMode) {
    std::string error;
    const auto device = pr::plan_device_of_board(std::string(board) + ",linux,headless", &error);
    check(device.has_value(), std::string(board) + ": " + error);
    spec::GpuKey gpu = device ? pr::gpu_key_of(*device) : spec::GpuKey{};
    gpu.activations  = activations;
    return pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.8-27B-GGUF",
                                                 .facts         = qwen27b_facts(),
                                                 .gguf          = true,
                                                 .with_drafters = true,
                                                 .quant         = "UD-Q4_K_M",
                                                 .commit        = kQwen27bCommit},
                               gpu);
}

// A choice may take another activation mode than was asked, and its drafter is then the one
// resolved for that mode (SpeculationSubject::at_activations; test_plan_dry_run checks that the
// plan asks for it): the rounds are priced by the kernels of the mode.
void test_subject_in_another_mode() {
    using Mode        = ninferno::ActivationMode;
    const auto prices = [](const pr::SpeculationSubject& subject) {
        return subject.resolved ? std::pair(subject.resolved->profile.round_price_one,
                                            subject.resolved->profile.joint_scale)
                                : decltype(std::pair(spec::Profile{}.round_price_one,
                                                     spec::Profile{}.joint_scale)){};
    };
    for (const char* board : {"RTX 3090", "RTX 4090", "RTX 5090"}) {
        const auto fast = qwen27b_on(board, Mode::Fast), exact = qwen27b_on(board, Mode::Exact);
        check(!prices(fast).first.empty() && prices(fast) != prices(exact),
              std::string(board) + ": a round's price is of the mode");
        check(prices(pr::subject_at(fast, Mode::Exact)) == prices(exact) &&
                  prices(pr::subject_at(exact, Mode::Fast)) == prices(fast) &&
                  prices(pr::subject_at(fast, Mode::Fast)) == prices(fast),
              std::string(board) + ": the subject in another mode is the one resolved for it");
    }
}

// --drafter-download off: no drafter of a repository of its own is planned, neither the GGUF's
// DFlash2 drafter nor the checkpoint's companion, so neither its weights nor its speculation are
// counted; the model's own MTP layers still are. A quantization converted here with its drafters
// keeps them (they are on disk): PlannedSubjects' conversion, checked through `alone`.
void test_drafter_downloads_off() {
    const spec::GpuKey gpu = pr::gpu_key_of(
        pr::plan_device_of_stats("NVIDIA GeForce RTX 4090", 24ULL << 30, 8, 9, false, 0x2684, 128));
    for (const bool gguf : {true, false}) {
        pr::PlannedTarget target{.repo  = gguf ? "unsloth/Qwen3.8-27B-GGUF" : "Qwen/Qwen3.8-27B",
                                 .facts = qwen27b_facts(),
                                 .gguf  = gguf,
                                 .with_drafters = true,
                                 .quant         = gguf ? "UD-Q4_K_M" : "",
                                 .commit        = kQwen27bCommit};
        const std::string what   = gguf ? "the GGUF" : "the checkpoint";
        const auto with          = pr::planned_subject(target, gpu);
        target.drafter_downloads = false;
        const auto without       = pr::planned_subject(target, gpu);
        check(!with.attached_drafters.empty() && with.components.contains("dflash2"),
              what + ": its DFlash2 drafter is planned when it may be downloaded");
        check(without.attached_drafters.empty() && !without.components.contains("dflash2"),
              what + ": a drafter planned with downloads off");
        check(without.components.contains("mtp"),
              what + ": its MTP layers dropped with downloads off");
    }
    pr::PlannedSubjects subjects(pr::PlannedTarget{.repo              = "unsloth/Qwen3.8-27B-GGUF",
                                                   .facts             = qwen27b_facts(),
                                                   .gguf              = true,
                                                   .drafter_downloads = false,
                                                   .commit            = kQwen27bCommit},
                                 gpu, {});
    check(subjects.of("UD-Q4_K_M", "").attached_drafters.empty() &&
              subjects.alone("UD-Q4_K_M", "") == nullptr,
          "a hub GGUF's subjects plan its separate drafter with downloads off");
}

// The head's own resolution (#777): a server that drafts with DFlash2 (subject_of_mode) keeps the
// kinds it does not draft with, so the model's MTP head is priced from this model's own lab
// measurement of it (head_priced_profile); the lab's pairs answer by the target's own weights or a
// sibling quantization of its revision, and only a group of other models (a fine-tune's acceptance
// is not its base's) where neither is measured.
void test_head_resolution() {
    const auto measures_mtp = [](const spec::Profile& p) {
        return std::any_of(
            p.measurements.begin(), p.measurements.end(),
            [](const spec::Measurement& m) { return m.config.mode == spec::Mode::Mtp; });
    };
    // On the RTX 4090 (Ada) and the RTX 3090 (Ampere, since #794) the generation has a round-cost
    // row, so the sibling's rounds are priced on the card and the pool rule's priced branch
    // decides.
    for (const char* board : {"4090", "3090"}) {
        const pr::SpeculationSubject subject = qwen27b_on(board);
        const pr::SpeculationSubject dflash2 = pr::subject_of_mode(subject, spec::Mode::DFlash2);
        check(dflash2.resolved && drafts_with(dflash2.resolved->profile, spec::Mode::DFlash2),
              std::string(board) + ": the DFlash2 drafter's own resolution");
        const spec::Profile& priced = pr::head_priced_profile(dflash2);
        check(measures_mtp(priced) && !priced.joint_scale.empty() &&
                  !priced.plain_step_scale.empty(),
              std::string(board) + ": a DFlash2 server takes the MTP head's measurements from the "
                                   "model's sibling pair, priced on the card's facts where it has "
                                   "them");
        // R_1 is one round in plain steps, whatever the sections it is averaged over (#1570), for
        // the tokens a chain of its depth yields. One request's chain that stops itself goes on
        // past a shallow depth, and brings more tokens for little more time (DECISIONS 354).
        check(!priced.round_price_one.empty(), std::string(board) + ": rounds priced");
        for (const auto& [label, price] : priced.round_price_one) {
            const bool longer = !priced.chains.empty() && spec::SpecConfig::parse(label).k < 5;
            check(price > (longer ? 0.5 : 1.0) && price < 3.0,
                  std::string(board) + ": a one-request round of " + label + " takes " +
                      std::to_string(price) + " plain steps");
            if (price <= 1.0) {
                std::cout << board << " " << label << ": " << price
                          << " plain steps for a chain's own tokens\n";
            }
        }
        check(&pr::head_priced_profile(subject) == &subject.resolved->profile,
              std::string(board) + ": a subject that measured MTP prices the head from its own");

        // The head fallback's load table (fit_fallbacks' Head step, and the pool rule's head)
        // follows the profile that prices it (#777): priced from the model's own MTP measurement,
        // at the depth it runs whichever head that measurement drafted through; without that
        // measurement it stays the built-in literal.
        const auto table = [](const pr::ServedSpeculation& head) {
            std::string out;
            for (const auto& bound : head.engine.load) {
                out += (out.empty() ? "" : ",") + std::to_string(bound.lanes) + ":" +
                       std::to_string(bound.draft_tokens);
            }
            return out + "/" + head.load_basis;
        };
        pr::SpeculationSubject bare = dflash2;
        bare.resolved->other_kinds.clear();
        const auto head      = pr::served_head_fallback(dflash2, false);
        const auto bare_head = pr::served_head_fallback(bare, false);
        check(head && bare_head && bare_head->load_basis == "none" && !head->engine.load.empty() &&
                  head->engine.load.front().draft_tokens > 0 && table(*head).ends_with("/facts"),
              std::string(board) +
                  ": the head fallback's table from the model's MTP measurement (" +
                  (head ? table(*head) : std::string("none")) + " against " +
                  (bare_head ? table(*bare_head) : std::string("none")) + ")");
    }

    const auto& pairs = spec::Registry::builtin().pairs();
    const auto bits   = spec::label_bits("UD-Q4_K_M");
    const auto at     = [&](const std::string& repo, const std::vector<std::string>& kinds) {
        return spec::pair_choice(pairs, "", "qwen3_5", kinds, bits, {}, {}, repo);
    };
    const auto base = at("unsloth/Qwen3.8-27B-GGUF@" + kQwen27bCommit, {"mtp"});
    check(base && base->step == spec::PairStep::Sibling &&
              base->source.find("unsloth/Qwen3.8-27B-GGUF") != std::string::npos,
          "the base model's sibling pair answers for its MTP (" +
              (base ? base->source : std::string("none")) + ")");
    // Another revision of the repository is the same model: the siblings measured at its other
    // commit answer.
    const auto other_commit =
        at("unsloth/Qwen3.8-27B-GGUF@0000000000000000000000000000000000000000", {"mtp"});
    check(other_commit && other_commit->step == spec::PairStep::Sibling &&
              other_commit->source.find("unsloth/Qwen3.8-27B-GGUF") != std::string::npos,
          "another revision: the repository's siblings (" +
              (other_commit ? other_commit->source : std::string("none")) + ")");
    // A fine-tune's repository is not the base model's: never its sibling (its own repository's
    // measurements at most).
    const auto fine_tune =
        at("mradermacher/Qwen3.8-27B-Uncensored-GGUF@" + kQwen27bCommit, {"mtp"});
    check(!fine_tune || fine_tune->step == spec::PairStep::Group ||
              (fine_tune->step == spec::PairStep::Sibling &&
               fine_tune->source.find("unsloth/Qwen3.8-27B-GGUF") == std::string::npos),
          "a fine-tune's pair is no sibling of the base model (" +
              (fine_tune ? fine_tune->source : std::string("none")) + ")");
    // A kind no pair drafts with: nothing.
    check(!at("unsloth/Qwen3.8-27B-GGUF@" + kQwen27bCommit, {"eagle"}), "no pair: nothing");
}

// The lab's measured pool runs against the rule (#777): Qwen3.8 27B with its drafters at
// --max-context 32768, the server drafting with DFlash2 (the measured runs' dflash2:7), a pool of n
// whole contexts taken at its least (n x 32768 tokens). Each prints the rule's speed of the head's
// pool over plain decode's in each part of the mix (the chats' part is the benchmark's short chats
// at C, which the runs measured) and at the mix, beside the measured speed a request.
//   RTX 3090, C = 8: plain decode 38.3 tok/s a request in 5 contexts, MTP 3 51.1 in 4.
//   RTX 4090, C = 4: dflash2 K=7 left 3 of 4 contexts; plain 48.9, MTP 3 88.8, the head leaving
//   every context plain decode does; C = 8: plain 46.2, MTP 3 69.4.
// The drafter's own count of contexts was not recorded: every count that enters the rule. Both
// cards' rounds are priced (Ampere since #794, whose frozen check this is: the 3090 takes the
// priced branch and keeps the head, as measured), so the price decides on both.
void test_pool_rule_lab_runs() {
    const auto run = [](const char* board, std::uint32_t streams, std::uint32_t plain,
                        std::uint32_t head, std::uint32_t drafter, double measured) {
        const pr::SpeculationSubject subject =
            pr::subject_of_mode(qwen27b_on(board), spec::Mode::DFlash2);
        const std::uint32_t context = 32768;
        const auto pool             = [&](std::uint32_t contexts) {
            return pr::PoolSize{.contexts = contexts,
                                            .tokens   = std::uint64_t{contexts} * context,
                                            .context  = context};
        };
        const pr::PoolDecision decision = pr::pool_rule(
            subject, false, drafter, streams, [&] { return pool(plain); },
            [&](const pr::ServedSpeculation&) { return std::optional<pr::PoolSize>(pool(head)); });
        const auto served           = pr::served_head_fallback(subject, false);
        const spec::Profile& priced = pr::head_priced_profile(subject);
        std::string parts;
        if (served) {
            for (const pr::MixPart& part : pr::mix_parts(streams, pool(head), pool(plain))) {
                const auto step = [&](std::uint32_t c) { return pr::plain_step_price(priced, c); };
                const auto with_head = pr::mix_steps(
                    part.head, part.requests,
                    [&](std::uint32_t c) { return pr::pool_head_gain(priced, *served, c); }, step);
                const auto plainly = pr::mix_steps(
                    part.plain, part.requests, [](std::uint32_t) { return 1.0; }, step);
                char text[96];
                std::snprintf(text, sizeof text, " %u requests on %u vs %u streams x%.3f;",
                              part.requests, part.head, part.plain,
                              with_head && plainly ? *plainly / *with_head : -1.0);
                parts += text;
            }
        }
        char line[320];
        std::snprintf(line, sizeof line,
                      "%s C %u, head %u / plain %u contexts (drafter %u): %s, mix x%.3f;%s "
                      "measured x%.3f a request",
                      board, streams, head, plain, drafter,
                      decision.keep == pr::PoolKeep::Head ? "the head" : "plain decode",
                      decision.head_price ? *decision.head_price : -1.0, parts.c_str(), measured);
        std::cout << line << '\n';
        // Both cards' rounds are priced, so the price decides (the unpriced four-fifths branch:
        // test_product_speculation's pool rule).
        check(decision.keep == pr::PoolKeep::Head && decision.head_price.has_value(),
              std::string(line) + ": measured faster, the rule keeps the head by its price");
    };
    for (std::uint32_t drafter = 1; drafter < 5; ++drafter) {
        run("3090", 8, 5, 4, drafter, 51.1 / 38.3);
    }
    run("4090", 4, 4, 4, 3, 88.8 / 48.9);
    for (std::uint32_t contexts = 2; contexts <= 8; ++contexts) {
        run("4090", 8, contexts, contexts, contexts - 1, 69.4 / 46.2);
    }
}

} // namespace

namespace {

// #1330: a published profile (the 27B's for the RTX 4070 Ti SUPER) that drafts mtp:3+head by
// default and for non-thinking requests, dflash2:7 for thinking ones. At the default thinking flag
// the drafter axis offers the MTP too (subject_of_mode runs MTP's default where a choice is another
// drafter's), so the choice can weigh it on a 16 GB card where DFlash2 does not fit.
void test_mixed_published_profile_offers_each_drafter() {
    pr::SpeculationSubject subject = qwen27b_on("4070 Ti SUPER");
    const auto* entry              = spec::Registry::builtin().by_id("qwen3.8-27b");
    if (!subject.resolved || entry == nullptr) {
        check(false, "the 27B resolves on the RTX 4070 Ti SUPER");
        return;
    }
    // As a model without lab pairs resolves: that profile alone.
    std::optional<spec::Profile> published;
    for (const auto& p : entry->profiles) {
        if (p.value("gpu_class", std::string()) != "ad103") { continue; }
        spec::Profile profile = spec::profile_from_published(p);
        if (spec::pick(profile, false).config.mode == spec::Mode::Mtp &&
            spec::pick(profile, true).config.mode != spec::Mode::Mtp) {
            published = std::move(profile);
        }
    }
    check(published.has_value(),
          "a mixed ad103 profile in the registry (MTP non-thinking, another drafter thinking)");
    if (!published) { return; }
    subject.resolved->profile  = *published;
    subject.resolved->drafters = {{"mtp", "component:mtp"}, {"dflash2", "component:dflash2"}};
    subject.resolved->other_kinds.clear();
    const spec::Profile& profile     = subject.resolved->profile;
    const pr::SpeculationSubject mtp = pr::subject_of_mode(subject, spec::Mode::Mtp);
    check(mtp.resolved && spec::pick(mtp.resolved->profile, true).config.mode == spec::Mode::Mtp,
          "the MTP subject runs MTP for thinking requests too");
    const pr::DrafterAxis axis = pr::drafter_axis(subject, pr::SpeculationAsk{});
    std::string offered;
    for (const auto& o : axis.options) { offered += " " + o.label; }
    check(mtp_option_of(axis).has_value() && offered.find(" dflash2:") != std::string::npos,
          "at the default thinking flag the axis offers MTP and DFlash2 (offers:" + offered + ")");
    check(axis.options.size() == 2 && mtp_option_of(axis) &&
              mtp_option_of(axis)->label == spec::pick(profile, false).config.label(),
          "two options, the MTP one at the profile's own MTP configuration");
    // The DFlash2 subject is the mixed profile as it was: it serves DFlash2 for thinking requests.
    const pr::SpeculationSubject dflash2 = pr::subject_of_mode(subject, spec::Mode::DFlash2);
    check(dflash2.resolved && spec::pick(dflash2.resolved->profile, true).config.label() ==
                                  spec::pick(profile, true).config.label(),
          "the DFlash2 subject keeps the profile's DFlash2 thinking choice");
}

} // namespace

// Without a per-request choice the Engine runs the thinking default's configuration for every
// request, and its table of depths by load is judged on that configuration (DECISIONS 109); where
// every choice of the profile is one configuration, that is the profile's own table. Which depth a
// load is given is the exam's question (test_spec_step_exam), not this one's: here the table
// served, the one the drafter's axis weighs and the one that mode's own server would run are the
// same.
void test_one_configuration_tables() {
    const auto table = [](const pr::ServedSpeculation& s) {
        std::string out;
        for (const auto& bound : s.engine.load) {
            out += (out.empty() ? "" : ",") + std::to_string(bound.lanes) + ":" +
                   std::to_string(bound.draft_tokens);
        }
        return out;
    };

    struct Case {
        const char* board;
        const char* repo;
        const char* commit;
        const char* quant;
        pr::PlanSourceFacts facts;
    };

    pr::PlanSourceFacts moe;
    moe.model.model_type        = "qwen3_5_moe_text";
    moe.model.architecture      = "qwen35moe";
    moe.model.hidden            = 2048;
    moe.shape.hidden_size       = 2048;
    moe.shape.num_hidden_layers = 40;
    moe.shape.vocab_size        = 248320;
    moe.shape.experts           = 256;
    moe.shape.experts_per_token = 8;
    moe.shape.builtin_mtp       = true;
    moe.shape.base_models       = {"Qwen/Qwen3.6-35B-A3B"};
    pr::PlanSourceFacts dense;
    dense.model.model_type        = "qwen3_5_text";
    dense.model.architecture      = "qwen35";
    dense.model.hidden            = 4096;
    dense.shape.hidden_size       = 4096;
    dense.shape.num_hidden_layers = 32;
    dense.shape.vocab_size        = 248320;
    dense.shape.builtin_mtp       = true;
    dense.shape.base_models       = {"Qwen/Qwen3.5-9B"};
    // Two resolutions: a published profile measured on this very quantization (it lists its own
    // depth alone, the shallower ones are priced from it, DECISIONS 188) and a pair of another
    // card.
    const std::vector<Case> cases = {
        {"5090", "unsloth/Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c",
         "UD-Q4_K_M", moe},
        {"3060", "unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Q4_K_M",
         dense},
    };
    for (const Case& c : cases) {
        std::string error;
        const auto device =
            pr::plan_device_of_board(std::string(c.board) + ",linux,headless", &error);
        check(device.has_value(), std::string(c.board) + ": " + error);
        const pr::SpeculationSubject subject =
            pr::planned_subject(pr::PlannedTarget{.repo          = c.repo,
                                                  .facts         = c.facts,
                                                  .gguf          = true,
                                                  .with_drafters = true,
                                                  .quant         = c.quant,
                                                  .commit        = c.commit},
                                device ? pr::gpu_key_of(*device) : spec::GpuKey{});
        pr::SpeculationAsk ask;
        ask.per_request_from_profile = true;
        const auto one               = pr::served_speculation(subject, ask.thinking, false);
        const auto each              = pr::served_speculation(subject, ask.thinking, true);
        // Where every choice is one configuration the Engine's table is the profile's.
        const bool single =
            subject.resolved && spec::pick(subject.resolved->profile, true).config.label() ==
                                    spec::pick(subject.resolved->profile, false).config.label();
        check(one && each && !each->load_one_configuration &&
                  one->load_one_configuration != single && !one->engine.load.empty() &&
                  one->load_basis == "facts" && (!single || table(*one) == table(*each)),
              std::string(c.board) + " " + c.repo + (single ? "" : " (two depths)") +
                  ": one configuration's table " + (one ? table(*one) : std::string("none")) +
                  ", per request the profile's " + (each ? table(*each) : std::string("none")) +
                  "; " + (subject.resolved ? subject.resolved->source : std::string("nothing")) +
                  (subject.resolved && !subject.resolved->notes.empty()
                       ? "; " + subject.resolved->notes.back()
                       : std::string()));
        // The configuration choice weighs the table the server runs (served_load): each drafter
        // option's load and plain-from count are its served step's, that mode's server deciding
        // per request by its own profile (per_request_of on the mode's subject, not the root's).
        const pr::DrafterAxis axis = pr::drafter_axis(subject, ask);
        check(!axis.options.empty(), std::string(c.board) + ": the axis offers a drafter");
        for (std::size_t i = 0; i < axis.options.size() && i < axis.served.size(); ++i) {
            const auto& option = axis.options[i];
            const auto& served = axis.served[i];
            std::string weighed;
            for (const auto& gain : option.load) {
                weighed += (weighed.empty() ? "" : ",") + std::to_string(gain.streams) + ":" +
                           std::to_string(gain.depth);
            }
            if (option.plain_from_streams != 0) {
                weighed +=
                    (weighed.empty() ? "" : ",") + std::to_string(option.plain_from_streams) + ":0";
            }
            check(weighed == table(served), std::string(c.board) + " " + option.label +
                                                ": the axis weighs " + weighed +
                                                ", the server runs " + table(served));
            const pr::SpeculationSubject mode = pr::subject_of_mode(subject, served.menu.mode);
            const auto own =
                pr::served_speculation(mode, ask.thinking, pr::per_request_of(ask, &mode));
            check(own && table(*own) == table(served) &&
                      own->load_one_configuration == served.load_one_configuration,
                  std::string(c.board) + " " + option.label +
                      ": the axis's step is its mode's server's, per request as that one decides");
        }
    }
}

// #1412, DECISIONS 117 and 193: the drafter axis's default is the drafter a server of C streams
// gains most with over the loads it runs (load_price at 1, 2, 4, ... and C). Qwen3.5-9B-MTP Q4_K_M
// drafts with DFlash or its own MTP, the shipped registry's pairs priced on the board's rates. MTP,
// whose chains stop themselves (DECISIONS 354), prices above DFlash on both boards: by the thinking
// section alone, the profile's choice for a server that thinks (read from whole thoughts, DECISIONS
// 346; from their openings it was DFlash on the RTX 3090), and over the whole mix, at one stream
// (DECISIONS 334) and over the loads of eight.
void test_drafter_kind_over_loads() {
    pr::PlanSourceFacts dense;
    dense.model.model_type        = "qwen3_5_text";
    dense.model.architecture      = "qwen35";
    dense.model.hidden            = 4096;
    dense.shape.hidden_size       = 4096;
    dense.shape.num_hidden_layers = 32;
    dense.shape.vocab_size        = 248320;
    dense.shape.builtin_mtp       = true;
    dense.shape.base_models       = {"Qwen/Qwen3.5-9B"};
    pr::SpeculationAsk ask;
    ask.per_request_from_profile = true;
    const auto label_of          = [](const pr::DrafterAxis& axis, std::size_t option) {
        return option == 0 || option > axis.options.size() ? std::string("plain")
                                                                    : axis.options[option - 1].label;
    };
    for (const std::string board : {"3090", "2070"}) {
        const std::string name = board + " 9B-MTP";
        std::string error;
        const auto device = pr::plan_device_of_board(board + ",linux,headless", &error);
        check(device.has_value(), name + ": " + error);
        const pr::SpeculationSubject subject = pr::planned_subject(
            pr::PlannedTarget{.repo          = "unsloth/Qwen3.5-9B-MTP-GGUF",
                              .facts         = dense,
                              .gguf          = true,
                              .with_drafters = true,
                              .quant         = "Q4_K_M",
                              .commit        = "9716a636ee4bddc3fed678220b7a33dd2a4160ae"},
            device ? pr::gpu_key_of(*device) : spec::GpuKey{});
        const pr::DrafterAxis one  = pr::drafter_axis(subject, ask, 1);
        const pr::DrafterAxis many = pr::drafter_axis(subject, ask, 8);
        check(one.options.size() == 2 && many.options.size() == 2,
              name + ": the axis offers DFlash and MTP");
        check(label_of(one, one.profile_drafter).rfind("mtp:", 0) == 0 &&
                  label_of(one, one.default_drafter).rfind("mtp:", 0) == 0,
              name + " at one stream: " + label_of(one, one.default_drafter) +
                  " for the profile's " + label_of(one, one.profile_drafter));
        check(many.load_price.size() == 2 && many.load_price[0] && many.load_price[1],
              name + " at C8: a load price beside each option");
        if (many.load_price.size() != 2 || !many.load_price[0] || !many.load_price[1] ||
            many.default_drafter == 0) {
            continue;
        }
        const double chosen = *many.load_price[many.default_drafter - 1],
                     other  = *many.load_price[2 - many.default_drafter];
        std::cout << name << " over the loads of 8: " << label_of(many, many.default_drafter)
                  << " x" << chosen << ", the other drafter x" << other << '\n';
        check(label_of(many, many.profile_drafter).rfind("mtp:", 0) == 0 &&
                  label_of(many, many.default_drafter).rfind("mtp:", 0) == 0,
              name + " at C8: the default is " + label_of(many, many.default_drafter));
        check(chosen > other, name + " at C8: the default prices above the other over the loads");
    }
}

// Under the expert offload the axis prices each drafter's misses at the cache a start with it has
// (DECISIONS 341): what one drafter's cache holds moves its own price and no other's, and a drafter
// whose misses cost more than its drafts bring gives way to the other.
void test_drafter_kind_under_offload() {
    pr::PlanSourceFacts moe;
    moe.model.model_type        = "qwen3_5_moe_text";
    moe.model.architecture      = "qwen35moe";
    moe.model.hidden            = 2048;
    moe.shape.hidden_size       = 2048;
    moe.shape.num_hidden_layers = 40;
    moe.shape.vocab_size        = 248320;
    moe.shape.experts           = 256;
    moe.shape.experts_per_token = 8;
    moe.shape.builtin_mtp       = true;
    moe.shape.base_models       = {"Qwen/Qwen3.6-35B-A3B"};
    std::string error;
    const auto device = pr::plan_device_of_board("5070 Ti,linux,headless", &error);
    check(device.has_value(), "5070 Ti: " + error);
    const spec::GpuKey gpu = device ? pr::gpu_key_of(*device) : spec::GpuKey{};
    const pr::SpeculationSubject subject =
        pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
                                              .facts         = moe,
                                              .gguf          = true,
                                              .with_drafters = true,
                                              .quant         = "UD-IQ3_XXS",
                                              .commit = "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"},
                            gpu);
    check(subject.resolved && subject.resolved->planned_facts &&
              subject.resolved->planned_facts->target.expert_bytes > 0,
          "the lab pair's round facts, with its experts");
    pr::SpeculationAsk ask;
    ask.per_request_from_profile = true;
    // The load price of a drafter where a start with MTP holds `mtp` of the experts, one with
    // DFlash `dflash`, one without 0.66; the default's label last.
    const auto priced = [&](double mtp, double dflash) {
        spec::OffloadPrice price;
        price.cache_fraction       = mtp;
        price.drafter_fraction     = {{"mtp", mtp}, {"dflash", dflash}};
        price.plain_fraction       = 0.66;
        price.link_bytes_per_s     = 23.6e9;
        price.misses               = spec::offload_misses("qwen3_5_moe_text");
        const pr::DrafterAxis axis = pr::drafter_axis(subject, ask, 1, std::pair{price, gpu});
        std::map<std::string, double> out;
        for (std::size_t i = 0; i < axis.options.size(); ++i) {
            const std::string& label              = axis.options[i].label;
            out[label.substr(0, label.find(':'))] = axis.load_price.at(i).value_or(0);
        }
        const std::string chosen =
            axis.default_drafter == 0 ? "plain" : axis.options.at(axis.default_drafter - 1).label;
        std::cout << "35B offloaded, " << mtp << " held with MTP, " << dflash
                  << " with DFlash: MTP x" << out["mtp"] << ", DFlash x" << out["dflash"] << ", "
                  << chosen << '\n';
        return std::pair{out, chosen};
    };
    auto [level, level_pick]   = priced(0.59, 0.59);
    auto [own, own_pick]       = priced(0.59, 0.62);
    auto [little, little_pick] = priced(0.30, 0.62);
    check(level["mtp"] > 0 && level["dflash"] > 0, "both drafters are priced under the offload");
    check(own["mtp"] == level["mtp"] && own["dflash"] > level["dflash"],
          "a larger cache with DFlash moves DFlash's price alone");
    check(little["mtp"] < level["mtp"] && little_pick.rfind("dflash:", 0) == 0,
          "MTP whose start holds half as many experts gives way: " + little_pick);

    // A plan and its start agree (#2405). The axis offers a drafter only where a start with it
    // keeps it: at eight requests the drafter's room in the cache costs what it brings at one.
    int kept = 0, turned_down = 0;
    for (const std::uint32_t streams : {1U, 8U}) {
        for (const double held : {0.20, 0.40, 0.59, 0.65}) {
            spec::OffloadPrice price;
            price.cache_fraction   = held;
            price.drafter_fraction = {{"mtp", held}};
            price.plain_fraction   = 0.66;
            price.link_bytes_per_s = 23.6e9;
            price.streams          = static_cast<std::int32_t>(streams);
            price.misses           = spec::offload_misses("qwen3_5_moe_text");
            const bool offered =
                mtp_option_of(pr::drafter_axis(subject, ask, streams, std::pair{price, gpu}))
                    .has_value();
            pr::SpeculationSubject start = pr::subject_of_mode(subject, spec::Mode::Mtp);
            check(pr::price_offload(start, price, gpu), "the start prices its misses");
            const auto served =
                pr::served_speculation(start, ask.thinking, pr::per_request_of(ask, &start));
            const bool drafts = served && served->drafts();
            check(drafts || !offered,
                  "a drafter that its start turns down is offered: " + std::to_string(held) +
                      " held, " + std::to_string(streams) + " requests");
            ++(drafts ? kept : turned_down);
        }
    }
    std::cout << "35B offloaded: " << kept << " starts keep MTP, " << turned_down
              << " turn it down\n";
    check(kept > 0 && turned_down > 0, "the cases hold starts of both kinds");

    // What a plan reports is the speculation with the misses in its prices.
    pr::DryRunInputs inputs;
    inputs.device                   = *device;
    inputs.gpu                      = gpu;
    inputs.subject                  = &subject;
    inputs.ask                      = ask;
    inputs.options.max_concurrency  = 8;
    inputs.options.max_context      = 8192;
    inputs.options.expert_offload   = ninferno::ExpertOffload::Fixed;
    inputs.options.expert_cache_mib = 5000;
    const auto offload              = pr::offload_price_of(moe, inputs);
    check(offload.has_value(), "the plan prices the offload");
    if (offload) {
        pr::SpeculationSubject start = subject;
        (void)pr::price_offload(start, offload->first, offload->second);
        const auto& priced = start.resolved->profile.joint_scale;
        check(!priced.empty() && priced != subject.resolved->profile.joint_scale,
              "the misses are in the joint rounds' prices");
        check(pr::plan_model(moe, inputs).speculation.joint_scale == priced,
              "the plan reports the prices that its start runs by");
    }

    // A plan from a repository's name knows a drafter in a file of its own by its size alone, and
    // a start uploads it beside the target: the cache gives it that room (#2599).
    pr::SpeculationSubject beside = subject;
    beside.attached_drafters      = {spec::DrafterDecl{.name = "dflash", .kind = "dflash"}};
    inputs.subject                = &beside;
    inputs.options.expert_offload = ninferno::ExpertOffload::Auto;
    const auto held_with          = [&](std::uint64_t bytes) {
        inputs.drafter_bytes = bytes;
        const auto price     = pr::offload_price_of(moe, inputs);
        if (!price || !price->first.drafter_fraction.contains("dflash")) { return -1.0; }
        return price->first.drafter_fraction.at("dflash");
    };
    const double unknown = held_with(0), known = held_with(std::uint64_t{1} << 30);
    std::cout << "35B offloaded: DFlash's start holds " << unknown << " of the experts, " << known
              << " with a drafter of 1 GiB beside it\n";
    check(known > 0 && known < unknown, "a separate drafter's weights leave the cache less room");

    // The prompts of a start are priced on the kernels of its quantization, which a plan from a
    // repository's name knows by the label alone.
    const auto planned = pr::plan_model(moe, inputs);
    const auto as_q3   = pr::start_seconds(moe, inputs, planned, "UD-Q3_K_S");
    const auto as_none = pr::start_seconds(moe, inputs, planned, "");
    std::cout << "35B offloaded: the mix takes " << as_q3.value_or(0) << " s as Q3_K_S, "
              << as_none.value_or(0) << " without a label\n";
    check(as_q3 && as_none && *as_q3 < *as_none, "the label tells the prompts' kernels");
}

// A target not converted yet is priced at the draft head rows its conversion will keep
// (spec::ResolvedSpeculation::planned_rows), as the converted file then is: at others a first start
// may take a drafter that the converted file's next one does not. unsloth's Qwen3.5-9B-MTP
// UD-Q5_K_XL on an RTX 4070 Ti, whose Q4_K_M was served there: DFlash with seven drafts for MTP
// with five and its side drafts gives a request 2 and 1 % more tokens a second at one and two
// requests, 1 and 8 % fewer at four and eight (DECISIONS 232). By the price MTP leads at every
// count (DECISIONS 334).
void test_planned_draft_head() {
    pr::PlanSourceFacts facts;
    facts.model.model_type        = "qwen3_5_text";
    facts.model.architecture      = "qwen35";
    facts.model.hidden            = 4096;
    facts.model.weight_bytes      = 6863376384; // the file's tensor table
    facts.model.embedding_bytes   = 699269120;
    facts.model.head_bytes        = 834355200;
    facts.model.mtp_bytes         = 180471808;
    facts.shape.hidden_size       = 4096;
    facts.shape.num_hidden_layers = 32;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    facts.shape.base_models       = {"Qwen/Qwen3.5-9B"};
    std::string error;
    const auto device = pr::plan_device_of_board("4070 Ti,linux,headless", &error);
    check(device.has_value(), "4070 Ti: " + error);
    const auto subject_of = [&](const pr::PlanSourceFacts& f) {
        return pr::planned_subject(
            pr::PlannedTarget{.repo          = "unsloth/Qwen3.5-9B-MTP-GGUF",
                              .facts         = f,
                              .gguf          = true,
                              .with_drafters = true,
                              .quant         = "UD-Q5_K_XL",
                              .commit        = "9716a636ee4bddc3fed678220b7a33dd2a4160ae"},
            device ? pr::gpu_key_of(*device) : spec::GpuKey{});
    };
    const auto axis_of = [](const pr::SpeculationSubject& subject, std::uint32_t streams) {
        pr::SpeculationAsk ask;
        ask.per_request_from_profile = true;
        return pr::drafter_axis(subject, ask, streams);
    };
    const auto default_of = [](const pr::DrafterAxis& axis) {
        return axis.default_drafter == 0 ? std::string("plain")
                                         : axis.options.at(axis.default_drafter - 1).label;
    };
    // Its size unread (no vocabulary): the lab artifact's rows.
    const pr::SpeculationSubject unread = subject_of(facts);
    check(unread.resolved && !unread.resolved->planned_rows, "no vocabulary: no rows planned");
    facts.model.vocab                    = 248320;
    const pr::SpeculationSubject subject = subject_of(facts);
    check(subject.resolved && subject.resolved->planned_rows.has_value(), "the rows are planned");
    if (!subject.resolved || !subject.resolved->planned_rows) { return; }
    // What the converter keeps: 81,920 rows for MTP, 163,840 for DFlash by its bytes, which this
    // plan does not know yet (a step of 8,192 less).
    const spec::ProposalRows& rows = *subject.resolved->planned_rows;
    check(rows.of("mtp") == 81920, "MTP's rows: " + std::to_string(rows.of("mtp")));
    check(rows.of("dflash") == 155648, "DFlash's rows: " + std::to_string(rows.of("dflash")));
    check(rows.q4, "of a Q6_K head, in Q4");
    check(subject.proposal_drafters.contains("mtp") && unread.proposal_drafters.empty(),
          "the drafters planned with rows have the short head, as the converted file's");
    // A table that stays in host memory is read by the row, by no pass whole (Qwen4's per-layer
    // token embeddings): the file with one keeps the rows of the file without.
    pr::PlanSourceFacts with_table    = facts;
    with_table.model.host_table_bytes = 11520258048;
    with_table.model.weight_bytes += with_table.model.host_table_bytes;
    const pr::SpeculationSubject beside = subject_of(with_table);
    check(beside.resolved && beside.resolved->planned_rows &&
              beside.resolved->planned_rows->of("mtp") == rows.of("mtp") &&
              beside.resolved->planned_rows->of("dflash") == rows.of("dflash"),
          "a table in host memory leaves the draft head's rows as they are");
    const spec::ProposalRows tuned =
        unread.resolved ? unread.resolved->profile.proposal_rows : spec::ProposalRows{};
    for (const std::uint32_t streams : {1U, 4U, 8U}) {
        const pr::DrafterAxis own = axis_of(subject, streams), lab = axis_of(unread, streams);
        const std::string label = default_of(own);
        std::cout << "planned draft head, " << streams << " streams: " << default_of(lab)
                  << " at the lab's rows, " << label << " at its own";
        for (std::size_t i = 0; i < own.options.size(); ++i) {
            const auto at =
                std::find_if(lab.options.begin(), lab.options.end(),
                             [&](const auto& o) { return o.label == own.options[i].label; });
            const auto price = own.load_price.at(i);
            if (at == lab.options.end() || !price) { continue; }
            const auto before        = lab.load_price.at(std::size_t(at - lab.options.begin()));
            const std::string mode   = at->label.substr(0, at->label.find(':'));
            const std::uint64_t kept = rows.of(mode), read = tuned.of(mode);
            std::cout << "; " << at->label << " over " << kept << " rows for " << read << ": x"
                      << *price / before.value_or(0);
            check(before &&
                      (kept == read ? *price == *before : (kept > read) == (*price < *before)),
                  std::to_string(streams) + " streams: " + at->label +
                      " is priced over the rows its conversion keeps");
        }
        std::cout << '\n';
        check(label.rfind("mtp:", 0) == 0, std::to_string(streams) + " streams plan " + label);
    }
}

namespace {

// The plan names where a drafter's evidence comes from when nobody measured it on the target: a
// drafter named with --drafter (convert::add_named_drafter) and a fine-tune's base-model drafters
// (convert::DrafterPlan::base_model) are priced at their group's fine-tune prior, and the plan says
// so; a GGUF quantization of the base model itself is no fine-tune.
void test_named_and_fine_tune_provenance() {
    pr::PlanSourceFacts facts;
    facts.model.model_type        = "qwen3_5_text";
    facts.model.architecture      = "qwen35";
    facts.model.hidden            = 4096;
    facts.shape.hidden_size       = 4096;
    facts.shape.num_hidden_layers = 32;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    facts.shape.base_models       = {"Qwen/Qwen3.5-9B"};
    const spec::GpuKey gpu        = pr::gpu_key_of(
        pr::plan_device_of_stats("NVIDIA GeForce RTX 4090", 24ULL << 30, 8, 9, false, 0x2684, 128));
    const auto has_note = [](const pr::SpeculationSubject& s, const std::string& part) {
        return s.resolved &&
               std::any_of(s.resolved->notes.begin(), s.resolved->notes.end(),
                           [&](const std::string& n) { return n.find(part) != std::string::npos; });
    };
    const auto notes_of = [](const pr::SpeculationSubject& s) {
        std::string out;
        if (s.resolved) {
            for (const auto& n : s.resolved->notes) { out += "\n  " + n; }
        }
        return out;
    };
    // A named DFlash drafter for a GGUF of the 9B (the shipped registry pins z-lab's).
    pr::PlannedTarget gguf{.repo          = "someone/Qwen3.5-9B-GGUF",
                           .facts         = facts,
                           .gguf          = true,
                           .with_drafters = true,
                           .quant         = "Q4_K_M"};
    ninferno::convert::PlannedDrafter named;
    named.decl.repo = "someone/Qwen3.5-9B-DFlash-ft";
    named.commit    = "0123456789abcdef0123";
    const nlohmann::json config{
        {"architectures", {"DFlashDraftModel"}},
        {"hidden_size", 4096},
        {"vocab_size", 248320},
        {"num_target_layers", 32},
        {"block_size", 16},
        {"dflash_config", {{"target_layer_ids", {1, 8, 15, 22, 29}}, {"mask_token_id", 248070}}}};
    ninferno::convert::check_named_drafter_config(pr::drafter_target_of(gguf), config, "", named);
    check(named.compatible, "the named DFlash drafter fits the 9B (" + named.reason + ")");
    // The target's tokenizer is compared, not only its vocabulary size: the same padded size and
    // other tokens is refused before any download.
    pr::PlannedTarget fingerprinted = gguf;
    fingerprinted.vocab_fingerprint = "v1:target";
    check(pr::drafter_target_of(fingerprinted).fingerprint == "v1:target",
          "the planned target carries its tokenizer's fingerprint");
    ninferno::convert::PlannedDrafter other_tokens;
    ninferno::convert::check_named_drafter_config(pr::drafter_target_of(fingerprinted), config,
                                                  "v1:drafter", other_tokens);
    check(!other_tokens.compatible &&
              other_tokens.reason.find("tokenizer differs") != std::string::npos,
          "a drafter of the same vocabulary size and other tokens is refused (" +
              other_tokens.reason + ")");
    gguf.named_drafter                = named;
    const pr::SpeculationSubject with = pr::planned_subject(gguf, gpu);
    check(std::any_of(with.attached_drafters.begin(), with.attached_drafters.end(),
                      [&](const spec::DrafterDecl& d) { return d.repo == named.decl.repo; }) &&
              std::none_of(
                  with.attached_drafters.begin(), with.attached_drafters.end(),
                  [](const spec::DrafterDecl& d) { return d.repo == "z-lab/Qwen3.5-9B-DFlash"; }),
          "the plan attaches the named drafter in place of the registry's");
    check(has_note(with, "named with --drafter): its acceptance on this model is not measured"),
          "the plan says the named drafter is not measured on this model:" + notes_of(with));
    // --drafter-download off keeps the model's other drafters off the plan, never the named one.
    pr::PlannedTarget offline                  = gguf;
    offline.drafter_downloads                  = false;
    const pr::SpeculationSubject named_offline = pr::planned_subject(offline, gpu);
    check(std::any_of(named_offline.attached_drafters.begin(),
                      named_offline.attached_drafters.end(),
                      [&](const spec::DrafterDecl& d) { return d.repo == named.decl.repo; }),
          "a named drafter is planned under --drafter-download off");

    // A safetensors fine-tune whose card names the base model.
    facts.model.model_type = "qwen3_5_text";
    const pr::SpeculationSubject tuned =
        pr::planned_subject(pr::PlannedTarget{.repo          = "someone/Qwen3.5-9B-roleplay",
                                              .facts         = facts,
                                              .gguf          = false,
                                              .with_drafters = true},
                            gpu);
    check(has_note(tuned, "drafter of the base model Qwen/Qwen3.5-9B; acceptance on this "
                          "fine-tune not measured"),
          "the plan names the base model's drafter of a fine-tune:" + notes_of(tuned));
    check(
        std::any_of(tuned.attached_drafters.begin(), tuned.attached_drafters.end(),
                    [](const spec::DrafterDecl& d) { return d.repo == "z-lab/Qwen3.5-9B-DFlash"; }),
        "a fine-tune is offered its base model's DFlash drafter");
    // A GGUF quantization of the base itself: the same model, no fine-tune.
    const pr::SpeculationSubject quant =
        pr::planned_subject(pr::PlannedTarget{.repo          = "bartowski/Qwen3.5-9B-GGUF",
                                              .facts         = facts,
                                              .gguf          = true,
                                              .with_drafters = true,
                                              .quant         = "Q4_K_M"},
                            gpu);
    check(!has_note(quant, "drafter of the base model"),
          "a quantization of the base model is no fine-tune:" + notes_of(quant));
}

// What a file's rounds cost is known from its own tensor table, and the tables of a repository are
// read one by one. A fine-tune of Muse Glimmer 1.5 nobody measured drafts only by that price: its
// largest file on an RTX 4090 leaves no room for the drafter, and the next one down, not read, was
// taken for a file without a drafter, so the plan kept the largest at a quarter of the speed.
void test_drafting_file_is_read() {
    pr::PlanSourceFacts facts = pr::plan_facts_of_json(nlohmann::json::parse(R"({
        "architecture": "muse-glimmer", "model_type": "dense_decoder", "ffn_active": 19968,
        "full_key_dim": 128, "full_kv_heads_total": 26, "full_layers": 13, "full_value_dim": 128,
        "hidden": 6656, "native_context": 1048576, "params": 26435715072.0,
        "recurrent_conv_bytes": 0, "recurrent_layers": 0, "recurrent_state_elements": 0,
        "sliding_key_dim": 128, "sliding_kv_heads_total": 78, "sliding_layers": 39,
        "sliding_value_dim": 128, "vocab": 202048, "window": 2048,
        "weight_basis": "gguf_tensors", "weight_bytes": 7192107520,
        "shape": {"active_params": 25090883584.0, "base_model": "meta-models/Muse-Glimmer-1.5-30B",
                  "builtin_mtp": false, "experts": 0, "experts_per_token": 0, "hidden_size": 6656,
                  "kquant": true, "num_hidden_layers": 52, "routed_expert_params": 0.0,
                  "vocab_size": 202048, "weight_formats": ["ggml_q5_k"]}})"));
    // The layers of a file of this model, as its measured pair keeps them.
    const auto& pairs   = spec::Registry::builtin().pairs();
    const auto measured = std::find_if(pairs.begin(), pairs.end(), [](const auto& p) {
        return p.target_repo.starts_with("unsloth/Muse-Glimmer-1.5-30B-GGUF") && p.round_facts;
    });
    check(measured != pairs.end(), "Muse Glimmer 1.5 was measured with its drafter");
    if (measured == pairs.end()) { return; }
    spec::RoundFacts file;
    file.target           = measured->round_facts->target;
    file.head             = measured->round_facts->head;
    const auto read_facts = std::make_shared<const spec::RoundFacts>(file);
    const auto table_of   = [&](std::uint64_t bytes) {
        pr::GgufTensorTable table{.tensor_bytes = bytes};
        table.round_facts = read_facts;
        return table;
    };
    std::string error;
    const auto board = pr::plan_device_of_board("RTX 4090", &error);
    check(board.has_value(), "the RTX 4090 board: " + error);
    if (!board) { return; }
    pr::DryRunInputs inputs;
    inputs.device                 = *board;
    inputs.gpu                    = pr::gpu_key_of(*board);
    const pr::LaunchPlanOptions o = pr::launch_options({});
    inputs.options                = o.options;
    inputs.ask                    = o.ask;
    inputs.drafter_bytes          = 1700ULL << 20;
    facts.round_facts             = read_facts; // the smallest file's, read for the model's shape
    pr::PlannedSubjects subjects(
        pr::PlannedTarget{
            .repo = "someone/Muse-Glimmer-1.5-30B-fine-tuned-GGUF", .facts = facts, .gguf = true},
        inputs.gpu, {});
    inputs.subject_of = subjects.lookup();
    const auto listed = [&] {
        std::vector<pr::QuantListing> out = {
            {.quant = "Q8_0", .format = "gguf", .bytes = 29640000000, .bits = 8},
            {.quant = "Q6_K", .format = "gguf", .bytes = 22870000000, .bits = 6},
            {.quant = "Q5_K_M", .format = "gguf", .bytes = 19810000000, .bits = 5},
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 16930000000, .bits = 4},
            {.quant = "IQ2_XXS", .format = "gguf", .bytes = 7192107520, .bits = 2}};
        out.back().table = table_of(out.back().bytes);
        return out;
    };
    const auto row_of = [](const pr::QuantPlan& plan, const std::string& quant) {
        return std::find_if(plan.rows.begin(), plan.rows.end(),
                            [&](const pr::QuantRow& r) { return r.listing.quant == quant; });
    };
    std::vector<pr::QuantListing> listing = listed();
    const pr::QuantPlan unread            = pr::plan_quants(facts, listing, inputs);
    check(unread.pick && unread.rows[unread.pick->index].listing.quant == "Q6_K",
          "no table read: the largest file that fits");
    const auto five = row_of(unread, "Q5_K_M");
    check(five->drafter_unread && !pr::quant_row_drafts(*five) &&
              pr::quant_row_plain_unknown(*five),
          "a file not read has a drafter without a price: unknown, not plain");
    check(!row_of(unread, "IQ2_XXS")->drafter_unread, "the file read is priced");

    std::vector<std::string> reads;
    const pr::QuantPlan plan =
        pr::plan_quants_read(facts, listing, inputs, [&](const std::string& quant) {
            reads.push_back(quant);
            const auto q = std::find_if(listing.begin(), listing.end(),
                                        [&](const auto& l) { return l.quant == quant; });
            return std::optional<pr::GgufTensorTable>(table_of(q->bytes));
        });
    check(reads == std::vector<std::string>{"Q6_K", "Q8_0", "Q5_K_M"},
          "the pick, the next file up, which may fit, and the next one down are read, none below "
          "one that drafts");
    const auto six = row_of(plan, "Q6_K");
    check(!pr::quant_row_drafts(*six) && !pr::quant_row_plain_unknown(*six),
          "the largest leaves no room for the drafter: plain, and known to be");
    check(plan.pick && plan.rows[plan.pick->index].listing.quant == "Q5_K_M" &&
              pr::quant_row_drafts(plan.rows[plan.pick->index]) && plan.plain_largest_index &&
              *plan.plain_largest_index == std::size_t(six - plan.rows.begin()),
          "the next file down drafts and is the pick: " + plan.rule);
    check(plan.rows[plan.pick->index].planned.speculation.engine.backend ==
              ninferno::SpeculativeBackend::DFlash2,
          "with the drafter its base model names");

    // On 16 GB the next file down has room for the drafter, but not for the context every request
    // is promised beside it: the one after it is read. On 12 GB the next ones have less than three
    // bits a weight, which no drafter is worth, and are not read.
    const auto reads_on = [&](const char* name, std::vector<pr::QuantListing> files) {
        const auto smaller = pr::plan_device_of_board(name, &error);
        check(smaller.has_value(), std::string("the board ") + name + ": " + error);
        std::pair<pr::QuantPlan, std::vector<std::string>> out;
        if (!smaller) { return out; }
        pr::DryRunInputs at = inputs;
        at.device           = *smaller;
        at.gpu              = pr::gpu_key_of(*smaller);
        pr::PlannedSubjects own(
            pr::PlannedTarget{.repo  = "someone/Muse-Glimmer-1.5-30B-fine-tuned-GGUF",
                              .facts = facts,
                              .gguf  = true},
            at.gpu, {});
        at.subject_of = own.lookup();
        out.first     = pr::plan_quants_read(facts, files, at, [&](const std::string& quant) {
            out.second.push_back(quant);
            const auto q = std::find_if(files.begin(), files.end(),
                                            [&](const auto& l) { return l.quant == quant; });
            return std::optional<pr::GgufTensorTable>(table_of(q->bytes));
        });
        return out;
    };
    const auto [on_16, read_16] =
        reads_on("RTX 4070 Ti SUPER",
                 {{.quant = "IQ4_XS", .format = "gguf", .bytes = 15214000000, .bits = 4},
                  {.quant = "Q3_K_M", .format = "gguf", .bytes = 14180000000, .bits = 3},
                  {.quant = "IQ3_S", .format = "gguf", .bytes = 12520000000, .bits = 3},
                  {.quant = "IQ3_XXS", .format = "gguf", .bytes = 11145000000, .bits = 3}});
    check(on_16.pick && on_16.rows[on_16.pick->index].listing.quant == "IQ3_S" &&
              read_16 == std::vector<std::string>{"IQ4_XS", "Q3_K_M", "IQ3_S"},
          "the largest that holds the context beside its drafter: " + on_16.rule);
    const auto [alone, read_alone] =
        reads_on("RTX 4070 Ti SUPER",
                 {{.quant = "IQ4_XS", .format = "gguf", .bytes = 15214000000, .bits = 4},
                  {.quant = "IQ3_XXS", .format = "gguf", .bytes = 11145000000, .bits = 3}});
    check(alone.pick && alone.rows[alone.pick->index].listing.quant == "IQ4_XS" &&
              read_alone == std::vector<std::string>{"IQ4_XS"},
          "a file under the quality floor takes no pick's place above it: " + alone.rule);
    const auto [on_12, read_12] = reads_on(
        "RTX 3060", {{.quant = "Q2_K", .format = "gguf", .bytes = 10683731000, .bits = 2},
                     {.quant = "IQ2_M", .format = "gguf", .bytes = 9845178816, .bits = 2},
                     {.quant = "IQ2_S", .format = "gguf", .bytes = 9130803648, .bits = 2}});
    check(on_12.pick && on_12.rows[on_12.pick->index].listing.quant == "Q2_K" &&
              read_12 == std::vector<std::string>{"Q2_K"},
          "nothing under three bits for a drafter: " + on_12.rule);

    // Without speculation nothing below the pick is read.
    listing                       = listed();
    const pr::LaunchPlanOptions n = pr::launch_options({.spec = "none"});
    inputs.options                = n.options;
    inputs.ask                    = n.ask;
    reads.clear();
    (void)pr::plan_quants_read(facts, listing, inputs, [&](const std::string& quant) {
        reads.push_back(quant);
        return std::optional<pr::GgufTensorTable>(table_of(22870000000));
    });
    check(reads == std::vector<std::string>{"Q6_K", "Q8_0"},
          "--spec none: nothing below the pick is read");
}

// A file is judged as its start serves it (DECISIONS 216). The rows are ranked at their first step,
// which plain decode holds; the start keeps the drafter there beside less for each request. Qwen3.8
// 27B for four requests on an RTX 5070 Ti took UD-Q3_K_XL so, 17,104 tokens each, where UD-IQ3_S
// gives each 32,768 beside the same drafter. The two files on that card with a little more memory
// or less: what each request gets at the start picked is the step its row was ranked by, and where
// the larger file would leave less beside its drafter, the plan says how much.
void test_a_file_is_judged_by_its_start() {
    constexpr double kGiB  = 1024.0 * 1024 * 1024;
    const std::string repo = "unsloth/Qwen3.8-27B-GGUF";
    std::string error;
    const auto board = pr::plan_device_of_board("RTX 5070 Ti,linux,headless", &error);
    check(board.has_value(), "RTX 5070 Ti: " + error);
    if (!board) { return; }
    const std::vector<std::pair<std::string, double>> files = {{"UD-IQ3_S", 11.21},
                                                               {"UD-Q3_K_XL", 12.23}};
    const nlohmann::json header                             = {{"general.architecture", "qwen35"},
                                                               {"qwen35.block_count", 65}, // 64 layers and the MTP block
                                                               {"qwen35.nextn_predict_layers", 1},
                                                               {"qwen35.context_length", 262144},
                                                               {"qwen35.embedding_length", 5120},
                                                               {"qwen35.feed_forward_length", 17408},
                                                               {"qwen35.attention.head_count", 24},
                                                               {"qwen35.attention.head_count_kv", 4},
                                                               {"qwen35.attention.key_length", 256},
                                                               {"qwen35.attention.value_length", 256},
                                                               {"qwen35.full_attention_interval", 4},
                                                               {"qwen35.ssm.conv_kernel", 4},
                                                               {"qwen35.ssm.state_size", 128},
                                                               {"qwen35.ssm.group_count", 16},
                                                               {"qwen35.ssm.time_step_rank", 48},
                                                               {"qwen35.ssm.inner_size", 6144}};
    pr::PlanSourceFacts facts                               = pr::plan_facts_of_gguf_metadata(
        header, static_cast<std::uint64_t>(files.back().second * kGiB));
    facts.model.mtp_bytes       = 335ULL << 20U; // what plain decode does not load
    facts.model.head_bytes      = 1042944000;    // Q6_K in both files, and the draft head is of it
    facts.model.embedding_bytes = 715161600;
    facts.model.params          = 27e9;
    facts.model.vocab = facts.shape.vocab_size = 248320;
    pr::DryRunInputs inputs;
    inputs.device                 = *board;
    inputs.gpu                    = pr::gpu_key_of(*board);
    inputs.gpu.streams            = 4;
    const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 4});
    inputs.options                = o.options;
    inputs.ask                    = o.ask;
    inputs.proposal_planned       = true;
    inputs.drafter_bytes          = 1300ULL << 20U; // of its DFlash2 drafter, a file of its own
    pr::PlannedSubjects subjects(
        pr::PlannedTarget{.repo = repo, .facts = facts, .gguf = true, .commit = kQwen27bCommit},
        inputs.gpu, {});
    inputs.subject_of = subjects.lookup();
    std::vector<pr::QuantListing> listing;
    for (const auto& [quant, gib] : files) {
        listing.push_back({.quant      = quant,
                           .format     = "gguf",
                           .bytes      = static_cast<std::uint64_t>(gib * kGiB),
                           .bits       = 3,
                           .head_bytes = facts.model.head_bytes});
    }
    const auto step = [](std::uint32_t tokens) {
        return tokens >= 32768 ? 32768U : tokens >= 16384 ? 16384U : tokens >= 8192 ? 8192U : 0U;
    };
    int less = 0;
    for (int hundredths = 1460; hundredths <= 1660; hundredths += 5) {
        inputs.device.total_bytes = static_cast<std::uint64_t>(hundredths * 0.01 * kGiB);
        const pr::QuantPlan plan  = pr::plan_quants(facts, listing, inputs);
        const std::string at = std::to_string(hundredths) + " hundredths of a GiB: " + plan.rule;
        const auto* got = plan.pick ? plan.rows[plan.pick->index].planned.plan.chosen() : nullptr;
        check(got != nullptr, "a plan with " + at);
        if (got == nullptr) { continue; }
        const pr::QuantRow& row = plan.rows[plan.pick->index];
        const bool drafts =
            row.planned.speculation.engine.backend != ninferno::SpeculativeBackend::None;
        const std::uint32_t each = std::min<std::uint32_t>(
            got->rung.max_context,
            static_cast<std::uint32_t>(got->rung.kv_pages / 4 *
                                       ninferno::runtime::kAutomaticContextGrain));
        std::cout << at << " | each " << each << '\n';
        check(!drafts || step(each) >= step(row.fit.own_context), "each at its start with " + at);
        if (!plan.rule_params.contains("plain_each")) { continue; }
        const std::uint32_t left = plan.rule_params["plain_each"].get<std::uint32_t>();
        less += left != 0 ? 1 : 0;
        check(drafts && row.listing.quant == "UD-IQ3_S" &&
                  plan.rule_params["plain_largest"] == "UD-Q3_K_XL" &&
                  !plan.rule_params.contains("plain_times_slower") &&
                  (left == 0 || (step(left) < step(each) &&
                                 plan.rule.find("tokens beside its drafter") != std::string::npos)),
              "passed over for what it leaves beside its drafter with " + at);
    }
    check(less > 0, "a larger file that leaves each less");
}

} // namespace

// The shipped registry with the Qwen3.8-27B's pairs measured with their MTP layers alone, so that
// the DFlash2 drafter its GGUF carries is one its pair does not draft with.
std::filesystem::path without_dflash2() {
    nlohmann::json doc;
    std::ifstream(std::string(NINFERNO_SOURCE_DIR) + "/src/spec/data/drafter_registry.json") >> doc;
    for (auto& pair : doc.at("pairs")) {
        if (pair.at("target_repo").get<std::string>().find("Qwen3.8-27B-GGUF@") ==
            std::string::npos) {
            continue;
        }
        auto& tune = pair.at("tune");
        auto kept  = nlohmann::json::array();
        for (const auto& m : tune.at("measurements")) {
            if (!m.at("config").get<std::string>().starts_with("dflash2:")) { kept.push_back(m); }
        }
        tune["measurements"] = kept;
        // The choices are made again from the measurements left (spec::profile_for_target).
        for (const char* name : {"default", "thinking", "non_thinking"}) {
            auto& choice = tune.at(name);
            if (choice.at("config").get<std::string>().starts_with("dflash2:")) {
                choice["config"]  = "mtp:3";
                choice["drafter"] = "mtp";
            }
        }
        tune.erase("portable");
        tune.erase("served");
        tune.erase("fit_fallback");
    }
    const auto path =
        std::filesystem::temp_directory_path() / "ninferno_plan_drafter_kinds_registry.json";
    std::ofstream(path) << doc.dump();
    return path;
}

// A plan that does not find the token ranking the drafters' short output head is made by says so,
// and that they then read the full one; one that finds it says neither.
void test_a_missing_ranking_is_said() {
    std::string error;
    const auto device = pr::plan_device_of_board("RTX 4090,linux,headless", &error);
    check(device.has_value(), "RTX 4090: " + error);
    if (!device) { return; }
    const auto facts   = qwen27b_facts();
    const auto planned = [&](const pr::SpeculationSubject& subject) {
        pr::DryRunInputs inputs;
        inputs.device  = *device;
        inputs.gpu     = pr::gpu_key_of(*device);
        inputs.subject = &subject;
        return pr::to_json(pr::plan_model(facts, inputs).speculation);
    };
    const auto with = planned(qwen27b_on("RTX 4090"));
    ninferno::convert::ranking_dirs_for_test(std::vector<std::filesystem::path>{});
    const auto without = planned(qwen27b_on("RTX 4090"));
    ninferno::convert::ranking_dirs_for_test(std::nullopt);
    check(with.at("ranking_found") == true && with.at("full_head").is_null(),
          "a plan says it found the ranking: " + with.at("full_head").dump());
    check(without.at("ranking_found") == false && without.at("full_head").is_string() &&
              without.at("full_head").get<std::string>().find("full output head") !=
                  std::string::npos,
          "and that it did not, and what the drafters then read: " +
              without.at("full_head").dump());
    pr::SpeculationSubject none = qwen27b_on("RTX 4090");
    none.ranking_found.reset();
    check(planned(none).at("ranking_found").is_null(), "nothing where no conversion asks for it");
    // A GGUF without MTP layers serves its DFlash drafter from a file of its own, no component of
    // the target: that drafter reads the ranking too.
    pr::PlanSourceFacts moe;
    moe.model.model_type        = "qwen3_5_moe_text";
    moe.model.architecture      = "qwen35moe";
    moe.model.hidden            = 2048;
    moe.shape.hidden_size       = 2048;
    moe.shape.num_hidden_layers = 40;
    moe.shape.vocab_size        = 248320;
    moe.shape.experts           = 256;
    moe.shape.experts_per_token = 8;
    moe.shape.base_models       = {"Qwen/Qwen3.6-35B-A3B"};
    for (const bool with_drafters : {true, false}) {
        const pr::SpeculationSubject separate = pr::planned_subject(
            pr::PlannedTarget{.repo          = "unsloth/Qwen3.6-35B-A3B-GGUF",
                              .facts         = moe,
                              .gguf          = true,
                              .with_drafters = with_drafters,
                              .quant         = "UD-IQ2_XXS",
                              .commit        = "a483e9e6cbd595906af30beda3187c2663a1118c"},
            pr::gpu_key_of(*device));
        const bool serves =
            separate.resolved && separate.resolved->profile.overall.config.enabled();
        check((serves || !with_drafters) && separate.ranking_found.has_value() == serves,
              std::string("a separate DFlash drafter's plan says whether it found the ranking") +
                  (with_drafters ? "" : ", without --with-drafters too"));
    }
}

int main() {
    spec::register_analyzer_linear_price();
    spec::Registry::use_file(without_dflash2());
    test_mixed_published_profile_offers_each_drafter();
    test_every_kind_carried();
    test_gain_note_names_where_the_price_is_held_from();
    test_head_resolution();
    test_pool_rule_lab_runs();
    test_one_configuration_tables();
    test_drafter_kind_over_loads();
    test_drafter_kind_under_offload();
    test_subject_in_another_mode();
    test_planned_draft_head();
    test_named_and_fine_tune_provenance();
    test_drafter_downloads_off();
    test_drafting_file_is_read();
    test_a_file_is_judged_by_its_start();
    test_a_missing_ranking_is_said();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "drafter kinds: ok\n";
    return 0;
}
