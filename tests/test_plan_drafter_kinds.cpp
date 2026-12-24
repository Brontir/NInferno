// The configuration choice weighs every drafter a target carries (spec::ResolvedSpeculation::
// other_kinds), on the shipped registry's lab pairs: the Qwen3.8-27B GGUF's sibling pair
// (UD-Q4_K_S, an RTX 5070 Ti) was measured with its MTP layers alone, the DFlash2 drafter the
// target carries resolves by itself (its published profile), the drafter axis offers both, and the
// chosen one serves from its own resolution. CPU.

#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_speculation.h"
#include "product/speculation/speculation.h"
#include "spec/pairs.h"
#include "spec/profile.h"
#include "spec/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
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
pr::SpeculationSubject qwen27b_on(const char* board) {
    std::string error;
    const auto device = pr::plan_device_of_board(std::string(board) + ",linux,headless", &error);
    check(device.has_value(), std::string(board) + ": " + error);
    return pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.8-27B-GGUF",
                                                 .facts         = qwen27b_facts(),
                                                 .gguf          = true,
                                                 .with_drafters = true,
                                                 .quant         = "UD-Q4_K_M",
                                                 .commit        = kQwen27bCommit},
                               device ? pr::gpu_key_of(*device) : spec::GpuKey{});
}

// #1508: a preliminary pair choice (a sibling quantization's tune, the group's prior) gives way to
// the profile the lab measured on this repository's very quantization on this card's own class,
// where that profile drafts with a drafter the pair never measured, at one stream only, and that
// very profile is served. Never a profile of other weights (another quantization's, a fine-tune's
// base model's), and a sibling's accepted measurements always stand. Every expectation is read
// from the shipped registry (its profiles and pairs), so a re-tune that keeps the behaviour keeps
// the test: a case the registry no longer has is skipped, a pair that measured the profile's
// drafter keeps its place.
namespace measured_class {

const std::string kRepo = "unsloth/Qwen3.8-27B-GGUF";

spec::GpuKey key_of(const char* board) {
    std::string error;
    const auto device = pr::plan_device_of_board(std::string(board) + ",linux,headless", &error);
    check(device.has_value(), std::string(board) + ": " + error);
    return device ? pr::gpu_key_of(*device) : spec::GpuKey{};
}

std::string source_of(const pr::SpeculationSubject& s) {
    return s.resolved ? s.resolved->source : std::string("unresolved");
}

// The profile the registry entry `id` publishes for `repo`'s `quant` measured on one of the card's
// own classes (the nearest key first; within it, the one requiring the most drafters), as the
// rule reads it; nullptr when none.
const nlohmann::json* own_measured(const char* id, const spec::GpuKey& gpu, const std::string& repo,
                                   const std::string& quant) {
    const auto* entry = spec::Registry::builtin().by_id(id);
    if (entry == nullptr) { return nullptr; }
    const std::size_t own = std::min(gpu.chain.size(), std::max<std::size_t>(gpu.own_keys, 1));
    for (std::size_t i = 0; i < own; ++i) {
        const nlohmann::json* best = nullptr;
        for (const auto& p : entry->profiles) {
            if (p.value("gpu_class", std::string()) != gpu.chain[i] ||
                !spec::published_measured_here(p, repo, quant) ||
                !spec::memory_in_range(p.value("mem", std::string()), gpu.memory_bytes)) {
                continue;
            }
            if (best == nullptr || p.value("requires", nlohmann::json::array()).size() >
                                       best->value("requires", nlohmann::json::array()).size()) {
                best = &p;
            }
        }
        if (best != nullptr) { return best; }
    }
    return nullptr;
}

// The lab's pair choice for `repo`@`commit`'s `quant` over its MTP layers and DFlash2 drafter, as
// a planned start asks it.
std::optional<spec::PairChoice> pair_of(const spec::GpuKey& gpu, const std::string& repo,
                                        const std::string& commit, const std::string& quant) {
    return spec::pair_choice(spec::Registry::builtin().pairs(), "", "qwen3_5", {"mtp", "dflash2"},
                             spec::label_bits(quant), spec::gpu_generation(gpu), {}, {},
                             repo + "@" + commit, &gpu);
}

// Whether `pair` measured every drafter `published` drafts with (then it keeps its place).
bool measured_its_drafters(const spec::PairChoice& pair, const nlohmann::json& published) {
    std::set<spec::Mode> measured = spec::drafting_modes(pair.profile);
    for (const auto& m : pair.profile.measurements) {
        if (m.config.enabled()) { measured.insert(m.config.mode); }
    }
    for (const auto mode : spec::drafting_modes(spec::profile_from_published(published))) {
        if (!measured.contains(mode)) { return false; }
    }
    return true;
}

bool pair_stands(const pr::SpeculationSubject& s) {
    return s.resolved && (s.resolved->basis == "preliminary" || s.resolved->basis == "measured");
}

pr::SpeculationSubject planned(const spec::GpuKey& gpu, const std::string& repo,
                               const std::string& quant, const std::string& commit,
                               bool with_drafters, pr::PlanSourceFacts facts = qwen27b_facts()) {
    return pr::planned_subject(pr::PlannedTarget{.repo          = repo,
                                                 .facts         = facts,
                                                 .gguf          = true,
                                                 .with_drafters = with_drafters,
                                                 .quant         = quant,
                                                 .commit        = commit},
                               gpu);
}

} // namespace measured_class

void test_measured_class_profile_over_sibling() {
    using namespace measured_class;

    struct Case {
        const char* board;
        const char* quant;
    };

    // The 5070 Ti's UD-IQ4_XS: its own keys hold a gb203 profile measured on UD-IQ4_XS and a
    // gb203:70sm one on UD-IQ3_XXS; the first is the one the pair gives way to and the one served.
    int fired = 0;
    for (const Case c : {Case{"5090", "UD-Q4_K_XL"}, Case{"4090", "UD-Q4_K_XL"},
                         Case{"3090", "UD-Q4_K_XL"}, Case{"5070 Ti", "UD-IQ4_XS"}}) {
        const std::string what = std::string(c.board) + " " + c.quant;
        const spec::GpuKey gpu = key_of(c.board);
        const auto* profile    = own_measured("qwen3.8-27b", gpu, kRepo, c.quant);
        const auto pair        = pair_of(gpu, kRepo, kQwen27bCommit, c.quant);
        if (profile == nullptr || !pair || pair->step == spec::PairStep::Own ||
            measured_its_drafters(*pair, *profile)) {
            std::cout << "note: " << what << ": the registry gives the rule nothing to replace\n";
            continue;
        }
        ++fired;
        const pr::SpeculationSubject with = planned(gpu, kRepo, c.quant, kQwen27bCommit, true);
        const spec::Profile expected      = spec::profile_from_published(*profile);
        const std::string revision        = profile->value("revision", std::string());
        const std::string at              = "(" + profile->value("gpu_class", std::string()) +
                               (revision.empty() ? "" : ", revision " + revision) + ")";
        check(with.resolved &&
                  with.resolved->profile.overall.config.label() ==
                      expected.overall.config.label() &&
                  with.resolved->basis == "own" && source_of(with).ends_with(at),
              what + ": with its drafters, the profile measured on it " + at + " (" +
                  (with.resolved ? with.resolved->profile.overall.config.label() : "none") +
                  " from " + source_of(with) + ")");
        // Every kind it carries is still weighed: what the root does not draft with, alone.
        for (const spec::Mode mode : {spec::Mode::Mtp, spec::Mode::DFlash2}) {
            const bool weighed =
                with.resolved &&
                (drafts_with(with.resolved->profile, mode) ||
                 std::any_of(with.resolved->other_kinds.begin(), with.resolved->other_kinds.end(),
                             [&](const auto& other) { return drafts_with(other.profile, mode); }));
            check(weighed, what + ": a kind it carries is weighed (" + spec::mode_name(mode) + ")");
        }
        const pr::SpeculationSubject alone = planned(gpu, kRepo, c.quant, kQwen27bCommit, false);
        check(alone.resolved && !drafts_with(alone.resolved->profile, spec::Mode::DFlash2),
              what + ": without its drafters no DFlash2 profile serves");
        // Without them (a start that would not run them: they do not fit), that profile's
        // measured fit fallback serves where it drafts with what the target carries (#1508).
        // The resolution a start without them makes (no manifest: the registry entry of the
        // model's shape, over its built-in MTP layers).
        if (expected.fit_fallback && expected.fit_fallback->config.mode == spec::Mode::Mtp) {
            const spec::ResolvedSpeculation bare = spec::resolve_planned_speculation(
                std::nullopt, spec::Registry::builtin().by_id("qwen3.8-27b"), {"text", "mtp"}, gpu,
                kRepo, "", c.quant, "qwen3_5", kRepo + "@" + kQwen27bCommit);
            check(bare.profile.overall.config.label() == expected.fit_fallback->config.label() &&
                      bare.basis == "own" && bare.source.ends_with(at),
                  what + ": without its drafters, the profile's measured fit fallback " +
                      expected.fit_fallback->config.label() + " (" +
                      bare.profile.overall.config.label() + " from " + bare.source + ")");
        }
        // A start never attaches a drafter the served speculation does not run: the profile
        // drafts with DFlash2, the served one (its fit fallback, as where DFlash2 does not fit)
        // with the built-in MTP, and the start without it serves that same configuration under
        // other bounds (the fit fallback's own, the profile's table cleared). #1462's comparison
        // alone would attach it for those bounds; at several streams it still does.
        if (expected.fit_fallback) {
            pr::SpeculationReport fallback;
            fallback.label = expected.fit_fallback->config.label();
            fallback.engine.backend =
                pr::backend_of_drafter_kind(spec::mode_name(expected.fit_fallback->config.mode));
            fallback.depths            = {expected.fit_fallback->config.k};
            fallback.load              = {spec::LoadBound{.lanes = 2, .depth = 1}};
            pr::SpeculationReport bare = fallback;
            bare.load.clear();
            check(!pr::start_attaches_drafters(with, fallback, &bare, 1),
                  what + ": no drafter attached that the served " + fallback.label +
                      " does not run");
            check(pr::start_attaches_drafters(with, fallback, &bare, 8),
                  what + ": several streams keep the comparison");
            pr::SpeculationReport other = bare;
            other.label                 = "mtp:5";
            check(pr::start_attaches_drafters(with, fallback, &other, 1),
                  what + ": another configuration without it: attached (#1462)");
        }
        // A start of several streams keeps the pair (spec::GpuKey::streams): a load table bounds
        // one drafter's depth, and under load the pair's MTP measured faster on the RTX 3090.
        spec::GpuKey loaded               = gpu;
        loaded.streams                    = 8;
        const pr::SpeculationSubject busy = planned(loaded, kRepo, c.quant, kQwen27bCommit, true);
        check(pair_stands(busy), what + ": at 8 streams the pair stays (" + source_of(busy) + ")");
        // The served profile's own choice per request where it keeps no measurements and its two
        // flags draft with one drafter at different depths (the 4090's thinking 11, 7 without).
        pr::SpeculationAsk ask;
        ask.per_request_from_profile = true;
        const bool split             = expected.thinking.config.enabled() &&
                           expected.non_thinking.config.enabled() &&
                           expected.thinking.config.mode == expected.non_thinking.config.mode &&
                           expected.thinking.config.k != expected.non_thinking.config.k;
        check(pr::per_request_of(ask, &with) == split,
              what + ": per request exactly where the profile's flags differ in depth");
        // A preliminary choice keeping no measurements (a group's prior) is no tune's choice per
        // flag: one configuration.
        if (busy.resolved && busy.resolved->basis == "preliminary" &&
            busy.resolved->profile.measurements.empty()) {
            check(!pr::per_request_of(ask, &busy),
                  what + ": a group's prior runs one configuration");
        }
    }
    if (fired == 0) { std::cout << "note: no case of the #1508 rule in this registry\n"; }

    // Another quantization (no profile measured on it on the card's classes) and a fine-tune (its
    // own repository; the base model's profiles measured other weights): the pair stands.
    struct Other {
        const char* board;
        std::string repo, commit, quant;
        bool fine_tune;
    };

    for (const Other& o : {Other{"5090", kRepo, kQwen27bCommit, "UD-Q4_K_M", false},
                           Other{"5090", "mradermacher/Qwen3.8-27B-Uncensored-GGUF",
                                 "f764bdb550c5b63fb4fdddbee54e0d26b87966f3", "Q4_K_M", true}}) {
        const std::string what = std::string(o.board) + " " + o.repo + " " + o.quant;
        const spec::GpuKey gpu = key_of(o.board);
        if (own_measured("qwen3.8-27b", gpu, o.repo, o.quant) != nullptr ||
            !pair_of(gpu, o.repo, o.commit, o.quant)) {
            std::cout << "note: " << what << ": measured itself, or no pair: skipped\n";
            continue;
        }
        pr::PlanSourceFacts facts = qwen27b_facts();
        if (o.fine_tune) { facts.shape.base_models = {"Qwen/Qwen3.8-27B"}; }
        const pr::SpeculationSubject s = planned(gpu, o.repo, o.quant, o.commit, true, facts);
        check(pair_stands(s),
              what + ": its pair stands, not a profile of other weights (" + source_of(s) + ")");
    }

    // A sibling's accepted measurements stand wherever it is asked, also on a card with more
    // memory than its lab board where a drafter it left untested may fit: a HauhauCS Gemma 4 12B
    // pair tuned on a 12 GB card, asked for another quantization on a 16 GB RTX 4060 Ti.
    const auto& pairs = spec::Registry::builtin().pairs();
    const auto hauhau = std::find_if(pairs.begin(), pairs.end(), [](const spec::MeasuredPair& p) {
        return p.target_repo.starts_with("HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced@");
    });
    if (hauhau != pairs.end()) {
        const std::string revision   = hauhau->target_repo.substr(0, hauhau->target_repo.find(' '));
        const spec::GpuKey rtx4060ti = pr::gpu_key_of(pr::plan_device_of_stats(
            "NVIDIA GeForce RTX 4060 Ti", 16ULL << 30, 8, 9, false, 0x2805, 34));
        const auto choice            = spec::pair_choice(
            pairs, "", hauhau->engine, {"gemma4_assistant", "dflash"}, spec::label_bits("Q4_K_S"),
            spec::gpu_generation(rtx4060ti), {}, {}, revision, &rtx4060ti);
        check(choice && choice->step != spec::PairStep::Group,
              "RTX 4060 Ti 16 GB: the 12 GB card's sibling answers for what it measured (" +
                  (choice ? choice->source : std::string("none")) + ")");
    }
}

// An artifact that carries every drafter its card's own profile needs (converted with them built
// in) serves that profile and names no profile of another key as missing a drafter: the note
// and the served profile come from one chain (#1508: the RTX 5070 Ti's UD-IQ3_XXS start logged
// "gb206 needs the drafter(s) ," with an empty list).
void test_no_missing_drafter_named_where_all_are_built_in() {
    using namespace measured_class;

    struct Case {
        const char* board;
        const char* quant;
    };

    int fired = 0;
    for (const Case& c : {Case{"5070 Ti", "UD-IQ3_XXS"}, Case{"5070 Ti", "UD-IQ4_XS"},
                          Case{"4090", "UD-Q4_K_XL"}, Case{"3090", "UD-Q4_K_XL"}}) {
        const spec::GpuKey gpu = key_of(c.board);
        const auto* own        = own_measured("qwen3.8-27b", gpu, kRepo, c.quant);
        if (own == nullptr) {
            std::cout << "note: no own profile for " << c.board << " " << c.quant << '\n';
            continue;
        }
        ++fired;
        const std::string what            = std::string(c.board) + " " + c.quant;
        const spec::ResolvedSpeculation r = spec::resolve_planned_speculation(
            std::nullopt, spec::Registry::builtin().by_id("qwen3.8-27b"),
            {"text", "mtp", "dflash2"}, gpu, kRepo, "", c.quant, "qwen3_5",
            kRepo + "@" + kQwen27bCommit);
        const std::string expected = spec::profile_from_published(*own).overall.config.label();
        check(r.profile.overall.config.label() == expected,
              what + ": the own profile " + expected + " serves (" +
                  r.profile.overall.config.label() + " from " + r.source + ")");
        for (const auto& note : r.notes) {
            check(note.find("needs the drafter(s)") == std::string::npos,
                  what + ": no drafter named missing: " + note);
        }
    }
    check(fired > 0, "an own profile measured on these weights in the registry");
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

// The columns a round gives to the likeliest places enter the prices of a start whose rounds choose
// them: not under --side-drafts off or --activations exact, whose rounds verify whole chains.
void test_whole_chains() {
    spec::GpuKey gpu = pr::gpu_key_of(
        pr::plan_device_of_stats("NVIDIA GeForce RTX 4090", 24ULL << 30, 8, 9, false, 0x2684, 128));
    const pr::PlannedTarget target{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                                   .facts  = qwen27b_facts(),
                                   .gguf   = true,
                                   .quant  = "UD-Q4_K_M",
                                   .commit = kQwen27bCommit};
    const auto chooses = [&](std::uint32_t side_draft_tokens,
                             ninferno::ActivationMode activations) {
        gpu.ask_of_start(8, activations, {.side_draft_tokens = side_draft_tokens});
        const pr::SpeculationSubject mtp =
            pr::subject_of_mode(pr::planned_subject(target, gpu), spec::Mode::Mtp);
        const spec::Profile& priced = pr::head_priced_profile(mtp);
        const ninferno::SpeculativeOptions options{.backend = ninferno::SpeculativeBackend::Mtp,
                                                   .draft_tokens = 5};
        check(priced.chooses_columns == !pr::priced_side_drafts(options, priced).empty(),
              "side drafts priced where the rounds choose their columns");
        return priced.chooses_columns;
    };
    check(gpu.streams == 0 &&
              chooses(ninferno::SpeculativeOptions::kSideDraftsAuto,
                      ninferno::ActivationMode::Fast) &&
              chooses(4, ninferno::ActivationMode::Int8) && gpu.streams == 8,
          "rounds that choose their columns priced as whole chains");
    check(!chooses(0, ninferno::ActivationMode::Fast) &&
              !chooses(ninferno::SpeculativeOptions::kSideDraftsAuto,
                       ninferno::ActivationMode::Exact),
          "rounds of whole chains priced with the columns they do not choose");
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
        // R_1 is one round in plain steps, whatever the sections it is averaged over (#1570).
        check(!priced.round_price_one.empty() &&
                  std::all_of(priced.round_price_one.begin(), priced.round_price_one.end(),
                              [](const auto& kv) { return kv.second > 1.0 && kv.second < 3.0; }),
              std::string(board) + ": a one-request round's price is a round in plain steps");
        check(&pr::head_priced_profile(subject) == &subject.resolved->profile,
              std::string(board) + ": a subject that measured MTP prices the head from its own");

        // The head fallback's load table (fit_fallbacks' Head step, and the pool rule's head)
        // follows the profile that prices it (#777): where the facts price the card's rounds they
        // derive it from the model's own MTP measurement (on the RTX 4090 2:3,5:2,6:3,7:2,9:0: each
        // count runs the depth whose C x (k + 1) rows fill its 8-row tiles best, depth 3 through 4
        // streams (16 rows) and at 6 (24), depth 2 at 5 (15 of 16) and 7 (21 of 24), #795,
        // DECISIONS 117; on the RTX 3090 a table of its own, basis facts, #794); without that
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
        check(head && bare_head && bare_head->load_basis == "none" &&
                  (std::string(board) == "4090"
                       ? table(*head) == "2:3,5:2,6:3,7:2,9:0/facts"
                       : !head->engine.load.empty() && table(*head).ends_with("/facts")),
              std::string(board) +
                  ": the head fallback's table from the model's MTP measurement (" +
                  (head ? table(*head) : std::string("none")) + " against " +
                  (bare_head ? table(*bare_head) : std::string("none")) + ")");
    }

    const auto& pairs = spec::Registry::builtin().pairs();
    const auto bits   = spec::label_bits("UD-Q4_K_M");
    const auto at     = [&](const std::string& repo, const std::vector<std::string>& kinds) {
        return spec::pair_choice(pairs, "", "qwen3_5", kinds, bits, "sm86", {}, {}, repo);
    };
    const auto base = at("unsloth/Qwen3.8-27B-GGUF@" + kQwen27bCommit, {"mtp"});
    check(base && base->step == spec::PairStep::Sibling &&
              base->source.find("unsloth/Qwen3.8-27B-GGUF") != std::string::npos,
          "the base model's sibling pair answers for its MTP (" +
              (base ? base->source : std::string("none")) + ")");
    // Another revision of the repository is the same model (DECISIONS 118): the siblings measured
    // at its other commit answer, said so.
    const auto other_commit =
        at("unsloth/Qwen3.8-27B-GGUF@0000000000000000000000000000000000000000", {"mtp"});
    check(other_commit && other_commit->step == spec::PairStep::Sibling &&
              other_commit->source.find("unsloth/Qwen3.8-27B-GGUF") != std::string::npos &&
              other_commit->source.find("at the repository's commit") != std::string::npos,
          "another revision: the repository's siblings, said so (" +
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

// #1330: the 27B's published ad103 profile (RTX 4070 Ti SUPER) drafts mtp:3+head by default and
// for non-thinking requests, dflash2:7 for thinking ones. At the default thinking flag the drafter
// axis offers the MTP too (subject_of_mode runs MTP's default where a choice is another drafter's),
// so the choice can weigh it on a 16 GB card where DFlash2 does not fit. (The gb203:70sm profile
// this case read first thinks with mtp:3+head since #1367's chat-like corpus: no longer mixed.)
void test_mixed_published_profile_offers_each_drafter() {
    pr::PlanSourceFacts facts;
    facts.model.model_type        = "qwen3_5_text";
    facts.model.architecture      = "qwen35";
    facts.model.hidden            = 5120;
    facts.shape.hidden_size       = 5120;
    facts.shape.num_hidden_layers = 64;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    const spec::GpuKey gpu        = pr::gpu_key_of(pr::plan_device_of_stats(
        "NVIDIA GeForce RTX 4070 Ti SUPER", 16ULL << 30, 8, 9, false, 0x2705, 66));
    const pr::SpeculationSubject subject =
        pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.8-27B-GGUF",
                                              .facts         = facts,
                                              .gguf          = true,
                                              .with_drafters = true,
                                              .quant         = "UD-IQ3_XXS",
                                              .commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502"},
                            gpu);
    if (!subject.resolved) {
        check(false, "the 27B resolves on the RTX 4070 Ti SUPER");
        return;
    }
    const spec::Profile& profile = subject.resolved->profile;
    const bool mixed             = spec::pick(profile, false).config.mode == spec::Mode::Mtp &&
                       spec::pick(profile, true).config.mode != spec::Mode::Mtp;
    check(mixed, "the ad103 profile is mixed (MTP non-thinking, another drafter thinking): " +
                     subject.resolved->source);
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

// The forced-depth grids' direction (r1297, 04.12; DECISIONS 109): without a per-request choice
// the Engine runs the thinking default's configuration for every request, and the table judges it
// on the thinking section and the answers. On the RTX 5090 (Qwen3.6-35B-A3B UD-Q4_K_M) depth 3 is
// best from two streams (970.6 / 1355.1 / 1689.8 tok/s at C2 / C4 / C8 against 902.5 / 1209.7 /
// 1384.4 at depth 7). Since #1367 (the tune corpus's thinking section chat-like) the sibling pair
// it resolves to thinks with dflash:3+head too, so every choice is one configuration and the
// profile's table drafts depth 3 to eight streams either way; before it, the thinking choice was
// dflash:7+head, the one table drafted 3 from two streams and per request the profile's table
// drafted 7 to six. On the RTX 3060 (Qwen3.5-9B
// Q4_K_M) the Engine's choices are all dflash:7, so the profile's table bounds it already:
// depth 7 at C2, where the grid measured depth 3 12 % faster. That is the law's price of a 16-row
// verify (R_1 / R_2 0.87 against 0.82 measured), not the table's rule: the analyzer's price of
// the dense linears (#1350, PR 1356) is what moves it.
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
        std::string one, each;
        bool one_config; // the one table applies (else every choice is one configuration already)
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
    const std::vector<Case> cases = {
        // At one stream the gb202 profile measured on this very quantization replaces the
        // sibling pair's estimate whatever it drafts with (#1512): its table.
        {"5090", "unsloth/Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c",
         "UD-Q4_K_M", moe, "2:7,9:0", "2:7,9:0", false},
        {"3060", "unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Q4_K_M",
         dense, "2:7,4:3,9:0", "2:7,4:3,9:0", false},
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
        const bool per_request       = pr::per_request_of(ask, &subject);
        const auto one               = pr::served_speculation(subject, ask.thinking, false);
        const auto each              = pr::served_speculation(subject, ask.thinking, true);
        check(!per_request && one && one->load_one_configuration == c.one_config &&
                  table(*one) == c.one,
              std::string(c.board) + " " + c.repo + ": one configuration's table " +
                  (one ? table(*one) : std::string("none")));
        check(each && !each->load_one_configuration && table(*each) == c.each,
              std::string(c.board) + " " + c.repo + ": per request, the profile's table " +
                  (each ? table(*each) : std::string("none")));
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

// #1412, DECISIONS 117: the drafter axis's default is the drafter a server of C streams gains most
// with over the loads it runs (load_price at 1, 2, 4, ... and C). RTX 3090, Qwen3.5-9B-MTP
// Q4_K_M (the shipped registry's pair, priced on the GA102's rates): the profile's
// dflash:7+head is the one-request choice, measured best there (330 tok/s against mtp:4's 312),
// and 8-13 % behind mtp:3 at 2-8 streams (oracle, short chat, 32K x 8). At C = 8 the MTP option
// prices above it over the loads and is the default; at one stream the profile's choice stands.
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
    std::string error;
    const auto device = pr::plan_device_of_board("3090,linux,headless", &error);
    check(device.has_value(), "3090: " + error);
    const pr::SpeculationSubject subject =
        pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.5-9B-MTP-GGUF",
                                              .facts         = dense,
                                              .gguf          = true,
                                              .with_drafters = true,
                                              .quant         = "Q4_K_M",
                                              .commit = "9716a636ee4bddc3fed678220b7a33dd2a4160ae"},
                            device ? pr::gpu_key_of(*device) : spec::GpuKey{});
    pr::SpeculationAsk ask;
    ask.per_request_from_profile = true;
    const auto label_of          = [](const pr::DrafterAxis& axis, std::size_t option) {
        return option == 0 || option > axis.options.size() ? std::string("plain")
                                                                    : axis.options[option - 1].label;
    };
    const pr::DrafterAxis one  = pr::drafter_axis(subject, ask, 1);
    const pr::DrafterAxis many = pr::drafter_axis(subject, ask, 8);
    check(one.options.size() == 2 && many.options.size() == 2,
          "3090 9B-MTP: the axis offers DFlash and MTP");
    check(one.default_drafter == one.profile_drafter &&
              label_of(one, one.default_drafter).rfind("dflash:", 0) == 0,
          "3090 9B-MTP at one stream: the profile's " + label_of(one, one.profile_drafter) +
              " stands (default " + label_of(one, one.default_drafter) + ")");
    check(many.load_price.size() == many.options.size(),
          "3090 9B-MTP: a load price beside each option");
    bool priced = !many.load_price.empty();
    for (const auto& price : many.load_price) { priced = priced && price.has_value(); }
    check(priced, "3090 9B-MTP at C8: every option is priced over the loads");
    check(label_of(many, many.profile_drafter).rfind("dflash:", 0) == 0 &&
              label_of(many, many.default_drafter).rfind("mtp:", 0) == 0,
          "3090 9B-MTP at C8: the default moves from " + label_of(many, many.profile_drafter) +
              " to the MTP option (" + label_of(many, many.default_drafter) + ")");
    if (priced && many.default_drafter != 0 && many.profile_drafter != 0) {
        check(*many.load_price[many.default_drafter - 1] >
                  *many.load_price[many.profile_drafter - 1],
              "3090 9B-MTP at C8: the default prices above the profile's over the loads");
    }
}

// A target not converted yet is priced at the draft head rows its conversion will keep
// (spec::ResolvedSpeculation::planned_rows), as the converted file then is. unsloth's
// Qwen3.5-9B-MTP UD-Q5_K_XL on an RTX 4070 Ti: the lab's artifact drafts with the whole head, and
// at its price the first start of four and eight streams took DFlash, fetched it, converted again
// and served MTP.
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
    const auto default_of = [](const pr::SpeculationSubject& subject, std::uint32_t streams) {
        pr::SpeculationAsk ask;
        ask.per_request_from_profile = true;
        const pr::DrafterAxis axis   = pr::drafter_axis(subject, ask, streams);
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
    // What the converter keeps: 65,536 rows for MTP, 147,456 for DFlash by its bytes, which this
    // plan does not know yet (a step of 8,192 less).
    const spec::ProposalRows& rows = *subject.resolved->planned_rows;
    check(rows.of("mtp") == 65536, "MTP's rows: " + std::to_string(rows.of("mtp")));
    check(rows.of("dflash") == 139264, "DFlash's rows: " + std::to_string(rows.of("dflash")));
    for (const std::uint32_t streams : {1U, 4U, 8U}) {
        const std::string label = default_of(subject, streams);
        std::cout << "planned draft head, " << streams
                  << " streams: " << default_of(unread, streams) << " at the lab's rows, " << label
                  << " at its own\n";
        check(label.rfind(streams == 1 ? "dflash:" : "mtp:", 0) == 0,
              std::to_string(streams) + " streams plan " + label);
    }
}

namespace {

// #1331: Volta's tables measured on the lab's Quadro GV100 (spec-tune --load 2,4,8, context 8192).
// Every Volta board is the GV100 chip, so no second card ever gives the round facts a Volta rate
// (spec::CardRates::known): the price cannot bound the load, and the class's measured table does
// (measured_or_unpriced), on the Quadro and on a Tesla V100 alike. Without it the load was
// unpriced, plain decode from two streams.
void test_volta_measured_tables() {
    const auto table = [](const pr::ServedSpeculation& s) {
        std::string out;
        for (const auto& bound : s.engine.load) {
            out += (out.empty() ? "" : ",") + std::to_string(bound.lanes) + ":" +
                   std::to_string(bound.draft_tokens);
        }
        return out;
    };
    // A GGUF target's facts as the plan reads them for the registry (family, shape, lineage).
    const auto facts = [](const char* model_type, const char* architecture, std::uint64_t hidden,
                          std::uint64_t layers, std::uint64_t vocab, bool mtp, const char* base) {
        pr::PlanSourceFacts f;
        f.model.model_type        = model_type;
        f.model.architecture      = architecture;
        f.model.hidden            = hidden;
        f.shape.hidden_size       = hidden;
        f.shape.num_hidden_layers = layers;
        f.shape.vocab_size        = vocab;
        f.shape.builtin_mtp       = mtp;
        f.shape.base_models       = {base};
        return f;
    };
    const auto q9 = facts("qwen3_5_text", "qwen35", 4096, 32, 248320, true, "Qwen/Qwen3.5-9B");
    const auto g26 =
        facts("gemma4_text", "gemma4", 2816, 30, 262144, false, "google/gemma-4-26B-A4B-it");
    const auto g31 =
        facts("gemma4_text", "gemma4", 5376, 60, 262144, false, "google/gemma-4-31B-it");
    const auto nem = facts("nemotron_h", "nemotron_h_moe", 2688, 52, 131072, false,
                           "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16");
    const auto qw4 =
        facts("qwen4_moe_text", "qwen4moe", 2048, 40, 248320, true, "Qwen/Qwen4-35B-A3B");
    for (const char* board : {"Quadro GV100", "Tesla V100 PCIe 32GB"}) {
        std::string error;
        const auto device =
            pr::plan_device_of_board(std::string(board) + ",linux,headless", &error);
        check(device.has_value(), std::string(board) + ": " + error);
        const spec::GpuKey gpu = device ? pr::gpu_key_of(*device) : spec::GpuKey{};
        // The lab's GGUF at the revision the GV100 measured.
        const auto on = [&](const char* repo, const pr::PlanSourceFacts& f, const char* quant,
                            const char* commit) {
            return pr::planned_subject(pr::PlannedTarget{.repo          = repo,
                                                         .facts         = f,
                                                         .gguf          = true,
                                                         .with_drafters = true,
                                                         .quant         = quant,
                                                         .commit        = commit},
                                       gpu);
        };

        struct Case {
            const char* what;
            pr::SpeculationSubject subject;
            std::string load;
        };

        const std::vector<Case> cases = {
            // The sibling pair's MTP layers (no proposal head, as the GGUF's artifact serves them):
            // depth 3 at two streams, 1 at three and four, plain from five.
            {"Qwen3.8-27B", qwen27b_on(board), "2:3,3:1,5:0"},
            // The registry pair's dflash:7 (its GV100 tune, the class's profile's template).
            {"Qwen3.5-9B Q4_K_M",
             on("unsloth/Qwen3.5-9B-GGUF", q9, "Q4_K_M",
                "3885219b6810b007914f3a7950a8d1b469d598a5"),
             "2:3,5:0"},
            // Gemma 4's assistant at its sibling's depth: unbounded at two streams (26B), 1 at
            // three and four, 3 again from five (26B), 1 from three on (31B).
            {"Gemma 4 26B-A4B UD-Q4_K_XL",
             on("unsloth/gemma-4-26B-A4B-it-GGUF", g26, "UD-Q4_K_XL",
                "c099eb48e663fd284577b04978a94ffccb261841"),
             "3:1,5:3"},
            {"Gemma 4 31B UD-Q4_K_XL",
             on("unsloth/gemma-4-31B-it-GGUF", g31, "UD-Q4_K_XL",
                "c1ac76e99d5513b141e8adde7288b85c3f9c32ec"),
             "2:3,3:1"},
            // The Nemotron's MTP drafter on the ga102 choices: depth 1 at two streams, plain from
            // three.
            {"Nemotron 3.5 Lightning UD-Q4_K_XL",
             on("unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", nem, "UD-Q4_K_XL",
                "f2d3fe3694501008786e81e5f20360cbf715496a"),
             "2:1,3:0"},
            // Qwen4's MTP block with its head: depth 1 at two streams, plain from three.
            {"Qwen4-35B-A3B UD-Q4_K_M",
             on("unsloth/Qwen4-35B-A3B-GGUF", qw4, "UD-Q4_K_M",
                "85a51187d937d87d799be9a10fa30732ee31432c"),
             "2:1,3:0"},
        };
        for (const Case& c : cases) {
            const auto served = pr::served_speculation(c.subject, true, false);
            check(served && served->load_basis == "measured" && table(*served) == c.load,
                  std::string(board) + " " + c.what + ": the GV100's measured table " + c.load +
                      ", served " +
                      (served ? table(*served) + " (" + served->load_basis + ")"
                              : std::string("nothing")));
        }
    }
}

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

} // namespace

int main() {
    test_volta_measured_tables();
    test_mixed_published_profile_offers_each_drafter();
    test_every_kind_carried();
    test_gain_note_names_where_the_price_is_held_from();
    test_head_resolution();
    test_pool_rule_lab_runs();
    test_one_configuration_tables();
    test_drafter_kind_over_loads();
    test_planned_draft_head();
    test_named_and_fine_tune_provenance();
    test_drafter_downloads_off();
    test_whole_chains();
    test_measured_class_profile_over_sibling();
    test_no_missing_drafter_named_where_all_are_built_in();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "drafter kinds: ok\n";
    return 0;
}
