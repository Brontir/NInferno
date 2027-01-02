// What a plan says of a request the card's memory refuses and --expert-offload auto would hold: the
// plan of that start itself, and nothing where the offload does not help. A GGUF's header in a
// sparse file, on named boards: no GPU and no weights.

#include "convert/ggml_quants.h"
#include "convert/gguf_headers.h"
#include "convert_native/gguf_writer.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "serve/plan_offline.h"
#include "serve/serve_options.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <unistd.h>

namespace {

namespace fs = std::filesystem;
namespace pr = ninferno::product;
namespace sv = ninferno::serve;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

// A 35B of 40 layers in Q4_K; `experts`: 18 GiB of routed ones, else dense layers as large.
void write_model(const fs::path& path, bool experts) {
    ninferno::convert::testing::GgufWriter w;
    const std::string arch = experts ? "qwen35moe" : "qwen35";
    w.kv_str("general.architecture", arch);
    w.kv_str("tokenizer.chat_template", "{{ messages }}");
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, std::uint32_t>>{
             {"block_count", 40},
             {"context_length", 262144},
             {"embedding_length", 2048},
             {"feed_forward_length", experts ? 512 : 131072},
             {"attention.head_count", 16},
             {"attention.head_count_kv", 2},
             {"attention.key_length", 256},
             {"attention.value_length", 256},
             {"full_attention_interval", 4},
             {"vocab_size", 248320},
             {"ssm.conv_kernel", 4},
             {"ssm.state_size", 128},
             {"ssm.group_count", 16},
             {"ssm.time_step_rank", 32},
             {"ssm.inner_size", 4096}}) {
        w.kv_u32(arch + "." + key, value);
    }
    if (experts) {
        w.kv_u32(arch + ".expert_count", 256);
        w.kv_u32(arch + ".expert_used_count", 8);
        w.kv_u32(arch + ".expert_feed_forward_length", 512);
    }
    const auto q4k = [&](const std::string& name, std::vector<std::uint64_t> ne) {
        std::uint64_t elements = 1;
        for (const auto n : ne) { elements *= n; }
        w.tensor_hole(name, ne, ninferno::convert::ggml::Q4_K, elements / 256 * 144);
    };
    q4k("token_embd.weight", {2048, 248320});
    q4k("output.weight", {2048, 248320});
    for (int layer = 0; layer < 40; ++layer) {
        const std::string block = "blk." + std::to_string(layer) + ".";
        q4k(block + "attn_output.weight", {4096, 2048});
        if (experts) {
            q4k(block + "ffn_gate_exps.weight", {2048, 512, 256});
            q4k(block + "ffn_up_exps.weight", {2048, 512, 256});
            q4k(block + "ffn_down_exps.weight", {512, 2048, 256});
        } else {
            q4k(block + "ffn_gate.weight", {2048, 131072});
            q4k(block + "ffn_up.weight", {2048, 131072});
            q4k(block + "ffn_down.weight", {131072, 2048});
        }
    }
    const auto head = w.finish();
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(head.data()),
               static_cast<std::streamsize>(head.size()));
    fs::resize_file(path, head.size() + w.holes());
}

sv::ServeOptions asked(const fs::path& model, const std::string& board) {
    sv::ServeOptions o;
    o.model_source    = model.string();
    o.plan_only       = true;
    o.plan_no_load    = true;
    o.plan_device     = board;
    o.max_concurrency = 4;
    o.max_context     = 32768;
    o.expert_offload_given = true; // --expert-offload off
    return o;
}

} // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() / ("ninferno_offload_advice_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const fs::path moe = dir / "moe.gguf", dense = dir / "dense.gguf";
    write_model(moe, true);
    write_model(dense, false);

    sv::ServeOptions options = asked(moe, "RTX 4060 Ti 16GB");
    const auto refused       = sv::plan_without_load(options);
    const std::string advice = sv::offload_advice(options);
    options.expert_offload   = ninferno::ExpertOffload::Auto;
    const auto started       = sv::plan_without_load(options);
    check(!refused.fits && started.fits, "18 GiB of experts fit 16 GB only in system RAM");
    check(refused.offloaded && started.offloaded, "both plans name what the offload holds");
    if (refused.offloaded && started.offloaded) {
        const auto& named = *refused.offloaded;
        const auto& held  = *started.offloaded;
        check(named.rung.max_context == 32768 && named.rung.max_context == held.rung.max_context &&
                  named.rung.kv_pages == held.rung.kv_pages &&
                  named.rung.prefill_chunk == held.rung.prefill_chunk &&
                  named.cache_mib == held.cache_mib && named.host_bytes == held.host_bytes,
              "the refusal names the rung of a start with the offload");
        check(advice == sv::describe(held) &&
                  advice.starts_with("--expert-offload auto holds 32,768 tokens x "),
              "the advice of a refused start: " + advice);
        check(refused.text.find(advice) != std::string::npos, "the plan prints it");
        check(refused.json.contains("fits_offloaded") && !started.json.contains("fits_offloaded"),
              "a field of its own, where the plan does not fit alone");
    }
    check(sv::offload_advice(options).empty(), "nothing is named to a start that offloads already");

    const auto roomy = sv::plan_without_load(asked(moe, "RTX 5090"));
    check(roomy.fits && !roomy.offloaded, "a card with room for the whole model hears nothing");
    const auto whole = sv::plan_without_load(asked(dense, "RTX 4060 Ti 16GB"));
    check(!whole.fits && !whole.offloaded &&
              sv::offload_advice(asked(dense, "RTX 4060 Ti 16GB")).empty(),
          "a dense model has no experts to keep in system RAM");

    // Without the flag: the offload where the whole model does not fit, the whole model where the
    // card has room or there are no experts.
    const auto by_itself = [&](const fs::path& model, const std::string& board) {
        sv::ServeOptions o     = asked(model, board);
        o.expert_offload_given = false;
        return sv::plan_without_load(o);
    };
    const auto taken = by_itself(moe, "RTX 4060 Ti 16GB");
    check(taken.fits && taken.json.value("expert_offload_why", "") == taken.offload_why &&
              taken.offload_why.find("GiB of experts in pinned system RAM") != std::string::npos &&
              taken.offload_why.find("the whole model does not fit") != std::string::npos,
          "a start that does not fit takes the offload by itself: " + taken.offload_why);
    check(by_itself(moe, "RTX 5090").offload_why.empty() &&
              by_itself(dense, "RTX 4060 Ti 16GB").offload_why.empty(),
          "a model that fits with room, and a dense one, stay as they are");

    // Where the engine refuses a whole model that the rule had kept: the offload, unless the flag
    // was given or there are no experts.
    sv::ServeOptions kept     = asked(moe, "RTX 4060 Ti 16GB");
    kept.expert_offload_given = false;
    check(sv::offload_instead(kept) == advice &&
              kept.expert_offload == ninferno::ExpertOffload::Auto &&
              sv::offload_instead(kept).empty(),
          "a refused start takes the offload, once");
    sv::ServeOptions off = asked(moe, "RTX 4060 Ti 16GB"), flat = asked(dense, "RTX 4060 Ti 16GB");
    flat.expert_offload_given = false;
    check(sv::offload_instead(off).empty() && off.expert_offload == ninferno::ExpertOffload::Off &&
              sv::offload_instead(flat).empty() &&
              flat.expert_offload == ninferno::ExpertOffload::Off,
          "--expert-offload off and a dense model keep their refusal");

    // A context that neither holds: the refusal is the whole model's, with its numbers, and names
    // no offload.
    sv::ServeOptions beyond     = asked(moe, "RTX 3050 6GB");
    beyond.expert_offload_given = false;
    beyond.max_context          = 262144;
    beyond.kv_cache             = ninferno::KvCacheStorage::BFloat16;
    const auto past             = sv::plan_without_load(beyond);
    check(!past.fits && past.offload_why.empty() && !past.offloaded &&
              !past.json.contains("expert_offload_why") && !past.json.contains("fits_offloaded") &&
              past.text.find("does not fit: ") != std::string::npos,
          "a context beyond both starts is refused as the whole model's: " + past.text);

    // The rule, of two plans that fit.
    pr::StartPlan whole_plan, other;
    whole_plan.fits = other.fits = true;
    whole_plan.rung = other.rung = ninferno::runtime::PlanRung{
        .max_context = 32768, .kv_pages = 4 * 512, .prefill_chunk = 1024};
    whole_plan.holds_requests = other.holds_requests = true;
    other.pinned_expert_bytes                        = std::uint64_t{18} << 30;
    whole_plan.seconds                               = [] { return 3.0; };
    other.seconds                                    = [] { return 2.4; };
    const auto whole_start                           = [&] { return whole_plan; };
    check(!pr::offload_for_price(whole_plan, other).empty(), "the one priced much faster");
    other.seconds = [] { return 2.5; };
    check(pr::offload_for_price(whole_plan, other).empty(),
          "a gain within the price's error moves nothing");
    check(pr::offload_for_room(whole_plan, other, whole_start).empty(),
          "a model with room for its requests");
    whole_plan.holds_requests = false;
    check(!pr::offload_for_room(whole_plan, other, whole_start).empty(), "one without that room");
    other.holds_requests = false;
    check(pr::offload_for_room(whole_plan, other, whole_start).empty(),
          "where the offload has no more either");
    other.holds_requests = true;
    whole_plan.fits      = false;
    check(!pr::offload_for_room(whole_plan, other, whole_start).empty() &&
              !pr::offload_for_price(whole_plan, other).empty(),
          "a model that does not fit");
    other.every_expert_held = true;
    check(pr::offload_for_room(whole_plan, other, whole_start).empty(),
          "a cache of every expert is no offload");
    other.every_expert_held   = false;
    other.pinned_expert_bytes = 0;
    check(pr::offload_for_room(whole_plan, other, whole_start).empty(),
          "a host that cannot pin the experts");
    // One request's context held, 4 chats' of 8,192 tokens not: as many times slower as the offload
    // holds more of the need, and no more (#2699).
    whole_plan.fits = whole_plan.holds_one = true;
    other.pinned_expert_bytes              = std::uint64_t{18} << 30;
    whole_plan.need_pages                  = 512;
    whole_plan.rung.kv_pages               = 256;
    other.seconds                          = [] { return 5.9; };
    check(!pr::offload_for_room(whole_plan, other, whole_start).empty(), "twice the need, 1.97 x");
    other.seconds = [] { return 6.1; };
    check(pr::offload_for_room(whole_plan, other, whole_start).empty(), "twice the need, 2.03 x");
    whole_plan.holds_one = false;
    check(!pr::offload_for_room(whole_plan, other, whole_start).empty(),
          "a request the whole model cannot hold at any price");
    whole_plan.holds_one = true;
    other.seconds        = [] { return std::optional<double>(); };
    check(!pr::offload_for_room(whole_plan, other, whole_start).empty(), "no price: room decides");

    // One request: what was asked for, and 16,384 tokens where nothing was (DECISIONS 531).
    const auto holds = [](std::uint32_t context, std::uint32_t need, bool automatic) {
        return pr::holds_one_request({.max_context = context, .kv_pages = 512, .prefill_chunk = 1024},
                                     {.context = need, .kv_pages = 2048}, automatic);
    };
    check(holds(25216, 32768, true) && holds(16384, 32768, true) && !holds(16383, 32768, true),
          "an automatic context of a whole model");
    check(!holds(25216, 32768, false) && holds(32768, 32768, false) && holds(8192, 8192, false) &&
              holds(8192, 8192, true),
          "a context asked for, and a model with no longer one");

    // A plan from a repository's name knows a drafter in a file of its own by its size alone, and a
    // start uploads it beside the target: it takes its room from the cache (#2599).
    std::string error;
    const auto device = pr::plan_device_of_board("4060 Ti 16GB,linux,headless", &error);
    check(device.has_value(), "RTX 4060 Ti: " + error);
    pr::PlanSourceFacts facts =
        pr::plan_facts_of_gguf(ninferno::convert::read_gguf_header(moe), fs::file_size(moe));
    facts.shape.base_models = {"Qwen/Qwen3.6-35B-A3B"};
    pr::DryRunInputs inputs;
    inputs.device = *device;
    inputs.gpu    = pr::gpu_key_of(*device);
    pr::SpeculationSubject subject =
        pr::planned_subject(pr::PlannedTarget{.repo          = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
                                              .facts         = facts,
                                              .gguf          = true,
                                              .with_drafters = true,
                                              .quant         = "UD-IQ3_XXS",
                                              .commit = "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"},
                            inputs.gpu);
    subject.attached_drafters           = {{.name = "dflash", .kind = "dflash"}};
    inputs.subject                      = &subject;
    inputs.ask.per_request_from_profile = true;
    inputs.options.max_concurrency      = 4;
    inputs.options.max_context          = 8192;
    inputs.options.expert_offload       = ninferno::ExpertOffload::Auto;
    const auto held_with                = [&](std::uint64_t bytes) {
        inputs.drafter_bytes = bytes;
        const auto price     = pr::offload_price_of(facts, inputs);
        if (!price || !price->first.drafter_fraction.contains("dflash")) { return -1.0; }
        return price->first.drafter_fraction.at("dflash");
    };
    const double alone = held_with(0), beside = held_with(std::uint64_t{1} << 30);
    std::cout << "a start with DFlash holds " << alone << " of the experts, " << beside
              << " with the drafter's 1 GiB beside them\n";
    check(beside > 0 && beside < alone - 0.03,
          "a separate drafter's weights take the cache's room");

    fs::remove_all(dir);
    if (failures == 0) { std::cout << "offload advice OK\n"; }
    return failures == 0 ? 0 : 1;
}
