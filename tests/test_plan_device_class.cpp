// The plan without the weights for a named board reads no GPU (#615 W4). `--plan --no-load
// --plan-device NAME` plans a board this machine may not have, so every capacity function the plan
// reaches must answer for that board's class (core/device_class.h, ScopedDeviceClass) and never
// for the device the process happens to run on.
//
// Every CUDA device is hidden from this process before the runtime starts (support/no_device.h):
// a device read that the substitute does not answer (an unsubstituted device_class(), a PerDevice
// cache keyed on the real ordinal, a direct runtime call) throws, as on a machine with no GPU. For
// each target row of gpu_facts.json, under the class the plan builds for the named board
// (support/named_board.h, over plan_device_of_board's facts):
// - each capacity function the registered Gemma 4 workspace query calls (runtime/engine/
//   plan_workspace.cpp gemma4_workspace: models::gemma4::target_op_bytes, generic_moe_bytes,
//   gemma_drafter_pass), called directly for Gemma 4 31B, Gemma 4 26B-A4B and Gemma 4 31B under
//   MTP at the columns a start sizes: the trunk's and the head's linear and GeGLU capacities, the
//   generic MoE's (ops::moe_workspace_bytes over described banks) and the fused MoE's, sampling,
//   the greedy acceptance, the assistant's BF16 projections and head. Each must answer; only
//   ops::gemma4_attention_workspace_bytes may throw, and it must, with cudaErrorNoDevice (the
//   known escape below);
// - the registered workspace query itself (plan_workspace_estimate) and plan_rung_bytes, for the
//   three Gemma 4 subjects and for
//   Qwen3.6-27B and Qwen3.6-35B-A3B (the family planner's KV, states, rings, graphs and context
//   capacity; Qwen 3.5's query (#615 W2) declines facts without an artifact's directory, so its
//   workspace is the formula, with that reason); the Gemma 4 query refused by the hidden device
//   (the escape);
// - dry_run_plan over the board's own PlanDeviceFacts with no class substituted by the test: the
//   dry run substitutes the named board's itself (#829), so it plans as above, by the family
//   planner, a ladder sized; a probe query in place of the workspace query sees it run under the
//   board's class (runtime::plan_device_class);
// - the registered MoE route query (register_plan_moe_route_query) for the 26B-A4B's and the
//   35B-A3B's routed layers at 1, 4 and 512 tokens under fast and exact activations: answered;
// - the registered prefill route query (register_plan_prefill_route_query, #613 PR-9) for a dense
//   trunk's Q4_K, Q6_K and Q8_0 linears at 512 and 1024 tokens under fast and exact activations:
//   answered;
// - how often the plan of each subject asks which board it is for: a bounded number of times.
// Every answer is the same with the boards taken in the reverse order (no cache keeps the first
// board's answer for the next), and each Gemma 4 subject's capacities and each dry run differ
// between boards (the substitute is read). The Qwen 3.5 workspace planner (build_workspace_plan) is
// checked the same way in tests/models/qwen3_5/test_workspace_inputs.cpp. CPU, no files.
//
// Not escapes, by design (#884): w4a8_ws_extra and prefill_a8_format's device read
// (qx_prefill_a8_pays, made on every call; only the Q4/Q5/Q6 G64 answer depends on it) answer
// false where no device class can be read, instead of throwing. Under a substitute they
// read the substitute; outside one, on a host with no GPU, those A8 planes and the producer-warp
// tile are left out of the size, not refused. A new caller outside the substitute's
// scope gets that answer silently: keep the plan's reads inside plan_device_class.
//
// No known escape. #830 (Gemma 4's attention decode plan read the host GPU) is closed: the decode
// plan prices its residency from the gemma4 section of the kernel-facts snapshot of the kernels the
// board runs (kernel_facts.h release_arch). A board whose kernels no snapshot holds refuses the
// Gemma 4 query by name ("no kernel facts"), never by the host GPU; every other board answers
// "start".
//
// The escaped calls print their CUDA_CHECK line to stderr; the test silences stderr around them
// (QuietStderr) and writes its own failures to stdout.

#include "artifact/formats.h"
#include "core/cuda_error.h"
#include "core/device_class.h"
#include "core/device_class_asks.h"
#include "core/machine_facts.h"
#include "core/weight_view.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/gemma4_moe.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/speculative_round.h"
#include "ops/generic/kernel_facts.h"
#include "ops/softmax_attention/gemma4/launch.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_moe_routes.h"
#include "runtime/engine/plan_prefill_routes.h"
#include "runtime/engine/plan_workspace.h"
#include "support/named_board.h"
#include "support/no_device.h"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#ifdef _WIN32
#    include <io.h>
#else
#    include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;
namespace rt = ninferno::runtime;
namespace pr = ninferno::product;
using json   = nlohmann::json;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures = 0;

// To stdout: stderr is silenced around the escaped calls (QuietStderr).
void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cout << "FAIL: " << what << std::endl;
    ++failures;
}

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.substr(0, prefix.size()) == prefix;
}

// While alive, stderr (descriptor 2) writes nowhere: what cuda_check prints for an escaped call.
class QuietStderr {
public:
    QuietStderr() {
        std::fflush(stderr);
#ifdef _WIN32
        saved_          = _dup(2);
        const int empty = _open("NUL", _O_WRONLY);
        if (empty >= 0) {
            _dup2(empty, 2);
            _close(empty);
        }
#else
        saved_          = dup(2);
        const int empty = open("/dev/null", O_WRONLY);
        if (empty >= 0) {
            dup2(empty, 2);
            close(empty);
        }
#endif
    }

    ~QuietStderr() {
        std::fflush(stderr);
        if (saved_ < 0) { return; }
#ifdef _WIN32
        _dup2(saved_, 2);
        _close(saved_);
#else
        dup2(saved_, 2);
        close(saved_);
#endif
    }

    QuietStderr(const QuietStderr&)            = delete;
    QuietStderr& operator=(const QuietStderr&) = delete;

private:
    int saved_ = -1;
};

// ---- The models: config.json as published, the formats a GGUF's tensor table names.

json gemma_config(int hidden, int layers, int heads, int kv_heads, int global_kv_heads,
                  int intermediate) {
    json types = json::array();
    for (int i = 0; i < layers; ++i) {
        types.push_back((i + 1) % 6 == 0 ? "full_attention" : "sliding_attention");
    }
    return {{"architectures", {"Gemma4ForConditionalGeneration"}},
            {"text_config",
             {{"model_type", "gemma4_text"},
              {"hidden_size", hidden},
              {"num_hidden_layers", layers},
              {"num_attention_heads", heads},
              {"num_key_value_heads", kv_heads},
              {"head_dim", 256},
              {"global_head_dim", 512},
              {"num_global_key_value_heads", global_kv_heads},
              {"sliding_window", 1024},
              {"layer_types", types},
              {"max_position_embeddings", 262144},
              {"vocab_size", 262144},
              {"intermediate_size", intermediate}}}};
}

json qwen_config(bool moe) {
    json text = {{"hidden_size", moe ? 2048 : 5120},
                 {"num_hidden_layers", moe ? 40 : 64},
                 {"num_attention_heads", moe ? 16 : 24},
                 {"num_key_value_heads", moe ? 2 : 4},
                 {"head_dim", 256},
                 {"max_position_embeddings", 262144},
                 {"vocab_size", 248320},
                 {"full_attention_interval", 4},
                 {"linear_num_value_heads", moe ? 32 : 48},
                 {"linear_value_head_dim", 128},
                 {"linear_num_key_heads", 16},
                 {"linear_key_head_dim", 128},
                 {"linear_conv_kernel_dim", 4}};
    if (moe) {
        text["model_type"]                      = "qwen3_5_moe_text";
        text["num_experts"]                     = 256;
        text["num_experts_per_tok"]             = 8;
        text["moe_intermediate_size"]           = 512;
        text["shared_expert_intermediate_size"] = 512;
    } else {
        text["model_type"]        = "qwen3_5_text";
        text["intermediate_size"] = 17408;
    }
    return {{"architectures",
             {moe ? "Qwen3_5MoeForConditionalGeneration" : "Qwen3_5ForConditionalGeneration"}},
            {"model_type", "qwen3_5"},
            {"text_config", text}};
}

rt::PlanModelFacts facts_of(const json& config, std::uint64_t weights) {
    return pr::plan_facts_of_config(config, weights, rt::WeightBasis::FileSize).model;
}

// The trunk's projections, the head and the routed banks in a GGUF's formats (Q4_K, its down
// projections Q6_K, a Q6_K head; Q8_0 where K is no whole number of K-quant blocks, as the
// quantizer keeps such tensors), as plan_facts_of_gguf reads them from the tensor table.
std::string gguf_format(double k, const char* k_quant) {
    return static_cast<std::uint64_t>(k) % 256 == 0 ? k_quant : "q8_g32_fp16";
}

rt::PlanModelFacts with_gguf_formats(rt::PlanModelFacts m) {
    std::string expert_up, expert_down;
    for (rt::PlanLinear& l : m.linears) {
        const bool down = l.role == rt::LinearRole::FfnDown || (l.expert && !l.gated);
        l.format        = gguf_format(l.k, down ? "ggml_q6_k" : "ggml_q4_k");
        if (l.expert) { (l.gated ? expert_up : expert_down) = l.format; }
    }
    m.head_format = "ggml_q6_k";
    m.head_rows   = m.vocab;
    if (m.experts != 0) {
        m.expert_up_formats   = {expert_up};
        m.expert_down_formats = {expert_down};
    }
    return m;
}

// A routed layer kind as plan_facts reads a GGUF's banks (#616 step 7).
rt::PlanExpertLayers routed(QType gate_up, QType down, std::uint64_t hidden, std::uint64_t inter,
                            std::uint32_t layers) {
    rt::PlanExpertLayers l;
    l.gate_up_format = std::string(artifact::format_name(gate_up));
    l.down_format    = std::string(artifact::format_name(down));
    l.gate_up_layout = std::string(artifact::layout_name(default_weight_layout(gate_up)));
    l.down_layout    = std::string(artifact::layout_name(default_weight_layout(down)));
    l.gate_up_k      = hidden;
    l.down_k         = inter;
    l.policy         = rt::PlanExpertPolicy::AllowA8;
    l.layers         = layers;
    l.bytes          = 1000;
    return l;
}

struct Subject {
    std::string name;
    rt::PlanModelFacts facts;
    EngineOptions options; // as ninferno-serve builds them (launch_options), then the speculation
    std::uint32_t concurrency = 1;
    bool gemma                = false; // the registered Gemma 4 workspace query sizes it
};

// #830, closed: Gemma 4's attention decode plan (ops/softmax_attention/gemma4/launch.cu,
// gemma4_attention_decode_plan, which ops::gemma4_attention_workspace_bytes calls, and so
// models::gemma4::target_op_bytes and drafter_pass_bytes) counts its splits from the resident CTAs
// of the decode kernel, now from the kernel's committed facts (gemma4_resident_ctas_per_sm). A
// board the snapshots cover answers on its release build's tile (#912: the tile is a function of
// the architecture, whatever this build is); any other refuses by name, never by the host GPU.
bool gemma4_facts_cover(const DeviceClass& d) {
    namespace kf           = ops::detail::generic::kernel_facts;
    const std::string arch = kf::release_arch(d.major, d.minor);
    return !arch.empty() && kf::section_header(arch, "gemma4").has_value();
}

EngineOptions served(std::uint32_t context, std::uint32_t streams, SpeculativeBackend backend) {
    EngineOptions o =
        pr::launch_options({.max_context = context, .max_concurrency = streams}).options;
    o.speculative.backend      = backend;
    o.speculative.draft_tokens = backend == SpeculativeBackend::None ? 0 : 3;
    return o;
}

// The routed models among subjects(), by index.
constexpr std::size_t kGemmaMoe = 1, kQwenMoe = 4;

std::vector<Subject> subjects() {
    std::vector<Subject> out;
    const rt::PlanModelFacts gemma31b =
        with_gguf_formats(facts_of(gemma_config(5376, 60, 32, 16, 4, 21504), 18 * kGiB));
    out.push_back(
        {"Gemma 4 31B Q4_K", gemma31b, served(32768, 2, SpeculativeBackend::None), 2, true});
    {
        json config                                    = gemma_config(2816, 30, 16, 8, 2, 2112);
        config["text_config"]["num_experts"]           = 128;
        config["text_config"]["top_k_experts"]         = 8;
        config["text_config"]["moe_intermediate_size"] = 704;
        out.push_back({"Gemma 4 26B-A4B Q4_K", with_gguf_formats(facts_of(config, 16 * kGiB)),
                       served(16384, 1, SpeculativeBackend::None), 1, true});
    }
    {
        // Its assistant (a separate drafter, BF16 as published): the MTP round's pass.
        rt::PlanModelFacts mtp = gemma31b;
        mtp.drafter_geometry   = rt::PlanDrafterGeometry{.hidden             = 1024,
                                                         .intermediate       = 8192,
                                                         .head_rows          = 262144,
                                                         .head_formats       = {"bf16"},
                                                         .projection_formats = {"bf16"}};
        mtp.drafter_bytes      = kGiB;
        out.push_back(
            {"Gemma 4 31B Q4_K, MTP 3", mtp, served(32768, 1, SpeculativeBackend::Mtp), 1, true});
    }
    out.push_back({"Qwen3.6-27B Q4_K", facts_of(qwen_config(false), 16 * kGiB),
                   served(65536, 4, SpeculativeBackend::None), 4, false});
    out.push_back({"Qwen3.6-35B-A3B Q4_K", facts_of(qwen_config(true), 20 * kGiB),
                   served(32768, 2, SpeculativeBackend::Mtp), 2, false});
    return out;
}

// ---- The boards: every target row of the registry, as --plan-device names it.

struct NamedBoard {
    std::string name;
    rt::PlanDeviceFacts device;
    DeviceClass substitute;
};

std::vector<NamedBoard> boards() {
    std::vector<NamedBoard> out;
    for (const GpuFactsRow& row : gpu_facts_table()) {
        if (!row.target) { continue; }
        // By its PCI id: a name with a comma ("GeForce GTX 1650 (TU116, GDDR6)") reads as a board
        // fact after it.
        char id[16];
        std::snprintf(id, sizeof id, "0x%04X", static_cast<unsigned>(row.pci_device_id));
        std::string error;
        const auto device = pr::plan_device_of_board(std::string(id) + ",linux,headless", &error);
        check(device.has_value() && device->name == row.name,
              row.name + ": --plan-device names it by " + id + " (" + error + ")");
        if (!device) { continue; }
        // The facts the class reads are named_board_facts' (the Qwen planner test's boards).
        const rt::PlanDeviceFacts own = named_board_facts(row);
        check(device->pci_device_id == own.pci_device_id &&
                  device->compute_capability == own.compute_capability && device->sms == own.sms &&
                  device->total_bytes == own.total_bytes,
              row.name + ": --plan-device's facts are named_board_facts'");
        out.push_back({row.name, *device, named_board_class(*device)});
    }
    return out;
}

// ---- What a plan asks for its board.

// Each ask is a call of the CUDA runtime at a start. The plan of Gemma 4 31B for eight sequences on
// an RTX 4090 once took 10 million of them, and 70 million beside a drafter: the ring tile's
// workspace went through all widths of an interval at every layer and rung. The limit leaves room
// for more queries, not for a loop like that. These are the process's first plans: what they keep
// would answer for them later.
void check_asks(const std::vector<Subject>& all, const std::vector<NamedBoard>& every) {
    constexpr std::uint64_t kMost = 1'000'000;
    const auto board              = std::ranges::find(every, "GeForce RTX 4090", &NamedBoard::name);
    check(board != every.end(), "the registry has the RTX 4090");
    if (board == every.end()) { return; }
    for (const Subject& s : all) {
        EngineOptions options     = s.options;
        options.max_context       = 8192;
        options.max_concurrency   = 8;
        const auto before         = device_class_asks();
        const rt::DryRunPlan plan = rt::dry_run_plan(s.facts, board->device, options);
        const auto asks           = device_class_asks() - before;
        std::cout << s.name << ", 8 x 8192 on an RTX 4090: " << plan.ladder.size() << " rungs, "
                  << asks << " asks for the board\n";
        check(plan.planned && asks > 0 && asks <= kMost, s.name + ": its plan asks for the board " +
                                                             std::to_string(asks) + " times, " +
                                                             std::to_string(kMost) + " at most");
    }
}

// ---- The Gemma 4 query's capacity functions, called one by one.

// A weight described by its format and shape alone, in the converter's layout, at an address never
// read (plan_workspace.cpp's DescribedWeight).
struct DescribedWeight {
    WeightParent parent;
    WeightView view;
    Weight weight;

    DescribedWeight(QType qtype, std::uint64_t n, std::uint64_t k) {
        parent.data                  = reinterpret_cast<const std::byte*>(std::uintptr_t{1} << 32);
        const std::uint64_t shape[2] = {n, k};
        parent.geometry              = weight_geometry(qtype, default_weight_layout(qtype), shape);
        view.shape                   = {n, k};
        view.parts                   = {WeightRegion{&parent, 0, n * k}};
        weight                       = native_weight(view, 0.0F);
    }

    DescribedWeight(const DescribedWeight&)            = delete;
    DescribedWeight& operator=(const DescribedWeight&) = delete;
};

// The policy a start's projection carries for a stored format (plan_workspace.cpp's policy_of).
ops::LinearPolicy policy_of(QType qtype) {
    if (qtype == QType::BF16 || qtype == QType::FP32) { return ops::LinearPolicy::A16Only; }
    if (qtype == QType::NVFP4) { return ops::LinearPolicy::AllowA4; }
    return ops::LinearPolicy::AllowA8;
}

struct Projection {
    QType qtype{};
    std::int32_t n = 0, k = 0;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool geglu               = false;
};

// Every capacity function the Gemma 4 query calls for `s` (gemma4_workspace and what it calls),
// at the columns a start sizes: one prefill chunk, the batch, an MTP round. Each answers (its
// bytes, joined); ops::gemma4_attention_workspace_bytes must throw the hidden device's error
// (#830), and no other piece may.
std::string gemma_pieces(const NamedBoard& b, const Subject& s) {
    const rt::PlanModelFacts& m = s.facts;
    const auto chunk =
        static_cast<std::int32_t>(std::min(s.options.prefill_chunk, s.options.max_context));
    const auto batch                  = static_cast<std::int32_t>(s.concurrency);
    const bool mtp                    = s.options.speculative.backend == SpeculativeBackend::Mtp;
    const auto context                = static_cast<std::int32_t>(s.options.max_context);
    std::vector<std::int32_t> columns = {1, batch, chunk};
    // The MTP round as a start lays it out (plan_workspace.cpp gemma4_workspace): the copy window
    // resolved by Gemma 4's rule (an automatic one widens the 3 drafts asked to its own window),
    // the round's rows and columns from the resolved launch windows. The configured depth's
    // columns too.
    std::int32_t width = 1, rows = 0;
    if (mtp) {
        namespace detail        = models::qwen3_5::detail;
        const auto copy_rounds  = detail::family_copy_rounds(models::StateFamily::Gemma4);
        EngineOptions planned   = s.options;
        planned.max_concurrency = s.concurrency;
        planned.speculative     = detail::resolve_copy_window(planned.speculative, copy_rounds);
        const detail::SequencePlanningInputs in =
            detail::sequence_planning_inputs(planned, copy_rounds, 0, false);
        detail::SequencePlanImpl plan;
        plan.max_concurrency         = in.max_concurrency;
        plan.draft_window            = in.draft_window;
        plan.copy_window             = in.copy_window;
        plan.launch_windows          = in.launch_windows;
        plan.launch_window_batches   = in.launch_window_batches;
        plan.speculative_batch_limit = in.speculative_batch_limit;
        plan.speculative_backend     = in.speculative_backend;
        width                        = static_cast<std::int32_t>(plan.draft_window) + 1;
        rows = static_cast<std::int32_t>(detail::speculative_round_batches(plan));
        check(width >= static_cast<std::int32_t>(s.options.speculative.draft_tokens) + 1 &&
                  rows > 0,
              b.name + ", " + s.name + ": the resolved MTP round covers the asked depth");
        columns.push_back(batch *
                          (static_cast<std::int32_t>(s.options.speculative.draft_tokens) + 1));
        columns.push_back(static_cast<std::int32_t>(detail::speculative_round_columns(plan)));
    }
    std::string out =
        "round width " + std::to_string(width) + ", rows " + std::to_string(rows) + "; ";
    const auto piece = [&](const std::string& what, const std::function<std::size_t()>& f) {
        try {
            out += what + " " + std::to_string(f()) + "; ";
        } catch (const std::exception& error) {
            check(false, b.name + ", " + s.name + ", " + what + ": " + error.what());
            out += what + " threw; ";
        }
    };

    std::vector<Projection> trunk;
    for (const rt::PlanLinear& l : m.linears) {
        if (l.expert) { continue; }
        const QType q = artifact::parse_format(l.format);
        trunk.push_back({q, static_cast<std::int32_t>(l.n), static_cast<std::int32_t>(l.k),
                         policy_of(q), l.role == rt::LinearRole::FfnUp && l.gated});
    }
    const QType head_q = artifact::parse_format(m.head_format);
    const Projection head{head_q, static_cast<std::int32_t>(m.head_rows),
                          static_cast<std::int32_t>(m.hidden), policy_of(head_q)};
    const auto vocab = static_cast<std::int32_t>(m.vocab);
    std::size_t column_index = 0;
    for (const std::int32_t c : columns) {
        const std::string at = " at " + std::to_string(c);
        // The chunk (columns[2]) is sized under the prefill routes, as plan_workspace.cpp asks it
        // (ScopedPrefillRoutes around target(chunk, 1)): an escape confined to a prefill route is
        // then caught too (#841). By position, so a chunk equal to another column leaves that
        // column's decode answer checked.
        std::optional<ops::ScopedPrefillRoutes> prefill;
        if (column_index++ == 2) { prefill.emplace(true); }
        for (const Projection& p : trunk) {
            const std::string name = std::to_string(p.n) + "x" + std::to_string(p.k);
            piece("linear " + name + at, [&] {
                return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, 1, c);
            });
            if (!p.geglu) { continue; }
            for (const auto policy : {p.policy, ops::LinearPolicy::A16Only}) {
                piece("geglu " + name + at, [&] {
                    return ops::linear_geglu_workspace_capacity_bytes(p.qtype, p.n, p.k, policy, 1,
                                                                      c);
                });
            }
        }
        for (const auto policy : {head.policy, ops::LinearPolicy::A16Only}) {
            piece("head" + at, [&] {
                return ops::linear_workspace_capacity_bytes(head.qtype, head.n, head.k, policy, 1,
                                                            c);
            });
        }
        if (m.experts != 0) {
            piece("gemma4_moe" + at, [&] { return ops::gemma4_moe_workspace_bytes(1, c); });
            // The generic MoE layer (plan_workspace.cpp generic_moe_bytes).
            piece("generic moe" + at, [&] {
                const auto e        = static_cast<std::uint64_t>(m.experts),
                           h        = static_cast<std::uint64_t>(m.hidden);
                std::uint64_t inter = 0;
                for (const rt::PlanLinear& l : m.linears) {
                    if (l.expert && !l.gated) { inter = static_cast<std::uint64_t>(l.k); }
                }
                const QType up_q   = artifact::parse_format(m.expert_up_formats.front());
                const QType down_q = artifact::parse_format(m.expert_down_formats.front());
                const auto router  = std::make_unique<DescribedWeight>(QType::BF16, e, h);
                const auto up      = std::make_unique<DescribedWeight>(up_q, e * 2 * inter, h);
                const auto down    = std::make_unique<DescribedWeight>(down_q, e * h, inter);
                ops::MoeWeights weights;
                weights.router        = router->weight;
                weights.gate_up       = up->weight;
                weights.down          = down->weight;
                weights.expert_policy = ops::moe_policy(policy_of(up_q), policy_of(down_q));
                ops::MoeConfig config;
                config.top_k          = static_cast<std::int32_t>(m.experts_used);
                config.scoring        = ops::MoeScoring::Softmax;
                config.activation     = ops::MoeActivation::GeGluTanh;
                config.gate_up_layout = ops::MoeGateUpLayout::Concatenated;
                return ops::moe_workspace_bytes(weights, config, 1, c);
            });
        }
    }
    piece("sampling", [&] { return ops::sampling_workspace_capacity_bytes(vocab, 1, batch); });
    if (mtp) {
        piece("greedy acceptance", [&] {
            return ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                vocab, 1, width - 1, 1, rows);
        });
    }
    if (mtp && m.drafter_geometry) {
        // The assistant's projections and head, A16 (plan_workspace.cpp gemma_drafter_pass).
        const rt::PlanDrafterGeometry& d = *m.drafter_geometry;
        const auto h                     = static_cast<std::int32_t>(d.hidden),
                   bb                    = static_cast<std::int32_t>(m.hidden),
                   ir                    = static_cast<std::int32_t>(d.intermediate),
                   q_sl = static_cast<std::int32_t>(m.query_heads * m.sliding_key_dim),
                   q_fu = static_cast<std::int32_t>(m.query_heads * m.full_key_dim);
        const DescribedWeight gate_up(QType::BF16, 2 * static_cast<std::uint64_t>(ir), d.hidden);
        const std::vector<Projection> projections = {
            {QType::BF16, h, 2 * bb},
            {QType::BF16, bb, h},
            {QType::BF16, q_sl, h},
            {QType::BF16, h, q_sl},
            {QType::BF16, q_fu, h},
            {QType::BF16, h, q_fu},
            {QType::BF16, 2 * ir, h, ops::LinearPolicy::A16Only,
             ops::linear_geglu_supports(gate_up.weight)},
            {QType::BF16, h, ir},
            {QType::BF16, static_cast<std::int32_t>(d.head_rows), h}};
        for (const std::int32_t pass : {1, batch, rows}) {
            for (const Projection& p : projections) {
                const std::string name = "assistant " + std::to_string(p.n) + "x" +
                                         std::to_string(p.k) + " at " + std::to_string(pass);
                piece(name, [&] {
                    return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, 1,
                                                                pass);
                });
                if (p.geglu) {
                    piece(name + " geglu", [&] {
                        return ops::linear_geglu_workspace_capacity_bytes(p.qtype, p.n, p.k,
                                                                          p.policy, 1, pass);
                    });
                }
            }
        }
    }

    // #830: the attention's capacity, of the target's sliding and full layers (and the
    // assistant's, which takes the same geometry), from the kernels' facts: answered where the
    // snapshots cover the board, refused by name (never by the hidden device) where they do not.
    struct Layer {
        std::int32_t head_dim, kv_heads, window;
    };

    const std::vector<Layer> layers = {
        {static_cast<std::int32_t>(m.sliding_key_dim),
         static_cast<std::int32_t>(m.sliding_kv_heads_total / m.sliding_layers),
         static_cast<std::int32_t>(m.window)},
        {static_cast<std::int32_t>(m.full_key_dim),
         static_cast<std::int32_t>(m.full_kv_heads_total / m.full_layers), 0}};
    const bool covered = gemma4_facts_cover(b.substitute);
    for (const Layer& l : layers) {
        const std::string what =
            b.name + ", " + s.name + ", attention D=" + std::to_string(l.head_dim);
        std::string refusal;
        try {
            const QuietStderr quiet;
            const std::size_t bytes = ops::gemma4_attention_workspace_bytes(
                l.head_dim, static_cast<std::int32_t>(m.query_heads), l.kv_heads,
                ops::Gemma4AttentionEnvelope{static_cast<std::uint32_t>(context), 1}, l.window);
            out += "attention D=" + std::to_string(l.head_dim) + " " + std::to_string(bytes) + "\n";
        } catch (const CudaError& error) {
            refusal = "the hidden device: " + std::string(cudaGetErrorName(error.code()));
        } catch (const std::exception& error) { refusal = error.what(); }
        if (covered) {
            check(refusal.empty(),
                  what + ": the snapshots cover the board, yet refused: " + refusal);
        } else {
            check(refusal.find("no kernel facts") != std::string::npos,
                  what + ": no snapshot covers the board, so the refusal names the facts, not '" +
                      refusal + "'");
        }
    }
    return out;
}

// ---- What the plan reaches, under the board's class.

std::string text_of(const rt::PlanRungBytes& b) {
    return "kv " + std::to_string(b.kv) + ", states " + std::to_string(b.states) + ", rings " +
           std::to_string(b.rings) + ", workspace " + std::to_string(b.workspace) + " (" +
           b.workspace_basis + "), graphs " + std::to_string(b.graphs) + ", fixed " +
           std::to_string(b.fixed);
}

std::string text_of(const rt::DryRunPlan& p) {
    std::string out = std::string(p.planned ? "planned" : "not planned: " + p.reason) +
                      (p.fits ? ", fits rung " + std::to_string(p.rung) : ", no fit") + " of " +
                      std::to_string(p.ladder.size());
    if (const rt::DryRunRung* chosen = p.chosen()) {
        out +=
            ": context " + std::to_string(chosen->rung.max_context) + ", " + text_of(chosen->bytes);
    }
    return out;
}

std::string text_of(const std::optional<rt::PlanExpertRoute>& r) {
    if (!r) { return "no answer"; }
    return std::to_string(static_cast<int>(r->gate_up)) + "/" +
           std::to_string(static_cast<int>(r->down)) + " by " + r->authority;
}

// The workspace the registered query answers under the board's class: the formula for Qwen 3.5
// (its query declines facts without the artifact's directory, #615 W2); for Gemma 4 the start's
// own answer where the kernel-facts snapshots cover the board, else the query's refusal by name
// (#830).
// Qwen 3.5's query declines facts that carry no converted artifact's directory
// (plan_workspace.cpp).
constexpr std::string_view kQwenWithoutDirectory =
    "formula: the start's forms are a converted artifact's bindings, not in these facts";

void check_workspace(const NamedBoard& b, const Subject& s, const std::string& basis,
                     const std::string& where) {
    const std::string what = b.name + ", " + s.name + ", " + where;
    if (s.gemma && gemma4_facts_cover(b.substitute)) {
        check(starts_with(basis, "start"),
              what + ": the Gemma 4 query answers the start's workspace, not '" + basis + "'");
    } else if (s.gemma) {
        check(starts_with(basis, "formula: an Op's capacity query refused the facts") &&
                  basis.find("no kernel facts") != std::string::npos,
              what + ": the Gemma 4 query is refused for want of kernel facts, not '" + basis +
                  "'");
    } else {
        check(basis == kQwenWithoutDirectory,
              what + ": the formula without the artifact's directory, not '" + basis + "'");
    }
}

// One board: every answer, keyed by what it is, for the order check.
std::map<std::string, std::string> run_board(const NamedBoard& b, const std::vector<Subject>& all) {
    std::map<std::string, std::string> out;
    const auto guarded = [&](const std::string& what, const std::function<std::string()>& f) {
        try {
            out[what] = f();
        } catch (const std::exception& error) {
            check(false, b.name + ", " + what + ": " + error.what());
            out[what] = std::string("threw: ") + error.what();
        }
    };
    {
        const ScopedDeviceClass scoped(b.substitute);
        for (const Subject& s : all) {
            const rt::PlanRung rung{.max_context   = s.options.max_context,
                                    .kv_pages      = 0,
                                    .cached_states = 1,
                                    .prefill_chunk = s.options.prefill_chunk};
            // The registered Gemma 4 query reaches #830 on every call: its CUDA_CHECK lines are
            // silenced.
            std::optional<QuietStderr> quiet;
            if (s.gemma) {
                quiet.emplace();
                guarded(s.name + " capacities", [&] { return gemma_pieces(b, s); });
            }
            guarded(s.name + " workspace", [&] {
                std::string basis;
                const std::uint64_t bytes = rt::plan_workspace_estimate(
                    s.facts, rung, s.options, s.concurrency, nullptr, &basis);
                check_workspace(b, s, basis, "the estimate");
                return std::to_string(bytes) + " (" + basis + ")";
            });
            guarded(s.name + " rung", [&] {
                const rt::PlanRungBytes bytes =
                    rt::plan_rung_bytes(s.facts, rung, s.options, s.concurrency, false);
                check_workspace(b, s, bytes.workspace_basis, "the rung");
                check(bytes.kv > 0, b.name + ", " + s.name + ": the rung holds KV pages");
                return text_of(bytes);
            });
        }
    }
    // The dry run substitutes the named board's class itself (#829): run with none in place, as
    // product::plan_artifact runs it.
    for (const Subject& s : all) {
        std::optional<QuietStderr> quiet;
        if (s.gemma) { quiet.emplace(); }
        {
            guarded(s.name + " dry run", [&] {
                const rt::DryRunPlan plan = rt::dry_run_plan(s.facts, b.device, s.options);
                check(plan.planned && plan.estimate_basis == "family_planner",
                      b.name + ", " + s.name + ": planned by the family planner (" +
                          plan.estimate_basis + ": " + plan.reason + ")");
                // A small board may fit no rung (the weights alone): the ladder is still sized.
                check(!plan.ladder.empty(), b.name + ", " + s.name + ": a ladder is sized");
                if (const rt::DryRunRung* chosen = plan.chosen()) {
                    check_workspace(b, s, chosen->bytes.workspace_basis, "the chosen rung");
                }
                return text_of(plan);
            });
        }
    }
    // The MoE route query substitutes the board's class itself (moe_route_query): asked with no
    // substitute in place, as the configuration choice asks it.
    const auto& moe_routes                         = rt::plan_moe_route_query();
    const std::vector<const Subject*> moe          = {&all[kGemmaMoe], &all[kQwenMoe],
                                                      &all[kQwenMoe]};
    std::vector<rt::PlanExpertLayers> layers       = {
        routed(QType::GGML_Q4_K, QType::Q8_G32_FP16, 2816, 704, 30),
        routed(QType::GGML_Q4_K, QType::GGML_Q6_K, 2048, 512, 40),
        routed(QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS, 2048, 512, 24)};
    // The last with its gates and its ups in two formats.
    layers[2].up_format = artifact::format_name(QType::GGML_IQ2_XS);
    layers[2].up_layout = artifact::layout_name(default_weight_layout(QType::GGML_IQ2_XS));
    for (std::size_t i = 0; i < moe.size(); ++i) {
        for (const std::uint32_t tokens : {1U, 4U, 512U}) {
            for (const ActivationMode mode : {ActivationMode::Fast, ActivationMode::Exact}) {
                const std::string what = moe[i]->name + " MoE route" +
                                         (layers[i].up_format.empty() ? "" : " of two formats") +
                                         " at " + std::to_string(tokens) +
                                         (mode == ActivationMode::Exact ? " exact" : " fast");
                guarded(what, [&] {
                    const auto route = moe_routes(b.device, moe[i]->facts, layers[i], tokens, mode);
                    check(route.has_value(), b.name + ", " + what + ": answered");
                    return text_of(route);
                });
            }
        }
    }
    // The prefill route query (#613 PR-9) substitutes the board's class itself too (route_query):
    // a dense trunk's Q4_K, Q6_K and Q8_0 linears (a gated pair among them) at prefill widths.
    const auto& prefill_routes = rt::plan_prefill_route_query();

    struct Linear {
        const char* format;
        double n, k;
        bool gated;
    };

    const Linear linears[] = {{"ggml_q4_k", 4096, 4096, false},
                              {"ggml_q6_k", 4096, 12288, false},
                              {"q8_g32_fp16", 24576, 4096, true}};
    for (const Linear& l : linears) {
        for (const std::uint32_t tokens : {512U, 1024U}) {
            for (const ActivationMode mode : {ActivationMode::Fast, ActivationMode::Exact}) {
                const std::string what = std::string(l.format) + " prefill route at " +
                                         std::to_string(tokens) +
                                         (mode == ActivationMode::Exact ? " exact" : " fast");
                guarded(what, [&] {
                    const rt::PlanPrefillKernel kernel =
                        prefill_routes(b.device, l.format, l.n, l.k, l.gated, tokens, mode);
                    check(kernel != rt::PlanPrefillKernel::Unknown,
                          b.name + ", " + what + ": answered");
                    return std::to_string(static_cast<int>(kernel));
                });
            }
        }
    }
    return out;
}

} // namespace

int main() {
    if (!hide_cuda_devices()) {
        std::cout << "FAIL: a CUDA device is visible to the test (run it with "
                     "CUDA_VISIBLE_DEVICES=-1)"
                  << std::endl;
        return 1;
    }
    rt::register_plan_workspace_queries();
    rt::register_plan_moe_route_query();
    rt::register_plan_prefill_route_query();
    const std::vector<Subject> all      = subjects();
    const std::vector<NamedBoard> every = boards();
    check(every.size() >= 50, "the registry has its target boards");
    check_asks(all, every);

    // Over BF16 rows the query leaves out what the kernels of coded rows take. On RTX 30 a round of
    // 16 tokens over the Gemma 4 12B's full layer (D 512, 16 query heads of one KV head) keeps the
    // partial sums of more splits over int8 rows: asked for over BF16 ones too, they cost a start
    // with --kv-dtype bf16 on an RTX 3060 a rung of its context.
    for (const NamedBoard& b : every) {
        if (!gemma4_facts_cover(b.substitute)) { continue; }
        const ScopedDeviceClass scoped(b.substitute);
        for (const std::int32_t tokens : {16, 1024}) {
            const auto bytes = [&](bool coded) {
                return ops::gemma4_attention_workspace_bytes(
                    512, 16, 1,
                    ops::Gemma4AttentionEnvelope{
                        .max_visible_keys = 220416, .max_tokens = tokens, .coded_rows = coded},
                    0);
            };
            const std::size_t plain = bytes(false), coded = bytes(true);
            const std::string what = b.name + ", " + std::to_string(tokens) +
                                     " tokens of the 12B's full layer: " + std::to_string(plain) +
                                     " B over BF16 rows, " + std::to_string(coded) +
                                     " over coded ones";
            const bool ours = b.name == "GeForce RTX 3060" || b.name == "GeForce RTX 3090";
            check(ours && tokens == 16 ? plain < coded : plain <= coded, what);
            if (ours) { std::cout << what << '\n'; }
        }
    }

    // #1112: a substituted board's chained-prefill workspace is its own build's tile's, whatever
    // this build is (launch.cu chain_plan through with_tile_arch). At a Gemma 4 31B full layer
    // (D 512, 32 query and 4 KV heads), T 2048 is a wide-tile width where the tile fits it: the
    // Volta and Turing builds' tiles do not (kWidePrefillFitsOf), Ampere's and later do, so their
    // chain bytes differ. Every snapshot arch with a board answers (no arch of with_tile_arch's
    // list missing), and every board of one arch answers alike. The lines are printed so the
    // builds' outputs can be compared.
    {
        std::map<std::string, std::string> by_arch;
        for (const NamedBoard& b : every) {
            const std::string arch = ops::detail::generic::kernel_facts::release_arch(
                b.substitute.major, b.substitute.minor);
            if (arch.empty()) continue;
            const ScopedDeviceClass scoped(b.substitute);
            std::string line;
            try {
                line = std::to_string(ops::detail::gemma4_attention_chain_bytes(
                           512, 32, 4, 0, false, false, 2048)) +
                       " / " +
                       std::to_string(ops::detail::gemma4_attention_chain_bytes(
                           512, 32, 4, 0, false, false, 1023));
            } catch (const std::exception& error) {
                check(false, b.name + ": the chain bytes of sm_" + arch + " answer (" +
                                 error.what() + ", #1112)");
                continue;
            }
            const auto [it, first] = by_arch.emplace(arch, line);
            check(first || it->second == line, b.name + ": the chain bytes of sm_" + arch +
                                                   " boards agree (" + line + " vs " + it->second +
                                                   ", #1112)");
        }
        for (const auto& [arch, line] : by_arch) {
            std::cout << "gemma4 chain bytes sm_" << arch << " (T 2048 / 1023): " << line << '\n';
        }
        const auto wide_bytes = [&](const std::string& arch) {
            const auto it = by_arch.find(arch);
            return it == by_arch.end() ? std::string() : it->second.substr(0, it->second.find(' '));
        };
        // The pairs below are skipped where an arch has no board: they must not all be.
        check(!wide_bytes("70").empty() && !wide_bytes("75").empty() &&
                  (!wide_bytes("86").empty() || !wide_bytes("89").empty() ||
                   !wide_bytes("120a").empty()),
              "the registry has sm_70, sm_75 and a wide-tile arch's boards (#1112)");
        for (const char* narrow : {"70", "75"}) {
            for (const char* wide : {"86", "89", "120a"}) {
                if (wide_bytes(narrow).empty() || wide_bytes(wide).empty()) continue;
                check(wide_bytes(narrow) != wide_bytes(wide),
                      std::string("sm_") + narrow + " and sm_" + wide +
                          " boards price their own tiles at T 2048 (" + wide_bytes(narrow) +
                          " vs " + wide_bytes(wide) + " bytes, #1112)");
            }
        }
        // #1115 item 6: with_tile_arch's hand-written list holds every committed snapshot's label,
        // so the boards of an arch the registry has none of (above) would not throw either.
        for (const std::string_view label : ops::detail::generic::kernel_facts::snapshot_archs()) {
            check(ops::detail::gemma4_tile_arch_known(label),
                  "gemma4 with_tile_arch lists the snapshot arch sm_" + std::string(label) +
                      " (#1115)");
        }
        check(!ops::detail::gemma4_tile_arch_known("bogus"),
              "gemma4 with_tile_arch refuses a label it holds no tile of (#1115)");
    }

    // The RTX PRO 5000 72GB, subsystem device 227A of 0x2BB3 under four vendor ids in NVIDIA's
    // driver list (codex on #905): by its name (NVIDIA's own subsystem, listed first) or by a
    // vendor's id it plans as its own 72 GiB board; the product's name keeps the 48 GiB row.
    {
        std::string error;
        const auto big   = pr::plan_device_of_board("RTX PRO 5000 72GB Blackwell", &error);
        const auto dell  = pr::plan_device_of_board("0x2BB3:0x1028227A", &error);
        const auto small = pr::plan_device_of_board("RTX PRO 5000 Blackwell", &error);
        check(big && dell && small, "--plan-device: the 0x2BB3 boards resolve (" + error + ")");
        if (big && dell && small) {
            check(big->pci_subsystem_id == 0x10DE227A && dell->pci_subsystem_id == 0x1028227A &&
                      small->pci_subsystem_id == 0,
                  "--plan-device: the 72 GB board by name is 10DE:227A, by a vendor's id that one");
            const DeviceClass big_class   = rt::plan_device_class(*big);
            const DeviceClass dell_class  = rt::plan_device_class(*dell);
            const DeviceClass small_class = rt::plan_device_class(*small);
            check(big_class.facts.vram_gib == 72 && dell_class.facts.vram_gib == 72 &&
                      small_class.facts.vram_gib == 48,
                  "the 72 GB board plans with 72 GiB, the product with 48: " +
                      std::to_string(big_class.facts.vram_gib) + " / " +
                      std::to_string(dell_class.facts.vram_gib) + " / " +
                      std::to_string(small_class.facts.vram_gib));
        }
    }

    // #903 item 4: --plan-device names a registered variant of a shared PCI product (the TITAN V
    // CEO Edition, subsystem 10DE:12EB of the Quadro GV100's 0x1DBA): by its name or as
    // "0x1DBA:0x10DE12EB". Its class carries the subsystem, so the machine facts are that board's
    // (1455 MHz, verified); the product's own name and id keep the product row's board, with no
    // subsystem; an unregistered subsystem is refused, naming the variants the row lists.
    {
        std::string error;
        const auto ceo    = pr::plan_device_of_board("TITAN V CEO Edition", &error);
        const auto by_id  = pr::plan_device_of_board("0x1DBA:0x10DE12EB,linux,headless", &error);
        const auto quadro = pr::plan_device_of_board("Quadro GV100", &error);
        const auto bare   = pr::plan_device_of_board("0x1DBA", &error);
        check(ceo && by_id && quadro && bare,
              "--plan-device: the 0x1DBA boards resolve (" + error + ")");
        if (ceo && by_id && quadro && bare) {
            check(ceo->name == "TITAN V CEO Edition" && ceo->pci_device_id == 0x1DBA &&
                      ceo->pci_subsystem_id == 0x10DE12EB,
                  "--plan-device 'TITAN V CEO Edition': the 0x1DBA variant 10DE:12EB (" +
                      ceo->name + ")");
            check(by_id->name == ceo->name && by_id->pci_subsystem_id == 0x10DE12EB,
                  "--plan-device 0x1DBA:0x10DE12EB: the same variant");
            check(quadro->name == "Quadro GV100" && quadro->pci_subsystem_id == 0 &&
                      bare->pci_subsystem_id == 0,
                  "--plan-device 'Quadro GV100' / 0x1DBA: the product row's board, no subsystem");
            const DeviceClass ceo_class    = rt::plan_device_class(*ceo);
            const DeviceClass quadro_class = rt::plan_device_class(*quadro);
            check(ceo_class.pci_subsystem_id == 0x10DE12EB && quadro_class.pci_subsystem_id == 0,
                  "plan_device_class carries the named variant's subsystem");
            check(ceo_class.facts.reference_clock_khz == 1455000 &&
                      ceo_class.facts.source == FactSource::Verified &&
                      quadro_class.facts.reference_clock_khz == 1627000,
                  "the variant's machine facts are its own board's (CEO 1455 MHz, Quadro 1627 "
                  "MHz): " +
                      std::to_string(ceo_class.facts.reference_clock_khz) + " / " +
                      std::to_string(quadro_class.facts.reference_clock_khz));
        }
        std::string refused;
        check(!pr::plan_device_of_board("0x1DBA:0x10DE0001", &refused) &&
                  refused.find("TITAN V CEO Edition") != std::string::npos,
              "--plan-device 0x1DBA:0x10DE0001: refused, naming the registered variants (" +
                  refused + ")");
        check(!pr::plan_device_of_board("0x2684:0x10DE0001", &refused),
              "--plan-device: a subsystem of a product that lists none is refused");
        // The other spellings of the id, a part of the variant's name, its name in lower case.
        for (const char* spelled :
             {"0x1DBA:10DE12EB", "0x1dba:10de:12eb", "CEO Edition", "titan v ceo edition"}) {
            std::string why;
            const auto v = pr::plan_device_of_board(spelled, &why);
            check(v && v->pci_subsystem_id == 0x10DE12EB,
                  std::string("--plan-device '") + spelled + "': the CEO Edition (" + why + ")");
        }
        check(!pr::plan_device_of_board("0x1DBA:", &refused) &&
                  refused.find("no subsystem id after ':'") != std::string::npos,
              "--plan-device 0x1DBA: (no subsystem): refused as such (" + refused + ")");
        check(!pr::plan_device_of_board("0x100001DBA", &refused),
              "--plan-device 0x100001DBA: a PCI id past 16 bits is refused, not wrapped");
        // A card in the machine whose driver did not give its subsystem (plan_device_of_cuda
        // carries DeviceClass::pci_subsystem_unread): a row listing boards by subsystem prices it
        // as the slowest of them, extrapolated, as its start does; a read subsystem is that board.
        if (quadro) {
            rt::PlanDeviceFacts live  = *quadro;
            live.pci_subsystem_unread = true;
            const DeviceClass unread  = rt::plan_device_class(live);
            check(unread.facts.reference_clock_khz == 1455000 &&
                      unread.facts.source == FactSource::Extrapolated &&
                      unread.facts.subsystem_unknown,
                  "an unread subsystem of 0x1DBA: the slowest listed board, extrapolated (" +
                      std::to_string(unread.facts.reference_clock_khz) + ")");
            live.pci_subsystem_unread = false;
            live.pci_subsystem_id     = 0x10DE12EB;
            check(rt::plan_device_class(live).facts.reference_clock_khz == 1455000 &&
                      rt::plan_device_class(live).facts.source == FactSource::Verified,
                  "a read CEO subsystem of 0x1DBA: the CEO Edition, verified");
        }
        check(!pr::plan_device_of_board("CEO Editon", &refused) &&
                  refused.find("TITAN V CEO Edition") != std::string::npos,
              "--plan-device 'CEO Editon': the close names hold the variant (" + refused + ")");
    }

    // #829: the dry run of a named board sizes its rungs under the board's class. A probe in place
    // of the workspace query sees the class every call of it runs under: the board's
    // plan_device_class, on every board; and none is left in place after the dry run.
    {
        std::vector<std::string> seen; // the substitute's key of each call ("" none)
        rt::set_plan_workspace_query(
            [&](const rt::PlanModelFacts&, const rt::PlanRung&, const EngineOptions&, std::uint32_t,
                const ninferno::models::qwen3_5::detail::SequencePlanImpl*) {
                const std::string* key = substituted_device_class_key();
                seen.push_back(key != nullptr ? *key : std::string());
                return rt::PlanWorkspaceAnswer{};
            });
        for (const NamedBoard& b : every) {
            seen.clear();
            (void)rt::dry_run_plan(all[0].facts, b.device, all[0].options);
            const std::string want = device_class_key(rt::plan_device_class(b.device));
            check(!seen.empty() && std::all_of(seen.begin(), seen.end(),
                                               [&](const std::string& k) { return k == want; }),
                  b.name + ": the dry run sizes its rungs under the named board's class (#829)");
            check(substituted_device_class_key() == nullptr,
                  b.name + ": no class is left substituted after the dry run");
        }
        rt::register_plan_workspace_queries();
    }

    std::vector<std::map<std::string, std::string>> forward;
    for (const NamedBoard& b : every) { forward.push_back(run_board(b, all)); }
    for (std::size_t i = every.size(); i-- > 0;) {
        const auto again = run_board(every[i], all);
        for (const auto& [what, answer] : forward[i]) {
            const auto it = again.find(what);
            check(it != again.end() && it->second == answer,
                  every[i].name + ", " + what + ": the same answer after the other boards (" +
                      answer + " then " + (it == again.end() ? "none" : it->second) + ")");
        }
    }

    // The substitute is read: the Gemma 4 capacities (the routes the linear capacity queries take
    // on each board's class) differ between boards, as each dry run does (the boards' memory).
    // Printed: how many distinct answers each key takes over the boards.
    std::map<std::string, std::set<std::string>> values;
    for (const auto& answers : forward) {
        for (const auto& [what, answer] : answers) { values[what].insert(answer); }
    }
    for (const auto& [what, answers] : values) {
        std::cout << "  " << answers.size() << " distinct over the boards: " << what << '\n';
        if (what.find(" capacities") != std::string::npos ||
            what.find(" dry run") != std::string::npos) {
            check(answers.size() > 1, what + ": differs between boards");
        }
    }

    std::cout << every.size() << " boards, " << all.size() << " models, "
              << (forward.empty() ? 0 : forward.front().size()) << " answers a board\n";
    if (!forward.empty()) {
        for (const auto& [what, answer] : forward.front()) {
            std::cout << "  " << every.front().name << ", " << what << ": " << answer.substr(0, 400)
                      << '\n';
        }
    }
    if (failures != 0) {
        std::cout << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "plan device class: pass\n";
    return 0;
}
