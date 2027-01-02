// The route tuner (route_tune_tool.h): offline autotuner for the generic projection path. It writes
// a per-GPU-class route table (ninferno-route-table/1; include/ninferno/ops/route_table.h) so that
// a new model gets tuned routes as data, with no C++. It runs as `ninferno-serve route-tune` (a
// release, through the dispatcher's engine for the GPU) and as the bench's ninferno_route_tune.
//
//   ninferno-serve route-tune --shapes FILE [--out routes/<key>.json] [--key chip|variant|arch]
//                     [--samples 15] [--prefill-chunk 1024] [--prefill-only 1] [--decode-only 1]
//                     [--points T,T,...] [--rotate 0|1] [--routes-out FILE.csv]
//                     [--selected-out FILE.csv] [--select-reps N] [--a8-candidates 1]
//                     [--group-sums-plane 1] [--route-policy relative|evidence|legacy|shortlist]
//                     [--route-dir DIR]
//                     [--graph 1]
//   ninferno-serve route-tune --measure-only PLAN --routes-out FILE.csv [--samples N] [--graph 1]
//                     [--fit-races 1] [--round 1 [--round-before-bytes N]] [--signals 0|1]
//
// The lab's PLAN contains "format policy epilogue n k T route" lines. It times exactly those
// named decode calls, rejecting unsupported or demoted launches, and never writes a route table.
// --round 1 times them as a model's round runs them and as a start's duels do (round_timer.h):
// every launch behind what pushes the kernel's code and the weight out of the caches. The routes of
// one call then take turns, --samples of them, each in the reverse order of the one before.
// --signals 0 gives the workspace no signals (ArenaPage): the ring tile's narrow calls then run
// their quantizer in a launch of its own.
//
// FILE holds one problem per line, "<format> <compute> <epilogue> <n> <k>", for example
// "nvfp4 a4 store 3584 1024" (format bf16|fp8|nvfp4|q4|q5|q6|q8, compute a16|a8|a4, epilogue
// store|add|swiglu; n is the op's output rows, SwiGLU's gate rows; a4 is taken only on nvfp4
// and a8 only on fp8, the compute classes a table entry can have). The engine writes such a file
// for a real model when run with NINFERNO_ROUTE_RECORD=FILE: every problem that reached the generic
// path, once. Duplicate lines are ignored.
//
// For every problem and every token count of the sweep, every admissible compiled route runs on a
// format-correct random weight with the L2 flushed before each sample; the median decides. Bands
// are the sweep points' winners; the prefill route is the token-invariant route with the least
// total time over the prefill widths (T = chunk/2 .. 8*chunk). The table is keyed by the current
// device's chip ("gb202", the default), its SM variant ("gb202:170sm", --key variant: only where
// boards of one chip tune apart) or its architecture ("sm120", --key arch). --prefill-only 1 skips
// the band sweep and writes only prefill routes: decode keeps whatever it takes today;
// --decode-only 1 skips the prefill route and bands (a lab sweep of the band points whose decode
// samples are not interleaved with wide prefill calls; its table holds no prefill route). Prefill
// bands (T = 32 .. 8*chunk, doubling) narrow the prefill route by width with routes that sum in its
// order (generic::same_summation), where one beats it by more than 2 %. A GGUF block format keys
// a16 under every policy, while the default policy (AllowA8) also runs ggml's matrix kernel at
// verify widths: the band sweep times it there as the dense tuner does (generic_tune.cpp), and the
// dispatch takes such a band only where the policy admits it. --points replaces the
// band sweep's token counts; --routes-out writes every timed (problem, T, route) as CSV, with the
// cost model's price of the route (route_cost_seconds: the model the selector ranks by at T >= 17
// outside the prefill profile, applied here at every T) and a register-MMA kernel's registers and
// local memory (spills or stack arrays) beside the timing, and the launch the route makes there
// (ctas: the grid's CTA count, threads: per CTA; route_resources, empty where it describes none).
// R8 is timed up to its verify form's widest call (kR8VerifyTokens) where the pre-quantized form
// takes the call (r8_prequantized_takes); past kR8MaxTokens its rows are timed, never tabled.
// --selected-out writes, per problem and band point, the route the production path runs there
// (select_route resolved for the call), which is timed too: tools/bench/regret_collect.py. Its
// rows also name the authority that answered and its evidence (select_answer, #614) and `ranker`,
// the route the call takes without a table or tuner entry (ranker_answer: the cost model where it
// prices, else the rules, under the Ask the call's rules see), resolved and timed the same way:
// what tools/bench/route_table_prune.py compares a measured override with. The selection reads
// the release's dense tuner entries as the engine's does (the tuner on in mode Off: nothing is
// timed or written), so a dense tuner override answers there as it does in a served model.
// --select-reps N adds select_ns, the host time of one select_route of that call (the mean of N,
// after a first one that fills the selection's caches): an eager call selects its route on the
// host, so the selection is a share of a host-bound decode step.
// --lanes N selects, and describes, as a round of N sequences does (ops::ScopedRoundLanes): some
// calls take another route there than on their own, an NVFP4 verify past 16 tokens among them.
// Without it the calls are asked outside a round, as a prefill's or a test's are.
// --describe 1 skips the sweep and prints, per problem and point (--points, else the band points),
// the description of the call the production path makes (generic::describe_call, #298): the route
// asked and run, workspace, tile, logical traffic, prepared activation, the cost model's price and
// the compiled kernel's resources on this board.
// --a8-candidates 1 admits and selects a GGUF block format, or a format with an R8 codec
// (generic::r8_supports: q8_g32, the g64 / u4 zero-point / q3 formats, NVFP4 on a build without
// the native NVFP4 kernels), under the default policy (AllowA8):
// the W4A8 tiles, R8 and ggml's matrix and vector kernels (the vector one alone for IQ1_M) are
// timed and priced at every width beside the A16 routes (--routes-out, --selected-out, whose rows
// then say a8: the AllowA8 case they time), but the W4A8 tiles and R8 never make the table, its
// bands or its prefill route.
// A decode or verify sample (T <= 32) is one call on each of a set of weight copies spanning 2x L2
// and 128 MiB, as decode runs its layers back to back; --rotate 0 times one call after the L2
// flush there too, as at the wider widths.
// --group-sums-plane 1 turns on the min-term formats' group-sums plane (#619), off by default since
// its A/B (#709, docs/maintainer/kernel-proposals.md entry A): a lab switch for the plane's next
// A/B, which then times the plane where the prefill profile reads it.
// --route-policy POLICY selects as the engine's --route-policy does (route_authorities.h); the
// default is the release's (kReleaseRoutePolicy). It moves what --selected-out and --describe
// report as the production pick (the evidence columns then name the authority that answered
// under it), never what is timed or written to the table: the two arms of an A/B are one sweep
// each. --route-dir DIR selects with the default lookup in DIR instead of the
// shipped routes/ (the engine's --route-dir): a copy of routes/ without the board's own table runs
// the board as a card the tables do not hold, its nearest table another board's. These
// settings are in every row's run id ("-policy.<name>" always, "-routedir.<name>", "-lanes.<N>"),
// so a CSV says which arm wrote it whatever the release selected with on the day.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/mmq_columns.h"
#include "core/tune_timer.h"
#include "core/weight_view.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/shortlist.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/generic/random_weight.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/relative_selector.h"
#include "ops/generic/round_timer.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_authorities.h"
#include "ops/generic/route_query.h"
#include "ops/generic/route_table.h"
#include "ops/generic/route_tune_tool.h"
#include "ops/route_pins.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// The widest call timed over the weight copies, as consecutive layers read theirs: the decode and
// speculative verify widths the analyzer is built to price (route_analyzer.h kMaxTokens, owner
// 02.12). A wider call keeps the one flushed call.
constexpr std::int32_t kCopiesMaxTokens = 32;
static_assert(kCopiesMaxTokens == ninferno::ops::route_analyzer::kMaxTokens);
// A measurement plan times every speed-profile width as the round runs it, layer after layer over
// the weight copies: up to eight sequences of fifteen drafts and their verified token.
constexpr std::int32_t kPlanMaxTokens = 128;

using namespace ninferno;
namespace generic = ninferno::ops::detail::generic;
using bench::random_weight;
using bench::RandomWeight;

struct Problem {
    QType qtype;
    generic::ComputeClass compute;
    generic::Epilogue epilogue;
    std::int32_t n;
    std::int32_t k;
    std::vector<std::pair<std::int32_t, generic::Route>> probes;
};

// The widths a plan may time a route at: those the speed profile could give it, and for the ring
// tile every one it has a kernel of its own at, a pass at most of the int8 schedules (the
// invariant profile runs the 16-bit one whatever the width).
bool planned_width(generic::Route r, const generic::Problem& p, const Weight& w, std::int32_t t) {
    if (r.family != generic::Family::RingMma) return generic::candidate_speed_width(r, p, w, t);
    return generic::ring_schedule_runs(r.schedule, w.qtype, t) &&
           (r.schedule == generic::kRingExact || t <= generic::ring_pass_tokens(r.schedule));
}

// Never construct a host buffer from unchecked plan dimensions. Describe the same
// aligned weight as random_weight, without touching its bytes or allocating it.
void preflight(const Problem& p, int rows, int max_tokens) {
    const std::uint64_t shape[]{static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(p.k)};
    WeightParent parent;
    parent.geometry = weight_geometry(p.qtype, bench::layout_of(p.qtype), shape);
    if (parent.geometry.bytes > (2ULL << 30) ||
        2ULL * max_tokens * std::max(p.k, p.n) > (128ULL << 20))
        throw std::invalid_argument("measurement exceeds 2 GiB weight or 128 MiB tensor limit");
    parent.data                 = reinterpret_cast<const std::byte*>(std::uintptr_t{1} << 32);
    parent.weight_scale_divisor = 1.0F;
    if (weight_has_peak(parent.geometry)) parent.peak = reinterpret_cast<const float*>(parent.data);
    const WeightView view{parent.geometry.shape,
                          {WeightRegion{&parent, 0, parent.geometry.elements}}};
    const Weight w    = native_weight(view, 4.0F);
    const auto policy = p.compute == generic::ComputeClass::A8 ? ops::LinearPolicy::AllowA8
                                                               : ops::LinearPolicy::A16Only;
    const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
    for (const auto& [t, r] : p.probes) {
        if (!generic::supports(w) || !generic::route_admits(r, w, policy) ||
            !planned_width(r, gp, w, t))
            throw std::invalid_argument("inadmissible measurement: " + generic::route_name(r) +
                                        " at T=" + std::to_string(t));
    }
}

// A frozen plan is an untrusted request. Check the build, policy, token band and the
// actual launch variant again on this device before attributing a time to its name.
bool measurable(generic::Route r, const generic::Problem& p, const Weight& w, std::int32_t t,
                std::size_t workspace) {
    if (!generic::route_admits(r, w, p.policy) || !planned_width(r, p, w, t)) return false;
    const generic::CallLayout layout{.x_aligned16    = true,
                                     .ldx            = p.k,
                                     .tokens         = t,
                                     .rows           = p.n,
                                     .segments       = 1,
                                     .epilogue       = p.epilogue,
                                     .workspace_free = workspace};
    const auto ran = generic::resolve_route(r, w, layout);
    return ran.executed == r && ran.reason == generic::Demotion::None &&
           generic::executed_workspace_bytes(r, ran.r8_prequantized, p.qtype, p.k, p.n, p.epilogue,
                                             t) <= workspace;
}

// Every format the route table names (qtype_name), so a recording of any artifact tunes.
QType parse_format(const std::string& s) {
    for (int v = 0; v <= 0xff; ++v) {
        const auto q = static_cast<QType>(v);
        if (s == generic::qtype_name(q)) return q;
    }
    throw std::invalid_argument("unknown format " + s);
}

generic::Epilogue parse_epilogue(const std::string& s) {
    if (s == "store") return generic::Epilogue::Store;
    if (s == "add") return generic::Epilogue::AddResidual;
    if (s == "swiglu") return generic::Epilogue::SwiGlu;
    throw std::invalid_argument("unknown epilogue " + s);
}

// Whether --a8-candidates sweeps the format under AllowA8: ggml's matrix kernel or its vector
// kernel takes it (IQ1_M has the vector kernel only, so its vec rows need the sweep too), or it has
// an R8 codec (generic::r8_supports; q8_g32 has neither ggml kernel, yet its decode takes R8 under
// AllowA8, rules_r8: without the sweep no grid timed its R8 schedules, #1221).
bool a8_sweep_format(QType qtype) {
    return generic::ggml_mmq_format(qtype) || generic::ggml_vec_format(qtype) ||
           generic::r8_supports(qtype);
}

// The widths the speed bands are timed at: T 1-8, the verify widths of one to eight sequences
// through T = 64, and the one class past them at T = 128 (route_table.h width_class_top; no wider
// width is timed: a call past 64 takes the class's route).
std::vector<std::int32_t> decode_points() { return {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}; }

std::vector<std::int32_t> wide_points() { return {24, 32, 48, 64, 128}; }

} // namespace

namespace ninferno::tools {

int route_tune_main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> opt;
        for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
        const bool measure_only =
            opt.count("--measure-only") ||
            (argc % 2 == 0 && std::string(argv[argc - 1]) == "--measure-only");
        const bool round = measure_only && opt.count("--round") && opt["--round"] == "1";
        std::optional<std::size_t> round_before_bytes;
        if (argc % 2 == 0 && std::string_view(argv[argc - 1]) == "--round-before-bytes")
            throw std::invalid_argument("--round-before-bytes needs a value");
        if (const auto it = opt.find("--round-before-bytes"); it != opt.end()) {
            if (!round)
                throw std::invalid_argument("--round-before-bytes requires --measure-only and "
                                            "--round 1");
            const auto& text     = it->second;
            const auto* end      = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, round_before_bytes.emplace());
            if (ec != std::errc{} || ptr != end)
                throw std::invalid_argument("--round-before-bytes expects an unsigned decimal "
                                            "byte count");
        }
        const bool fit_races                 = opt.count("--fit-races") != 0;
        const std::int32_t copies_max_tokens = measure_only ? kPlanMaxTokens : kCopiesMaxTokens;
        if (fit_races && (!measure_only || opt.at("--fit-races") != "1" || !opt.count("--graph") ||
                          opt.at("--graph") != "1")) {
            throw std::invalid_argument("--fit-races 1 requires --measure-only and --graph 1");
        }
        if (measure_only) {
            if (!opt.count("--routes-out") || argc % 2 == 0 ||
                opt.size() != static_cast<std::size_t>(argc / 2))
                throw std::invalid_argument("--measure-only requires a plan and --routes-out");
            for (const auto& [name, value] : opt) {
                if (name != "--measure-only" && name != "--routes-out" && name != "--samples" &&
                    name != "--graph" && name != "--rotate" && name != "--fit-races" &&
                    name != "--round" && name != "--round-before-bytes" && name != "--signals")
                    throw std::invalid_argument("unsupported with --measure-only: " + name);
                if ((name == "--graph" || name == "--rotate" || name == "--round" ||
                     name == "--signals") &&
                    value != "0" && value != "1")
                    throw std::invalid_argument("expected 0 or 1 for " + name);
                if (name == "--samples" &&
                    value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("invalid --samples");
            }
            if (std::filesystem::exists(opt["--routes-out"]) &&
                std::filesystem::equivalent(opt["--measure-only"], opt["--routes-out"]))
                throw std::invalid_argument("plan and measurement CSV must be different files");
        } else if (!opt.count("--shapes")) {
            std::cerr
                << "usage: ninferno-serve route-tune --shapes FILE [--out FILE] "
                   "[--key chip|variant|arch] [--samples N] [--prefill-chunk C] "
                   "[--prefill-only 1] [--decode-only 1] [--points T,...] "
                   "[--routes-out FILE.csv] "
                   "[--selected-out FILE.csv] [--select-reps N] [--a8-candidates 1] "
                   "[--rotate 0|1] [--describe 1] [--group-sums-plane 1] "
                   "[--route-policy relative|evidence|legacy|shortlist] [--route-dir DIR] [--graph "
                   "1]\n"
                   "       ninferno-serve route-tune --measure-only PLAN --routes-out FILE.csv "
                   "[--samples N] [--graph 1] [--fit-races 1] "
                   "[--round 1 [--round-before-bytes N]]\n";
            return 2;
        }

        // The arm's policy and table directory, for this run alone (the process's are back to
        // the release's and the shipped tables on return).
        struct PolicyReset {
            ~PolicyReset() {
                ops::detail::generic::clear_shortlist();
                ops::set_route_policy(kReleaseRoutePolicy);
                ops::set_route_table_dir({});
            }
        } policy_reset;

        const RoutePolicy policy = opt.count("--route-policy")
                                       ? parse_route_policy(opt["--route-policy"])
                                       : kReleaseRoutePolicy;
        ops::set_route_policy(policy);
        if (opt.count("--route-dir")) ops::set_route_table_dir(opt["--route-dir"]);
        if (policy == RoutePolicy::Shortlist)
            ops::detail::generic::load_shortlist(opt["--route-dir"]);
        std::cerr << "route-tune: --route-policy " << route_policy_name(policy) << ", tables "
                  << ops::route_table_dir() << '\n';
        const int samples       = opt.count("--samples") ? std::stoi(opt["--samples"]) : 15;
        const int chunk         = opt.count("--prefill-chunk") ? std::stoi(opt["--prefill-chunk"]) : 1024;
        const bool prefill_only = opt.count("--prefill-only") && opt["--prefill-only"] == "1";
        const bool decode_only =
            measure_only || (opt.count("--decode-only") && opt["--decode-only"] == "1");
        if (measure_only && (samples <= 0 || samples == std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid --samples for one warm-up and timed samples");
        if (prefill_only && decode_only) {
            throw std::invalid_argument("--prefill-only 1 and --decode-only 1 exclude each other");
        }
        const bool rotate = !(opt.count("--rotate") && opt["--rotate"] == "0");
        if (opt.count("--group-sums-plane") && opt["--group-sums-plane"] == "1") {
            generic::set_group_sums_plane_enabled(true);
        }
        const auto& device      = device_class();
        // On Volta run_route may replace an admitted RMMA schedule with an HMMA
        // or GEMV after resolution. That time cannot be attributed to the plan.
        if (measure_only && !device.features.mma_tensor)
            throw std::invalid_argument("--measure-only requires native tensor MMA");
        std::string_view fit_kernel;
        if (fit_races) {
            fit_kernel = generic::relative_kernel_digest();
            if (device.compute_capability() != NINFERNO_BUILD_ARCH || fit_kernel.empty()) {
                throw std::invalid_argument(
                    "--fit-races requires a matching build with a fit identity");
            }
        }
        const int lanes = opt.count("--lanes") ? std::stoi(opt["--lanes"]) : 0;
        if (opt.count("--lanes") && (lanes < 1 || lanes > 64)) {
            throw std::invalid_argument("--lanes must be 1 to 64");
        }
        const std::string key_kind = opt.count("--key") ? opt["--key"] : "chip";
        if (key_kind != "chip" && key_kind != "variant" && key_kind != "arch") {
            throw std::invalid_argument("--key must be chip, variant or arch");
        }
        const std::string key = key_kind == "chip"      ? device.chip
                                : key_kind == "variant" ? device.id()
                                                        : device.arch();
        // ':' cannot appear in a Windows file name: "gb202:170sm" is written as gb202-170sm.json.
        std::string file_key = key;
        std::replace(file_key.begin(), file_key.end(), ':', '-');
        const std::string out_path = opt.count("--out") ? opt["--out"] : file_key + ".json";
        std::vector<std::int32_t> custom_points;
        if (opt.count("--points")) {
            std::stringstream list(opt["--points"]);
            for (std::string item; std::getline(list, item, ',');) {
                custom_points.push_back(std::stoi(item));
            }
        }
        // Every row names the run that wrote it and the board it ran on, so a collector pairs a
        // pass's --routes-out with its own --selected-out and never mixes boards (#518). An A/B
        // arm's settings are in it too (#614 F1), so its rows say which arm they are:
        // "-policy.<name>" always, the release's policy included: the release's has changed
        // twice (legacy, evidence, relative), and a row without the label says nothing of the
        // policy that selected it (a build before this wrote none for the release's of its day),
        // "-routedir.<name>" under --route-dir
        // (the directory's last component, characters outside [A-Za-z0-9._] as '_').
        const std::string run_id = [&] {
            std::random_device entropy;
            char hex[17];
            std::snprintf(hex, sizeof(hex), "%08x%08x", entropy(), entropy());
            std::string arm = std::string("-policy.") + route_policy_name(policy);
            if (opt.count("--route-dir")) {
                std::string name = std::filesystem::path(opt["--route-dir"]).filename().string();
                if (name.empty()) {
                    name =
                        std::filesystem::path(opt["--route-dir"]).parent_path().filename().string();
                }
                for (char& ch : name) {
                    const bool kept = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                                      (ch >= '0' && ch <= '9') || ch == '.' || ch == '_';
                    if (!kept) ch = '_';
                }
                arm += "-routedir." + name;
            }
            return file_key + arm + "-" + hex;
        }();
        // The board itself, not only its class: two GPUs of one chip and SM count share
        // device.id(), their UUIDs differ.
        const std::string device_id =
            device.id() + (uuid_known(device.identity) ? " " + uuid_text(device.identity) : "");
        // The SKU, which the class does not name: an RTX 4070 Ti and an RTX 4500 Ada are both
        // ad104:60sm with other DRAM rates and clocks (#684). Empty when the driver gave no id.
        const std::string pci_id = [&] {
            if (device.pci_device_id == 0) return std::string{};
            char hex[11];
            std::snprintf(hex, sizeof(hex), "0x%04x", static_cast<unsigned>(device.pci_device_id));
            return std::string{hex};
        }();
        // --describe runs no sweep and writes no rows: opening an output would truncate it.
        if (opt.count("--describe") && opt["--describe"] == "1" &&
            (opt.count("--routes-out") || opt.count("--selected-out"))) {
            throw std::runtime_error("--describe 1 writes no CSV: drop --routes-out and "
                                     "--selected-out");
        }
        std::ofstream routes_csv;
        if (opt.count("--routes-out")) {
            routes_csv.open(opt["--routes-out"]);
            if (!routes_csv) throw std::runtime_error("cannot open " + opt["--routes-out"]);
            routes_csv << "format,compute,epilogue,n,k,T,route,median_us,model_us,registers,"
                          "local_bytes,weight_bytes,activation_bytes,output_bytes,run,device,"
                          "protocol,calls,samples,pci_device_id,ctas,threads";
            if (fit_races) routes_csv << ",fit_arch,fit_kernel_sha256";
            // How far the slowest of a route's turns lies past its fastest, as a share.
            if (round) routes_csv << ",spread";
            if (round_before_bytes) routes_csv << ",round_before_bytes";
            routes_csv << '\n';
        }
        // The route the production path runs at each band point (#301): select_route's choice
        // with the tables this device loads, resolved for the contiguous call and this workspace,
        // and timed like the candidates, so a regret collector compares it to them.
        std::ofstream selected_csv;
        if (opt.count("--selected-out")) {
            selected_csv.open(opt["--selected-out"]);
            if (!selected_csv) throw std::runtime_error("cannot open " + opt["--selected-out"]);
            selected_csv << generic::kSelectedCsvHeader << '\n';
            // The selection reads the release's dense tuner entries as the engine's does: the
            // tuner on, in mode Off (read the release's routes/tuner/dense_tune.json, time and
            // write nothing; the user's own tuning cache is not read either).
            generic::set_dense_tune(ninferno::TuneMode::Off, {});
            generic::enable_dense_tune(true);
        }
        const int select_reps = opt.count("--select-reps") ? std::stoi(opt["--select-reps"]) : 0;
        const bool a8_candidates = opt.count("--a8-candidates") && opt["--a8-candidates"] == "1";

        std::vector<Problem> problems;
        {
            const auto& input = opt[measure_only ? "--measure-only" : "--shapes"];
            std::ifstream in(input);
            if (!in) throw std::runtime_error("cannot open " + input);
            std::map<std::tuple<int, int, int, int, int>, std::size_t> seen;
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream fields(line);
                std::string fmt, comp, epi;
                std::int32_t n = 0, k = 0;
                if (!(fields >> fmt >> comp >> epi >> n >> k)) {
                    if (measure_only) throw std::invalid_argument("invalid measurement: " + line);
                    continue;
                }
                // The table keys a problem by the compute class the format has (route_table.cpp
                // refuses the whole file over any other): A4 only on nvfp4, A8 only on fp8.
                if (!measure_only &&
                    ((comp == "a4" && fmt != "nvfp4") || (comp == "a8" && fmt != "fp8"))) {
                    std::cerr << "skipped '" << line << "': " << fmt << " has no " << comp
                              << " table entry\n";
                    continue;
                }
                const Problem p{parse_format(fmt),
                                comp == "a4"   ? generic::ComputeClass::A4
                                : comp == "a8" ? generic::ComputeClass::A8
                                               : generic::ComputeClass::A16,
                                parse_epilogue(epi),
                                n,
                                k,
                                {}};
                const auto [it, added] =
                    seen.emplace(std::tuple{static_cast<int>(p.qtype), static_cast<int>(p.compute),
                                            static_cast<int>(p.epilogue), n, k},
                                 problems.size());
                if (added) problems.push_back(p);
                if (measure_only) {
                    std::int32_t t = 0;
                    std::string name, extra;
                    if (!(fields >> t >> name) || (fields >> extra) ||
                        (comp != "a16" && comp != "a8") || n <= 0 || k <= 0 || n > (1 << 24) ||
                        k > (1 << 24) || t <= 0 || t > copies_max_tokens)
                        throw std::invalid_argument("invalid measurement: " + line);
                    // Bound the signed launch units used by the MMQ width picker, just
                    // as analyze_execution does before constructing a projection.
                    const auto ceil_div = [](std::int64_t x, int b) { return 1 + (x - 1) / b; };
                    const auto tiles    = ceil_div(n, mmq_columns::kTile) *
                                       ceil_div(t, mmq_columns::kTilesEverywhere[0]);
                    if (tiles * ceil_div(k, mmq_columns::kUnitK) > std::numeric_limits<int>::max())
                        throw std::invalid_argument("measurement exceeds launch indexing range");
                    const auto route = generic::parse_route(name);
                    if (!route) throw std::invalid_argument("unknown measurement route: " + name);
                    auto& probes     = problems[it->second].probes;
                    const auto probe = std::pair{t, *route};
                    if (std::find(probes.begin(), probes.end(), probe) != probes.end())
                        throw std::invalid_argument("duplicate measurement: " + line);
                    probes.push_back(probe);
                    custom_points.push_back(t);
                }
            }
            if (measure_only && (in.bad() || problems.empty()))
                throw std::invalid_argument("empty or unreadable measurement plan");
        }
        std::cerr << "device " << device.name << " class " << device.id() << " (table key "
                  << key << "), "
                  << problems.size() << " problems\n";

        // --describe 1 (#298): no sweep. For every problem and point (--points, else the decode and
        // wide band points) the route the production path runs and what describes it, one line
        // each on stdout: generic::describe_call (the resolved route, its workspace, tile, logical
        // traffic, prepared activation, cost-model price and the compiled kernel's registers,
        // shared memory, threads and grid): the same functions the launch and the selector ask.
        if (opt.count("--describe") && opt["--describe"] == "1") {
            const ops::ScopedRoundLanes round_scope(lanes);
            std::vector<std::int32_t> points = custom_points;
            if (points.empty()) {
                points = decode_points();
                for (const auto t : wide_points()) points.push_back(t);
            }
            for (const Problem& p : problems) {
                // The sweep's policy (a8_sweep below): an A16 line of a format a8_sweep_format
                // admits runs AllowA8 under --a8-candidates.
                const bool a8_sweep = a8_candidates && p.compute == generic::ComputeClass::A16 &&
                                      a8_sweep_format(p.qtype);
                const auto policy = p.compute == generic::ComputeClass::A4
                                        ? ops::LinearPolicy::AllowA4
                                    : p.compute == generic::ComputeClass::A8 || a8_sweep
                                        ? ops::LinearPolicy::AllowA8
                                        : ops::LinearPolicy::A16Only;
                for (const std::int32_t t : points) {
                    // The workspace the plan reserves for the call (no weight: the conservative
                    // reservation of a weight whose column order is unknown).
                    const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
                    const std::size_t own = generic::workspace_capacity_bytes(gp, nullptr, t, t);
                    const auto d = generic::describe_call(device, p.qtype, policy, p.epilogue, p.n,
                                                          p.k, t, own, false, 0, true);
                    std::cout << generic::qtype_name(p.qtype) << ' ' << p.n << 'x' << p.k
                              << " T=" << t << ": "
                              << (d ? generic::describe_text(*d) : std::string("none")) << '\n';
                }
            }
            return 0;
        }

        std::vector<std::int32_t> prefill_points;
        for (int t = chunk / 2; t <= 8 * chunk; t *= 2) prefill_points.push_back(t);
        // Widths of the prefill bands: 32 .. 8 * chunk, doubling.
        std::vector<std::int32_t> band_points;
        for (int t = 32; t <= 8 * chunk; t *= 2) band_points.push_back(t);
        // A decode-only run allocates for its band points alone.
        std::int32_t t_max =
            decode_only ? 1 : *std::max_element(prefill_points.begin(), prefill_points.end());
        for (const auto t : custom_points) t_max = std::max(t_max, t);
        if (decode_only && custom_points.empty()) {
            for (const auto t : decode_points()) t_max = std::max(t_max, t);
            for (const auto t : wide_points()) t_max = std::max(t_max, t);
        }

        // --graph 1: a decode or verify sample (T <= 32, over the copies) is captured once into a
        // CUDA graph and its replays are timed, as the engine replays decode (#1193 M4). On a
        // stream every kernel waits ~0.7 us for the front end (RTX 3090 nsys of this tuner, q4k
        // 4096 x 4096 T 2: 0.67-0.70 us before each kernel; in the engine's graph -0.06..0.1), so
        // a two-kernel route (vec's quantizer, r8 / mmq's pre-pass) paid it twice. Capture needs a
        // stream of its own: the legacy default stream cannot be captured.
        const bool graph         = round || (opt.count("--graph") && opt["--graph"] == "1");
        const bool signals       = !opt.count("--signals") || opt["--signals"] != "0";
        cudaStream_t tune_stream = nullptr;
        if (graph) CUDA_CHECK(cudaStreamCreateWithFlags(&tune_stream, cudaStreamNonBlocking));

        struct StreamReset {
            cudaStream_t s;

            ~StreamReset() {
                if (s != nullptr) cudaStreamDestroy(s);
            }
        } stream_reset{tune_stream};

        TuneTimer timer(tune_stream, 1, samples);
        std::optional<generic::RoundTimer> round_timer;
        if (round) round_timer.emplace(tune_stream, signals ? generic::ring_signal_bytes() : 0);
        // Whether the speed loop times a decode or verify width (T <= kCopiesMaxTokens) over the
        // weight copies. The prefill loop never does, whatever its chunk: it times under
        // ScopedPrefillRoutes, where measure() takes one flushed call.
        const bool times_small_t =
            !prefill_only && (custom_points.empty() ||
                              std::any_of(custom_points.begin(), custom_points.end(),
                                          [&](std::int32_t t) { return t <= copies_max_tokens; }));
        std::vector<generic::RouteEntry> entries;

        for (const Problem& p : problems) {
            const bool swiglu     = p.epilogue == generic::Epilogue::SwiGlu;
            const std::int32_t rows = swiglu ? 2 * p.n : p.n;
            if (measure_only) preflight(p, rows, t_max);
            RandomWeight w        = random_weight(p.qtype, rows, p.k, 7U + p.n + p.k);
            // A decode or verify sample is one call on each of `copies` weights in turn, between
            // one event pair, as consecutive decode layers read theirs: up to 64 copies spanning
            // 2x L2 and 128 MiB, so a sample holds many calls (a single call of a few microseconds
            // is timed only to the timer's tick, 1.024 us on the consumer boards and GV100) and its
            // reads stay cold where the timer has no flush buffer; the activations stay in L2.
            // Only where the run times such a width.
            std::vector<RandomWeight> spare;
            if (rotate && times_small_t && !round) {
                const std::size_t bytes = std::max<std::size_t>(w.parent.geometry.bytes, 1);
                const std::size_t span  = std::max<std::size_t>(2 * device.l2_bytes, 128U << 20);
                const std::size_t copies =
                    std::clamp<std::size_t>((span + bytes - 1) / bytes, 1, 64);
                for (std::size_t c = 1; c < copies; ++c) {
                    spare.push_back(random_weight(p.qtype, rows, p.k, 7U + p.n + p.k + 977U * c));
                }
            }
            // --a8-candidates 1: a format a8_sweep_format admits, keyed a16, is admitted and
            // selected under the default policy (AllowA8), so the W4A8 tiles, R8 and ggml's matrix
            // and vector kernels (where they take it) run beside the A16 routes at every width,
            // with their prices; the table still takes A16 winners.
            const bool a8_sweep = a8_candidates && p.compute == generic::ComputeClass::A16 &&
                                  a8_sweep_format(p.qtype);
            // An a8 sweep's rows (--routes-out, --selected-out) are the AllowA8 case they time:
            // the collector (tools/bench/regret_collect.py) then judges its int8 picks eligible.
            const char* row_compute = a8_sweep ? "a8" : generic::compute_class_name(p.compute);
            // The A8 candidates of an a8 sweep are timed and priced, never tabled.
            const auto tabled = [&](generic::Route r) {
                return !(a8_sweep && (r.family == generic::Family::W4a8Mma ||
                                      r.family == generic::Family::R8Mma));
            };
            const auto policy = p.compute == generic::ComputeClass::A4 ? ops::LinearPolicy::AllowA4
                                : p.compute == generic::ComputeClass::A8 || a8_sweep
                                    ? ops::LinearPolicy::AllowA8
                                    : ops::LinearPolicy::A16Only;
            // One --routes-out row, but its end: how a route was timed and what describes it.
            const auto write_row = [&](generic::Route r, std::int32_t t, double us,
                                       std::string_view protocol, std::size_t calls,
                                       std::size_t workspace_bytes) {
                routes_csv << generic::qtype_name(p.qtype) << ',' << row_compute << ','
                           << generic::epilogue_name(p.epilogue) << ',' << p.n << ',' << p.k << ','
                           << t << ',' << generic::route_name(r) << ',' << us << ',';
                // The cost model's time for the route (at every T, though the selector ranks
                // by it only at T >= 17 outside the prefill profile, and not for NVFP4), and
                // the register-MMA kernel's compiled registers and local memory (spills or
                // stack arrays): what a timing far from its price is read against. Empty
                // where the model prices no such route or the route is no register MMA.
                const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
                if (const auto s = generic::route_cost_seconds(gp, w.weight, r, t)) {
                    // 17 digits round-trip a double: two routes the model prices equally
                    // (cost_route keeps the first offered) read equal here, and two it
                    // prices apart do not, which six digits would not keep.
                    const auto digits = routes_csv.precision(17);
                    routes_csv << *s * 1e6;
                    routes_csv.precision(digits);
                }
                routes_csv << ',';
                const auto res = r.family == generic::Family::RegisterMma
                                     ? generic::rmma_resources(r.schedule, w.weight, p.epilogue, t)
                                     : std::nullopt;
                if (res) {
                    routes_csv << res->registers << ',' << res->local_bytes;
                } else {
                    routes_csv << ',';
                }
                // The route's logical traffic (#298, route_traffic): what its tile requests
                // before a cache serves it. Empty where no tile describes the route.
                routes_csv << ',';
                if (const auto tr = generic::route_traffic(r, w.weight, gp, t)) {
                    routes_csv << std::llround(tr->weight_bytes) << ','
                               << std::llround(tr->activation_bytes) << ','
                               << std::llround(tr->output_bytes);
                } else {
                    routes_csv << ",,";
                }
                // How the sample was timed (#518): "copies", consecutive calls over `calls`
                // weight copies between one event pair (a decode width under --rotate 1),
                // "graph", the same calls captured once into a CUDA graph and replayed (--graph
                // 1), "round", such a graph with a round's filler between the calls (--round
                // 1), "flushed", one call after the L2 flush, or "warm", one call where the
                // timer has no flush buffer (#574); the median of `samples` of them.
                routes_csv << ',' << run_id << ',' << device_id << ',' << protocol << ',' << calls
                           << ',' << samples << ',' << pci_id << ',';
                // The launch the route makes for this call: its CTAs and threads per CTA
                // (ggml's vector kernel: its first kVecMaxColumns tokens, its matrix kernel one
                // prefill slice; R8 in the form the call takes, pre-quantized where this
                // workspace admits it).
                const std::optional<bool> pre =
                    r.family == generic::Family::R8Mma
                        ? std::optional<bool>(
                              generic::r8_prequantized_takes(r, p.qtype, p.k, t, workspace_bytes))
                        : std::nullopt;
                if (const auto kr =
                        generic::route_resources(r, w.weight, p.epilogue, t, p.n, pre)) {
                    routes_csv << static_cast<std::uint64_t>(kr->grid_x) * kr->grid_y * kr->grid_z
                               << ',' << kr->threads;
                } else {
                    routes_csv << ',';
                }
                if (fit_races) routes_csv << ',' << NINFERNO_BUILD_ARCH << ',' << fit_kernel;
            };
            if (round) {
                const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
                std::map<std::int32_t, std::vector<generic::Route>> widths;
                for (const auto& [t, r] : p.probes) widths[t].push_back(r);
                for (const auto& [t, menu] : widths) {
                    generic::TimedCall timed{.problem = gp, .tokens = t, .x_values = p.k};
                    timed.call.rows            = p.n;
                    timed.call.up_offset       = swiglu ? p.n : 0;
                    timed.call.epilogue        = p.epilogue;
                    timed.call.segment_rows[0] = p.n;
                    timed.out_values[0]        = p.n;
                    timed.weights              = {w.weight};
                    // Without a recorded predecessor the ordinary race uses the call's own
                    // weight size. An explicit zero keeps the filler but omits its weight read.
                    timed.before_bytes = round_before_bytes.value_or(w.weight.payload_bytes);
                    const int launches = generic::round_launches(w.weight.payload_bytes);
                    generic::RoundRace race(*round_timer, timed, launches);
                    const auto space = generic::workspace_capacity_bytes(gp, &w.weight, t, t);
                    for (const auto r : menu) {
                        if (!measurable(r, gp, w.weight, t, space) || !race.add(r))
                            throw std::invalid_argument(
                                "inadmissible measurement: " + generic::route_name(r) +
                                " at T=" + std::to_string(t));
                    }
                    std::vector<std::size_t> order(menu.size());
                    std::iota(order.begin(), order.end(), std::size_t{0});
                    std::vector<std::vector<double>> us(menu.size());
                    for (int turn = 0; turn < samples; ++turn) {
                        const auto rows = race.time(order); // the filler's first
                        for (std::size_t i = 0; i < order.size(); ++i)
                            us[order[i]].push_back((rows[i + 1] - rows[0]) / launches);
                        std::reverse(order.begin(), order.end());
                    }
                    for (std::size_t i = 0; i < menu.size(); ++i) {
                        auto& turns = us[i];
                        std::sort(turns.begin(), turns.end());
                        write_row(menu[i], t, turns[turns.size() / 2], "round",
                                  static_cast<std::size_t>(launches), space);
                        routes_csv << ',' << turns.back() / turns.front() - 1;
                        if (round_before_bytes) routes_csv << ',' << timed.before_bytes;
                        routes_csv << '\n';
                    }
                }
                continue;
            }
            DeviceBuffer x(static_cast<std::size_t>(p.k) * t_max * 2);
            {
                std::vector<std::uint16_t> host(static_cast<std::size_t>(p.k) * t_max);
                std::mt19937 rng(11);
                std::normal_distribution<float> nd(0.0F, 1.0F);
                for (auto& v : host) {
                    const float f = nd(rng);
                    std::uint32_t bits;
                    std::memcpy(&bits, &f, 4);
                    v = static_cast<std::uint16_t>(bits >> 16);
                }
                x.copy_from_host(host.data(), host.size() * 2);
            }
            DeviceBuffer y(static_cast<std::size_t>(p.n) * t_max * 2);
            y.fill(0);
            // A plan may time the ring tile at a width the dispatch does not give it.
            std::size_t planned_ring = 0;
            for (const auto& [t, r] : p.probes) {
                if (r.family != generic::Family::RingMma) continue;
                planned_ring =
                    std::max(planned_ring, generic::executed_workspace_bytes(r, false, p.qtype, p.k,
                                                                             p.n, p.epilogue, t));
            }
            // And the 16-bit tile's at every width this run times it at.
            const generic::Route exact{generic::Family::RingMma, generic::kRingExact};
            const bool exact_ring = p.compute != generic::ComputeClass::A8 && !measure_only &&
                                    generic::ring_supports(p.qtype) && generic::ring_k(p.k) &&
                                    generic::ring_on_device();
            const auto exact_most =
                std::min<std::int32_t>(t_max, generic::ring_pass_tokens(generic::kRingExact));
            for (std::int32_t t = 1; exact_ring && t <= exact_most; ++t) {
                for (const int i : {generic::kRingA8, generic::kRingSplit}) {
                    if (p.compute != generic::ComputeClass::A4 ||
                        !generic::ring_schedule_runs(i, p.qtype, t)) {
                        continue;
                    }
                    planned_ring = std::max(
                        planned_ring, generic::ring_workspace_bytes(i, *format_facts(p.qtype).codec,
                                                                    p.k, p.n, p.epilogue, t));
                }
                planned_ring = std::max(planned_ring,
                                        generic::ring_workspace_bytes(generic::kRingExact,
                                                                      *format_facts(p.qtype).codec,
                                                                      p.k, p.n, p.epilogue, t));
            }
            DeviceArena workspace(
                std::max<std::size_t>(
                    {planned_ring,
                     generic::route_workspace_bytes({generic::Family::W4a4Mma, 0}, p.k, t_max),
                     generic::route_workspace_bytes({generic::Family::W4a8Mma, 0}, p.k, t_max),
                     generic::route_workspace_bytes({generic::Family::R8Mma, 0}, p.k,
                                                    generic::kR8VerifyTokens),
                     // R8's verify form reads the activation pre-quantized into the workspace (its
                     // planes are within the W4A8 ones at that width, as the dense tuner sizes it).
                     generic::route_workspace_bytes({generic::Family::W4a8Mma, 0}, p.k,
                                                    generic::kR8VerifyTokens),
                     generic::ggml_mmq_workspace_bytes(
                         p.k, rows,
                         a8_sweep || measure_only ? std::min(t_max, generic::kMmqPrefillSlice)
                                                  : 16) +
                         256,
                     // What a plan reserves for this weight up to t_max, so every route runs the
                     // form it takes in the product: on Volta the tiled route at T >= 17 runs
                     // CUTLASS over a decoded copy of the weight only where the workspace holds
                     // that copy, and its own tile (a CUTLASS-only format: the scalar kernel) where
                     // it does not (#787, GV100, q4_K 8192x4096: a decode-only run sized for T = 32
                     // timed tiled at T = 32 4072 us against 430 us; a full run fell short above T
                     // 2048, 24155 against 9414 us at T = 8192, and for SwiGLU at every width).
                     generic::workspace_capacity_bytes(
                         generic::Problem{p.qtype, policy, p.n, p.k, p.epilogue}, &w.weight, 1,
                         t_max),
                     std::size_t{256}}),
                signals ? generic::ring_signal_bytes() : 0);

            std::vector<generic::Route> routes;
            for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
                routes.push_back({generic::Family::RegisterMma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::w4a4_schedule_count(); ++i) {
                routes.push_back({generic::Family::W4a4Mma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::w4a8_schedule_count(); ++i) {
                routes.push_back({generic::Family::W4a8Mma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::r8_schedule_count(); ++i) {
                routes.push_back({generic::Family::R8Mma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::staged_schedule_count(); ++i) {
                routes.push_back({generic::Family::StagedMma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::tiled_schedule_count(); ++i) {
                routes.push_back({generic::Family::TiledMma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::nvfp4_tiled_schedule_count(); ++i) {
                routes.push_back({generic::Family::Nvfp4TiledMma, static_cast<std::uint8_t>(i)});
            }
            for (int i = 0; i < generic::wide_schedule_count(); ++i) {
                routes.push_back({generic::Family::WideMma, static_cast<std::uint8_t>(i)});
            }
            std::erase_if(routes, [&](generic::Route r) {
                return !generic::route_admits(r, w.weight, policy);
            });
            // ggml's matrix kernel where the default policy runs it (the table keys the call a16).
            const bool mmq = p.compute == generic::ComputeClass::A16 &&
                             generic::ggml_mmq_format(p.qtype);

            // The (route, T) pairs --routes-out holds: a route re-timed at a width under the
            // prefill profile (the prefill bands from 32 tokens) keeps the speed profile's row, as
            // the selection at that width runs it, so a pass times each pair once
            // (tools/bench/regret_collect.py refuses a pair twice).
            std::set<std::pair<int, std::int32_t>> written;
            const auto measure = [&](generic::Route r, std::int32_t t) {
                const auto demotions = measure_only ? generic::route_demotion_count() : 0;
                Tensor tx(x.p, DType::BF16, {p.k, t});
                Tensor ty(y.p, DType::BF16, {p.n, t});
                generic::Call call;
                call.x               = &tx;
                call.weight          = &w.weight;
                call.rows            = p.n;
                call.up_offset       = swiglu ? p.n : 0;
                call.epilogue        = p.epilogue;
                call.out[0]          = &ty;
                call.segment_rows[0] = p.n;
                // One warm sample, then the median of `samples`, each after the tuners' read flush
                // (core/tune_timer.h): a memset flush left the L2 dirty and the timed call paid its
                // write-back (RTX 4070 Ti, Q6_K 4096x12288 T=4, rmma.m1.n1.w1x8: 169 us with the
                // memset flush, 125 with this one, ninferno_linear_bench 125). A decode or verify
                // call runs over the copies: a flushed single call of a few microseconds
                // is timed only to the event tick and counts its launch, which consecutive layers
                // overlap (RTX 5090, Q4_K 4096x4096 T=1: 12.3 us flushed, 8.2 over copies; 13 of 40
                // small-T winners changed; pass-to-pass spread 2.2 -> 0.6 % at p90, GV100 20 ->
                // 0.6 %). The verify widths up to 32 run layer after layer as decode does (owner
                // 02.12: the analyzer prices them): timed over the copies too. A wider call is
                // long against both and keeps the one flushed call, and so does every prefill
                // timing (the prefill route and its bands, T 32 included), whatever else the run
                // times.
                const bool over_copies = t <= copies_max_tokens && !ops::prefill_routes_active();
                // The GPU waits while the host enqueues the sample (20 us a call), so a sample of
                // short calls times the kernels and not the host's launch rate. Launch overlap
                // between the calls is the stream's front end only: the tuner sets no PDL joins.
                timer.set_lead_us(over_copies && !spare.empty() ? 20.0 * (1 + spare.size()) : 0.0);
                const auto sample = [&](cudaStream_t s) {
                    call.weight = &w.weight;
                    generic::run_route(r, call, &workspace, s);
                    if (!over_copies) return;
                    for (const RandomWeight& c : spare) {
                        call.weight = &c.weight;
                        generic::run_route(r, call, &workspace, s);
                    }
                };
                // A graph sample is the copies' one: a call without spare copies (--rotate 0, or
                // one weight past 2x L2) keeps the flushed single call, and its row says so.
                const bool graphed = graph && over_copies && !spare.empty();
                if (fit_races && !graphed && !timer.flushes())
                    throw std::invalid_argument("--fit-races requires graph or L2-flushed timing");
                double us_sum      = 0.0;
                if (graphed) {
                    // One eager pass first: a route's lazy setup (its workspace, a table read)
                    // must not happen inside the capture.
                    sample(tune_stream);
                    CUDA_CHECK(cudaStreamSynchronize(tune_stream));
                    // The graph, its instance and the capture are released on every path: a
                    // throw inside the capture ends it before the stream is destroyed.
                    struct Captured {
                        cudaStream_t s;
                        cudaGraph_t g      = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        bool capturing     = false;
                        ~Captured() {
                            if (capturing) {
                                cudaGraph_t partial = nullptr;
                                cudaStreamEndCapture(s, &partial);
                                if (partial != nullptr) cudaGraphDestroy(partial);
                            }
                            if (ge != nullptr) cudaGraphExecDestroy(ge);
                            if (g != nullptr) cudaGraphDestroy(g);
                        }
                    } cap{tune_stream};
                    CUDA_CHECK(
                        cudaStreamBeginCapture(tune_stream, cudaStreamCaptureModeThreadLocal));
                    cap.capturing = true;
                    sample(tune_stream);
                    cap.capturing = false;
                    CUDA_CHECK(cudaStreamEndCapture(tune_stream, &cap.g));
                    CUDA_CHECK(cudaGraphInstantiate(&cap.ge, cap.g, 0));
                    us_sum = timer.median_us(
                        [&](cudaStream_t s) { CUDA_CHECK(cudaGraphLaunch(cap.ge, s)); });
                } else {
                    us_sum = timer.median_us(sample);
                }
                if (measure_only && generic::route_demotion_count() != demotions)
                    throw std::runtime_error("measurement demoted at launch: " +
                                             generic::route_name(r));
                const double us = us_sum / static_cast<double>(over_copies ? 1 + spare.size() : 1);
                const bool rotated = over_copies && !spare.empty();
                if (routes_csv &&
                    written.insert({static_cast<int>(r.family) * 256 + r.schedule, t}).second) {
                    write_row(r, t, us,
                              graphed           ? "graph"
                              : rotated         ? "copies"
                              : timer.flushes() ? "flushed"
                                                : "warm",
                              rotated ? 1 + spare.size() : std::size_t{1}, workspace.capacity());
                    routes_csv << '\n';
                }
                return us; // microseconds
            };
            // One measurement per (route, T, profile): the band sweep, the prefill total and the
            // prefill bands share them where they run the same kernel. The prefill profile's are
            // its own: there a min-term register-MMA tile reads the group-sums plane at every width
            // where the plane is on (--group-sums-plane 1; off by default) and the board's facts
            // admit it (rmma_group_sums, rmma_plane_taken), and outside it a tile of four or more
            // token tiles adds (rmma_add_sums).
            std::map<std::tuple<int, std::int32_t, bool>, double> timed;
            const auto time_route = [&](generic::Route r, std::int32_t t) {
                const std::tuple<int, std::int32_t, bool> key{
                    static_cast<int>(r.family) * 256 + r.schedule, t, ops::prefill_routes_active()};
                const auto it = timed.find(key);
                if (it != timed.end()) return it->second;
                return timed[key] = measure(r, t);
            };

            if (measure_only) {
                const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
                for (const auto& [t, r] : p.probes) {
                    if (!measurable(r, gp, w.weight, t, workspace.capacity()))
                        throw std::invalid_argument(
                            "inadmissible measurement: " + generic::route_name(r) +
                            " at T=" + std::to_string(t));
                    if (fit_races && r.family == generic::Family::R8Mma) {
                        const auto ordinary =
                            generic::workspace_capacity_bytes(gp, &w.weight, t, t);
                        if (generic::r8_prequantized_takes(r, p.qtype, p.k, t, ordinary) !=
                            generic::r8_prequantized_takes(r, p.qtype, p.k, t,
                                                           workspace.capacity()))
                            throw std::invalid_argument(
                                "fit race would time a different R8 variant");
                    }
                    time_route(r, t);
                }
                continue;
            }

            generic::RouteEntry entry{p.qtype, p.compute, p.epilogue, p.n, p.k, {}, std::nullopt, {}, false};
            std::vector<std::int32_t> points;
            if (!prefill_only) points = custom_points;
            if (!prefill_only && points.empty()) {
                points = decode_points();
                for (const auto t : wide_points()) points.push_back(t);
            }
            std::vector<std::pair<std::int32_t, generic::Route>> winners;
            for (const auto t : points) {
                double best = 1e30;
                generic::Route best_route{};
                for (const auto r : routes) {
                    // A4 is taken only from 17 tokens (decode and verify run A16); the staged
                    // family, the NVFP4 tiles and the wide one serve prefill widths.
                    if ((r.family == generic::Family::W4a4Mma ||
                         r.family == generic::Family::StagedMma ||
                         r.family == generic::Family::Nvfp4TiledMma ||
                         r.family == generic::Family::WideMma ||
                         r.family == generic::Family::TiledMma) &&
                        t < generic::kPrefillBandMinTokens) {
                        continue;
                    }
                    // R8 serves decode and verify widths only: past kR8MaxTokens its verify form
                    // (the activation pre-quantized into the workspace), timed and never tabled.
                    const bool r8_verify =
                        r.family == generic::Family::R8Mma && t > generic::kR8MaxTokens;
                    if (r8_verify && (t > generic::kR8VerifyTokens ||
                                      !generic::r8_prequantized_takes(r, p.qtype, p.k, t,
                                                                      workspace.capacity()))) {
                        continue;
                    }
                    const double us = time_route(r, t);
                    if (!tabled(r) || r8_verify) continue;
                    if (us < best) {
                        best       = us;
                        best_route = r;
                    }
                }
                if (mmq && generic::ggml_mmq_call(w.weight, ops::LinearPolicy::AllowA8, p.n, t)) {
                    const generic::Route r{generic::Family::GgmlMmq, 0};
                    const double us = time_route(r, t);
                    if (us < best) {
                        best       = us;
                        best_route = r;
                    }
                } else if (a8_sweep && t >= generic::kPrefillBandMinTokens &&
                           p.n % ops::ggml_mmq::kRowMultiple == 0 &&
                           generic::ggml_mmq_admits(w.weight, ops::LinearPolicy::AllowA8)) {
                    time_route({generic::Family::GgmlMmq, 0}, t);
                }
                // The 16-bit ring tile to one pass, whatever takes the call: timed, never tabled.
                if (exact_ring && t <= exact_most &&
                    generic::route_admits(exact, w.weight, ops::LinearPolicy::A16Only)) {
                    time_route(exact, t);
                }
                // And the int8 ones where the weight's policy allows four bits.
                for (int i = 0; p.compute == generic::ComputeClass::A4 && exact_ring &&
                                i < generic::ring_schedule_count();
                     ++i) {
                    const generic::Route ring{generic::Family::RingMma,
                                              static_cast<std::uint8_t>(i)};
                    if (i != generic::kRingExact && t <= generic::ring_pass_tokens(i) &&
                        generic::ring_schedule_runs(i, p.qtype, t) &&
                        generic::route_admits(ring, w.weight, ops::LinearPolicy::AllowA4)) {
                        time_route(ring, t);
                    }
                }
                // The int8 ring tile at every width it is a candidate at, timed and never tabled.
                for (int i = 0; a8_sweep && i < generic::ring_schedule_count(); ++i) {
                    if (exact_ring && i == generic::kRingExact) continue;
                    const generic::Route ring{generic::Family::RingMma,
                                              static_cast<std::uint8_t>(i)};
                    const generic::Problem a8{p.qtype, ops::LinearPolicy::AllowA8, p.n, p.k,
                                              p.epilogue};
                    if (generic::route_admits(ring, w.weight, a8.policy) &&
                        generic::candidate_speed_width(ring, a8, w.weight, t)) {
                        time_route(ring, t);
                    }
                }
                // ggml's vector kernel at every width it runs (generic::vec_call), timed and never
                // tabled, like the A8 routes: otherwise it was timed only where the selection or
                // the ranker took it, and a sweep could not say where the vec rule leaves it out
                // wrongly (the analyzer's coverage grids, 24.11).
                if (a8_sweep && generic::vec_call(w.weight, ops::LinearPolicy::AllowA8, t) &&
                    generic::route_admits({generic::Family::GgmlVec, 0}, w.weight,
                                          ops::LinearPolicy::AllowA8)) {
                    time_route({generic::Family::GgmlVec, 0}, t);
                }
                // The few-row MMA tile (vector schedule 1, #1162) where it admits the call: the
                // same activation and widths, timed and never tabled.
                if (a8_sweep && generic::vec_call(w.weight, ops::LinearPolicy::AllowA8, t) &&
                    generic::route_admits({generic::Family::GgmlVec, 1}, w.weight,
                                          ops::LinearPolicy::AllowA8)) {
                    time_route({generic::Family::GgmlVec, 1}, t);
                }
                winners.push_back({t, best_route});
                if (selected_csv) {
                    const ops::ScopedRoundLanes round_scope(lanes);
                    const generic::Problem gp{p.qtype, policy, p.n, p.k, p.epilogue};
                    {
                        // The release's dense tuner entry of the problem, as the engine's
                        // selection reads it (routes/tuner/dense_tune.json, keyed by this class
                        // and build). The tuner is in its default mode, Off: it reads the release's
                        // file only and never times or writes (generic_tune.cpp tune_dense).
                        Tensor tx(x.p, DType::BF16, {p.k, t});
                        Tensor ty(y.p, DType::BF16, {p.n, t});
                        generic::Call call;
                        call.x               = &tx;
                        call.weight          = &w.weight;
                        call.rows            = p.n;
                        call.up_offset       = swiglu ? p.n : 0;
                        call.epilogue        = p.epilogue;
                        call.out[0]          = &ty;
                        call.segment_rows[0] = p.n;
                        generic::tune_dense(gp, call, nullptr);
                    }
                    const generic::RouteAnswer answer =
                        generic::select_answer(gp, w.weight, t, ops::prefill_routes_active());
                    const generic::Route asked = answer.route;
                    double select_ns           = 0;
                    if (select_reps > 0) {
                        int sink      = 0;
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < select_reps; ++i) {
                            sink += generic::select_route(gp, w.weight, t,
                                                          ops::prefill_routes_active())
                                        .schedule;
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        select_ns     = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                    select_reps;
                        if (sink == -1) std::fputc(' ', stderr); // keeps the loop
                    }
                    const generic::CallLayout layout{.x_aligned16    = true,
                                                     .ldx            = p.k,
                                                     .tokens         = t,
                                                     .rows           = p.n,
                                                     .segments       = 1,
                                                     .epilogue       = p.epilogue,
                                                     .workspace_free = workspace.capacity()};
                    const generic::Route ran =
                        generic::resolve_route(asked, w.weight, layout).executed;
                    time_route(ran, t);
                    // The ranker's route (no pin, table or tuner entry: ranker_answer, under the
                    // Ask the call's rules see), as it would run.
                    const generic::Route ranker =
                        generic::resolve_route(
                            generic::ranker_answer(
                                generic::ask_below_profiles(t, ops::prefill_routes_active()), gp,
                                w.weight)
                                .route,
                            w.weight, layout)
                            .executed;
                    time_route(ranker, t);
                    selected_csv << generic::qtype_name(p.qtype) << ',' << row_compute << ','
                                 << generic::epilogue_name(p.epilogue) << ',' << p.n << ',' << p.k
                                 << ',' << t << ',' << generic::route_name(asked) << ','
                                 << generic::route_name(ran) << ',' << select_ns << ',' << run_id
                                 << ',' << device_id << ',' << pci_id << ','
                                 << generic::evidence_columns(answer.evidence) << ','
                                 << generic::route_name(ranker) << '\n';
                }
                std::printf("%s %s %s n=%d k=%d T=%d best=%s %.2f us\n",
                            generic::qtype_name(p.qtype), generic::compute_class_name(p.compute),
                            generic::epilogue_name(p.epilogue), p.n, p.k, t,
                            generic::route_name(best_route).c_str(), best);
            }
            // A width through T = 64 starts its band; past it the class (65 up: width_class_top)
            // takes the winner at the widest timed width up to its top, 128, as route_table.cpp
            // speed_band reads a finer table (with none in 65-128, the last exact band runs on;
            // with no exact band either, each wide width keeps its own band), the
            // class's other widths not tabled. A band runs to the next one's start,
            // the last to every wider call. The points in order, once each, the first timing of
            // a repeated point kept (a --points list may repeat or not be sorted).
            std::stable_sort(winners.begin(), winners.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            winners.erase(
                std::unique(winners.begin(), winners.end(),
                            [](const auto& a, const auto& b) { return a.first == b.first; }),
                winners.end());
            std::vector<std::pair<std::int32_t, generic::Route>> starts;
            for (std::size_t i = 0; i < winners.size(); ++i) {
                const std::int32_t t = winners[i].first;
                if (t <= generic::kExactMaxTokens) {
                    starts.push_back({t, winners[i].second});
                    continue;
                }
                const std::int32_t top   = generic::width_class_top(t);
                const std::int32_t first = generic::width_class_first(top);
                std::size_t pick         = i;
                while (i + 1 < winners.size() &&
                       generic::width_class_top(winners[i + 1].first) == top) {
                    ++i;
                    if (winners[i].first <= top) pick = i;
                }
                // No width of 65-128 timed: no band reaches the class, so speed_band answers
                // exactly. The last exact band runs on, or (no exact width) each wide width
                // starts its own band, as a finer table holds them.
                if (winners[pick].first > top) {
                    if (starts.empty()) {
                        for (std::size_t j = pick; j <= i; ++j) starts.push_back(winners[j]);
                    }
                    continue;
                }
                starts.push_back({first, winners[pick].second});
            }
            for (std::size_t i = 0; i < starts.size(); ++i) {
                const std::int32_t hi = i + 1 < starts.size() ? starts[i + 1].first - 1 : 1 << 24;
                if (!entry.bands.empty() && entry.bands.back().route == starts[i].second) {
                    entry.bands.back().t_max = hi;
                } else {
                    entry.bands.push_back({starts[i].first, hi, starts[i].second});
                }
            }
            // The prefill candidates and bands are timed as the prefill profile runs them (a
            // register-MMA tile there keeps the MMA with ones for its min-term sums); none in a
            // decode-only run.
            if (decode_only) {
                entries.push_back(std::move(entry));
                std::fflush(stdout);
                continue;
            }
            const ops::ScopedPrefillRoutes prefill_profile(true);
            const generic::Ask prefill_ask = generic::ask_below_profiles(17, true);
            double best_total = 1e30;
            for (const auto r : routes) {
                if (!generic::profile_admits(r, prefill_ask) || !tabled(r)) continue;
                double total = 0;
                for (const auto t : prefill_points) total += time_route(r, t);
                std::printf("  prefill candidate %s %.2f us\n", generic::route_name(r).c_str(), total);
                if (total < best_total) {
                    best_total    = total;
                    entry.prefill = r;
                }
            }
            if (entry.prefill) {
                std::printf("%s %s %s n=%d k=%d prefill=%s %.2f us over T=%d..%d\n",
                            generic::qtype_name(p.qtype), generic::compute_class_name(p.compute),
                            generic::epilogue_name(p.epilogue), p.n, p.k,
                            generic::route_name(*entry.prefill).c_str(), best_total,
                            prefill_points.front(), prefill_points.back());
                // Prefill bands: per width, the fastest route that sums as the prefill route does
                // (the same bytes), where it beats the prefill route by more than 2 %. Band i spans
                // [point i, point i+1 - 1] (the first from 17, the last open); between bands the
                // prefill route answers.
                std::vector<std::pair<std::int32_t, generic::Route>> width_winners;
                for (const auto t : band_points) {
                    const generic::Ask band_ask = generic::ask_below_profiles(t, true);
                    // The routes the profile filter admits are timed in `routes` order with the
                    // prefill route in its place: a pass writes the rows of one family in the
                    // order the cost model offers them (cost_route keeps the first offered on an
                    // equal price), which a reader of the CSV takes to break a model tie. The pick
                    // below reads these timings back and times nothing new.
                    double base = 0;
                    for (const auto r : routes) {
                        if (r == *entry.prefill) {
                            base = time_route(r, t);
                        } else if (tabled(r) &&
                                   generic::profile_admits_as(r, band_ask, *entry.prefill)) {
                            time_route(r, t);
                        }
                    }
                    double best         = base;
                    generic::Route pick = *entry.prefill;
                    for (const auto r : routes) {
                        if (r == *entry.prefill || !tabled(r) ||
                            !generic::profile_admits_as(r, band_ask, *entry.prefill)) {
                            continue;
                        }
                        const double us = time_route(r, t);
                        if (us < best && us < base * 0.98) {
                            best = us;
                            pick = r;
                        }
                    }
                    std::printf("  prefill T=%d best=%s %.2f us (prefill route %.2f us)\n", t,
                                generic::route_name(pick).c_str(), best, base);
                    width_winners.push_back({t, pick});
                }
                for (std::size_t i = 0; i < width_winners.size(); ++i) {
                    const std::int32_t lo =
                        i == 0 ? generic::kPrefillBandMinTokens : width_winners[i].first;
                    const std::int32_t hi =
                        i + 1 < width_winners.size() ? width_winners[i + 1].first - 1 : 1 << 24;
                    const generic::Route r = width_winners[i].second;
                    if (!entry.prefill_bands.empty() && entry.prefill_bands.back().route == r &&
                        entry.prefill_bands.back().t_max == lo - 1) {
                        entry.prefill_bands.back().t_max = hi;
                    } else if (!(r == *entry.prefill)) {
                        entry.prefill_bands.push_back({lo, hi, r});
                    }
                }
            }
            entries.push_back(std::move(entry));
            std::fflush(stdout);
        }
        if (measure_only) {
            routes_csv.close();
            if (!routes_csv) throw std::runtime_error("cannot finish measurement CSV");
            return 0;
        }
        std::ofstream out(out_path);
        out << generic::write_route_table(key, device.name, entries);
        std::cerr << "wrote " << out_path << " (" << entries.size() << " entries)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "route-tune: " << e.what() << '\n';
        return 1;
    }
}

} // namespace ninferno::tools
