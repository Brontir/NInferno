// The lab table may override only an admitted call on the measured board. Exercise the
// selector through its host query, including the policy and evidence the manifest records.
#include "ops/generic/shortlist.h"

#include "core/device_class.h"
#include "core/machine_facts.h"
#include "core/sha256.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/option_enums.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/route_authorities.h"
#include "ops/generic/route_query.h"
#include "ops/route_pins.h"
#include "support/temp_dir.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;
namespace g = ops::detail::generic;
using ops::LinearPolicy;
using enum RoutePolicy;

void check(bool ok, std::string_view what) {
    if (!ok) throw std::runtime_error(std::string(what));
}

struct Table {
    TempDir dir{"ninferno_shortlist_test"};
    const std::filesystem::path path = dir.path() / "tuner" / "shortlist.json";

    void write(const std::string& bytes) const {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        out << bytes;
        out.close();
        check(out.good(), "could not write fixture");
    }

    void load(const std::string& bytes) const {
        write(bytes);
        g::load_shortlist(dir.path());
        check(g::shortlist_source() == named_bytes_sha256(path, bytes), "wrong source digest");
    }
};

std::string document(const DeviceClass& d, const std::string& rows) {
    return R"(["ninferno-shortlist/1",[)" + std::to_string(d.compute_capability()) + "," +
           std::to_string(d.sms) + "," + std::to_string(d.pci_device_id) + ",\"" + d.chip +
           "\"],[" + rows + "]]\n";
}

const std::string one = R"(["q4k","a8","store",4096,4096,1,"ggml_vec"])";

void rejects(const std::filesystem::path& dir, const DeviceClass& device, std::string_view what,
             std::string_view diagnostic = {}) {
    try {
        g::load_shortlist(dir, &device);
    } catch (const std::invalid_argument& error) {
        check(std::string_view{error.what()}.find(diagnostic) != std::string_view::npos,
              "wrong shortlist error");
        return;
    }
    throw std::runtime_error("accepted invalid shortlist: " + std::string(what));
}

void files(const Table& table, const DeviceClass& d) {
    rejects({}, d, "no directory");
    rejects(table.dir.path(), d, "missing file");
    for (const char* bad : {"", "[", "{}", R"(["ninferno-shortlist/2",[89,128,9860,"ad102"],[]])",
                            R"(["ninferno-shortlist/1",[89,128,0,"ad102"],[]])",
                            R"(["ninferno-shortlist/1",[89,128,9860,""],[]])",
                            R"(["ninferno-shortlist/1",[89,128,9860,"ad102"],{}])",
                            R"(["ninferno-shortlist/1",[89,128,9860,"ad102"],[],1])"}) {
        table.write(bad);
        rejects(table.dir.path(), d, bad);
    }
    // A malformed later row must not publish the valid prefix.
    for (const char* bad : {R"(["q4k","a8","store",4096,4096,1,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,1,"scalar"])",
                            R"(["unknown","a8","store",4096,4096,4,"ggml_vec"])",
                            R"(["q4k","auto","store",4096,4096,4,"ggml_vec"])",
                            R"(["q4k","a8","unknown",4096,4096,4,"ggml_vec"])",
                            R"(["q4k","a8","store",0,4096,4,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,-1,4,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,true,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,4.0,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,2,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,8,"ggml_vec"])",
                            R"(["q4k","a8","store",4096,4096,4,"bogus"])",
                            R"(["q4k","a8","store",4096,4096,4,"ggml_vec",0])"}) {
        table.write(document(d, one + "," + bad));
        rejects(table.dir.path(), d, bad);
        check(g::shortlist_source() == "none", "a rejected table published its prefix");
    }
    const auto bytes = document(d, "");
    table.write(bytes);
    for (int field = 0; field < 4; ++field) {
        DeviceClass other = d;
        if (field == 0) ++other.minor;
        if (field == 1) ++other.sms;
        if (field == 2) ++other.pci_device_id;
        if (field == 3) other.chip += "x";
        rejects(table.dir.path(), other, "wrong board", "Bound CUDA device");
        check(g::shortlist_source() == "none", "a wrong-board table was published");
    }
    g::load_shortlist(table.dir.path(), &d);
    const auto source = named_bytes_sha256(table.path, bytes);
    check(g::shortlist_source() == source, "matching board table was not installed");

    DeviceClass other = d;
    ++other.sms;
    table.write(document(other, one));
    rejects(table.dir.path(), d, "wrong-board replacement", "Bound CUDA device");
    g::validate_shortlist_device(d);
    bool wrong_board = false;
    try {
        g::validate_shortlist_device(other);
    } catch (const std::invalid_argument& error) {
        wrong_board =
            std::string_view{error.what()}.find("Bound CUDA device") != std::string_view::npos;
    }
    check(wrong_board, "a shared wrong-board shortlist was accepted");
    check(g::shortlist_source() == source, "a rejected replacement changed the installed table");
}

// A /2 table names the dense kernel build that timed it and may name one model. The build is
// checked at load. The Engine compares the model with the artifact it serves.
void identity(const Table& table, const DeviceClass& d) {
    const auto bound = [&](const std::string& tail) {
        auto text = document(d, one);
        text.replace(text.find("shortlist/1"), 11, "shortlist/2");
        text.insert(text.size() - 2, tail); // ahead of the closing bracket and newline
        return text;
    };
    const auto kernels = [](const std::string& digest) { return "\"kernels\":\"" + digest + "\""; };
    const std::string built{g::relative_kernel_digest()};
    const std::string other(64, built == std::string(64, 'e') ? 'd' : 'e');
    const std::string model(64, 'a');
    g::clear_shortlist();
    const std::vector<std::string> malformed{
        "",
        ",1",
        ",{}",
        ",{\"model\":\"" + model + "\"}",
        ",{" + kernels(std::string(63, 'e')) + "}",
        ",{" + kernels(std::string(64, 'E')) + "}",
        ",{\"kernels\":7}",
        ",{" + kernels(other) + ",\"model\":\"none\"}",
        ",{" + kernels(other) + ",\"server\":\"" + model + "\"}",
        ",{" + kernels(other) + ",\"model\":\"" + model + "\",\"server\":\"" + model + "\"}",
        ",{" + kernels(other) + "},1"};
    for (const auto& tail : malformed) {
        table.write(bound(tail));
        rejects(table.dir.path(), d, tail, "expected");
        check(g::shortlist_source() == "none", "a malformed bound table was published");
    }
    // Well formed, timed by another build of the dense kernels.
    table.write(bound(",{" + kernels(other) + "}"));
    rejects(table.dir.path(), d, "another build", "Prepare the table again with this binary");
    check(g::shortlist_source() == "none" && g::shortlist_binding() == "none" &&
              g::shortlist_model().empty(),
          "a table of another kernel build was published");
    if (built.empty()) {
        std::cout << "Bound table accepted nowhere: this build has no dense kernel identity\n";
        return;
    }
    table.load(bound(",{" + kernels(built) + "}"));
    check(g::shortlist_model().empty() &&
              g::shortlist_binding().find("kernel build") != std::string::npos &&
              g::shortlist_binding().find("model") == std::string::npos,
          "a table without a model reported one");
    table.load(bound(",{" + kernels(built) + ",\"model\":\"" + model + "\"}"));
    check(g::shortlist_model() == model &&
              g::shortlist_binding().find("the model") != std::string::npos,
          "the bound model was not kept");
    // The unbound format is still read, and says what it is.
    table.load(document(d, one));
    check(g::shortlist_model().empty() && g::shortlist_binding().find("v1") != std::string::npos,
          "a v1 table inherited an identity");
    g::clear_shortlist();
    check(g::shortlist_model().empty() && g::shortlist_binding() == "none", "identity after clear");
}

struct Call {
    int t                = 1;
    int lanes            = 1;
    bool prefill         = false;
    LinearPolicy policy  = LinearPolicy::AllowA8;
    g::Epilogue epilogue = g::Epilogue::Store;
    int n                = 4096;
    int k                = 4096;
    int parent           = 0;
    g::PlaneOffsets planes{};
};

g::RouteAnswer query(const DeviceClass& d, RoutePolicy policy, Call call = {}) {
    const ops::ScopedRoutePolicy scoped(policy);
    const ops::ScopedRoundLanes round(call.lanes);
    const auto a =
        g::route_answer_query(d, QType::GGML_Q4_K, call.policy, call.epilogue, call.n, call.k,
                              call.t, call.prefill, call.parent, {}, call.planes);
    check(a.has_value(), "no route for the fixture");
    check(a->evidence.policy == policy, "wrong evidence policy");
    return *a;
}

void fallback(const DeviceClass& d, Call call = {}, RoutePolicy policy = Shortlist) {
    const auto base = query(d, Evidence, call);
    const auto a    = query(d, policy, call);
    check(a.route == base.route && a.evidence.source == base.evidence.source &&
              a.evidence.kind == base.evidence.kind && a.evidence.source != "shortlist",
          "miss did not preserve the evidence walk");
}

void hit(const DeviceClass& d, Call call, const std::string& route) {
    const auto a = query(d, Shortlist, call);
    check(g::route_name(a.route) == route && a.evidence.source == "shortlist" &&
              a.evidence.kind == g::Evidence::Kind::Measured,
          "expected measured pick at T=" + std::to_string(call.t) +
              " lanes=" + std::to_string(call.lanes));
}

void selection(const Table& table, const DeviceClass& d) {
    fallback(d); // empty file
    const auto before = query(d, Evidence, {4, 4});
    const auto ranked = query(d, Relative);
    // A non-default, admitted schedule proves the table actually changes the choice.
    const std::string pick =
        g::route_name(before.route) == "ggml_vec" ? "rmma.m1.n1.w1x4" : "ggml_vec";
    const auto bytes = document(d, one + R"(,["q4k","a8","store",4096,4096,4,")" + pick + "\"]");
    table.load(bytes);
    {
        g::ShortlistCoverage coverage;
        const g::Problem p{QType::GGML_Q4_K, LinearPolicy::AllowA8, 4096, 4096, g::Epilogue::Store};
        const auto answer = query(d, Shortlist, {4, 4});
        g::ShortlistCoverage::record(p, 4, before, before.route);
        g::ShortlistCoverage::record(p, 4, answer, before.route);
        check(coverage.total() == 2 && coverage.applied() == 0,
              "inventory, Evidence or a demoted choice counted as a table launch");
        g::ShortlistCoverage::record(p, 4, answer, answer.route);
        g::ShortlistCoverage::record(p, 4, answer, answer.route);
        check(coverage.applied() == 1, "repeated row counted twice");
        {
            g::ShortlistCoverage nested;
            check(nested.applied() == 0, "nested start inherited the previous ledger");
        }
        const auto single = query(d, Shortlist);
        g::ShortlistCoverage::record(p, 1, single, single.route);
        check(coverage.applied() == 2, "distinct widths did not count independently");
    }
    hit(d, {1, 0}, "ggml_vec");
    hit(d, {1, 1}, "ggml_vec");
    hit(d, {4, 4}, pick);
    check(query(d, Evidence, {4, 4}).route == before.route, "pick leaked into evidence");
    // The ranking's own pick, or the walk's where it leaves the call (a lead within its margin).
    const auto still = query(d, Relative);
    check(still.route == ranked.route && still.evidence.source == ranked.evidence.source &&
              ranked.evidence.source != "shortlist",
          "pick leaked into relative");
    if (d.compute_capability() == 80 || g::relative_fit_status() != "active")
        fallback(d, {}, Relative);
    for (int lanes : {0, 1, 2, 3}) fallback(d, {4, lanes});
    for (int t : {2, 3, 5}) fallback(d, {t, 1});
    fallback(d, {.prefill = true});
    fallback(d, {.policy = LinearPolicy::A16Only});
    fallback(d, {.epilogue = g::Epilogue::AddResidual});
    fallback(d, {.n = 2048});
    fallback(d, {.k = 2048});
    fallback(d, {.parent = 8192});
    fallback(d, {.planes = {.qdata = 8}});
    {
        const ops::ScopedInvariantRoutes invariant;
        fallback(d);
    }
    ops::set_route_pins({.decode = DecodeRoute::A16});
    check(query(d, Shortlist).evidence.source == "route-pin", "shortlist overrode a pin");
    ops::set_route_pins({});
    g::set_group_sums_plane_enabled(true);
    fallback(d);
    g::set_group_sums_plane_enabled(false);
    for (int field = 0; field != 4; ++field) {
        DeviceClass other = d;
        if (field == 0) ++other.sms;
        if (field == 1) ++other.pci_device_id;
        if (field == 2) other.chip += "x";
        if (field == 3) other.facts = {};
        fallback(other);
    }
    // Neither the lookup nor the decision source rereads the file after it was installed.
    table.write(document(d, ""));
    hit(d, {4, 4}, pick);
    check(g::shortlist_source() == named_bytes_sha256(table.path, bytes), "source reread the path");
    table.load(document(d, R"(["q4k","a8","store",4096,4096,1,"ggml_mmq"])"));
    fallback(d);         // a real kernel, inadmissible at T1
    fallback(d, {4, 4}); // no stale T4 entry on a same-path reload
    table.load(bytes);
    hit(d, {4, 4}, pick);
    g::clear_shortlist();
    check(g::shortlist_source() == "none", "stale source after clear");
    fallback(d);
}

void launch_guard(const Table& table, const DeviceClass& d) {
    const g::Problem problem{QType::GGML_Q4_K, LinearPolicy::AllowA8, 2048, 4096,
                             g::Epilogue::Store};
    alignas(16) static const std::byte codes[16]{};
    const Weight weight{.qtype  = problem.qtype,
                        .qdata  = codes,
                        .n      = problem.n,
                        .k      = problem.k,
                        .layout = QuantLayout::GgmlBlocks};
    const g::CallLayout ordinary{.ldx            = problem.k,
                                 .tokens         = 4,
                                 .rows           = problem.n,
                                 .workspace_free = std::numeric_limits<std::size_t>::max()};
    const ScopedDeviceClass device(d);
    const ops::ScopedRoundLanes round(4);
    const auto ask = [&](RoutePolicy policy, const g::CallLayout& call) {
        const ops::ScopedRoutePolicy scoped(policy);
        return g::select_launch_answer(problem, weight, false, call);
    };
    const auto check_evidence = [&](const g::CallLayout& call) {
        const auto evidence = ask(Evidence, call);
        const auto guarded  = ask(Shortlist, call);
        check(guarded.evidence.policy == Shortlist && guarded.evidence.source != "shortlist" &&
                  guarded.route == evidence.route &&
                  guarded.evidence.source == evidence.evidence.source &&
                  guarded.evidence.kind == evidence.evidence.kind,
              "refused lab route did not fall through to Evidence");
    };

    table.load(document(d, R"(["q4k","a8","store",2048,4096,4,"ggml_vec"])"));
    check(ask(Shortlist, ordinary).evidence.source == "shortlist",
          "ample arena did not keep the measured vector route");
    // One launch does the work of a gate's and an up weight's calls.
    const auto paired = [&](RoutePolicy policy) {
        const ops::ScopedRoutePolicy scoped(policy);
        const g::PairHalf half{&weight, problem.policy, 0};
        const bool vector =
            g::gated_pair_launches(g::Family::GgmlVec, half, half, false, ordinary).has_value();
        check(ops::route_policy() == policy, "the pair's selection changed the active policy");
        return vector;
    };
    const bool walked = ask(Evidence, ordinary).route.family == g::Family::GgmlVec;
    check(paired(Shortlist), "the measured vector route did not take the gated pair");
    check(paired(Evidence) == walked && paired(Relative) >= walked &&
              paired(Legacy) == (ask(Legacy, ordinary).route.family == g::Family::GgmlVec),
          "a gated pair left the vector route both its halves have");
    auto actual = ordinary;
    actual.workspace_free.reset();
    check_evidence(actual);
    actual.workspace_free = 0;
    check_evidence(actual);

    table.load(document(d, R"(["q4k","a8","store",2048,4096,4,"rmma.m1.n1.w1x4"])"));
    check(ask(Shortlist, ordinary).evidence.source == "shortlist",
          "aligned activation did not keep the measured register MMA");
    check(paired(Shortlist) == walked, "a register MMA measured for one call parted a gated pair");
    // The local tuner caches one result per width for both pairs and standalone projections.
    const auto tuner_skip = [&](RoutePolicy policy) {
        const ops::ScopedRoutePolicy scoped(policy);
        const auto base = g::heuristic_route(problem, weight, 4, false);
        return g::answered_before_tuner(problem, weight, 4, false, base);
    };
    const bool skip = tuner_skip(Evidence);
    check(tuner_skip(Shortlist) == skip && tuner_skip(Relative) == skip,
          "an isolated override changed the shared dense tuner cache");

    actual             = ordinary;
    actual.x_aligned16 = false;
    actual.x_aligned8  = false;
    check_evidence(actual);
}

void lab_menu(const Table& table, const DeviceClass& d) {
    const g::Problem p{QType::GGML_Q4_K, LinearPolicy::AllowA8, 2048, 4096, g::Epilogue::Store};
    constexpr auto enough = std::numeric_limits<std::size_t>::max();
    const auto menu       = g::shortlist_candidates_query(d, p, 4, enough, 4, false, 0);
    const auto has        = [](const auto& routes, std::string_view name) {
        return std::ranges::any_of(routes, [&](g::Route r) { return g::route_name(r) == name; });
    };
    check(has(menu, "ggml_vec") && has(menu, "rmma.m1.n1.w1x4") && has(menu, "r8.w4r1"),
          "lab menu lost ordinary routes or the prequantized R8 path");
    table.load(document(d, R"(["q4k","a8","store",2048,4096,4,"r8.w4r1"])"));
    const auto describe = [&](RoutePolicy policy, std::optional<std::size_t> free) {
        const ops::ScopedRoutePolicy scoped(policy);
        const ops::ScopedRoundLanes round(4);
        const auto call = g::describe_call(d, p.qtype, p.policy, p.epilogue, p.n, p.k, 4, free);
        check(call && call->evidence, "expected a resolved R8 fixture");
        return *call;
    };
    const auto full = describe(Shortlist, enough);
    check(full.evidence->source == "shortlist" && full.resolved.r8_prequantized,
          "ample arena did not use measured R8 variant");
    for (auto free : {std::optional<std::size_t>{0}, std::optional<std::size_t>{}}) {
        const auto base   = describe(Evidence, free);
        const auto actual = describe(Shortlist, free);
        check(actual.evidence->policy == Shortlist && actual.evidence->source != "shortlist" &&
                  actual.evidence->source == base.evidence->source &&
                  actual.resolved.executed == base.resolved.executed &&
                  actual.resolved.r8_prequantized == base.resolved.r8_prequantized,
              "short arena let a measured R8 name stand for a different launch");
        const auto small = g::shortlist_candidates_query(d, p, 4, free, 4, false, 0);
        check(!has(small, "ggml_vec") && !has(small, "r8.w4r1") && has(small, "rmma.m1.n1.w1x4"),
              "short arena must not offer a different R8 variant with the same name");
    }
    for (int lanes : {0, 1, 2, 3}) {
        check(g::shortlist_candidates_query(d, p, 4, enough, lanes, false, 0).empty(),
              "lab menu offered single-sequence or partial-lane verify");
    }
    check(g::shortlist_candidates_query(d, p, 2, enough, 2, false, 0).empty() &&
              g::shortlist_candidates_query(d, p, 4, enough, 4, true, 0).empty() &&
              g::shortlist_candidates_query(d, p, 4, enough, 4, false, 4096).empty(),
          "lab menu offered unsupported width, prefill, or parent");

    const auto paired = g::parse_route("rmma.m1.n1.w1x8.c2");
    const bool native_pair =
        paired && g::route_admitted_query(d, *paired, p.qtype, p.policy, p.epilogue, p.n, p.k);
    check(has(menu, "rmma.m1.n1.w1x8.c2") == native_pair,
          "lab menu omitted a compiled cluster or offered one on the wrong build");
    if (native_pair) {
        {
            const ops::ScopedRoutePolicy relative(Relative);
            const auto ranks = g::relative_candidates_query(d, p, 4, enough, 4, false, 0);
            if (g::relative_fit_status() == "active") {
                check(std::ranges::any_of(
                          ranks, [&](const g::RelativeCandidate& r) { return r.route == *paired; }),
                      "compiled cluster missing from the scored candidates");
            } else {
                check(ranks.empty(), "an inactive fit ranked a compiled cluster");
                fallback(d, {.t = 4, .lanes = 4, .n = 2048}, Relative);
            }
        }
        check(
            has(g::shortlist_candidates_query(d, p, 1, enough, 1, false, 0), "rmma.m1.n1.w1x8.c8"),
            "lab menu omitted the compiled eight-CTA schedule");
        const auto relative =
            query(d, Relative, {4, 4, false, LinearPolicy::AllowA8, g::Epilogue::Store, 2048});
        table.load(document(d, R"(["q4k","a8","store",2048,4096,4,"rmma.m1.n1.w1x8.c2"])"));
        hit(d, {.t = 4, .lanes = 4, .n = 2048}, "rmma.m1.n1.w1x8.c2");
        fallback(d, {.t = 4, .lanes = 1, .n = 2048});
        check(query(d, Relative, {.t = 4, .lanes = 4, .n = 2048}).route == relative.route,
              "cluster pick changed the relative decision");
    }
}

} // namespace

int main() try {
    check(parse_route_policy("shortlist") == Shortlist &&
              std::string_view(route_policy_name(Shortlist)) == "shortlist",
          "policy name did not round trip");
    constexpr int cc = NINFERNO_BUILD_ARCH;
    const auto* row  = find_gpu_facts(cc == 80    ? 0x20B0
                                      : cc == 86  ? 0x2204
                                      : cc == 120 ? 0x2c02
                                                  : 0x2782);
    check(row != nullptr, "missing board fixture");
    const auto d = board_class({.pci_device_id = row->pci_device_id,
                                .major         = row->major,
                                .minor         = row->minor,
                                .sms           = row->sms});
    const ScopedDeviceClass device(d);
    const Table table;
    files(table, d);
    identity(table, d);
    if (cc == 80 || cc == 86 || cc == 89 || cc == 120) {
        selection(table, d);
        launch_guard(table, d);
        lab_menu(table, d);
    } else {
        std::cout << "Parser checks only: no shortlist ranker for this build\n";
    }
    g::clear_shortlist();
    return 0;
} catch (const std::exception& e) {

    std::cerr << "FAIL shortlist: " << e.what() << '\n';
    return 1;
}
