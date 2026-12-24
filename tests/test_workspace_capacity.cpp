// The workspace a token interval reserves (generic::workspace_capacity_bytes) is kept once it is
// known, for a plan asks for the same few shapes at every layer, kind of round and rung. All that
// an answer is read from has to be told apart: the board, the thread's route profile and probe, the
// process's pins, the weight's column order and where its planes lie. Each is changed here between
// two questions of one shape, and every answer, a kept one too, is the one laid out anew
// (laid_out_capacity_bytes). What moves no answer today, a route policy or a round's sequences, is
// asked the same way. No GPU.
#include "core/device_class.h"
#include "core/device_class_asks.h"
#include "core/weight_view.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_query.h"
#include "ops/generic/selector_facts.h"
#include "ops/route_pins.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::ops::detail;
using namespace ninferno::ops::detail::generic;
using ops::LinearPolicy;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    if (++failures <= 20) std::cerr << "FAIL: " << what << '\n';
}

// A weight that is only described: nothing reads its planes.
Weight weight_at(const Problem& p, std::uintptr_t qdata, bool ordered = false) {
    const auto at = [](std::uintptr_t address) { return reinterpret_cast<const void*>(address); };
    Weight w;
    w.qtype  = p.qtype;
    w.layout = ordered ? QuantLayout::RowGroupZpOrdered : default_weight_layout(p.qtype);
    w.n = w.shape[0] = w.padded_shape[0] = static_cast<std::int32_t>(call_weight_rows(p));
    w.k = w.shape[1] = w.padded_shape[1] = p.k;
    w.qdata                              = at(qdata);
    w.qhigh                              = at(std::uintptr_t{2} << 32);
    w.scales                             = at(std::uintptr_t{3} << 32);
    if (ordered) w.k_order = at(std::uintptr_t{4} << 32);
    return w;
}

struct Question {
    Problem problem;
    const Weight* weight;
    std::int32_t from, to;
};

using Answers = std::vector<std::size_t>;

Answers ask(const std::vector<Question>& questions, const std::string& under) {
    Answers answers;
    for (const Question& q : questions) {
        const auto kept = workspace_capacity_bytes(q.problem, q.weight, q.from, q.to);
        const auto anew = laid_out_capacity_bytes(q.problem, q.weight, q.from, q.to);
        check(kept == anew, under + ": " + std::string(format_facts(q.problem.qtype).name) + ' ' +
                                std::to_string(q.problem.n) + " x " + std::to_string(q.problem.k) +
                                (q.weight != nullptr ? " bound" : "") + ", tokens " +
                                std::to_string(q.from) + " to " + std::to_string(q.to) + ": " +
                                std::to_string(kept) + " bytes kept, " + std::to_string(anew) +
                                " laid out");
        answers.push_back(kept);
    }
    return answers;
}

// One change of what an answer is read from: `with` asks under it.
struct Change {
    const char* what;
    std::function<Answers(const std::function<Answers()>& asked)> with;
    bool moves; // some answer of some board
};

std::vector<Change> changes() {
    const auto pinned = [](ops::RoutePins pins) {
        return [pins](const std::function<Answers()>& asked) {
            ops::set_route_pins(pins);
            auto answers = asked();
            ops::set_route_pins({});
            return answers;
        };
    };
    return {
        {"the exact profile",
         [](const auto& asked) {
             const ops::ScopedInvariantRoutes scoped;
             return asked();
         },
         true},
        {"a prefill's profile",
         [](const auto& asked) {
             const ops::ScopedPrefillRoutes scoped(true);
             return asked();
         },
         true},
        {"a probe of the 16-bit routes",
         [](const auto& asked) {
             const RouteProbe scoped(0, 0);
             return asked();
         },
         true},
        {"a probe of the quantized routes",
         [](const auto& asked) {
             const RouteProbe scoped(0, 1);
             return asked();
         },
         true},
        {"a probe of a width",
         [](const auto& asked) {
             const RouteProbe scoped(64);
             return asked();
         },
         false},
        {"--prefill-route a16", pinned({.prefill = PrefillRoute::A16}), true},
        {"--decode-route r8", pinned({.decode = DecodeRoute::R8}), false},
        {"--moe-path generic", pinned({.moe = MoePath::Generic}), false},
        {"--route-policy evidence",
         [](const auto& asked) {
             const ops::ScopedRoutePolicy scoped(ops::route_policy() == RoutePolicy::Evidence
                                                     ? RoutePolicy::Relative
                                                     : RoutePolicy::Evidence);
             return asked();
         },
         false},
        {"a round of four sequences",
         [](const auto& asked) {
             const ops::ScopedRoundLanes scoped(4);
             return asked();
         },
         false},
    };
}

} // namespace

int main() {
    // Shapes with a route of every quantized kind, a policy each, as a plan asks for them (by
    // format) and as a start does (by its weights).
    const std::vector<Problem> problems{
        {QType::GGML_Q4_K, LinearPolicy::AllowA8, 10240, 2560, Epilogue::SwiGlu},
        {QType::GGML_IQ3_XXS, LinearPolicy::AllowA8, 2560, 10240, Epilogue::Store},
        // The first with its policy changed, and with its epilogue; that one with other rows, and
        // with other rows and inputs.
        {QType::GGML_Q4_K, LinearPolicy::A16Only, 10240, 2560, Epilogue::SwiGlu},
        {QType::GGML_Q4_K, LinearPolicy::AllowA8, 10240, 2560, Epilogue::Store},
        {QType::GGML_Q4_K, LinearPolicy::AllowA8, 2560, 2560, Epilogue::Store},
        {QType::GGML_Q4_K, LinearPolicy::AllowA8, 2560, 10240, Epilogue::Store},
        {QType::Q4_G64_FP16, LinearPolicy::AllowA8, 5120, 2048, Epilogue::Store},
        {QType::NVFP4, LinearPolicy::AllowA4, 5120, 2048, Epilogue::Store},
        {QType::FP8_E4M3FN_B128_F32, LinearPolicy::AllowA8, 5120, 2048, Epilogue::Store},
        {QType::U4_G128_ZP_FP16, LinearPolicy::AllowA8, 5120, 2048, Epilogue::Store},
    };
    std::deque<Weight> weights; // the questions point at them
    std::vector<Question> questions;
    std::vector<std::pair<std::size_t, std::size_t>> moved_weights; // questions of one shape
    for (const Problem& p : problems) {
        for (const auto& [from, to] : {std::pair{1, 8}, std::pair{2, 16}, std::pair{9, 16},
                                       std::pair{2, 48}, std::pair{1, 512}, std::pair{17, 4096}}) {
            const std::size_t first = questions.size();
            questions.push_back({p, nullptr, from, to});
            if (!format_facts(p.qtype).codec) continue; // its weights are never asked for
            for (const std::uintptr_t past : {0, 8}) {
                weights.push_back(weight_at(p, (std::uintptr_t{1} << 32) + past));
                questions.push_back({p, &weights.back(), from, to});
            }
            moved_weights.emplace_back(first + 1, first + 2);
            if (p.qtype == QType::U4_G128_ZP_FP16) {
                weights.push_back(weight_at(p, std::uintptr_t{1} << 32, true));
                questions.push_back({p, &weights.back(), from, to});
                moved_weights.emplace_back(first + 1, first + 3);
            }
        }
    }

    std::set<std::string> moved;
    std::set<Answers> by_board;
    for (int again = 0; again < 2; ++again) {
        for (const FactsBoard& b : kFactsBoards) {
            const ScopedDeviceClass board(board_device_class(b));
            const auto plain = ask(questions, b.name);
            by_board.insert(plain);
            for (const auto& [a, c] : moved_weights) {
                if (plain[a] != plain[c]) moved.insert("a weight's planes and order");
            }
            for (const Change& change : changes()) {
                const auto under = std::string(b.name) + " under " + change.what;
                if (change.with([&] { return ask(questions, under); }) != plain)
                    moved.insert(change.what);
                check(ask(questions, under + ", and after it") == plain,
                      under + " leaves nothing behind");
            }
        }
    }
    // A change that moves an answer shows whether the kept answers tell it apart.
    for (const Change& change : changes())
        check(!change.moves || moved.contains(change.what),
              std::string(change.what) + " moves an answer of some board");
    check(moved.contains("a weight's planes and order"), "and so do a weight's planes and order");
    check(by_board.size() > 2, "and boards");

    // A kept answer goes through no width.
    const ScopedDeviceClass board(board_device_class(kFactsBoards[0]));
    const auto asks = device_class_asks();
    for (const Question& q : questions)
        (void)workspace_capacity_bytes(q.problem, q.weight, q.from, q.to);
    check(device_class_asks() - asks <= 4 * questions.size(),
          std::to_string(device_class_asks() - asks) + " looks at the board for " +
              std::to_string(questions.size()) + " kept answers");

    if (failures == 0)
        std::cout << "workspace capacity: ok, " << questions.size() << " questions\n";
    return failures == 0 ? 0 : 1;
}
