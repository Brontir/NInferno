#include "ops/generic/route_analyzer_tool.h"

#include "core/machine_facts.h"
#include "ops/generic/route_analyzer.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace ninferno::tools {

namespace ra = ops::route_analyzer;
using ops::detail::generic::Epilogue;

namespace {
// A cell's PCI id ("0x2B85"); 0 (no board: the cell prints "- -") where it is not one.
std::uint32_t pci_of(const std::string& text) {
    try {
        return static_cast<std::uint32_t>(std::stoul(text, nullptr, 16));
    } catch (const std::exception&) { return 0; }
}
} // namespace

int route_analyzer_main(int argc, char** argv) {
    std::string cells, timing;
    ra::Settings s;
    bool explain   = false;
    bool execution = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--execution") {
            execution = true;
        } else if (a == "--explain") {
            explain = true;
        } else if (a == "--round") {
            // A cell that names a route is priced as a round's time is (Settings::queue_law).
            s.queue_law = true;
        } else if (a == "--cells" && i + 1 < argc) {
            cells = argv[++i];
        } else if (a == "--lab-timing" && i + 1 < argc && timing.empty() && *argv[i + 1]) {
            timing = argv[++i];
        } else if (a == "--launch" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m != "graph" && m != "stream") {
                std::cerr << "route-analyzer: --launch graph or stream\n";
                return 2;
            }
            s.launch = m == "graph" ? ra::LaunchMode::Graph : ra::LaunchMode::Stream;
        } else {
            std::cerr
                << "usage: ninferno-serve route-analyzer [--cells FILE] [--launch graph|stream] "
                   "[--round] [--explain|--execution [--lab-timing FILE]]\n";
            return 2;
        }
    }
    std::ifstream file;
    if (!cells.empty()) {
        file.open(cells);
        if (!file) {
            std::cerr << "route-analyzer: cannot read " << cells << "\n";
            return 2;
        }
    }
    std::istream& in = cells.empty() ? std::cin : file;
    if (execution && explain) {
        std::cerr << "route-analyzer: choose --execution or --explain\n";
        return 2;
    }
    std::ifstream profile;
    if (!timing.empty()) {
        if (!execution) {
            std::cerr << "route-analyzer: --lab-timing requires --execution\n";
            return 2;
        }
        profile.open(timing);
        if (!profile) {
            std::cerr << "route-analyzer: cannot read lab timing file\n";
            return 2;
        }
    }
    if (execution) return execution_queries(in, s, timing.empty() ? nullptr : &profile);
    std::string line;
    char buf[64];
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string pci, fmt, ep;
        long n = 0, k = 0, T = 0;
        if (!(f >> pci >> fmt >> ep >> n >> k >> T)) {
            std::cerr << "route-analyzer: malformed cell: " << line << "\n";
            return 2;
        }
        const std::string head = pci + ' ' + fmt + ' ' + ep + ' ' + std::to_string(n) + ' ' +
                                 std::to_string(k) + ' ' + std::to_string(T);
        const auto q           = ra::format_of_name(fmt);
        const GpuFactsRow* row = find_gpu_facts(pci_of(pci));
        const auto card        = row ? ra::card_of(*row) : std::nullopt;
        const Epilogue e       = ep == "swiglu" ? Epilogue::SwiGlu
                                 : ep == "add"  ? Epilogue::AddResidual
                                                : Epilogue::Store;
        // One side of Qwen4's hyper-connection mix, which is no route (route_analyzer.h mix_ns).
        if (q && card && (ep == "mix.down" || ep == "mix.up")) {
            const auto ns =
                ra::mix_ns(*card, ep == "mix.up" ? ra::MixSide::Up : ra::MixSide::Down, *q,
                           static_cast<std::int32_t>(n), static_cast<std::int32_t>(k),
                           static_cast<std::int32_t>(T), s);
            std::snprintf(buf, sizeof buf, "%.17g", ns.value_or(0));
            std::cout << head << " mix " << (ns ? buf : "-") << '\n';
            continue;
        }
        if (!q || !card || (ep != "store" && ep != "add" && ep != "swiglu")) {
            std::cout << head << " - -\n";
            continue;
        }
        const ra::Call call{*q, e, static_cast<std::int32_t>(n), static_cast<std::int32_t>(k),
                            static_cast<std::int32_t>(T)};
        // A route named after the cell is priced alone, the ring's too, which no ranking lists.
        std::vector<ra::Priced> ranked;
        if (std::string route; f >> route) {
            if (const auto ns = ra::price_ns(*card, call, route, s)) ranked.push_back({route, *ns});
        } else {
            ranked = ra::rank(*card, call, s);
        }
        if (ranked.empty()) std::cout << head << " - -\n";
        for (const ra::Priced& p : ranked) {
            std::snprintf(buf, sizeof buf, "%.17g", p.ns);
            std::cout << head << ' ' << p.route << ' ' << buf << '\n';
            if (explain) {
                // --explain: the price's parts under its line (route_analyzer.h explain_ns).
                std::vector<ra::Term> terms;
                (void)ra::explain_ns(*card, call, p.route, terms, s);
                for (const ra::Term& t : terms) {
                    std::snprintf(buf, sizeof buf, "%.6g", t.ns);
                    std::cout << "    " << t.name << ' ' << buf << '\n';
                }
            }
        }
    }
    return 0;
}

} // namespace ninferno::tools
