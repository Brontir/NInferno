#include "ops/generic/shortlist.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/sha256.h"
#include "core/weight_view.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/relative_selector.h"
#include "ops/route_pins.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace ninferno::ops::detail::generic {
namespace {

using Json = nlohmann::json;
using Key  = std::tuple<QType, LinearPolicy, Epilogue, int, int, int>;

struct Picks {
    int cc, sms;
    std::uint32_t pci;
    std::string chip;
    std::string source;
    // ninferno-shortlist/2: the dense kernel build that timed the picks and, optionally, the
    // source identity of the model they were prepared for. Both empty in a /1 table.
    std::string kernels;
    std::string model;
    std::map<Key, Route> entries;

    [[nodiscard]] bool matches(const DeviceClass& device) const {
        return cc == device.compute_capability() && sms == device.sms &&
               pci == device.pci_device_id && chip == device.chip;
    }
};

std::atomic<std::shared_ptr<const Picks>> current;
thread_local ShortlistCoverage* coverage = nullptr;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

std::string board_name(int cc, int sms, std::uint32_t pci, const std::string& chip) {
    return chip + " (SM " + std::to_string(cc) + ", " + std::to_string(sms) + " SMs, PCI product " +
           std::to_string(pci) + ")";
}

void require_matching_device(const Picks& picks, const DeviceClass& device) {
    if (picks.matches(device)) return;
    throw std::invalid_argument(
        "table is for " + board_name(picks.cc, picks.sms, picks.pci, picks.chip) +
        ". Bound CUDA device " + std::to_string(device.device) + " is " +
        board_name(device.compute_capability(), device.sms, device.pci_device_id, device.chip));
}

void require_matching_build(const Picks& picks) {
    if (picks.kernels.empty()) return;
    const auto built = relative_kernel_digest();
    if (picks.kernels == built) return;
    throw std::invalid_argument(
        "table was timed with dense kernels " + picks.kernels + ". This build has " +
        (built.empty() ? std::string("no dense kernel identity") : std::string(built)) +
        ". Prepare the table again with this binary");
}

std::string sha256_field(const Json& identity, const char* name) {
    const auto& value = identity.at(name);
    require(value.is_string(), "expected a SHA-256 identity");
    auto text = value.get<std::string>();
    require(
        text.size() == 64 &&
            std::all_of(text.begin(), text.end(),
                        [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }),
        "expected a SHA-256 identity");
    return text;
}

int positive(const Json& value, unsigned limit) {
    require(value.is_number_unsigned(), "expected an unsigned integer");
    const auto n = value.get<std::uint64_t>();
    require(n > 0 && n <= limit, "integer outside the accepted range");
    return static_cast<int>(n);
}

Picks parse(const Json& doc) {
    // Arrays give each field exactly one position, including in hand-edited files.
    require(doc.is_array() && !doc.empty(), "expected ninferno-shortlist/1 or /2");
    const bool bound = doc[0] == "ninferno-shortlist/2";
    require(bound ? doc.size() == 4 : (doc.size() == 3 && doc[0] == "ninferno-shortlist/1"),
            "expected ninferno-shortlist/1 or /2");
    const auto& board = doc[1];
    require(board.is_array() && board.size() == 4, "expected [CC, SMs, PCI product, chip]");
    Picks out{};
    if (bound) {
        const auto& identity = doc[3];
        const bool model     = identity.is_object() && identity.contains("model");
        require(identity.is_object() && identity.contains("kernels") &&
                    identity.size() == (model ? 2U : 1U),
                "expected {kernels[, model]}");
        out.kernels = sha256_field(identity, "kernels");
        if (model) out.model = sha256_field(identity, "model");
    }
    out.cc   = positive(board[0], 999);
    out.sms  = positive(board[1], 4096);
    out.pci  = static_cast<std::uint32_t>(positive(board[2], 65535));
    out.chip = board[3].get<std::string>();
    require(!out.chip.empty() && out.chip.size() <= 32, "invalid chip");
    require(doc[2].is_array() && doc[2].size() <= 65536, "invalid pick list");
    for (const auto& row : doc[2]) {
        require(row.is_array() && row.size() == 7, "invalid pick");
        const auto format = find_route(row[0].get<std::string>());
        require(format.has_value(), "unknown weight format");
        require(row[1] == "a8" || row[1] == "a16", "invalid activation policy");
        const auto policy = row[1] == "a8" ? LinearPolicy::AllowA8 : LinearPolicy::A16Only;
        require(row[2] == "add" || row[2] == "store" || row[2] == "swiglu", "invalid epilogue");
        const auto epilogue = row[2] == "add"     ? Epilogue::AddResidual
                              : row[2] == "store" ? Epilogue::Store
                                                  : Epilogue::SwiGlu;
        const int n         = positive(row[3], 1U << 24);
        const int k         = positive(row[4], 1U << 24);
        const int t         = positive(row[5], 4);
        require(t == 1 || t == 4, "expected T=1 or T=4");
        const auto route = parse_route(row[6].get<std::string>());
        require(route && route_name(*route) == row[6].get<std::string>(), "unknown kernel name");
        require(out.entries.emplace(Key{*format, policy, epilogue, n, k, t}, *route).second,
                "duplicate pick");
    }
    return out;
}

bool shortlist_call_admits(const Ask& ask, const Problem& p, const Weight& w,
                           const DeviceClass& d) {
    constexpr int max_dim = 1 << 24;
    if (ask.policy != RoutePolicy::Shortlist || ask.profile != Profile::Speed ||
        !((ask.tokens == 1 && (ask.lanes == 0 || ask.lanes == 1)) ||
          (ask.tokens == 4 && ask.lanes == 4)) ||
        (p.policy != LinearPolicy::AllowA8 && p.policy != LinearPolicy::A16Only) ||
        (p.epilogue != Epilogue::Store && p.epilogue != Epilogue::AddResidual &&
         p.epilogue != Epilogue::SwiGlu) ||
        p.n < 1 || p.n > max_dim || p.k < 1 || p.k > max_dim || w.qtype != p.qtype || w.k != p.k ||
        w.n != call_weight_rows(p) || w.k_order != nullptr || !supports(w) ||
        w.layout != default_weight_layout(p.qtype) || group_sums_plane_enabled() ||
        route_pins().decode != DecodeRoute::Auto || route_probe_state.quantized_act >= 0 ||
        route_probe_state.tokens_as != 0)
        return false;
    for (const void* plane : {w.qdata, w.qhigh, w.scales}) {
        if (reinterpret_cast<std::uintptr_t>(plane) % 16 != 0) return false;
    }
    const auto cc = d.compute_capability();
    return cc == NINFERNO_BUILD_ARCH && (cc == 80 || cc == 86 || cc == 89 || cc == 120) &&
           d.features.mma_bf16_native && !d.features.mma_slow && d.sms >= 1 &&
           d.facts.has_roofline() &&
           !(ask.lanes > 1 && mmq_verify_rule(w, p.policy, p.n, ask.tokens, ask.lanes));
}

bool shortlist_launch_admits(Route r, const Problem& p, const Weight& w, int tokens,
                             std::size_t capacity, std::optional<std::size_t> workspace_free) {
    // Limit this contract to the lab's ordinary T1/T4 projection families.
    if (r.family != Family::RegisterMma && r.family != Family::R8Mma && r.family != Family::GgmlVec)
        return false;
    if (!route_admits(r, w, p.policy) || !candidate_speed_width(r.family, p, w, tokens))
        return false;

    const CallLayout call{.ldx            = p.k,
                          .tokens         = tokens,
                          .rows           = p.n,
                          .epilogue       = p.epilogue,
                          .workspace_free = workspace_free};
    const auto ran = resolve_route(r, w, call);
    return ran.executed == r && ran.reason == Demotion::None &&
           ran.r8_prequantized == r8_prequantized_takes(r, p.qtype, p.k, tokens, capacity) &&
           executed_workspace_bytes(r, ran.r8_prequantized, p.qtype, p.k, p.n, p.epilogue,
                                    tokens) <= workspace_free.value_or(0);
}

} // namespace

ShortlistCoverage::ShortlistCoverage() : previous_(coverage) {
    if (const auto picks = current.load()) total_ = picks->entries.size();
    coverage = this;
}

ShortlistCoverage::~ShortlistCoverage() { coverage = previous_; }

void ShortlistCoverage::record(const Problem& p, int tokens, const RouteAnswer& answer,
                               Route executed) {
    if (coverage && answer.evidence.source == "shortlist" && executed == answer.route) {
        coverage->applied_.emplace(p.qtype, p.policy, p.epilogue, p.n, p.k, tokens);
    }
}

void load_shortlist(const std::filesystem::path& dir, const DeviceClass* device) {
    const auto path = dir / "tuner" / "shortlist.json";
    try {
        require(!dir.empty(), "supply --route-dir with a prepared shortlist");
        require(std::filesystem::is_regular_file(path), "expected a regular shortlist file");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto size = in.tellg();
        require(in && size > 0 && size <= 8 * 1024 * 1024, "missing, empty or oversized file");
        std::string bytes(static_cast<std::size_t>(size), '\0');
        in.seekg(0);
        require(static_cast<bool>(in.read(bytes.data(), static_cast<std::streamsize>(size))),
                "short read");
        auto table = std::make_shared<Picks>(parse(Json::parse(bytes)));
        if (device) require_matching_device(*table, *device);
        require_matching_build(*table);
        table->source = named_bytes_sha256(path, bytes);
        current.store(std::move(table));
    } catch (const std::exception& e) {
        throw std::invalid_argument("--route-policy shortlist (" + utf8_path(path) +
                                    "): " + e.what());
    }
}

void validate_shortlist_device(const DeviceClass& device) {
    const auto picks = current.load();
    try {
        require(picks != nullptr, "no shortlist is loaded");
        require_matching_device(*picks, device);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string("--route-policy shortlist: ") + error.what());
    }
}

void clear_shortlist() noexcept { current.store(nullptr); }

std::string shortlist_model() {
    const auto picks = current.load();
    return picks ? picks->model : std::string();
}

std::string shortlist_binding() {
    const auto picks = current.load();
    if (!picks) return "none";
    if (picks->kernels.empty()) return "the board alone (v1, no kernel build or model identity)";
    return picks->model.empty() ? "the board and the kernel build"
                                : "the board, the kernel build and the model";
}

std::string shortlist_source() {
    const auto picks = current.load();
    return picks ? picks->source : "none";
}

std::vector<Route> shortlist_candidates(const Ask& ask, const Problem& p, const Weight& w,
                                        const DeviceClass& d,
                                        std::optional<std::size_t> workspace_free) {
    if (!shortlist_call_admits(ask, p, w, d)) return {};
    const auto capacity = workspace_capacity_bytes(p, &w, ask.tokens, ask.tokens);
    const auto free =
        workspace_free ? std::optional{std::min(*workspace_free, capacity)} : std::nullopt;
    std::vector<Route> routes;
    const auto consider = [&](Family family, int schedules) {
        for (int i = 0; i < schedules; ++i) {
            const Route r{family, static_cast<std::uint8_t>(i)};
            if (shortlist_launch_admits(r, p, w, ask.tokens, capacity, free)) routes.push_back(r);
        }
    };
    consider(Family::RegisterMma, rmma_schedule_count());
    consider(Family::R8Mma, r8_schedule_count());
    consider(Family::GgmlVec, ggml_vec_schedule_count());
    return routes;
}

std::optional<Route> shortlist_route(const Ask& ask, const Problem& p, const Weight& w) {
    const auto picks = current.load();
    if (!picks) return std::nullopt;
    const auto it = picks->entries.find({p.qtype, p.policy, p.epilogue, p.n, p.k, ask.tokens});
    if (it == picks->entries.end()) return std::nullopt;
    const DeviceClass* d;
    try {
        d = &device_class();
    } catch (const std::exception&) { return std::nullopt; }
    if (!picks->matches(*d) || !shortlist_call_admits(ask, p, w, *d)) return std::nullopt;
    const auto capacity = workspace_capacity_bytes(p, &w, ask.tokens, ask.tokens);
    if (!shortlist_launch_admits(it->second, p, w, ask.tokens, capacity, capacity))
        return std::nullopt;
    // run_resolved also checks the actual call's alignment, stride, segments and free arena.
    return it->second;
}

} // namespace ninferno::ops::detail::generic
