// The Engine refuses a --route-dir or --route-table that cannot be read before it touches the
// device: Engine::Impl admits its options (runtime::admit_engine_options) before the
// process-options lease and the device, and admission checks them (ops/route_options.h).
// Read as no table, they would run the heuristic routes. CPU-only.

#include "core/device_class.h"
#include "runtime/engine/model_instance.h"
#include "support/temp_dir.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

void write_file(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

// Whether admitting `options` is refused with a message that holds `expected`.
bool refused(const ninferno::EngineOptions& options, const std::string& expected) {
    try {
        (void)ninferno::runtime::admit_engine_options(options);
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find(expected) != std::string::npos) { return true; }
        std::cerr << "  refused with: " << error.what() << '\n';
    }
    return false;
}

} // namespace

int main() {
    const TempDir scratch("ninferno_engine_route_options_test");
    const auto& root = scratch.path();
    write_file(root / "routes" / "gb202.json",
               R"({"schema":"ninferno-route-table/1","gpu":{"class":"gb202"},"entries":[]})");
    write_file(root / "bad.json", R"({"schema":"other"})");

    ninferno::EngineOptions options;
    options.max_concurrency = 1;
    {
        auto o                 = options;
        o.maintainer.route_dir = root / "none";
        check(refused(o, "--route-dir"), "a missing --route-dir was accepted");
        o.maintainer.route_dir = root / "bad.json";
        check(refused(o, "not a directory"), "a file as --route-dir was accepted");
    }
    {
        auto o                   = options;
        o.maintainer.route_table = root / "none.json";
        check(refused(o, "--route-table"), "a missing --route-table was accepted");
        o.maintainer.route_table = root / "bad.json";
        check(refused(o, "is not ninferno-route-table/1"),
              "a malformed --route-table was accepted");
    }
    {
        auto o                   = options;
        o.maintainer.route_dir   = root / "routes";
        o.maintainer.route_table = root / "routes" / "gb202.json";
        try {
            const auto normalized = ninferno::runtime::admit_engine_options(o);
            check(normalized.maintainer.route_dir == o.maintainer.route_dir &&
                      normalized.maintainer.route_table == o.maintainer.route_table,
                  "readable route options did not pass through");
        } catch (const std::exception& error) {
            check(false, std::string("readable route options were refused: ") + error.what());
        }
    }
    {
        // One kernel a problem at every width: neither the duels of a start nor the rounds timed
        // before them may give an exact engine another, or a file of theirs a fast one left.
        using ninferno::RoundTiles;
        using ninferno::runtime::round_tiles_of;
        using ninferno::runtime::takes_route_duels;
        auto o = options;
        check(takes_route_duels(o), "a fast engine held no duels");
        o.maintainer.start_timing = ninferno::TuneMode::Retune;
        check(takes_route_duels(o), "--start-timing retune held no duels");
        o.maintainer.start_timing = ninferno::TuneMode::Off;
        check(!takes_route_duels(o), "--start-timing off held duels");
        o             = options;
        o.activations = ninferno::ActivationMode::Exact;
        check(!takes_route_duels(o), "an exact engine took a duel's winners");

        // The rounds give the companion's tile where a companion runs beside them (an RTX 4090's
        // class, and not an RTX 3090's). A start that times nothing times no round either: one key
        // for the same kernels on every board of a class.
        const auto board_of = [](int major, int minor, int pci, int sms) {
            ninferno::BoardClassSpec spec;
            spec.major         = major;
            spec.minor         = minor;
            spec.pci_device_id = pci;
            spec.sms           = sms;
            return ninferno::board_class(spec);
        };
        const auto ada = board_of(8, 9, 0x2684, 128), ampere = board_of(8, 6, 0x2204, 82);
        o = options;
        check(round_tiles_of(o, ada) == RoundTiles::Auto &&
                  round_tiles_of(o, ampere) == RoundTiles::Off,
              "the rounds time the tile where a companion runs, and nowhere else");
        o.maintainer.start_timing = ninferno::TuneMode::Retune;
        check(round_tiles_of(o, ada) == RoundTiles::Auto, "--start-timing retune timed no round");
        o.maintainer.start_timing = ninferno::TuneMode::Off;
        check(round_tiles_of(o, ada) == RoundTiles::Off,
              "--start-timing off left the rounds their timing");
        // The maintainer's pin times nothing, and stays.
        o.maintainer.round_tiles = RoundTiles::On;
        check(round_tiles_of(o, ada) == RoundTiles::On &&
                  round_tiles_of(o, ampere) == RoundTiles::Off,
              "--round-tiles on did not reach the rounds beside a companion alone");
        o.maintainer.start_timing = ninferno::TuneMode::On;
        o.maintainer.round_tiles  = RoundTiles::Off;
        check(round_tiles_of(o, ada) == RoundTiles::Off,
              "--round-tiles off left the rounds a tile");
        o.maintainer.round_tiles = RoundTiles::On;
        o.maintainer.weight_walk = ninferno::WeightWalkMode::Off;
        check(round_tiles_of(o, ada) == RoundTiles::Off, "no companion, and still a tile");
        o             = options;
        o.activations = ninferno::ActivationMode::Exact;
        check(round_tiles_of(o, ada) == RoundTiles::Off, "an exact engine took the rounds' tile");
    }
    std::cout << (failures ? "FAIL" : "OK") << " engine_route_options\n";
    return failures ? 1 : 0;
}
