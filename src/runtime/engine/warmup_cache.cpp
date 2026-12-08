#include "runtime/engine/warmup_cache.h"

#include "core/ascii.h"
#include "core/sha256.h"
#include "core/sys.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <random>
#include <system_error>

namespace ninferno::runtime {
namespace {

// /5: the cold loop's bytes apart from a warm one's (#1484); /4 records were written by warm
// loops too and are misses.
constexpr std::string_view kSchema = "ninferno-warm-up/5";

std::filesystem::path record_path(std::string_view key_text) {
    const auto dir = warm_up_cache_dir();
    if (dir.empty()) { return {}; }
    return dir / (sha256_hex(key_text) + ".json");
}

} // namespace

bool warm_up_cache_enabled() {
    const auto value = ascii_lower(sys::env("NINFERNO_WARMUP_CACHE"));
    return value != "0" && value != "off" && value != "no" && value != "false";
}

std::filesystem::path warm_up_cache_dir() {
    const auto root = sys::cache_dir();
    return root.empty() ? root : root / "warm-up";
}

std::optional<WarmUpRecord> read_warm_up_record(std::string_view key_text) {
    if (!warm_up_cache_enabled()) { return std::nullopt; }
    const auto path = record_path(key_text);
    if (path.empty()) { return std::nullopt; }
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) { return std::nullopt; }
        const auto json = nlohmann::json::parse(in);
        if (json.value("schema", std::string()) != kSchema) { return std::nullopt; }
        // The key text itself, so that a hash collision or a hand-edited file is a miss.
        if (json.value("key", std::string()) != key_text) { return std::nullopt; }
        WarmUpRecord record;
        record.stack_limit_bytes  = json.at("stack_limit_bytes").get<std::size_t>();
        record.loop_bytes         = json.at("loop_bytes").get<std::size_t>();
        record.confirmed          = json.value("confirmed", false);
        record.stack_limit_source = json.value("stack_limit_source", std::string());
        record.warm_loop_bytes    = json.value("warm_loop_bytes", std::size_t{0});
        return record;
    } catch (const std::exception&) { return std::nullopt; }
}

bool warm_up_records_agree(const WarmUpRecord& a, const WarmUpRecord& b) {
    const auto close = [](std::size_t x, std::size_t y) {
        const std::size_t gap = x > y ? x - y : y - x;
        return gap <= std::max<std::size_t>(std::size_t{32} << 20, std::max(x, y) / 50);
    };
    return a.stack_limit_bytes == b.stack_limit_bytes && close(a.loop_bytes, b.loop_bytes);
}

WarmUpRecord merge_warm_up_loop(const std::optional<WarmUpRecord>& kept, std::size_t loop_bytes,
                                std::size_t stack_limit_bytes, std::string source, bool cold) {
    WarmUpRecord out = kept.value_or(WarmUpRecord{});
    if (!cold) {
        out.warm_loop_bytes = loop_bytes;
        return out;
    }
    // A cold loop keeps at least what a warm one did (the warm process had loaded some of its code
    // already): one below is a measurement another process moved, never kept.
    if (out.warm_loop_bytes != 0 && loop_bytes < out.warm_loop_bytes) { return out; }
    const WarmUpRecord measured{.stack_limit_bytes  = stack_limit_bytes,
                                .loop_bytes         = loop_bytes,
                                .stack_limit_source = std::move(source)};
    const bool agrees     = kept && kept->loop_bytes != 0 && warm_up_records_agree(*kept, measured);
    out.stack_limit_bytes = measured.stack_limit_bytes;
    out.stack_limit_source = measured.stack_limit_source;
    out.loop_bytes         = agrees ? std::max(kept->loop_bytes, loop_bytes) : loop_bytes;
    out.confirmed          = agrees;
    return out;
}

std::optional<std::size_t> warm_up_kept_reserve(const std::optional<WarmUpRecord>& kept,
                                                std::size_t allowance, bool cold) {
    if (!cold || !kept || !kept->confirmed || kept->loop_bytes == 0) { return std::nullopt; }
    return std::max(allowance, kept->loop_bytes);
}

void write_warm_up_record(std::string_view key_text, const WarmUpRecord& record) {
    if (!warm_up_cache_enabled()) { return; }
    const auto path = record_path(key_text);
    if (path.empty()) { return; }
    try {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        const nlohmann::json json = {{"schema", kSchema},
                                     {"key", std::string(key_text)},
                                     {"stack_limit_bytes", record.stack_limit_bytes},
                                     {"loop_bytes", record.loop_bytes},
                                     {"confirmed", record.confirmed},
                                     {"stack_limit_source", record.stack_limit_source},
                                     {"warm_loop_bytes", record.warm_loop_bytes}};
        // Written beside under a name of its own, then renamed: a concurrent start reads the old
        // record or the new one, and two writers never share the partial file.
        auto partial = path;
        partial += "." + std::to_string(std::random_device{}()) + ".partial";
        {
            std::ofstream out(partial, std::ios::binary | std::ios::trunc);
            if (!out) { return; }
            out << json.dump(1) << '\n';
            if (!out) { return; }
        }
        std::filesystem::rename(partial, path, error);
        if (error) {
            // Where the rename cannot replace the record (Windows, while another process has it
            // open), the old one goes first: a start reading in between misses and runs the loop.
            error.clear();
            std::filesystem::remove(path, error);
            if (!error) { std::filesystem::rename(partial, path, error); }
        }
        if (error) { std::filesystem::remove(partial, error); }
    } catch (const std::exception&) {}
}

} // namespace ninferno::runtime
