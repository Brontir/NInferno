#include "core/host_memory.h"

#include "core/parse.h"
#include "core/sys.h"
#include "core/units.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <sys/stat.h>
#    include <sys/utsname.h>
#    include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace ninferno {
namespace {

constexpr std::uint64_t kMinimumHeadroom = 4 * kGiB;

// The value of a "Key:   123 kB" line, in bytes.
std::optional<std::uint64_t> meminfo_value(std::string_view text, std::string_view key) {
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        std::string_view line = text.substr(at, end - at);
        at                    = end + 1;
        if (!line.starts_with(key) || line.size() <= key.size() || line[key.size()] != ':') {
            continue;
        }
        line.remove_prefix(key.size() + 1);
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1);
        }
        std::uint64_t value = 0;
        const auto [rest, error] = std::from_chars(line.data(), line.data() + line.size(), value);
        if (error != std::errc{}) { return std::nullopt; }
        std::string_view unit(rest, line.data() + line.size() - rest);
        while (!unit.empty() && (unit.front() == ' ' || unit.front() == '\t')) {
            unit.remove_prefix(1);
        }
        while (!unit.empty() && (unit.back() == ' ' || unit.back() == '\r')) { unit.remove_suffix(1); }
        if (unit == "kB") {
            if (value > std::numeric_limits<std::uint64_t>::max() / 1024) { return std::nullopt; }
            return value * 1024;
        }
        return unit.empty() ? std::optional<std::uint64_t>(value) : std::nullopt;
    }
    return std::nullopt;
}

} // namespace

std::optional<HostMemory> parse_meminfo(std::string_view text) {
    const auto total     = meminfo_value(text, "MemTotal");
    const auto available = meminfo_value(text, "MemAvailable");
    if (!total || !available) { return std::nullopt; }
    return HostMemory{.total_bytes             = *total,
                      .available_bytes         = *available,
                      .meminfo_total_bytes     = *total,
                      .meminfo_available_bytes = *available,
                      .meminfo_free_bytes      = meminfo_value(text, "MemFree").value_or(0),
                      .meminfo_cached_bytes    = meminfo_value(text, "Cached").value_or(0)};
}

namespace {

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
        text.remove_suffix(1);
    }

    return text;
}

std::optional<std::uint64_t> leading_number(std::string_view text) {
    text                     = trim(text);
    std::uint64_t value      = 0;
    const auto [rest, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} ? std::optional<std::uint64_t>(value) : std::nullopt;
}

} // namespace

std::optional<std::vector<int>> parse_node_list(std::string_view text) {
    std::vector<int> nodes;
    text = trim(text);
    if (text.empty()) { return std::nullopt; }
    std::size_t at = 0;
    while (at <= text.size()) {
        const std::size_t comma     = std::min(text.find(',', at), text.size());
        const std::string_view part = text.substr(at, comma - at);
        at                          = comma + 1;
        const std::size_t dash      = part.find('-');
        const auto first            = leading_number(part.substr(0, dash));
        const auto last =
            dash == std::string_view::npos ? first : leading_number(part.substr(dash + 1));
        if (!first || !last || *last < *first || *last > 1U << 16) { return std::nullopt; }
        for (std::uint64_t node = *first; node <= *last; ++node) {
            nodes.push_back(static_cast<int>(node));
        }
    }
    return nodes;
}

std::optional<std::vector<int>> mems_allowed_nodes(std::string_view status_text) {
    constexpr std::string_view key = "Mems_allowed_list:";
    std::size_t at                 = 0;
    while (at < status_text.size()) {
        const std::size_t end       = std::min(status_text.find('\n', at), status_text.size());
        const std::string_view line = status_text.substr(at, end - at);
        at                          = end + 1;
        if (line.starts_with(key)) { return parse_node_list(line.substr(key.size())); }
    }
    return std::nullopt;
}

std::optional<std::uint64_t> zoneinfo_free_above_watermark(std::string_view text,
                                                           const std::vector<int>& nodes,
                                                           std::uint64_t page_size) {
    // "Node 0, zone   Normal" opens a zone; in it "  pages free     123" and "        high     45"
    // (the per-cpu "high:" has a colon and is not this one).
    bool in_wanted_zone = false, found = false;
    std::uint64_t free_pages = 0, high_pages = 0, sum = 0;
    const auto close_zone = [&] {
        if (in_wanted_zone) {
            sum += free_pages > high_pages ? free_pages - high_pages : 0;
            found = true;
        }
        free_pages = high_pages = 0;
    };
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end       = std::min(text.find('\n', at), text.size());
        const std::string_view line = trim(text.substr(at, end - at));
        at                          = end + 1;
        if (line.starts_with("Node ")) {
            close_zone();
            const auto node = leading_number(line.substr(5));
            in_wanted_zone =
                node && (nodes.empty() || std::find(nodes.begin(), nodes.end(),
                                                    static_cast<int>(*node)) != nodes.end());
        } else if (in_wanted_zone && line.starts_with("pages free")) {
            free_pages = leading_number(line.substr(10)).value_or(0);
        } else if (in_wanted_zone && line.starts_with("high") && line.size() > 4 &&
                   line[4] == ' ') {
            high_pages = leading_number(line.substr(4)).value_or(0);
        }
    }
    close_zone();
    if (!found) { return std::nullopt; }
    return sum * page_size;
}

std::uint64_t CgroupMemory::available_bytes() const noexcept {
    const std::uint64_t unreclaimable =
        usage_bytes > reclaimable_bytes ? usage_bytes - reclaimable_bytes : 0;
    return limit_bytes > unreclaimable ? limit_bytes - unreclaimable : 0;
}

HostMemory within_cgroup(HostMemory memory, const CgroupMemory& cgroup) {
    memory.total_bytes            = std::min(memory.total_bytes, cgroup.limit_bytes);
    const std::uint64_t available = cgroup.available_bytes();
    if (!memory.cgroup || available <= memory.cgroup->available_bytes()) {
        memory.cgroup = cgroup;
    }
    memory.available_bytes = std::min(memory.available_bytes, available);
    return memory;
}

namespace {

// The whole of a small kernel file; nullopt when it does not exist.
std::optional<std::string> read_text(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) { return std::nullopt; }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

[[noreturn]] void malformed(const std::filesystem::path& path, const std::string& why) {
    throw std::runtime_error("cgroup memory: " + path.string() + " " + why);
}

// A file holding one number, or "max" (nullopt) when `max_allowed`.
std::optional<std::uint64_t> read_number(const std::filesystem::path& path, bool max_allowed) {
    const auto text = read_text(path);
    if (!text) { malformed(path, "is missing"); }
    std::string_view value(*text);
    while (!value.empty() && (value.back() == '\n' || value.back() == ' ' || value.back() == '\r')) {
        value.remove_suffix(1);
    }
    if (max_allowed && value == "max") { return std::nullopt; }
    const auto number = parse_exact<std::uint64_t>(value);
    if (!number) { malformed(path, "is not a number: \"" + std::string(value) + "\""); }
    return *number;
}

// The sum of `keys` in a memory.stat ("key value" lines); every key must be there.
std::uint64_t stat_sum(const std::filesystem::path& path,
                       std::initializer_list<std::string_view> keys) {
    const auto text = read_text(path);
    if (!text) { malformed(path, "is missing"); }
    const std::string_view all(*text);
    std::uint64_t sum = 0;
    for (const std::string_view key : keys) {
        bool found     = false;
        std::size_t at = 0;
        while (at < all.size() && !found) {
            const std::size_t end = std::min(all.find('\n', at), all.size());
            std::string_view line = all.substr(at, end - at);
            at                    = end + 1;
            if (!line.starts_with(key) || line.size() <= key.size() || line[key.size()] != ' ') {
                continue;
            }
            line.remove_prefix(key.size() + 1);
            std::uint64_t value      = 0;
            const auto [rest, error] = std::from_chars(line.data(), line.data() + line.size(), value);
            if (error != std::errc{}) { malformed(path, "has a malformed " + std::string(key)); }
            sum += value;
            found = true;
        }
        if (!found) { malformed(path, "has no " + std::string(key)); }
    }
    return sum;
}

} // namespace

std::optional<CgroupMemory> read_cgroup_level(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    if (fs::exists(dir / "memory.max")) {
        // cgroup v2. memory.high limits too: past it the kernel holds the cgroup in reclaim, and
        // pinned pages cannot be reclaimed.
        const auto max  = read_number(dir / "memory.max", true);
        const auto high = fs::exists(dir / "memory.high") ? read_number(dir / "memory.high", true)
                                                          : std::nullopt;
        if (!max && !high) { return std::nullopt; }
        return CgroupMemory{
            .path              = dir.string(),
            .limit_bytes       = std::min(max.value_or(UINT64_MAX), high.value_or(UINT64_MAX)),
            .usage_bytes       = *read_number(dir / "memory.current", false),
            .reclaimable_bytes = stat_sum(dir / "memory.stat", {"inactive_file", "active_file"})};
    }
    if (fs::exists(dir / "memory.limit_in_bytes")) {
        // cgroup v1: no limit reads as a page-rounded LONG_MAX, beyond any host.
        const std::uint64_t limit = *read_number(dir / "memory.limit_in_bytes", false);
        if (limit >= (1ULL << 62)) { return std::nullopt; }
        return CgroupMemory{
            .path              = dir.string(),
            .limit_bytes       = limit,
            .usage_bytes       = *read_number(dir / "memory.usage_in_bytes", false),
            .reclaimable_bytes = stat_sum(dir / "memory.stat",
                                          {"total_inactive_file", "total_active_file"})};
    }
    return std::nullopt;
}

std::vector<CgroupMemory> read_cgroup_memory(const std::filesystem::path& self_cgroup,
                                             const std::filesystem::path& cgroup_mount) {
    namespace fs = std::filesystem;
    std::vector<CgroupMemory> out;
    const auto text = read_text(self_cgroup);
    if (!text) { return out; }
    // Each level from `path` (as /proc/self/cgroup names it, under `root`) up to `root` itself.
    const auto walk = [&](const fs::path& root, std::string_view path) {
        fs::path relative = fs::path(std::string(path)).relative_path();
        while (true) {
            const fs::path dir = relative.empty() ? root : root / relative;
            if (fs::is_directory(dir)) {
                if (auto level = read_cgroup_level(dir)) { out.push_back(std::move(*level)); }
            }
            if (relative.empty()) { break; }
            relative = relative.parent_path();
        }
    };
    const std::string_view all(*text);
    std::size_t at = 0;
    while (at < all.size()) {
        const std::size_t end       = std::min(all.find('\n', at), all.size());
        const std::string_view line = all.substr(at, end - at);
        at                          = end + 1;
        const std::size_t first     = line.find(':');
        if (first == std::string_view::npos) { continue; }
        const std::size_t second = line.find(':', first + 1);
        if (second == std::string_view::npos) { continue; }
        const std::string_view id          = line.substr(0, first);
        const std::string_view controllers = line.substr(first + 1, second - first - 1);
        const std::string_view path        = line.substr(second + 1);
        if (id == "0" && controllers.empty()) {
            walk(cgroup_mount, path);
            continue;
        }
        // v1: the hierarchy whose controllers include memory, mounted under its controller list.
        std::size_t from = 0;
        while (from <= controllers.size()) {
            const std::size_t comma = std::min(controllers.find(',', from), controllers.size());
            if (controllers.substr(from, comma - from) == "memory") {
                walk(cgroup_mount / std::string(controllers), path);
                break;
            }
            from = comma + 1;
        }
    }
    return out;
}

std::optional<HostMemory> read_host_memory(const std::filesystem::path& meminfo,
                                           const std::filesystem::path& self_cgroup,
                                           const std::filesystem::path& cgroup_mount) {
#ifdef _WIN32
    // Windows has no /proc: asked for the running process (the default paths), the physical memory
    // and what is available of it; given other files (the tests), they are read as on Linux.
    if (meminfo == "/proc/meminfo") {
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        HostMemory memory;
        memory.total_bytes = memory.meminfo_total_bytes = status.ullTotalPhys;
        memory.available_bytes = memory.meminfo_available_bytes = status.ullAvailPhys;
        return memory;
    }
#endif
    const auto text = read_text(meminfo);
    if (!text) { return std::nullopt; }
    std::optional<HostMemory> memory = parse_meminfo(*text);
    if (!memory) { return std::nullopt; }
    for (const CgroupMemory& level : read_cgroup_memory(self_cgroup, cgroup_mount)) {
        *memory = within_cgroup(*memory, level);
    }
    // The free pages the pin can take: only for the running process's own files (the tests give
    // theirs, and set the field by hand).
    if (meminfo == "/proc/meminfo") {
        if (const auto zones = read_text("/proc/zoneinfo")) {
            const auto status = read_text("/proc/self/status");
            const std::vector<int> nodes =
                (status ? mems_allowed_nodes(*status) : std::nullopt).value_or(std::vector<int>{});
            memory->free_above_watermark_bytes = zoneinfo_free_above_watermark(
                *zones, nodes, static_cast<std::uint64_t>(sys::page_size()));
        }
    }
    return memory;
}

std::uint64_t pinned_host_headroom(const HostMemory& memory) noexcept {
    return std::max(kMinimumHeadroom, memory.total_bytes / 8);
}

std::uint64_t pinned_host_cap(const HostMemory& memory) noexcept {
    return memory.total_bytes / 5 * 3;
}

std::uint64_t pinned_host_limit(const HostMemory& memory) noexcept {
    const std::uint64_t headroom  = pinned_host_headroom(memory);
    const std::uint64_t available = memory.available_bytes > headroom
                                        ? memory.available_bytes - headroom
                                        : 0;
    return std::min(available, pinned_host_cap(memory));
}

namespace {

// "MemAvailable 20.00 GiB of MemTotal 30.00 GiB", within the memory cgroup when one lowers either.
std::string describe_available(const HostMemory& memory) {
    std::string meminfo = "MemAvailable " + format_gib(memory.meminfo_available_bytes) +
                          " of MemTotal " + format_gib(memory.meminfo_total_bytes);
    if (!memory.cgroup) { return meminfo; }
    const CgroupMemory& cgroup = *memory.cgroup;
    return "available " + format_gib(memory.available_bytes) + " of " +
           format_gib(memory.total_bytes) + " (" + meminfo + ", within the memory cgroup " +
           cgroup.path + ": limit " + format_gib(cgroup.limit_bytes) + ", " +
           format_gib(cgroup.usage_bytes) + " charged, " + format_gib(cgroup.reclaimable_bytes) +
           " of it reclaimable page cache)";
}

} // namespace

void require_pinned_host_fits(std::uint64_t pinned_bytes, const HostMemory& memory,
                              std::string_view what, std::string_view remedy) {
    const std::uint64_t limit = pinned_host_limit(memory);
    if (pinned_bytes <= limit) { return; }
    std::string message =
        std::string(what) + " needs " + format_gib(pinned_bytes) +
        " of pinned Host memory, but this host can pin at most " + format_gib(limit) + ": " +
        describe_available(memory) + " minus " + format_gib(pinned_host_headroom(memory)) +
        " kept for the rest of the host (max(4 GiB, total/8); pinned pages "
        "cannot be reclaimed or swapped), and at most " +
        format_gib(pinned_host_cap(memory)) + " pinned in all (3/5 of the total).";
    if (memory.free_above_watermark_bytes && *memory.free_above_watermark_bytes < pinned_bytes) {
        message +=
            " Free memory above the zone watermarks, on the NUMA nodes this process may use: " +
            format_gib(*memory.free_above_watermark_bytes) + " (MemFree " +
            format_gib(memory.meminfo_free_bytes) + ", Cached " +
            format_gib(memory.meminfo_cached_bytes) +
            "); a pin takes free pages and what the kernel reclaims of the page cache.";
    }
    if (!remedy.empty()) { message += " " + std::string(remedy); }
    throw std::runtime_error(message);
}

std::string describe_host_tier(const HostTierBytes& tier) {
    return "the context cache's Host tier (" + std::to_string(tier.state_slots) +
           " Host StateImages, " + format_gib(tier.states) + "; Host KV " + format_gib(tier.kv) +
           ")";
}

void require_host_tier_fits(const HostTierBytes& tier, const HostMemory& memory) {
    const std::uint64_t limit = pinned_host_limit(memory);
    std::string remedy        = "Ask for less Host KV or fewer Host StateImages (--host-kv-mib, "
                                "--host-state-slots)";
    // Rounded down: by the next start the host may have a few MiB less.
    const std::uint64_t kv_mib = limit > tier.states ? (limit - tier.states) / kMiB / 256 * 256 : 0;
    if (kv_mib != 0) {
        remedy +=
            ": beside these StateImages --host-kv-mib " + std::to_string(kv_mib) + " fits now";
    }
    remedy += ". Without the two options the tier takes what the host can spare.";
    require_pinned_host_fits(tier.states + tier.kv, memory, describe_host_tier(tier), remedy);
}

bool fits_beside_host_tier(std::uint64_t spare, const HostTierBytes& tier, std::uint64_t pinned,
                           const HostMemory& memory) noexcept {
    HostMemory before = memory;
    before.available_bytes += pinned;
    return tier.states + tier.kv + spare <= pinned_host_limit(before);
}

std::string pin_refusal_hint() {
#ifdef _WIN32
    return {};
#else
    try {
        const auto memory = read_host_memory();
        if (!memory || memory->meminfo_free_bytes == 0) { return {}; }
        std::string hint = "At this moment MemFree is " + format_gib(memory->meminfo_free_bytes) +
                           " and Cached " + format_gib(memory->meminfo_cached_bytes) +
                           " (MemAvailable " + format_gib(memory->meminfo_available_bytes) + ")";
        if (memory->free_above_watermark_bytes) {
            hint += "; free above the zone watermarks on the NUMA nodes this process may use: " +
                    format_gib(*memory->free_above_watermark_bytes);
        }
        hint += ". A pin takes free pages and as much page cache as the kernel reclaims for it, "
                "which can be little: a full page cache (model files just read, a copy, a backup) "
                "has refused pins that MemAvailable allowed. Evicting the files' cache helps "
                "(posix_fadvise DONTNEED, `vmtouch -e`, as root `sync; echo 1 > "
                "/proc/sys/vm/drop_caches`).";
        return hint;
    } catch (...) { return {}; }
#endif
}

bool pages_may_need_moving(std::string_view zoneinfo, std::string_view meminfo) {
    bool movable = false; // the zone whose lines follow
    for (std::size_t at = 0; at < zoneinfo.size();) {
        const std::size_t end = std::min(zoneinfo.find('\n', at), zoneinfo.size());
        std::string_view line = trim(zoneinfo.substr(at, end - at));
        at                    = end + 1;
        if (line.starts_with("Node ")) {
            movable = line.ends_with("Movable");
            continue;
        }
        // "cma  4325376": the zone's pages in CMA blocks, free or not.
        const std::string_view key = movable ? "managed " : "cma ";
        if (line.starts_with(key) && leading_number(line.substr(key.size())).value_or(0) != 0) {
            return true;
        }
    }
    return meminfo_value(meminfo, "CmaTotal").value_or(0) != 0;
}

bool host_pages_may_need_moving() {
    try {
        return pages_may_need_moving(read_text("/proc/zoneinfo").value_or(""),
                                     read_text("/proc/meminfo").value_or(""));
    } catch (const std::exception&) { return false; }
}

std::string slow_pin_text(std::uint64_t bytes, std::uint64_t seconds) {
    std::string kernel = "of this system";
    std::string pages;
#ifndef _WIN32
    utsname name{};
    if (::uname(&name) == 0) { kernel = std::string(name.sysname) + " " + name.release; }
    try {
        const std::string meminfo = read_text("/proc/meminfo").value_or("");
        for (const char* key : {"CmaTotal", "CmaFree", "MemFree", "Cached"}) {
            if (const auto value = meminfo_value(meminfo, key)) {
                pages +=
                    (pages.empty() ? " (" : ", ") + std::string(key) + " " + format_gib(*value);
            }
        }
        if (!pages.empty()) { pages += ")"; }
    } catch (const std::exception&) {}
#endif
    return "page-locking " + format_gib(bytes) + " of host memory for the GPU has taken " +
           std::to_string(seconds) + " s and goes on: the kernel, " + kernel +
           ", is still finding or moving its pages" + pages +
           ". A start with less of it (--host-kv-mib, --host-state-slots) takes less time; one "
           "that "
           "does not end is a fault to report with this line";
}

std::uint64_t automatic_host_tier_budget(const HostMemory& memory, int host_gpus) noexcept {
    const long double share =
        static_cast<long double>(kAutomaticHostTierShare) / std::max(1, host_gpus);
    return static_cast<std::uint64_t>(static_cast<long double>(pinned_host_limit(memory)) * share);
}

HostTierFit fit_host_tier(std::uint64_t image_bytes, std::uint32_t state_slots,
                          std::uint64_t kv_bytes, std::uint64_t budget) noexcept {
    const std::uint64_t images = image_bytes * state_slots;
    if (images + kv_bytes <= budget) {
        return {.state_slots = state_slots, .kv_bytes = kv_bytes, .reduced = false};
    }
    const long double factor =
        static_cast<long double>(budget) / static_cast<long double>(images + kv_bytes);
    HostTierFit out{.reduced = true};
    out.state_slots = static_cast<std::uint32_t>(static_cast<long double>(state_slots) * factor);
    out.kv_bytes = static_cast<std::uint64_t>(static_cast<long double>(kv_bytes) * factor) / kMiB *
                   kMiB;
    // Rounding keeps both at or under their scaled shares, so the sum stays within the budget.
    return out;
}

HostPinLock::HostPinLock() {
#ifndef _WIN32
    // A directory every process of the host sees: /run/lock and /dev/shm are outside a unit's
    // PrivateTmp, the temporary directory last. The first that exists is the one, for every
    // process alike (one that cannot open the file there takes no lock rather than another
    // directory's, which its neighbours would not share). Processes in separate mount namespaces
    // (containers) see separate files: they are not serialized (each container usually has its
    // own memory limit; a refused pin still halves the tier).
    std::vector<std::filesystem::path> dirs = {"/run/lock", "/dev/shm"};
    std::error_code error;
    if (std::filesystem::path tmp = std::filesystem::temp_directory_path(error); !error) {
        dirs.push_back(std::move(tmp));
    }
    int fd = -1;
    for (const std::filesystem::path& dir : dirs) {
        if (!std::filesystem::is_directory(dir, error)) { continue; }
        const std::string path = (dir / "ninferno-host-pin.lock").string();
        // Every user may take it (0666). A file another user created in a sticky directory under
        // fs.protected_regular refuses O_CREAT: read-only is enough for flock. Never through a
        // symlink (O_NOFOLLOW), and only a plain file of one link is taken; its mode is set only
        // where this process owns it, so a path another user planted cannot make this process
        // change the mode of a file of theirs or a victim's.
        // A file another process just created under a restrictive umask is 0600 until its
        // creator's fchmod: an EACCES is retried for up to a second before the start goes on
        // unlocked.
        for (int attempt = 0; attempt < 100; ++attempt) {
            fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0666);
            if (fd < 0) { fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW); }
            if (fd >= 0 || errno != EACCES) { break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) {
                ::close(fd);
                fd = -1;
            } else if (st.st_uid == ::geteuid()) {
                (void)::fchmod(fd, 0666);
            }
        }
        break;
    }
    if (fd < 0) { return; }
    // At most kHostPinLockWaitSeconds: a holder stopped or hung inside its pin must not stall
    // every other start; past it the start goes on unserialized, as before the lock.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kHostPinLockWaitSeconds);
    for (;;) {
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            fd_ = fd;
            return;
        }
        if (errno != EWOULDBLOCK && errno != EINTR) { break; }
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out_ = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ::close(fd);
#endif
}

HostPinLock::~HostPinLock() {
#ifndef _WIN32
    if (fd_ >= 0) {
        (void)::flock(fd_, LOCK_UN);
        ::close(fd_);
    }
#endif
}

std::string format_gib(std::uint64_t bytes) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.2f GiB", to_gib(bytes));
    return buffer;
}

} // namespace ninferno
