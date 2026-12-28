// The RAM check before a host-placed table is pinned (artifact/materializer.h,
// require_mapped_host_fits; #1373): a host that cannot spare the table refuses the start with the
// numbers and what to do; one that can passes. No GPU.

#include "artifact/materializer.h"
#include "core/units.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using ninferno::kGiB;

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

ninferno::HostMemory host(std::uint64_t total, std::uint64_t available) {
    ninferno::HostMemory memory;
    memory.total_bytes = memory.meminfo_total_bytes = total;
    memory.available_bytes = memory.meminfo_available_bytes = available;
    return memory;
}

} // namespace

int main() {
    using ninferno::artifact::require_mapped_host_fits;
    const std::uint64_t table = 11 * kGiB; // Qwen4-35B-A3B's 11.52 GB engram table, rounded down.

    // 16 GiB of RAM, 12 GiB available: max(4 GiB, 2 GiB) kept leaves 8 GiB to pin.
    std::string message;
    try {
        require_mapped_host_fits(table, 1, host(16 * kGiB, 12 * kGiB));
    } catch (const std::runtime_error& error) { message = error.what(); }
    require(message.find("keeps off the GPU (1 object(s)") != std::string::npos &&
                message.find("needs 11.00 GiB of pinned Host memory") != std::string::npos &&
                message.find("can pin at most 8.00 GiB") != std::string::npos &&
                message.find("minus 4.00 GiB kept for the rest of the host") != std::string::npos &&
                message.find("--host-table disk") != std::string::npos &&
                message.find("without --expert-offload") != std::string::npos &&
                message.find("UD-IQ3_XXS") != std::string::npos,
            "a 16 GiB host refuses the table with the numbers and the remedy: " + message);

    // 64 GiB of RAM, 48 GiB available: 40 GiB may be pinned (cap 38.4 GiB), the table fits.
    bool threw = false;
    try {
        require_mapped_host_fits(table, 1, host(64 * kGiB, 48 * kGiB));
    } catch (const std::exception&) { threw = true; }
    require(!threw, "a 64 GiB host pins the table");

    // The 21.76 GB table of UD-Q6_K and up on a 32 GiB host: the cap (3/5 of 32 = 19.2 GiB)
    // refuses.
    threw = false;
    try {
        require_mapped_host_fits(20 * kGiB, 1, host(32 * kGiB, 30 * kGiB));
    } catch (const std::exception&) { threw = true; }
    require(threw, "a 32 GiB host refuses a 20 GiB table");

    if (failures == 0) { std::cout << "mapped host fit: ok\n"; }
    return failures == 0 ? 0 : 1;
}
