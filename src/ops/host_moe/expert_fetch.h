#pragma once
// The expert offload's file-resident layers (#1574): where the host cannot pin every routed
// expert, some layers' banks stay in the artifact's file. A call of such a layer (ops/moe/
// moe_stage.cu) fetches every expert it misses: its plan writes (expert, copy index) pairs to a
// mailbox in mapped pinned memory, then the sequence word; the reader threads here, spinning on
// that word, read each expert's planes from the file into the bounce slot of its copy index
// (mapped pinned memory, laid out as a staging slot), then write the done word; the copy kernel
// waits for it and copies from the bounce slots as from a mapped bank. The bytes are the bank's,
// so the result is the same as with the bank pinned.
//
// Reads go through the page cache (buffered positioned reads): a warm cache serves them at about
// the PCIe rate (RTX 3060 stand, Samsung 990 PRO, 2.6 MiB reads: 22 GB/s with 4 threads), a cold
// one at the disk's (6.5 GB/s). The readers: models/common/expert_fetch.h.

#include <cstdint>

namespace ninferno::ops::host_moe {

inline constexpr int kMaxFetches = 1024; // a call's experts (ops::detail::moe::kStageMaxExperts)

// The mailbox: the plan's (expert) per copy index, then the sequence word; the readers' done word.
struct alignas(128) FetchBox {
    volatile std::uint32_t seq;
    std::uint32_t pad0[31];
    volatile std::uint32_t done;
    std::uint32_t pad1[31];
    std::int32_t layer, count, pad2[2];
    std::int32_t expert[kMaxFetches]; // by copy index
};

} // namespace ninferno::ops::host_moe
