#pragma once

// The device class: every hardware quantity a heuristic, a launch shape or a data table depends
// on, queried once per CUDA ordinal from the runtime. Code reads these instead of writing literal
// SM counts, cache sizes or memory sizes; per-GPU-class data (route tables, tuning presets) is
// keyed by id().
//
// Each ordinal is queried once and cached for the life of the process; a lookup is a
// cudaGetDevice() and an index, cheap enough for a launch path. The cache is per ordinal, so a
// multi-GPU host sees each card's own facts as long as the caller's device is current
// (DeviceContext binds it, and Ops run on the bound device). An ordinal is this process's name for
// a board only; what outlives the process or chooses among GPUs reads DeviceClass::identity
// (core/device_identity.h).
//
// Capability gates compare the feature set, never a compute-capability inequality: sm_120 is
// numerically above sm_100 and lacks its tensor-core instructions, and "== 120" misses sm_121.
// A feature names the instruction family the kernels actually issue.
//
// GPU identity. The class of a GPU is its CHIP ("gb202": RTX 5090 and RTX PRO 6000; "gb203": RTX
// 5080 and 5070 Ti; "ad102", "ga102", ...), found from the PCI product id through a data table
// (device_class.cpp), else from the architecture and the SM count. Boards of one chip can enable
// different SM counts (the 5090 170, the PRO 6000 188), so the full id adds that as a variant,
// "gb202:170sm". Per-GPU-class data (speculation profiles in the drafter registry, route tables,
// bench roofs) is keyed by chip, by the variant only where boards of a chip truly tune apart, and
// looked up along class_chain(): "gb202:170sm" -> "gb202" -> "sm120" (the architecture) -> "*".
// Memory size is never part of an id: the same RTX 5090 reports 31.36 GiB under a native Linux
// driver and 31.84 GiB under WDDM. A choice that depends on memory reads global_bytes (or free
// memory) and compares ranges.

#include "core/machine_facts.h"
#include "core/device_identity.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {

struct DeviceFeatures {
    bool mma_bf16 = false;     // mma.sync m16n8k16 BF16/FP16 -> FP32 and m16n8k32 S8 -> S32
                               // (composed from Turing's m16n8k8 / m8n8k16 in the sm_75 build)
    bool mma_bf16_native = false; // BF16 operands in the MMA itself (sm_80 on); Turing's build
                                  // rounds them to f16 and issues two k8 MMAs per k16
    bool mma_tensor = false;      // mma.sync on tensor cores (sm_75 on); Volta's build computes the
                                  // same fragments in FP32 FMAs and dp4a (ops/common/mma.cuh)
    bool mma_fp8      = false; // mma.sync m16n8k32 E4M3 -> FP32, the un-prefixed form (sm_89 on)
    bool mma_f8f6f4   = false; // mma.sync .kind::f8f6f4 (FP8 E4M3 operands)
    bool mma_mxf4nvf4 = false; // mma.sync .kind::mxf4nvf4 block-scaled NVFP4
    bool tma          = false; // cp.async.bulk with mbarrier transaction counts
    bool pdl          = false; // griddepcontrol (programmatic dependent launch)
    bool clusters     = false; // thread-block clusters and distributed shared memory (sm_90 on)
    bool mma_slow = false; // mma.sync without tensor cores: TU116 / TU117 (GTX 16xx, T400..T1200)
                           // run it on their FP16 units, as do the GTX 16 boards on TU106;
                           // board_mma_slow, never the compute capability
};

// Whether a chip of this compute capability has mma.sync but no tensor cores (TU116, TU117): the
// fact of a chip, for a board the PCI-ID table lacks (board_mma_slow) and for the chips themselves
// (the similar-chip lists, a measured table's board keyed by its chip).
[[nodiscard]] bool chip_mma_slow(int major, int minor, std::string_view chip) noexcept;

// The board's mma_slow, from one source: the PCI-ID table's row where the table knows the id
// (`facts.sku` set, the row of the device's architecture), else the chip's (chip_mma_slow of the
// chip the id's block names, or the SM-count guess for an unknown id). The table marks every
// TU116 / TU117 board and the GTX 16 boards on TU106, whose chip has tensor cores.
[[nodiscard]] bool board_mma_slow(const MachineFacts& facts, int major, int minor,
                                  std::string_view chip) noexcept;

// The architecture's feature set by compute capability: a table, not an ordering.
[[nodiscard]] DeviceFeatures device_features_for(int major, int minor) noexcept;

// Every feature in `required` is present in `available`.
[[nodiscard]] bool has_features(const DeviceFeatures& available,
                                const DeviceFeatures& required) noexcept;

// The features both sets have.
[[nodiscard]] DeviceFeatures common_features(const DeviceFeatures& a,
                                             const DeviceFeatures& b) noexcept;

// What this build's device code carries: the row of the architecture it was compiled for
// (NINFERNO_BUILD_ARCH), without the block-scaled kinds unless the target was architecture- or
// family-specific ("120a", "120f": a plain sm_120 build compiles them out). A GPU newer than the
// build runs the build's code, its PTX compiled by the driver (NINFERNO_CUDA_EMBED_PTX), so
// DeviceClass::features is the device's row and this one in common: an sm_89 build on an RTX
// 5090 takes no PDL or TMA path, whose kernels it compiled empty.
[[nodiscard]] DeviceFeatures build_features() noexcept;

struct DeviceClass {
    int device                       = 0;
    int major                        = 0;
    int minor                        = 0;
    int sms                          = 0; // multiprocessors
    std::size_t l2_bytes             = 0;
    std::size_t smem_per_block_optin = 0;
    std::size_t smem_per_sm          = 0;
    std::size_t global_bytes         = 0;
    std::string name; // informational only; never a key
    std::uint32_t pci_device_id = 0; // PCI product id (0x2B85: RTX 5090); 0 when unreadable
    // The PCI subsystem, vendor << 16 | device (0x10DE12EB), and whether the driver was asked and
    // could not say (DriverReport): only machine_facts reads them, the facts are in the key.
    std::uint32_t pci_subsystem_id = 0;
    bool pci_subsystem_unread      = false;
    std::string chip;                // "gb202"; the architecture ("sm120") when the chip is unknown
    bool chip_from_pci = false;      // chip named by the PCI id's block, not guessed by SM count
    DeviceIdentity identity; // which board (PCI address, UUID): logs and ordering, never a key

    int max_threads_per_sm              = 0;
    int max_blocks_per_sm               = 0;
    int registers_per_sm                = 0;
    std::size_t persisting_l2_max_bytes = 0;
    // What the driver reports: informational, and the input of `facts`. No decision reads these
    // (docs/maintainer/deterministic-decisions.md): they are 0 on MIG and some WSL drivers and
    // carry a board's factory overclock.
    int memory_bus_bits                 = 0;
    int memory_clock_khz                = 0;
    int sm_clock_khz                    = 0;
    DeviceFeatures features;
    // The board's canonical facts (core/machine_facts.h): the PCI-ID table's row, else the driver
    // values above on the 2^(1/16) grid. What the cost model, the board distance and the
    // speculation load model read.
    MachineFacts facts;

    // "<chip>:<sms>sm", for example "gb202:170sm" (RTX 5090) and "gb203:84sm" (RTX 5080).
    [[nodiscard]] std::string id() const;
    // "sm<major><minor>", for example "sm120".
    [[nodiscard]] std::string arch() const;
    // The keys a per-GPU-class table is searched by, closest first: id(), chip, arch(), "*".
    [[nodiscard]] std::vector<std::string> class_chain() const;
    // The other known chips of this architecture, most similar first (gpu_similar_chips): where
    // per-class data is borrowed from when no key of class_chain() has any.
    [[nodiscard]] std::vector<std::string> similar_chips() const;
    // class_chain() widened by similarity, for data that carries across architectures (a
    // speculation profile measures the model's acceptance and the card's relative verify cost):
    // gpu_similarity_chain.
    [[nodiscard]] std::vector<std::string> similarity_chain() const;

    [[nodiscard]] int compute_capability() const noexcept { return major * 10 + minor; }
    // CTAs the whole device holds at `ctas_per_sm` resident CTAs per SM: one wave.
    [[nodiscard]] std::int64_t wave(std::int64_t ctas_per_sm = 1) const noexcept {
        return static_cast<std::int64_t>(sms) * ctas_per_sm;
    }
    // Nominal DRAM bandwidth in GB/s from the facts (MachineFacts::dram_gbps); 0 when unknown.
    [[nodiscard]] double dram_gbps() const noexcept { return facts.dram_gbps(); }
};

// The driver's values of `d` as machine_facts() takes them.
[[nodiscard]] DriverReport driver_report_of(const DeviceClass& d) noexcept;

// machine_facts(driver_report_of(d)): what the query stores in DeviceClass::facts. A test that
// sets a substitute's driver clocks calls it after them.
[[nodiscard]] MachineFacts machine_facts_of(const DeviceClass& d);

// A board as per-card measured data sees it: its instruction set and the quantities a kernel's
// best launch shape scales with. Data measured on one card (a route table, an R8 decode table, a
// measured gate) records the board it was measured on, and a device takes the data of the nearest
// measured board of its own instruction set (board_distance), never a chip name or an exact SM
// count: one chip ships as boards of 46 to 128 SMs and 300 to 1008 GB/s (AD102 4070 Ti SUPER,
// RTX 4090; AD104 L4, RTX 4070 Ti), and one product as two chips (RTX 4070 on AD104 and AD103).
struct Board {
    int major        = 0;
    int minor        = 0;
    int sms          = 0;
    double l2_mib    = 0; // 0: unknown, not compared
    double dram_gbps = 0; // 0: unknown, not compared
    bool mma_slow    = false; // DeviceFeatures::mma_slow: no tensor cores (board_mma_slow)
};

[[nodiscard]] Board board_of(const DeviceClass& d) noexcept;

// The board's L2 in bytes: the driver's where it gave one, else the machine facts' (a planned or
// substituted class built without it: plan_device_class, plan_prefill_routes.cpp class_of). Every
// selector reads the L2 through it or board_of, so a plan and a running card of one board read the
// same L2 (#1082, #1084).
[[nodiscard]] std::size_t class_l2_bytes(const DeviceClass& d) noexcept;

// How far measured data of board `b` carries to board `a`: |log2| of the SM ratio, plus |log2| of
// the bandwidth ratio, plus half |log2| of the L2 ratio (a quantity either side does not know is
// not compared). Infinite between instruction sets (device_features_for rows that differ either
// way: routes and schedules are kernels of one) and between FP32-accumulate HMMA rates
// (GenerationRow::fp32acc_full_rate: an A30 is the A100's kind, not the A10's; a generation the
// table does not know has no kind, apart from every other compute capability). Symmetric; 0 for
// the same board.
[[nodiscard]] double board_distance(const Board& a, const Board& b) noexcept;

// board_distance without the FP32-accumulate HMMA rate: how far a memory-bound choice carries (a
// decode or verify width, whose kernels stream weights at any rate). Infinite only between
// instruction sets.
[[nodiscard]] double board_memory_distance(const Board& a, const Board& b) noexcept;

// The quantities board_distance could not compare between two boards because either side does
// not know them (#373): a distance without them is not evidence of nearness in them.
struct BoardUnknowns {
    bool l2   = false;
    bool dram = false;
    [[nodiscard]] bool any() const noexcept { return l2 || dram; }
};
[[nodiscard]] BoardUnknowns board_unknowns(const Board& a, const Board& b) noexcept;

// The entry of `measured` (anything with a `board`) nearest `board`, ties to the earlier; null
// when none is within `max_distance` (by default: any board of the same instruction set).
template <class Measured, std::size_t Extent>
[[nodiscard]] const Measured* nearest_measured(
    std::span<const Measured, Extent> measured, const Board& board,
    double max_distance = std::numeric_limits<double>::max()) noexcept {
    const Measured* nearest = nullptr;
    for (const Measured& m : measured) {
        const double d = board_distance(board, m.board);
        if (d <= max_distance && (nearest == nullptr || d < board_distance(board, nearest->board))) {
            nearest = &m;
        }
    }
    return nearest;
}

// nearest_measured among the entries whose distance to `board` compares every quantity (#373):
// an L2 or bandwidth unknown on either side drops out of board_distance, so a distance without it
// is no evidence that the boards are near in it (even 0: equal SM counts are not one board). A
// lookup bounded by a distance skips such an entry and keeps its unmeasured default, as
// gate_answer refuses an Incomplete donor (here a farther complete entry within the bound may
// still answer: that is evidence). Every lab board has both facts, and a running device
// reports its L2 (CUDA) and its bandwidth (the facts table or the driver); what this drops is a
// GPU that leaves either unreported.
template <class Measured, std::size_t Extent>
[[nodiscard]] const Measured* nearest_known_measured(std::span<const Measured, Extent> measured,
                                                     const Board& board,
                                                     double max_distance) noexcept {
    const Measured* nearest = nullptr;
    double nearest_distance = 0;
    for (const Measured& m : measured) {
        if (board_unknowns(board, m.board).any()) { continue; }
        const double d = board_distance(board, m.board);
        if (d <= max_distance && (nearest == nullptr || d < nearest_distance)) {
            nearest          = &m;
            nearest_distance = d;
        }
    }
    return nearest;
}

// Whether every entry of a measured table knows its board's L2 and bandwidth: an entry that does
// not is no one's donor under nearest_known_measured, so the tables assert it where they are
// defined and a new entry cannot drop out of its lookup silently.
template <class Measured, std::size_t Extent>
[[nodiscard]] constexpr bool
measured_boards_known(std::span<const Measured, Extent> measured) noexcept {
    for (const Measured& m : measured) {
        if (!(m.board.l2_mib > 0 && m.board.dram_gbps > 0)) { return false; }
    }
    return true;
}

// "sm<major><minor>".
[[nodiscard]] std::string gpu_arch_id(int major, int minor);

// The chip of a GPU: by its PCI product id when the table knows it, else the smallest chip of its
// architecture whose full SM count holds `sms`, else the architecture ("sm<major><minor>").
[[nodiscard]] std::string gpu_chip(std::uint32_t pci_device_id, int major, int minor, int sms);
// Whether the PCI id's block names a chip of this architecture (gpu_chip then needs no SM count).
[[nodiscard]] bool gpu_chip_by_pci(std::uint32_t pci_device_id, int major, int minor);

// The NVIDIA GPUs of the host (or of the container, which NVML sees only its own of), whatever
// CUDA_VISIBLE_DEVICES hides from this process: NVML's count, loaded at run time; else the CUDA
// devices this process sees; at least 1. Read once. A board in MIG mode counts its instances,
// which a server each may run on.
[[nodiscard]] int host_gpu_count() noexcept;

// The facts this class lacks or guessed, each with the conservative choice taken in its place:
// the chip from the SM count (no PCI id, or one no block lists; the board's clocks may still be
// the PCI-ID table's), the clocks or bus width a virtualized or MIG GPU leaves unreported (the
// table's facts stand in for a listed board; otherwise no roofline: the A16 routes stand alone),
// and facts the table only approximates (MachineFacts::source extrapolated: an unlisted id, a
// laptop, a MIG slice). Empty for a fully known GPU. Logged at startup, so a degraded fact is
// never silent.
[[nodiscard]] std::vector<std::string> device_fact_notes(const DeviceClass& d);

// The architecture ("sm86") of a chip ("ga102") or GPU class key ("ga102:84sm") by the
// full-chip table; an architecture key ("sm86") is its own when the table has a chip of it. Empty
// for a chip the table does not know, an unknown architecture, or an architecture with an SM
// count ("sm86:84sm": the count belongs to a chip). Lower-case keys only.
[[nodiscard]] std::string gpu_chip_arch(std::string_view gpu_class);
// The full-chip SM count of a chip or GPU class key by the same table; 0 when unknown.
[[nodiscard]] int gpu_chip_full_sms(std::string_view gpu_class);

// "<chip>:<sms>sm".
[[nodiscard]] std::string gpu_class_id(std::string_view chip, int sms);

// The known chips of architecture <major>.<minor> other than `own_chip`, most similar first: by the
// distance of the chip's full SM count from `sms` on a log scale, so a 46-SM board is nearer a
// 60-SM chip than a 144-SM one, and ties go to the larger chip. After them the chips of a sibling
// architecture (the same major and the same feature row: sm_80 and sm_86, sm_121 and sm_120), in
// the same order; an architecture of other instructions is never similar. A board without tensor
// cores (mma_slow) and one with them are never similar: `mma_slow` is the board's own (the
// device's DeviceFeatures::mma_slow, board_mma_slow: also the GTX boards of TU106),
// chip_mma_slow(own_chip) when not given.
[[nodiscard]] std::vector<std::string> gpu_similar_chips(int major, int minor, int sms,
                                                         std::string_view own_chip,
                                                         std::optional<bool> mma_slow = {});

// The class chain widened by similarity: id, chip, arch (gpu_class_chain without "*"), the similar
// chips of the architecture, "*", then the chips of every other architecture, nearest first by
// compute capability and then by SM count as gpu_similar_chips orders them. Data that holds on any
// card walks it and takes the first key that has an entry: a card's own measurement, its
// architecture's, a sibling chip's, the curated fallback, and only then the most similar card
// measured at all.
// `mma_slow` is the board's own, as gpu_similar_chips takes it.
[[nodiscard]] std::vector<std::string> gpu_similarity_chain(std::string_view chip, int sms,
                                                            int major, int minor,
                                                            std::optional<bool> mma_slow = {});

// id, chip, arch, "*", without repeats (the chip is the arch when it is unknown).
[[nodiscard]] std::vector<std::string> gpu_class_chain(std::string_view chip, int sms,
                                                       std::string_view arch);

// The class of the device this thread runs on, probed once: what device_class() returns where no
// class is substituted (ScopedDeviceClass). Throws where CUDA cannot report the device; a host-only
// build (device_class_nodevice.cpp) always throws. Defined in ninferno_core (device_class.cpp) or
// the host-only stub, never in ninferno_core_host.
[[nodiscard]] const DeviceClass& current_device_class();

// The substitute this thread's device_class() answers (ScopedDeviceClass), or null.
[[nodiscard]] const DeviceClass* substituted_device_class() noexcept;

// The current device's class: the ScopedDeviceClass substitute of this thread, else the probed
// class. Throws std::runtime_error when CUDA cannot report the device. Inline, so that the
// reference to current_device_class() sits in the object that calls device_class():
// ninferno_core_host keeps no reference into ninferno_core. The selector's objects in
// ninferno_ops_host call it: ninferno_ops holds the same objects and links ninferno_core, and a
// host-only test adds the stub (device_class_nodevice.cpp) to its own sources.
[[nodiscard]] inline const DeviceClass& device_class() {
    if (const DeviceClass* substitute = substituted_device_class()) { return *substitute; }
    return current_device_class();
}
[[nodiscard]] const DeviceClass& device_class(int device);

// The identity of ordinal `device`: cudaDeviceGetPCIBusId and cudaGetDeviceProperties' uuid,
// without the rest of the class (no NVML, no kernel probe). Each part stands alone: an address CUDA
// cannot report leaves pci_domain kUnknownPciDomain (sorted last, never named) and keeps the UUID
// (a paravirtual or vGPU host's boards still order and select by it); a UUID it cannot report
// stays zero.
[[nodiscard]] DeviceIdentity query_device_identity(int device);

// The PCIe link ordinal `device` reaches with this host: NVML's maximum generation and width
// for this device and system (nvmlDeviceGetMaxPcieLink*: a Gen5 board in a Gen4 slot reads 4).
// Zeros where NVML is absent or does not say. Its copy rate (pcie_copy_bytes_per_s) prices the
// expert offload's misses (#1570).
struct PcieLink {
    unsigned generation = 0;
    unsigned width      = 0;
};

[[nodiscard]] PcieLink query_pcie_link(int device);
// The rate a host-to-device copy of whole experts reaches over `link`, bytes/s: the generation's
// per-lane rate after its encoding times the lanes times 0.75 (measured: Gen3 x16 11.5 GB/s on a
// Quadro GV100; Gen4 x16 22-30 on RTX 3090/4090/5090, against 15.75 and 31.5 nominal). 0 when the
// link is unknown.
[[nodiscard]] double pcie_copy_bytes_per_s(PcieLink link) noexcept;
// The rate a kernel on ordinal `device` reads mapped pinned host memory, bytes/s, to 0.5 GB/s: the
// best of three passes over 128 MiB (about 50 ms). The link's nominal rate does not say it: Gen4
// x16 hosts read 10.8-14.3 GB/s (RTX 5070 Ti, RTX 3090), a Gen3 x16 one 13.1 (RTX 4070 Ti SUPER),
// against 23.6 for 0.75 of Gen4 x16 (#1570). 0 when the probe fails.
[[nodiscard]] double measure_host_read_bytes_per_s(int device) noexcept;

// Every ordinal's identity, entry i for ordinal i. A board CUDA cannot report is sorted last
// (domain 0xFFFFFFFF), so it is never the default.
[[nodiscard]] std::vector<DeviceIdentity> visible_device_identities();

// The ordinal EngineOptions::device names (resolve_device in core/device_identity.h over the
// visible boards): an explicit ordinal as given, kDefaultDevice the first visible board in PCI
// order, whatever CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER made of the enumeration. 0 when CUDA
// reports no device, which DeviceContext then refuses as it refuses any ordinal there.
[[nodiscard]] int resolve_device(int requested);

// The ordinal of the visible board a --device selector names (select_device in
// core/device_identity.h). 0 when CUDA reports no device (DeviceContext refuses it, as above);
// throws std::invalid_argument listing the visible GPUs when none matches.
[[nodiscard]] int select_device(const DeviceSelector& selector);

// The startup line for a host with more than one visible GPU ("" with one): how many, and which
// one runs (its PCI bus id and name) and why, so a changed default is never silent.
[[nodiscard]] std::string visible_devices_note(int device, const DeviceSelector& selector);

// The board the current device's facts were read from, for the decision fingerprint to print
// beside its hash (never hashed: two boards of one chip type share a fingerprint).
[[nodiscard]] const DeviceIdentity& device_identity();

// A class built from a board's facts alone, as the query would build it (no CUDA call): the chip
// from the PCI id or the SM count, the architecture's features, and the per-block and per-SM
// limits of the architecture. Its driver clocks are 0 and its `facts` empty (FactSource::None):
// a test that wants the table's facts sets `facts = machine_facts_of(d)`. For host tests of the
// heuristics and route tables that want arbitrary fields, on GPUs this machine lacks; not a board
// (a named board's class is board_class below). Host only (device_class_host.cpp, in
// ninferno_core_host).
[[nodiscard]] DeviceClass synthetic_device_class(std::uint32_t pci_device_id, int major, int minor,
                                                 int sms, std::size_t l2_bytes,
                                                 std::size_t global_bytes);

// What the CUDA query reports of a board besides its identity and memory size: the L2 and the
// clocks and bus width DeviceClass carries as the driver's, the input of machine_facts().
struct BoardDriverView {
    std::size_t l2_bytes = 0;
    int sm_clock_khz     = 0;
    int memory_clock_khz = 0;
    int memory_bus_bits  = 0;
};

// A registry row's values as a stock board's driver spells them: the row's L2 (0 where the row has
// none), the boost clock, half the data rate (rounded as machine_facts reads the row) and the bus
// width, so machine_facts() of the class is the row's own.
[[nodiscard]] BoardDriverView registry_driver_view(const GpuFactsRow& row) noexcept;

// A board known by its facts (#612 step 10): the PCI id, the compute capability, the SMs and the
// memory size; the rest from the registry.
struct BoardClassSpec {
    std::uint32_t pci_device_id = 0; // 0: an id the registry has no row of
    int major = 0, minor = 0, sms = 0;
    std::size_t global_bytes = 0; // a driver's total, or plan_board_total_bytes of the row's VRAM
    // The driver's view. nullopt: the registry row of the id and architecture
    // (registry_driver_view), all 0 for an id the registry lacks.
    std::optional<BoardDriverView> driver;
    // The features of the engine the board would run under. nullopt: the architecture's row
    // (device_features_for). mma_slow is the board's own (board_mma_slow) either way.
    std::optional<DeviceFeatures> engine;
    // A registered variant of the product id (GpuFactsRow::subsystems: subsystem vendor << 16 |
    // subsystem device, #903): machine_facts_of then takes that board's values. 0: none named.
    std::uint32_t pci_subsystem_id = 0;
    // The driver was asked for the subsystem and did not say (DeviceClass::pci_subsystem_unread):
    // a row that lists boards by subsystem is priced as the slowest of them.
    bool pci_subsystem_unread = false;
};

// The one class builder for a named board: synthetic_device_class's identity, features and
// architecture limits, the driver's view of `spec`, and `facts = machine_facts_of` of it. What the
// plan (runtime::plan_device_class), the selector golden boards (board_device_class) and
// `ninferno-serve price` substitute for a board. Host only, like synthetic_device_class.
[[nodiscard]] DeviceClass board_class(const BoardClassSpec& spec);

// While alive, device_class() (the current device's form) answers `substitute` on this thread;
// device_class(int) still queries the ordinal. A PerDevice cache (core/per_device.h) and the route
// table (ops/route_table.cpp) keep what they read of a substitute apart from the ordinal's, by the
// substitute's content (device_class_key): one process may answer several boards, one after the
// other (ops/generic/route_query.h, the selector golden test). A consumer with its own cache of
// the class (a function-local static) keeps what it read first.
class ScopedDeviceClass {
public:
    explicit ScopedDeviceClass(DeviceClass substitute);
    ~ScopedDeviceClass();
    ScopedDeviceClass(const ScopedDeviceClass&)            = delete;
    ScopedDeviceClass& operator=(const ScopedDeviceClass&) = delete;

private:
    DeviceClass substitute_;
    std::string key_;
    const DeviceClass* previous_;
    const std::string* previous_key_;
};

// The substitute this thread's device_class() answers (substituted_device_class, above), or null;
// and its device_class_key, computed once when the substitution began (null without one).
[[nodiscard]] const std::string* substituted_device_class_key() noexcept;
// Whether this thread's device_class() answers a substitute other than the current CUDA device's
// own class (by content): state measured or loaded on that device (a tuned route, an explicit
// route table) is not the substitute's.
[[nodiscard]] bool substituted_foreign_class() noexcept;

// Every field of a class that a decision may read, as one string: two classes with the same key
// answer every query alike. A cache keyed by it holds one entry per distinct substitute.
[[nodiscard]] std::string device_class_key(const DeviceClass& d);

// Whether this binary carries a kernel image device `device` can load (SASS or PTX for its
// architecture), probed once per ordinal with an empty kernel compiled with the build. Kept out of
// DeviceClass so reading the class never launches the probe: that is safe before main (a static
// initializer can run before this binary's kernels are registered with the runtime).
[[nodiscard]] bool device_has_kernel_image(int device);

// A kernel of a separately compiled CUDA library, registered under `library` so that
// require_device_support also refuses a device that library has no image for. The build compiles
// every library for one architecture list, which the core probe above stands for; a library with
// its own list (or a plugin) registers a kernel of its own. Call from ordinary code, not a static
// initializer (the runtime may not have registered the kernel yet).
void register_kernel_image_probe(const char* library, const void* kernel);

// Whether the device can load `kernel` (an image of its architecture, SASS or PTX, is present).
[[nodiscard]] bool kernel_image_loadable(const void* kernel, int device);

// Resident CTAs per SM of one compiled kernel at `threads` threads and `dynamic_shared_bytes` of
// dynamic shared memory on the current device (cudaOccupancyMaxActiveBlocksPerMultiprocessor),
// queried once per (kernel, launch shape, device). Registers and shared memory are properties of
// the compiled object, so a cooperative grid must be sized from this, never from a table.
[[nodiscard]] int kernel_resident_ctas_per_sm(const void* kernel, int threads,
                                              std::size_t dynamic_shared_bytes);

// Throws std::runtime_error naming `consumer` when this build has no kernel image for the device
// or the device lacks a feature in `required`; the message lists every missing piece.
void require_device_support(const DeviceClass& device, const DeviceFeatures& required,
                            const char* consumer);

} // namespace ninferno
