#pragma once

// ISA facts: what one architecture's SM does per clock, measured by the ISA probe on one card of
// it (tools/bench/isa_probe/, its rows in core/data/isa_facts.json, compiled in). The tensor pipe's
// rate and cycles per MMA, the dependent MMA latency, the INT32 / FP32 cycles per warp instruction,
// and the dependent L1 / L2 / shared / DRAM load latencies alone and under 2, 4, 8 chasing warps
// per SM; in a row's launch entry, the launch facts of the launch probe (IsaLaunch below), and in
// its cluster entry the cluster facts of the cluster probe (IsaCluster, sm_90+). A
// cost law reads these instead of a constant; nothing in the engine reads them yet (#613).
//
// A fact the row does not carry is unknown (an empty optional), never a default number: a row of
// an older probe lacks the facts a later probe added, and the law that needs one stands aside.
// The table is keyed by the row's compute capability (the "cc" field; the key is the build's
// arch, "120a"). An architecture without a row is unknown (isa_row() gives nullopt): a row speaks
// for its own architecture only, sm_80 is not sm_86.
//
// Units are the table's and are checked on parse: clk (SM clocks), flop, ns. The mma_cycles_*
// facts are per PTX mma.sync of the row's mma_shape: on sm_70 one mma.sync.m8n8k4 is four SASS
// HMMA.884 STEPs. A law that counts SASS MMAs prices them as flops over tensor_flops_per_sm_clock,
// which holds on every architecture. This header and its source need no CUDA.

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {

// A latency measured with 1, 2, 4 and 8 chasing warps on every SM (the facts "<name>_w1" ..
// "<name>_w8").
struct IsaByWarps {
    std::optional<double> w1, w2, w4, w8;
};

// The launch facts of an architecture (#613 PR-8b), measured by the launch probe
// (tools/bench/isa_probe/launch_probe.cu, a probe of its own) on one card of it: the cost in wall
// ns of one more launch in a long back-to-back series of empty kernels (the series' fixed parts
// cancel), the row's "launch" entry. Each fact is unknown where the entry lacks it, and the whole
// entry is absent where the architecture has no launch run.
struct IsaLaunch {
    std::string card;  // the card the launch probe ran on
    std::string probe; // "launch_probe 1"
    int sms = 0;       // that card's SMs (the floor_ns_sms and floor_ns_4sms grids)
    // An empty one-warp CTA as a node of a captured graph's linear chain (graph replay).
    std::optional<double> node_ns;
    // The same node with the programmatic stream serialization attribute, waiting on the grid
    // before it at its start and releasing the next at its end (griddepcontrol, sm_90+); below
    // sm_90 the attribute alone (the engine does not set it there), unknown where the driver
    // refused it.
    std::optional<double> node_pdl_ns;
    // The one-warp kernel launched on a stream, from a backlog: the GPU's cost per stream launch.
    std::optional<double> stream_ns;
    // An empty grid of 1, SMs, 4 x SMs, 1024 and 4096 CTAs of 128 threads as a graph-chain node:
    // the call of an empty grid of that size, so floor_ns_C - floor_ns_1 is the CTA dispatch
    // ramp. floor_ns_4096 from launch_probe 2 on (#886): unknown on a row an older probe measured.
    std::optional<double> floor_ns_1, floor_ns_sms, floor_ns_4sms, floor_ns_1024, floor_ns_4096;
};

// The cluster facts of an architecture (#1228, sm_90+), measured by the cluster probe
// (tools/bench/isa_probe/cluster_probe.cu, a probe of its own) on one card of it, the row's
// "cluster" entry, at each cluster size of the register-MMA K split (the rmma cN schedules, C 2
// and 8): what the cN epilogue's reduce and the cluster launch cost. Each fact is unknown where
// the entry lacks it, and the whole entry is absent where the architecture has no cluster run
// (below sm_90 there are no clusters).
struct IsaClusterSize {
    std::optional<double> sync_ns;    // one cluster.sync() of C 256-thread CTAs, in ns
    std::optional<double> rank_ns_s1; // rank 0's read of one other rank's partial of one weight
                                      // set (one warp, 512 B), in ns
    std::optional<double> rank_ns_s2; // the same of two sets (SwiGLU's gate and up), in ns
    std::optional<double> slots;      // the CTAs a launch of C-CTA clusters holds at once (a
                                      // cluster lives in one GPC), for a CTA a plain launch
                                      // holds four of an SM
};

struct IsaCluster {
    std::string card;  // the card the cluster probe ran on
    std::string probe; // "cluster_probe 1"
    int sms = 0;       // that card's SMs
    IsaClusterSize c2, c8;

    // The facts of cluster size C, nullptr for a size the probe does not measure.
    [[nodiscard]] const IsaClusterSize* size(int C) const {
        return C == 2 ? &c2 : C == 8 ? &c8 : nullptr;
    }
};

// One architecture's row of the ISA facts table.
struct IsaRow {
    // Where the row comes from.
    std::string arch; // the table's key: the build's arch ("86", "120a")
    int major = 0, minor = 0;
    std::string card;       // the card the probe ran on
    std::string probe;      // the probe version that measured it ("isa_probe 16")
    std::string provenance; // "Measured"
    std::string mma_shape;  // the PTX mma.sync the MMA facts are of ("hmma_16816_f32_bf16")
    int mma_flops = 0;      // flops of one such mma.sync
    // SASS MMA instructions of one such mma.sync in the probe's build (4 on sm_70); rows from
    // probe 17 on carry it.
    std::optional<int> sass_per_mma;
    int sms = 0; // the probe card's SMs

    // Tensor pipe (flop, clk).
    std::optional<double> tensor_flops_per_sm_clock; // dense, per SM and SM clock
    std::optional<double> mma_cycles_per_sm;         // throughput, one mma.sync, whole SM
    std::optional<double> mma_cycles_per_partition;  // the same per SM sub-partition (scheduler)
    // The period of a chain of mma.sync through the accumulators (on sm_70 of a group of four
    // STEPs, each chained to the same STEP of the next mma.sync).
    std::optional<double> mma_dependent_latency;
    // The SM clock (MHz) the probe's card ran while it multiplied: above its reference clock.
    std::optional<double> sm_clock_mhz_mma;

    // ALU throughput, cycles per warp instruction at one SM sub-partition (clk).
    std::optional<double> int32_cycles_per_warp_instruction;
    std::optional<double> fp32_cycles_per_warp_instruction;

    // Dependent load latencies on a chip running nothing else (clk unless _ns).
    IsaByWarps l1_latency;
    IsaByWarps l2_latency;
    IsaByWarps l2_latency_ns; // the L2 chase in wall nanoseconds
    std::optional<double> shared_latency;
    IsaByWarps dram_latency;            // links anywhere in a 2 GiB buffer
    IsaByWarps dram_tlbwarm_latency;    // each warp in a 512 KB range whose pages are walked
    IsaByWarps dram_tlbwarm_latency_ns; // the same in wall nanoseconds

    // The L2's bytes per SM clock per SM: coalesced 32-bit ld.cg loads over an L2-resident
    // buffer, 4 CTAs of 4 warps an SM, 8 in flight a warp (isa_probe 18 on; unknown on a row an
    // older probe measured).
    std::optional<double> l2_bytes_per_sm_clock;
    // The SM clocks one warp's 32-bit load takes of the SM's L1 throughput (all its lanes hit).
    std::optional<double> l1_ldg32_cycles_per_sm;
    // Dependent issue latencies (clk): an IMAD after an IMAD, a SHFL after a SHFL.
    std::optional<double> lat_imad;
    std::optional<double> lat_shfl;
    // The int8 MMA shapes the W4A8 tiles run, by role (isa_probe 19, #978): `wide` the 32-value K
    // group's (IMMA.16832 from sm_80, IMMA.8816 on sm_75), `narrow` the 16-value sub-block
    // codecs' (IMMA.16816; IMMA.8816 on sm_75), per SASS IMMA a partition with every partition
    // busy, and a dependent chain's period. Per SASS instruction, as kernel facts count them: on
    // sm_75 one mma_s8 (wide) is four IMMA.8816 and one mma_s8_k16 (narrow) two (common/mma.cuh),
    // so a price over tile calls multiplies there. None on sm_70 (no int8 MMA). The table's
    // _w4 / _w8 variants (one CTA of 4 or 8 warps) check the saturation and are not read here.
    std::optional<double> imma_wide_cycles_per_partition;
    std::optional<double> imma_narrow_cycles_per_partition;
    std::optional<double> imma_wide_dependent_latency;
    std::optional<double> imma_narrow_dependent_latency;

    // The launch facts, nullopt where the architecture has no launch run (core/launch_facts.h
    // reads them as seconds).
    std::optional<IsaLaunch> launch;
    // The cluster facts, nullopt where the architecture has no cluster run (sm_90+ only).
    std::optional<IsaCluster> cluster;
};

// The table, parsed once from the embedded JSON. Throws std::runtime_error when the embedded text
// is malformed (a build defect: the host test parses the same text).
[[nodiscard]] std::span<const IsaRow> isa_facts_table();

// The row of compute capability major.minor, nullopt when the table has none.
[[nodiscard]] std::optional<IsaRow> isa_row(int major, int minor);

// Parses a table text (the embedded one, or a test's). Throws std::runtime_error naming the row
// and the fact: a schema other than 1, a key that is not the row's cc, a cc twice, a fact in
// another unit than its name's or not a positive number.
[[nodiscard]] std::vector<IsaRow> parse_isa_facts(std::string_view json_text);

// The names of the facts the reader takes from a row, in the table's spelling ("l1_latency_w4").
[[nodiscard]] std::span<const std::string> isa_fact_names();

// The names of the launch facts the reader takes from a row's "launch" entry ("node_ns"), all in
// ns.
[[nodiscard]] std::span<const std::string> isa_launch_fact_names();

// The names of the cluster facts the reader takes from a row's "cluster" entry
// ("cluster_sync_ns_c2"), in the order of IsaCluster's members.
[[nodiscard]] std::span<const std::string> isa_cluster_fact_names();

} // namespace ninferno
