#pragma once

// The kernel-facts snapshots (#612): what ptxas made of the generic path's register-MMA kernels,
// per build architecture, as committed data (src/ops/generic/data/kernel_facts/sm_<arch>.txt,
// written by tools/kernel_facts/kernel_facts.py from the linked binary, all of them embedded in
// every build). The selector's price and the launch's variant rules read these facts, never the
// host GPU's kernels (cudaFuncGetAttributes): a decision is then a function of data in git, the
// same on every machine whatever its nvcc or driver (#556), any board of any architecture is
// priced on a CPU host, and the selector goldens are kept per board again. The live query stays a
// maintainer check that the table equals the build (ninferno-serve selector-facts,
// ninferno_kernel_facts_live_test).
//
// A kernel is keyed as its symbol spells it: the decoder type, the schedule's template arguments
// (NINFERNO_GENERIC_RMMA_SCHEDULES), the epilogue, its latency variant and where its min-term
// sums come from (the `sums` column: the MMA with ones, FP32 adds, the plane). The launch builds
// the key from the template arguments it instantiates (rmma_kernel_key), the tool from the
// demangled symbol, in one canonical spelling (decoder_name): nothing is retyped.

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno {
struct DeviceClass;
}

namespace ninferno::ops::detail::generic::kernel_facts {

struct RmmaKernelKey {
    std::string decoder; // canonical type name: "GgmlQ45KQuadDecoder<4>", "Bf16Decoder"
    int warps_m = 0, warps_k = 0, m_tiles = 0, n_tiles = 0, cluster = 1;
    int epilogue = 0; // Epilogue as an integer
    bool latency = false;
    // Where a min-term kernel's group sums come from (rmma_kernel's RmmaSums): 0 the MMA with
    // ones (every other decoder's kernels too), 1 FP32 adds, 2 the call's pre-summed plane.
    int sums = 0;
};

// The instructions of the kernel's K loop, counted once per loop iteration off the SASS
// (tools/kernel_facts/sass_counts.py, #613 PR-3: how the loop is found and what a static count
// means). One iteration of rmma_kernel's loop is two K steps; k_iter is the K values a warp's
// weight MMAs cover in it (2 * 4 * Decoder::kRun where the loop was found), so a count per K
// value is count / k_iter. Bytes are what the warp's instructions request (32 lanes times the
// width), not unique memory traffic. Facts for the price's terms (kernel_roofline.h): mma and
// mma_shape feed the tensor-pipe term, the loads the LSU and spill terms, int_alu and fp_alu the
// issue term. Nothing reads them yet.
//
// The static schedule (schema 4, #613 PR-C): read off the control code ptxas writes into every
// sm_70+ instruction (bits 41-57 of its high word: the stall count, the scoreboards it sets and
// the ones it waits on; sass_counts.py names the public sources of the layout). Over the counted
// iteration: the stall counts summed (the clocks one warp alone takes to issue it when no
// scoreboard holds it; at least one per instruction), the instructions waiting on a scoreboard
// and of them those waiting on a local load (a spill reload); outside the K loop, the code a
// warp runs once (prologue, first fetch, split-K reduce, epilogue): every instruction the entry
// reaches beyond the loop, their stall sum, scoreboard waits and CTA barriers. Static counts,
// clocks of no card: the card's latencies are its own facts.
struct StaticSchedule {
    int stall_sum      = 0;
    int sb_waits       = 0;
    int sb_waits_local = 0;
    int outside_total  = 0;
    int outside_stall  = 0;
    int outside_waits  = 0;
    int outside_bar    = 0;
};

// The pipe counts of the same iteration (#785; tools/kernel_facts/sass_counts.py PIPE_FIELDS):
// the instructions the classes above lump together but that issue to different pipes, by base
// opcode. Carried by the section families' rows (ggml's matrix kernel, the W4A8 tiles), never by
// the register-MMA ones. Data for the launch laws of #785; nothing prices with them yet.
struct PipeCounts {
    int i2f  = 0; // I2F: int-to-float on the multi-function path (Turing's)
    int i2fp = 0; // I2FP: int-to-float on the ALU (sm_86 on)
    int ffma = 0; // FFMA, FFMA32I
    int fmul = 0; // FMUL, FMUL32I
    int fadd = 0; // FADD, FADD32I
    int imad = 0; // every IMAD form (IMAD.MOV, IMAD.WIDE ...)
    int bar  = 0; // CTA barriers: BAR.SYNC, BAR.ARV, BAR.RED
    // The iteration's scoreboard waits by what they wait for (sass_counts.py WAIT_FIELDS, #613
    // PR-5): on a global load's result, and on a shared load's where no global load is waited.
    int sb_waits_global = 0;
    int sb_waits_shared = 0;
    // The global loads the K loop keeps in flight a lane, and the bytes they hold
    // (sass_counts.py INFLIGHT_FIELDS, #1185): written for the vec section, 0 elsewhere.
    int ldg_peak       = 0;
    int ldg_peak_bytes = 0;
};

// A second counted loop of a section row (#613 PR-10): the R8 decode kernels' activation
// quantizer, the F2I-marked loop before the dp4a loop (sass_counts.py PROLOGUE_FIELDS). One
// iteration's counts; loops 0 where the kernel reads a quantized activation (kPre).
struct PrologueCounts {
    int loops     = 0;
    int total     = 0; // instructions of one iteration
    int int_alu   = 0;
    int fp_alu    = 0;
    int ldg_bytes = 0; // global bytes one iteration loads, per warp
    int sts_bytes = 0; // shared bytes one iteration stores, per warp
    int stall_sum = 0; // the static schedule's clocks for one warp alone
    // The waits that expose a global load's latency (sass_counts.py global_waits): in one
    // iteration of this loop, in one iteration of the dp4a loop and outside both (the r8 row's
    // glb_waits columns, kept here beside the quantizer's: only the r8 section has them).
    int global_waits         = 0;
    int loop_global_waits    = 0;
    int outside_global_waits = 0;
};

// The producer warps' loop of the w4a8 producer-warp tile (#613 PR-6; sass_counts.py
// PRODUCER_FIELDS): the BAR-marked loop without an MMA, one iteration a K tile; loops 0 on the
// classic tile.
struct ProducerCounts {
    int loops           = 0;
    int total           = 0; // instructions of one iteration
    int stall_sum       = 0; // the static schedule's clocks for one warp alone
    int sb_waits        = 0;
    int sb_waits_global = 0; // of them on a global load (sass_counts.py WAIT_FIELDS' rule)
    int sb_waits_shared = 0; // of them on a shared load
    int int_alu         = 0;
};

// The K loop's weight loads in flight a lane (#1196; tools/kernel_facts/sass_counts.py
// STREAM_FIELDS): the most streamed (LDG .EF, the decoders' ld.global.cs) loads the SASS keeps in
// flight at once over the iteration walked twice, and the most bytes they hold. Times 32 lanes, a
// warp's weight bytes in flight; the activations' cached loads are not counted. Then the
// iteration's waits on any global load (the ggml decoders' weights are plain LDG; activations too)
// and the static stall clocks from each such generation's first load to its wait, summed
// (weight_wait_gaps).
struct StreamCounts {
    int loads = 0;
    int bytes = 0;
    int waits = 0;
    int gap   = 0;
};

struct LoopCounts {
    int loops  = 0; // candidate K loops found: 1 normally; 0 none (every count is 0); 2+ ambiguous
    int k_iter = 0; // K values per warp per iteration from the weight MMAs; 0 unknown
    int mma    = 0; // tensor-core MMAs, the min-term ones included
    int mma_ones = 0; // of them, the min-term MMAs with a 1.0 operand (Q4_K / Q5_K / Q4_1 / Q5_1)
    std::string mma_shape;        // the MMA opcode ("HMMA.16816.F32.BF16"), "-" without one
    int ldg                  = 0; // global loads
    std::size_t ldg_bytes    = 0;
    int ld                   = 0; // generic loads (the activations)
    std::size_t ld_bytes     = 0;
    int ldgsts               = 0; // asynchronous global-to-shared copies
    std::size_t ldgsts_bytes = 0;
    int lds                  = 0; // shared loads
    std::size_t lds_bytes    = 0;
    int sts                  = 0; // shared stores
    std::size_t sts_bytes    = 0;
    int local                = 0; // local loads and stores: the spills in the loop
    std::size_t local_bytes  = 0;
    int shfl                 = 0;
    int int_alu              = 0;
    int fp_alu               = 0;
    int uniform              = 0; // uniform-datapath instructions
    int other                = 0; // branches, barriers, convergence, constant loads, NOP
    int total                = 0;
    std::optional<StaticSchedule> schedule; // every row of a snapshot with a loop
    std::optional<PipeCounts> pipes;        // every loop row of a section family
    std::optional<StreamCounts> stream;     // the register-MMA rows of a schema 5 snapshot
};

struct KernelFacts {
    int registers                   = 0;    // per thread
    std::size_t stack_bytes         = 0;    // per thread: the stack frame (spills and stack arrays)
    std::size_t local_bytes         = 0;    // per thread: other local memory
    std::size_t static_shared_bytes = 0;    // per CTA
    std::optional<LoopCounts> loop;         // schema 4 snapshots; nullopt in a resources-only one
    std::optional<PrologueCounts> prologue; // the r8 section's pro_ columns (#613 PR-10)
    std::optional<ProducerCounts> producer; // the w4a8 section's prod_ columns (#613 PR-6)

    // Per thread: every local-memory byte (the driver's localSizeBytes), the one spill measure
    // the price, the wide rule and the live check all read.
    [[nodiscard]] std::size_t spill_bytes() const noexcept { return stack_bytes + local_bytes; }
};

// A committed snapshot's header, as the file records it.
struct SnapshotHeader {
    std::string arch;   // the build architecture label: "89", "120a"
    std::string nvcc;   // the nvcc that compiled the kernels
    std::string flags;  // the CUDA flags of that build
    std::string source; // sha256 of the device sources it was made from
    std::size_t kernels = 0;
};

// Whether this reader accepts a snapshot's text: schema 4 (loop counts and schedule) or the
// resources-only schema 1, then any sections (kSectionFamilies) with their own columns. Any other
// columns line, the loop without a schedule (schema 2) among them, is refused, as
// tools/kernel_facts/kernel_facts.py refuses it.
[[nodiscard]] bool snapshot_text_accepted(std::string_view text);

// The section families (#785): after its register-MMA rows a snapshot holds a section per
// further kernel family, each with its own nvcc, kernel count and columns (the key, the resources,
// the loop's counts and schedule, the pipe counts). Facts only: no price or rule reads them yet.
//   "mmq"   ggml's matrix kernel mul_mat_q<type, J, fallback, prec>: one iteration of its loop
//           is one unit, a 128-row x J-column tile over 256 K values; key "type J fallback prec"
//           with the ggml_type and ggml_prec values ("12 32 0 30": Q4_K, J 32)
//   "w4a8"  the W4A8 tiles, w4a8_kernel and the producer-warp w4a8_ws_kernel: one iteration is
//           a 128-value K tile; key "codec block_m block_n warps_m warps_n epilogue flavor stages
//           producers" ("W4a8Q45K<4> 32 128 2 4 0 1 0 0")
//   "gemma4" the Gemma 4 attention kernels (#830), resources alone (no loop columns): key
//           "kernel D G slice rows Bc partial fp8 chain", kernel `attention`
//           (gemma4_attention_kernel<Gemma4Geometry<D, G, slice>, WR = rows, Bc, ...>: "attention
//           256 8 256 2 64 1 0 0"; or gemma4_attention_thin_kernel in its place) or `volta` /
//           `volta_tiled` (the Volta decode kernels <D, MaxRows = rows>, the other fields 0). The
//           decode plan reads the CTAs an SM holds from them (#830), never the host's kernels.
//   "r8"    the R8 decode kernels r8_kernel<codec, R8Schedule<warps, rows>, NT, epilogue, kPre>
//           (#613 PR-10): one iteration of the loop holding the dp4a is a group of 32-value
//           blocks per lane and row (no MMA: k_iter 0); key "codec warps rows nt epilogue pre"
//           ("W4a8Q45K<4> 4 1 1 0 0").
//   "i8"    the I8 tiles i8_kernel<WT, WN, Stages, Bits, epilogue> (#613 PR-6): one iteration of
//           the counted loop is one cp.async stage, a group of 64 K values (k_iter 2048: a warp's
//           32 m16n8 tiles x 64 K); key "WT WN stages bits epilogue" ("4 2 4 4 0"). The stages
//           are the build's (generic_i8_schedules.h i8_stages: 3 for 6-bit codes on sm_86 / 89 /
//           120a); empty bodies (no loop) below sm_80.
//   "moer8"   the routed-expert R8 kernels moe_r8_kernel<codec, R8Schedule<warps, rows>, NT,
//             stage, kPre> (#619 step 11), counted as the r8 rows; key "codec warps rows nt stage
//             pre", stage as moe_internal.h's Stage (0 Router, 1 GateUp, 2 Down, 3 Up).
//   "moegemm" the routed-expert register-MMA kernels moe_gemm_kernel<decoder, RmmaSchedule<warps_m,
//             warps_k, m_tiles, n_tiles, cluster>, stage> (#619 step 11): key "decoder warps_m
//             warps_k m_tiles n_tiles cluster stage".
//   "vec"     ggml's vector kernels vec_kernel<type, T, KS, Gated, Bounded> (ggml_vec.cu, #763),
//             resources alone: key "type T KS gated bounded" ("13 2 0 0 0"; KS is 0, the runtime
//             K, or a static K of 5120, 6144 or 17408). A substituted board's launch reads the
//             CTAs an SM holds and a bounded twin's local bytes from them; a real device asks its
//             own kernel.
//   "vecmma"  the vector family's few-row MMA tiles vec_mma_kernel<type, Gated> (ggml_vec.cu,
//             #1162; route ggml_vec.mma): key "type gated" ("12 0"); below sm_80 no MMA in the
//             loop (a trap stand-in, never launched).
//   "vhmma" / "vgemv" / "vgemvr"  Volta's substitutes of the register MMA (#1165), in the sm_70
//             snapshot alone (the HMMA kernel traps elsewhere; the GEMVs compile everywhere and
//             are routed on sm_70 alone): volta_hmma_kernel<format, epilogue, NG,
//             ahead> (generic_volta_hmma.cu; key "fmt E NG ahead", "HK45<4> 0 1 2"),
//             volta_kquant_gemv_kernel<format, epilogue, NT> and its rows twin <..., NT, R>
//             (generic_volta_gemv.cu; "Q8G32 0 1", "K6 0 4 4"). One iteration is one 256-value
//             superblock of the warp's rows; k_iter the HMMA's m16n8-equivalent work (128 NG
//             sets), 0 for the GEMVs, whose SwiGLU rows hold two K loops (loops 2, the heavier
//             counted). The route analyzer (route_analyzer.cpp) prices
//             sm_70's rmma.* routes as the kernel the launch substitutes.
inline constexpr std::string_view kSectionFamilies[] = {"mmq",    "w4a8",  "gemma4",  "r8",
                                                        "i8",     "moer8", "moegemm", "vec",
                                                        "vecmma", "vhmma", "vgemv",   "vgemvr"};

struct MmqKernelKey {
    int type      = 0; // the ggml_type value: 12 Q4_K, 13 Q5_K, 14 Q6_K
    int J         = 0; // the column tile
    bool fallback = false;
    int prec      = 30; // the ggml_prec value: 30 GGML_PREC_Q8, the activation ggml_mmq quantizes
};

struct W4a8KernelKey {
    std::string codec; // canonical type name: "W4a8Q45K<4>", "W4a8Q6K"
    int block_m = 0, block_n = 0, warps_m = 0, warps_n = 0;
    int epilogue  = 0; // Epilogue as an integer
    int flavor    = 0; // w4a8_kernel's Flavor; 0 for the producer-warp tile
    int stages    = 0; // the producer-warp tile's ring; 0 for w4a8_kernel
    int producers = 0;
};

struct Gemma4KernelKey {
    std::string kernel; // "attention", "volta", "volta_tiled"
    int D = 0, G = 0, slice = 0;
    int rows     = 0; // the attention tile's warp rows; the Volta instance's MaxRows
    int Bc       = 0;
    bool partial = false, fp8 = false, chain = false;
};

struct R8KernelKey {
    std::string codec; // canonical type name: "W4a8Q45K<4>", "W4a8Q6K"
    int warps = 0, rows = 0;
    int nt       = 0;     // the token slots the kernel is compiled for
    int epilogue = 0;     // Epilogue as an integer
    bool pre     = false; // the activation arrives quantized (kPre)
};

struct I8KernelKey {
    int WT = 0, WN = 0; // warps along the tokens and along the rows
    int stages   = 0;   // the cp.async ring (generic_i8_schedules.h i8_stages)
    int bits     = 0;   // the code width: 4, 5 or 6 (generic_i8.cu's instances)
    int epilogue = 0;   // Epilogue as an integer
};

struct VecKernelKey {
    int type     = 0; // the ggml_type value
    int T        = 0; // the tokens the instance is compiled for
    int KS       = 0; // the static K the slice loop unrolls over, 0 for the runtime K
    bool gated   = false;
    bool bounded = false; // the __launch_bounds__ twin
};

// One section of a label's snapshot: the nvcc its rows were read under and their count; nullopt
// where the label has no snapshot or the snapshot no such section.
struct SectionHeader {
    std::string nvcc;
    std::size_t kernels = 0;
};

[[nodiscard]] std::optional<SectionHeader> section_header(std::string_view arch,
                                                          std::string_view family);
// Every row of a section as (its key as the file spells it, its facts), in key order.
[[nodiscard]] std::vector<std::pair<std::string, KernelFacts>>
section_rows(std::string_view arch, std::string_view family);
[[nodiscard]] std::optional<KernelFacts> mmq_facts(std::string_view arch, const MmqKernelKey& key);
[[nodiscard]] std::optional<KernelFacts> w4a8_facts(std::string_view arch,
                                                    const W4a8KernelKey& key);
[[nodiscard]] std::optional<KernelFacts> gemma4_facts(std::string_view arch,
                                                      const Gemma4KernelKey& key);
[[nodiscard]] std::optional<KernelFacts> r8_facts(std::string_view arch, const R8KernelKey& key);
[[nodiscard]] std::optional<KernelFacts> i8_facts(std::string_view arch, const I8KernelKey& key);
[[nodiscard]] std::optional<KernelFacts> vec_facts(std::string_view arch, const VecKernelKey& key);
// The vector family's few-row MMA tile vec_mma_kernel<type, Gated> (the "vecmma" section, #1162).
[[nodiscard]] std::optional<KernelFacts> vec_mma_facts(std::string_view arch, int type, bool gated);

// The build architecture labels with a committed snapshot, in file order.
[[nodiscard]] std::vector<std::string_view> snapshot_archs();
// The header of a label's snapshot; nullopt where none is committed.
[[nodiscard]] std::optional<SnapshotHeader> snapshot_header(std::string_view arch);
// The SHA-256 (hex) of a label's committed snapshot text, "" where none is committed: the decision
// fingerprint's facts.kernel_facts_sha256 (#612 step 10) for the label sass_arch() gives, so that
// two starts whose prices read the same kernel facts say so in their facts sections.
[[nodiscard]] std::string snapshot_sha256(std::string_view arch);
// Only the dense families used by relative scoring in this platform's embedded snapshot.
[[nodiscard]] std::string projection_sha256(std::string_view arch);
// The facts of one kernel of a label's snapshot; nullopt where the label has no snapshot or the
// snapshot holds no such kernel (the build then prices by threads alone).
[[nodiscard]] std::optional<KernelFacts> rmma_facts(std::string_view arch,
                                                    const RmmaKernelKey& key);
// Every kernel's facts of a label's snapshot, in no particular order (empty where none is
// committed): for checks over all rows.
[[nodiscard]] std::vector<KernelFacts> rmma_rows(std::string_view arch);
// The keys of those rows, in the snapshot's spelling without the family column: "<decoder>
// <warps_m> <warps_k> <m_tiles> <n_tiles> <cluster> <epilogue> <latency> <sums>" (the route
// analyzer's candidates).
[[nodiscard]] std::vector<std::string> rmma_row_keys(std::string_view arch);

// The label of the release engine whose SASS a board of this compute capability runs, by the
// dispatcher's rule over the committed snapshots (apps/dispatch): an architecture-specific
// snapshot of the exact capability, else a family one of the same major, else the newest plain
// one of the same major not above it. Empty where no engine's SASS runs there (the driver would
// compile the PTX: no facts).
[[nodiscard]] std::string release_arch(int major, int minor);

// The label of the kernels this thread's device_class() runs, where their facts are known: a
// substituted board's release engine (release_arch: what the board would run, whatever this
// build is), else this build's own label where the current device runs its SASS (an exact match
// for an architecture-specific build, the family for a family build, the same major and an equal
// or higher minor for a plain one). nullopt where the device would run PTX the driver compiled,
// or there is no device: the price is then by threads alone and no variant pays.
[[nodiscard]] std::optional<std::string> sass_arch();

// The host part of sass_arch(), which reads no device: the label for board `d`, given whether `d`
// is a substituted class (ScopedDeviceClass) or the current CUDA device's own. sass_arch() is this
// over the class it finds (kernel_facts_device.cpp), through the device_class() seam.
[[nodiscard]] std::optional<std::string> sass_arch_of(const DeviceClass& d, bool substituted);

// This build's architecture label (CMAKE_CUDA_ARCHITECTURES: "120a", "89").
[[nodiscard]] std::string_view build_arch();

// The maintainer's live check (ninferno-serve selector-facts, ninferno_kernel_facts_live_test):
// while a sink is installed on this thread, rmma_resources describes through the launch itself
// (rmma_resources_by_launch: the host table lookup of generic_rmma_describe.cpp never reaches a
// launch), and every register-MMA kernel that launch describes is also read from the running GPU
// (cudaFuncGetAttributes, cudaOccupancyMaxActiveBlocksPerMultiprocessor); both readings are
// recorded here for the caller to compare. A caller whose sink stays empty has checked nothing and
// fails (selector_facts_live_check, ninferno_kernel_facts_live_test). The decisions themselves
// never read the live values.
struct LiveRead {
    RmmaKernelKey key;
    std::string arch;                     // the snapshot the price read (sass_arch), "" for none
    std::optional<KernelFacts> snapshot;  // what the price read
    KernelFacts live;                     // what the running GPU's kernel has
    int threads                      = 0; // the launch's
    std::size_t dynamic_shared_bytes = 0; // the launch's
    int snapshot_ctas                = 0; // resident CTAs per SM from the snapshot (0: no facts)
    int live_ctas                    = 0; // the same from the driver

    [[nodiscard]] bool agrees() const noexcept {
        return snapshot && snapshot->registers == live.registers &&
               snapshot->spill_bytes() == live.stack_bytes &&
               snapshot->static_shared_bytes == live.static_shared_bytes &&
               snapshot_ctas == live_ctas;
    }
};

using LiveCheckSink = std::vector<LiveRead>;

class ScopedLiveCheck {
public:
    explicit ScopedLiveCheck(LiveCheckSink& sink) noexcept;
    ~ScopedLiveCheck();
    ScopedLiveCheck(const ScopedLiveCheck&)            = delete;
    ScopedLiveCheck& operator=(const ScopedLiveCheck&) = delete;

private:
    LiveCheckSink* previous_;
};

[[nodiscard]] LiveCheckSink* live_check_target() noexcept;

// One line naming a read: its key, the snapshot's facts and the live ones.
[[nodiscard]] std::string describe(const LiveRead& read);

// The canonical spelling of a type name as the snapshots key it: the generic namespace dropped,
// no `struct`/`class`, no spaces, integers bare, bools true/false (the tool spells cu++filt's
// output the same way).
[[nodiscard]] std::string canonical_type_name(std::string_view raw);

// The compiler's spelling of T, from the enclosing function's signature string.
template <class T>
constexpr std::string_view raw_type_name() {
#if defined(_MSC_VER) && !defined(__clang__)
    constexpr std::string_view sig  = __FUNCSIG__; // "... raw_type_name<struct X<4>>(void)"
    constexpr std::string_view head = "raw_type_name<";
    const auto start                = sig.find(head) + head.size();
    const auto end                  = sig.rfind(">(void)");
    return sig.substr(start, end - start);
#else
    constexpr std::string_view sig = __PRETTY_FUNCTION__; // "[with T = X<4>; ...]" or "[T = X<4>]"
    const auto start               = sig.find("T = ") + 4;
    auto end                       = sig.find(';', start);
    if (end == std::string_view::npos) end = sig.find(']', start);
    return sig.substr(start, end - start);
#endif
}

// The canonical name of a decoder type, once per type. A decoder whose template argument is an
// enumerator declares kKeyArgument, its value: compilers spell an enum argument by name
// (Ggml32::Q4_0), cu++filt by value ((Ggml32)0), and the snapshot keeps the value.
// kKeyArgument stands for the one template argument of the decoder itself: a decoder with more
// arguments, or one derived from such a decoder, must not carry or inherit it.
template <class T>
const std::string& decoder_name() {
    static const std::string name = [] {
        std::string n = canonical_type_name(raw_type_name<T>());
        if constexpr (requires { T::kKeyArgument; }) {
            n = n.substr(0, n.find('<')) + '<' + std::to_string(int{T::kKeyArgument}) + '>';
        }
        return n;
    }();
    return name;
}

} // namespace ninferno::ops::detail::generic::kernel_facts
