// The route analyzer (route_analyzer.h): the one copy of the law, the engine's at T 1-8 (T 9-16 on
// kVerifyChips) and the lab's exams' (`ninferno-serve route-analyzer`,
// ninferno_route_analyzer_host); the comments name the source each input mirrors.
#include "ops/generic/route_analyzer.h"

#include "core/arch_registry.h"
#include "core/device_class.h"
#include "core/dram_latency_facts.h"
#include "core/isa_facts.h"
#include "core/machine_facts.h"
#include "core/mmq_columns.h"
#include "core/sm_rate_facts.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_rmma_decoders.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_table.h"
#include "ops/route_pins.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

namespace ninferno::ops::route_analyzer {
namespace {

// The terms of the price being computed, where explain_ns asks for them (null otherwise): each
// price function names its parts here; nothing in a price reads them.
thread_local std::vector<Term>* g_terms = nullptr;

void note(std::string_view name, double ns) {
    if (g_terms != nullptr) g_terms->push_back({std::string(name), ns});
}

// A round kind's two sides and their composition, `count` times.
void note_round(const char* kind, double count, double sm, double mem, double round) {
    if (g_terms == nullptr || count <= 0) return;
    const std::string head =
        std::string(kind) + " x" + std::to_string(static_cast<long long>(count));
    note(head + " sm", sm);
    note(head + " mem", mem);
    note(head + " round", round);
}

namespace kf = detail::generic::kernel_facts;
using detail::generic::Epilogue;
using detail::generic::WeightCodec;
using kf::KernelFacts;
using kf::LoopCounts;
using kf::PipeCounts;
using kf::PrologueCounts;
using kf::StaticSchedule;

constexpr double kL1MinKib   = 28.0; // SET: the L1 an SM keeps beside its shared memory
constexpr double kPartitions = 4.0;  // tensor partitions of an SM
// Counted: the SASS instructions of one emulated MMA call (sm_70, nvcc 12.8.93,
// generic_gemm_bf16.cu.o mma_bf16_fma_call; #1165).
constexpr double kEmuCall = 551.0;
// Measured (few/bw/emu.cu, Quadro GV100, 24.11): a warp's ns a call with 1 / 2 / 4 independent
// accumulator chains, and the issue cost a call (4 partitions x 1627 MHz / 18.86 calls a us).
constexpr double kEmuLatNs[5] = {0.0, 563.2, 437.0, 437.0, 377.6};
constexpr double kEmuIssue    = 4.0 * 1627.0 / 18.86;
constexpr double kMmqWarps    = 8.0;
constexpr int kMmqTile        = 128;
constexpr int kR8StaticSmem   = 48 * 1024;           // arch_limits.h kStaticSharedBytesPerBlock
constexpr int kVecWarps       = 4;                   // ggml_vec.cu kVecWarps
constexpr int kVecTwinBlocks  = 7;                   // ggml_vec.cu kVecBoundedBlocks
constexpr int kVecKs[]        = {5120, 6144, 17408}; // ggml_vec.cu vec_launch_k
// Of Qwen4's mix on Volta (mix_ns, DECISIONS 400): the reads of shared memory, fitted; and the
// clock the Quadro GV100 of the times ran them at, 1,447 MHz by nvidia-smi, beside the 1,627 of its
// facts.
constexpr double kMixStaged   = 1.52;
constexpr double kMixClock    = 1447.0 / 1627.0;
constexpr int kVoltaCtaRows   = 32;                  // generic_volta_hmma.cuh kCtaRows

// The narrow-load facts per architecture (probe narrow.cu, #1183): a warp load's issue cap at
// (4 B a lane, 4 B stride), a wavefront's clocks, the bank width whose wavefront count matches.
// Equal on every card of an architecture.
struct Narrow {
    std::string_view arch;
    double cap, wf;
    int bank;
};

constexpr Narrow kNarrow[] = {{"70", 1.621, 1.027, 8},
                              {"75", 2.012, 2.000, 8},
                              {"86", 2.000, 1.019, 4},
                              {"89", 2.000, 1.019, 4},
                              {"120a", 2.000, 1.008, 4}};

// The die's DRAM read ceiling per architecture: the most GB/s of any point of the rowprobe run on
// the architecture's reference card over that card's nominal bus (bus_bits x gbps / 8), to 4
// places (tools/bench/rowprobe/runs/rowprobe_<arch>.txt; tools/bench/rowprobe/ceilings.py computes
// it from the runs, its --check ctest holds this table equal to them). GDDR dies
// stream at 0.95 of the bus, GV100's HBM2 at 0.76 (#1219).
struct DramCeiling {
    std::string_view arch;
    double ceil;
};

constexpr DramCeiling kDramCeiling[] = {
    {"70", 0.7608}, {"75", 0.9494}, {"86", 0.9518}, {"89", 0.9499}, {"120a", 0.9467}};

// The bits a weight value of a format takes (format_facts.h), its rmma latency-variant
// threshold class and the formats the law prices.
struct FormatRow {
    QType q;
    std::string_view name;
    double bits;
    // Whether the evidence walk takes the law's order for the format (device_routes). A format
    // no exam scored is only priced: the relative ranker reads the price as an input.
    bool ordered = true;
};

constexpr FormatRow kFormats[] = {
    {QType::GGML_Q4_K, "q4k", 4.5},
    {QType::GGML_Q5_K, "q5k", 5.5},
    {QType::GGML_Q6_K, "q6k", 6.5625},
    {QType::Q8_G32_FP16, "q8", 8.5},
    {QType::GGML_Q3_K, "q3k", 3.4375},
    {QType::GGML_Q2_K, "q2k", 2.625},
    {QType::GGML_IQ4_XS, "iq4xs", 4.25},
    {QType::GGML_IQ4_NL, "iq4nl", 4.5},
    {QType::GGML_IQ3_S, "iq3s", 3.4375},
    {QType::GGML_IQ3_XXS, "iq3xxs", 3.0625},
    {QType::GGML_IQ2_S, "iq2s", 2.5625},
    {QType::GGML_IQ2_XS, "iq2xs", 2.3125},
    {QType::GGML_IQ2_XXS, "iq2xxs", 2.0625},
    {QType::GGML_IQ1_S, "iq1s", 1.5625},
    {QType::GGML_IQ1_M, "iq1m", 1.75},
    {QType::GGML_Q4_0, "q40", 4.5},
    {QType::GGML_Q4_1, "q41", 5.0},
    {QType::GGML_Q5_0, "q50", 5.5},
    {QType::GGML_Q5_1, "q51", 6.0},
    {QType::BF16, "bf16", 16.0},
    {QType::FP8_E4M3FN_ROW_BF16, "fp8", 8.0},
    {QType::FP8_E4M3FN_ROW_F32, "fp8r32", 8.0},
    {QType::NVFP4, "nvfp4", 4.5},
    {QType::Q4_G64_FP16, "q4", 4.25},
    {QType::Q5_G64_FP16, "q5", 5.25},
    {QType::Q6_G64_FP16, "q6", 6.25},
    {QType::MXFP4, "mxfp4", 4.25, false},
    {QType::U4_G128_ZP_FP16, "u4zp", 4.1875, false},
};

const FormatRow* format_row(QType q) {
    for (const FormatRow& f : kFormats)
        if (f.q == q) return &f;
    return nullptr;
}

// supports(): the K a weight of the format must span to be loaded at all.
int format_k(QType q) {
    switch (q) {
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
        return 32;
    case QType::NVFP4:
        return 64;
    default:
        return format_facts(q).block_values == 256 ? 256 : 1;
    }
}

std::optional<WeightCodec> codec_of(QType q) { return format_facts(q).codec; }

// MXFP4 decodes with the FP4 converter on sm_120a and with a byte permute elsewhere, under
// another name in the facts.
std::string rmma_decoder(const Card& card, QType q, int k) {
    const auto c = codec_of(q);
    if (!c) return {};
    const auto d = detail::generic::rmma_decoder_of(*c, k, card.arch != "120a");
    return d.name ? std::string(d.name) : std::string();
}

std::string r8_codec(QType q) {
    const auto c = codec_of(q);
    if (!c) return {};
    return std::string(detail::generic::w4a8_decoder_name(*c));
}

int ggml_type(QType q) { return format_facts(q).ggml_type; }

int epi_of(Epilogue e) { return static_cast<int>(e); }

double lat_bytes(Epilogue e) { return e == Epilogue::SwiGlu ? 4.5 : 5.5; }

// ---- the kernel-facts reads (kf_row: a loop row needs loops > 0) ----
bool has_loop(const KernelFacts& f) { return !f.loop || f.loop->loops > 0; }

double loop_i(const KernelFacts& f, int LoopCounts::* m) { return f.loop ? (*f.loop).*m : 0.0; }

double loop_z(const KernelFacts& f, std::size_t LoopCounts::* m) {
    return f.loop ? static_cast<double>((*f.loop).*m) : 0.0;
}

double sched(const KernelFacts& f, int StaticSchedule::* m) {
    return f.loop && f.loop->schedule ? (*f.loop->schedule).*m : 0.0;
}

double pipe(const KernelFacts& f, int PipeCounts::* m) {
    return f.loop && f.loop->pipes ? (*f.loop->pipes).*m : 0.0;
}

double pro(const KernelFacts& f, int PrologueCounts::* m) {
    return f.prologue ? (*f.prologue).*m : 0.0;
}

std::string mma_shape(const KernelFacts& f) { return f.loop ? f.loop->mma_shape : std::string(); }

// Whether the kernel's MMAs are calls of an emulation (sm_70 without BF16 tensor cores).
bool emulated(const KernelFacts& f) { return mma_shape(f).ends_with(".EMU"); }

// Whether the launch takes the adds instance (RmmaSums 1) of the call's register-MMA kernel:
// launch_rmma_schedule runs it for a min-term decoder at four token tiles or more where the call
// asks for the adds (rmma_add_sums: native BF16 MMA, sm_80 on, outside the invariant and prefill
// profiles; the analyzer prices the decode profile) (#1243).
bool rmma_adds_launched(const Card& c, QType q, int k, int N) {
    const auto codec = codec_of(q);
    return codec && N >= 4 && c.cc >= 80 && detail::generic::rmma_decoder_of(*codec, k).min_term;
}

std::optional<KernelFacts> rmma_row(const Card& c, const std::string& decoder, int A, int B, int M,
                                    int N, int C, Epilogue ep, bool latency, bool adds = false) {
    kf::RmmaKernelKey key;
    key.decoder  = decoder;
    key.warps_m  = A;
    key.warps_k  = B;
    key.m_tiles  = M;
    key.n_tiles  = N;
    key.cluster  = C;
    key.epilogue = epi_of(ep);
    key.latency  = latency;
    key.sums     = adds ? 1 : 0;
    auto r       = kf::rmma_facts(c.arch, key);
    if (r && (!has_loop(*r) || r->registers <= 0 || !r->loop || r->loop->k_iter <= 0 ||
              !r->loop->stream))
        r.reset();
    if (!r && adds) return rmma_row(c, decoder, A, B, M, N, C, ep, latency, false);
    return r;
}

std::optional<KernelFacts> r8_row(const Card& c, const std::string& codec, int Wp, int R, int nt,
                                  Epilogue ep, bool pre) {
    if (codec.empty()) return std::nullopt;
    auto r = kf::r8_facts(c.arch, kf::R8KernelKey{codec, Wp, R, nt, epi_of(ep), pre});
    if (r && (!has_loop(*r) || r->registers <= 0)) r.reset();
    return r;
}

// ---- the board ----
// The die's loaded-latency row: its own run, else the run of the measured die of the same
// architecture with the nearest SM count (a fact of the architecture's memory system carried to
// its siblings, as the rate facts are); nullopt where the architecture has no run.
std::optional<DramLatencyRow> latency_row_of(const std::string& chip, int cc, int sms) {
    if (auto own = dram_latency_row(chip)) return own;
    std::optional<DramLatencyRow> best;
    int best_gap = 0;
    for (const GpuFactsRow& g : gpu_facts_table()) {
        if (g.major * 10 + g.minor != cc || g.chip == chip) continue;
        const auto row = dram_latency_row(g.chip);
        if (!row) continue;
        const int gap = std::abs(g.sms - sms);
        if (!best || gap < best_gap) {
            best     = row;
            best_gap = gap;
        }
    }
    return best;
}

std::optional<Card> card_from(int cc, int sms, double mhz, double bus_bytes_ns,
                              const std::string& chip) {
    const IsaRow* isa = nullptr;
    std::optional<IsaRow> isa_r;
    std::string arch;
    for (const std::string a : {std::to_string(cc), std::to_string(cc) + "a"}) {
        for (const IsaRow& r : isa_facts_table()) {
            if (r.arch == a) {
                isa_r = r;
                arch  = a;
                break;
            }
        }
        if (isa_r) break;
    }
    if (!isa_r) return std::nullopt;
    isa             = &*isa_r;
    const auto rate = sm_rate_row(cc / 10, cc % 10);
    bool snapshot   = false;
    for (const std::string_view a : kf::snapshot_archs()) snapshot = snapshot || a == arch;
    if (!rate || rate->arch != arch || !isa->launch || !isa->launch->node_ns || !snapshot) {
        return std::nullopt;
    }
    Card c;
    set_board_limits(c, cc, sms, mhz, bus_bytes_ns);
    c.arch                              = arch;
    const IsaLaunch& la                 = *isa->launch;
    c.l0                                = rate->dram_stream_latency_ns;
    c.node                              = *la.node_ns;
    c.stream                            = la.stream_ns;
    c.pdl                               = la.node_pdl_ns.has_value();
    c.imma_n                            = isa->imma_narrow_cycles_per_partition;
    c.imma_w                            = isa->imma_wide_cycles_per_partition;
    const std::optional<double>* need[] = {&isa->mma_dependent_latency,
                                           &isa->mma_cycles_per_partition,
                                           &isa->lat_imad,
                                           &isa->l1_latency.w1,
                                           &isa->l2_latency_ns.w1,
                                           &isa->int32_cycles_per_warp_instruction,
                                           &isa->fp32_cycles_per_warp_instruction,
                                           &isa->lat_shfl,
                                           &isa->shared_latency,
                                           &isa->l1_ldg32_cycles_per_sm,
                                           &isa->l2_bytes_per_sm_clock,
                                           &isa->dram_latency.w1,
                                           &isa->l2_latency.w1};
    for (const auto* n : need)
        if (!n->has_value()) return std::nullopt;
    if (!rate->warp_fill_bytes_per_clock) return std::nullopt;
    c.mma_lat  = *isa->mma_dependent_latency;
    c.hmma     = *isa->mma_cycles_per_partition;
    c.lat      = *isa->lat_imad;
    c.fill     = *rate->warp_fill_bytes_per_clock;
    c.l1lat    = *isa->l1_latency.w1;
    c.l2lat_ns = *isa->l2_latency_ns.w1;
    c.int_cyc  = *isa->int32_cycles_per_warp_instruction;
    c.fp_cyc   = *isa->fp32_cycles_per_warp_instruction;
    c.shfl     = *isa->lat_shfl;
    c.smem_lat = *isa->shared_latency;
    c.l1cyc    = *isa->l1_ldg32_cycles_per_sm;
    c.l2bpc    = *isa->l2_bytes_per_sm_clock;
    c.dramlat  = *isa->dram_latency.w1;
    // The L2 round trip of four warps (the stream-k fixup's walk), the one-warp trip where the
    // probe has no w4 row.
    c.l2trip       = isa->l2_latency.w4 ? *isa->l2_latency.w4 : *isa->l2_latency.w1;
    const int lsms = la.sms;
    const std::pair<int, const std::optional<double>*> pts[] = {{1, &la.floor_ns_1},
                                                                {lsms, &la.floor_ns_sms},
                                                                {4 * lsms, &la.floor_ns_4sms},
                                                                {1024, &la.floor_ns_1024},
                                                                {4096, &la.floor_ns_4096}};
    for (const auto& [n, v] : pts)
        if (n > 0 && v->has_value()) c.floor.emplace_back(n, **v);
    std::sort(c.floor.begin(), c.floor.end());
    if (c.floor.size() < 2) return std::nullopt;
    c.run_clk = c.clk;
    for (const GpuFactsRow& row : gpu_facts_table())
        if (isa->sm_clock_mhz_mma && isa->card.ends_with(row.name) && row.sms == isa->sms &&
            row.boost_mhz > 0)
            c.run_clk = c.clk * *isa->sm_clock_mhz_mma / row.boost_mhz;
    const Narrow* nr = nullptr;
    for (const Narrow& x : kNarrow)
        if (x.arch == arch) nr = &x;
    if (nr == nullptr) return std::nullopt;
    c.nr_cap  = nr->cap;
    c.nr_wf   = nr->wf;
    c.nr_bank = nr->bank;
    const DramCeiling* dc = nullptr;
    for (const DramCeiling& x : kDramCeiling)
        if (x.arch == arch) dc = &x;
    if (dc == nullptr) return std::nullopt;
    c.ceil = dc->ceil;
    const auto lat = latency_row_of(chip, cc, sms);
    if (!lat) return std::nullopt;
    for (const DramLatencyPoint& p : lat->points) c.latency.emplace_back(p.share, p.ns);
    c.visit = lat->visit;
    c.p_sm  = rate->bytes_per_clock_free * c.clk;
    if (!(c.p_sm > 0)) return std::nullopt; // no SM rate fact: no price, never an infinite one
    if (isa->cluster && isa->cluster->sms > 0) {
        for (const int C : {2, 8}) {
            const IsaClusterSize* f = isa->cluster->size(C);
            if (!f || !f->sync_ns || !f->rank_ns_s1 || !f->rank_ns_s2 || !f->slots) continue;
            (C == 2 ? c.cluster2 : c.cluster8) = Card::ClusterSize{
                *f->sync_ns, *f->rank_ns_s1, *f->rank_ns_s2, *f->slots / isa->cluster->sms};
        }
    }
    return c;
}

// ---- shared terms ----
double occupancy(const Card& c, double warps, double regs, double smem = 0.0) {
    const long long unit = static_cast<long long>(std::ceil(regs * 32.0 / 256.0) * 256.0);
    const long long by_regs =
        unit > 0 ? (c.regs_sm / unit) / static_cast<long long>(warps) : 1LL << 30;
    double lim = static_cast<double>(
        std::min<long long>({by_regs, c.thr_sm / static_cast<long long>(warps * 32),
                             static_cast<long long>(c.blk_sm)}));
    if (smem > 0) lim = std::min(lim, std::floor(c.smem_sm / (smem + c.smem_res)));
    return std::max(lim, 1.0);
}

double launch_ns(const Card& c, const Settings& s, double ctas) {
    const auto& fl = c.floor;
    const double n = std::max(ctas, 1.0);
    const auto& a  = fl[fl.size() - 2];
    const auto& b  = fl.back();
    double f       = b.second + (n - b.first) * (b.second - a.second) / (b.first - a.first);
    for (std::size_t i = 0; i + 1 < fl.size(); ++i) {
        if (n <= fl[i + 1].first) {
            f = fl[i].second + (fl[i + 1].second - fl[i].second) * (n - fl[i].first) /
                                   (fl[i + 1].first - fl[i].first);
            break;
        }
    }
    const double base = s.launch == LaunchMode::Stream && c.stream ? *c.stream : c.node;
    return base + std::max(f - fl.front().second, 0.0);
}

double second_kernel(const Card& c) { return c.stream ? *c.stream : c.node; }

double window(const Card& c, double bw) {
    return c.l0 + std::max(bw - 512.0, 0.0) / c.fill / c.clk;
}

bool latency_launched(const Card& c, Epilogue ep, int A, int B, int M, double n,
                      const KernelFacts& plain, const std::optional<KernelFacts>& lat, int C) {
    if (!lat || c.bpc < lat_bytes(ep) || c.cc < 75) return false;
    if (ep == Epilogue::SwiGlu && c.cc < 80 && A * B * 32 > 128) return false;
    const double warps = A * B;
    const double var   = occupancy(c, warps, lat->registers),
                 pla   = occupancy(c, warps, plain.registers);
    if (var >= pla) return true;
    const double ctas = std::ceil(n / (16.0 * M * A)) * C;
    return std::ceil(ctas / (var * c.sms)) <= std::ceil(ctas / (pla * c.sms));
}

double price_rmma(const Card& c, const Settings& s, const KernelFacts& r, double n, double k,
                  double T, double pitch, int M, int N, int A, int B, int C, bool issue,
                  double sets, bool finite_launch) {
    const double sms = c.sms, clk = c.clk, bus = c.bus;
    const double passes   = std::ceil(T / (8.0 * N));
    const double rows_cta = 16.0 * M * A, warps = A * B;
    const double ctas  = std::ceil(n / rows_cta) * passes * C;
    // A launch of C-CTA clusters holds fewer CTAs than a plain one (a cluster lives in one GPC; 2
    // an SM on GB20x whatever the threads): the cluster facts' slots an SM over this board's SMs,
    // in whole clusters (the nearest: the RTX 5090's 328 CTAs at C 8 give the RTX 5070 Ti 17
    // clusters, 136 CTAs, as its own launch holds), as CTAs an SM (#1228, #1234).
    const Card::ClusterSize* cl = C > 1 ? c.cluster(C) : nullptr;
    const double whole =
        cl ? C * std::max(1.0, std::floor(cl->slots_sm * sms / C + 0.5)) / sms : 0.0;
    const double occ =
        cl ? std::min(occupancy(c, warps, r.registers), whole) : occupancy(c, warps, r.registers);
    const double kiter = loop_i(r, &LoopCounts::k_iter), slots = sms * occ;
    const double trips = k / (B * C * kiter);
    const double nfull = std::floor(ctas / slots);
    const double tail  = ctas - nfull * slots;
    const double cp    = ctas / passes;
    const double share =
        passes > 1 ? std::min(std::max((slots - cp) / std::max(ctas - cp, 1e-9), 0.0), 1.0) : 1.0;
    const double bcta  = n * pitch * (1.0 + (passes - 1.0) * (1.0 - share)) / ctas;
    // The cN epilogue (generic_gemm.cuh): two cluster.sync() and rank 0's reads of the C - 1
    // other ranks' partials, one rank after another (#pragma unroll 1), of `sets` weight sets.
    const double out = c.lat * sched(r, &StaticSchedule::outside_stall) / clk +
                       (cl ? 2.0 * cl->sync + (C - 1) * (sets > 1.5 ? cl->rank2 : cl->rank1) : 0.0);
    const double red        = (passes - 1.0) / passes;
    const double st         = sched(r, &StaticSchedule::stall_sum) / clk;
    const double tot        = loop_i(r, &LoopCounts::total);
    const bool emu_mma      = emulated(r);
    const double mma        = loop_i(r, &LoopCounts::mma);
    const double emu        = emu_mma ? mma * kEmuIssue : 0.0;
    const double w_lat =
        emu_mma ? mma * kEmuLatNs[std::min(4, static_cast<int>(M * N * sets))] : 0.0;
    const double iint = loop_i(r, &LoopCounts::int_alu);

    // The round law (#1291 step 3). A round is a closed queue: each resident warp keeps one K
    // trip's weight bytes in flight. A warp's trip takes its own chain (the static stall clocks)
    // plus what its exposed weight waits leave of the loaded DRAM latency: a wait whose load was
    // issued `gap` stall clocks before it exposes L(x) - gap (kernel facts wglb_waits, wglb_gap);
    // the SM's issue and its DRAM rate P bound the trip too. The round's SMs then ask
    // S x cps x W x b x pattern(cps) / trip bytes a ns, which the die serves up to its ceiling;
    // the latency L rises with the share x the round holds (the die's latload curve), so the
    // share is the fixed point x = min(ceil, demand(x) / bus), found by bisection (one root while
    // the demand falls with x faster than x rises: the curves' small dips keep it so). The round
    // takes
    // its bytes at that share, and the code outside the loop once a CTA, hidden under the other
    // resident CTAs' loops but one CTA's (r8's rule, #1207).
    const kf::StreamCounts& wl = *r.loop->stream;
    const double chain         = st + w_lat;
    const double gap           = wl.gap / clk;
    // The rows a round's SMs keep open (the pattern's DRAM penalty, g) and a K step's wait for
    // its bytes of every row of the round at the bus rate over the warps on K (the wave term) stay
    // as they were priced: the round law replaces the composition only.
    const auto pattern = [&](double cps) {
        return std::pow(std::max(1.0, cps * rows_cta * pitch / c.l1), s.g);
    };
    const bool finite_grid = finite_launch && !cl;
    const auto trip_at = [&](double cps, double nc, double x) {
        const double b  = bcta / (trips * warps); // a warp's weight bytes a trip
        const double cm = std::max(cps, 1.0);
        // The waits' gap is their sum (wglb_gap): one wait issued long before its use can
        // cover another's latency here, a lower bound on the exposure (per-wait clamp: #1310).
        const double dependency = chain + std::max(0.0, wl.waits * c.latency_ns(x) - gap);
        const double wave       = nc * bcta / bus / static_cast<double>(B) / trips;
        // With one warp on K the wave already covers the whole row. Test
        // partial overlap with the memory dependence in that warp's chain.
        const double tau = finite_grid && B == 1 ? std::hypot(dependency, wave) : dependency + wave;
        const double issued =
            std::max({red * cps * warps * iint / kPartitions / clk,
                      issue ? cps * warps * tot / kPartitions / clk : 0.0,
                      emu > 0 ? cm * warps * (tot + emu) / kPartitions / clk : 0.0});
        const double sm_rate = cps * warps * b / c.p_sm;
        return std::max({tau, issued, sm_rate});
    };
    // The die serves a weight row's visit as whole line transactions (lineprobe, #1291): the
    // round's CTA visits a row B x 4 x (a lane's load bytes) at a time (its B warps on K take
    // adjacent K steps, a quad of 4 lanes a row, the SASS's weight loads in flight), and the die's
    // visit curve caps the ceiling at that share. A kernel whose weights load by plain LDG (the
    // ggml decoders: no streamed-load facts) visits with a lane's mean LDG bytes from its loop's
    // facts: on GB203 Q4_K SwiGLU 12288 x 4096 at T 8 w2x2 (85-B visit) runs 84.7 us against
    // w1x8's 75.1 (341 B) on the same code, which an uncapped price called a tie.
    const double ldg_n      = loop_i(r, &LoopCounts::ldg);
    const double lane_bytes = wl.loads > 0
                                  ? static_cast<double>(wl.bytes) / static_cast<double>(wl.loads)
                              : ldg_n > 0.0 ? loop_z(r, &LoopCounts::ldg_bytes) / ldg_n / 32.0
                                            : 0.0;
    double visited          = B * 4.0 * lane_bytes;
    if (finite_grid) {
        // Average bytes per instruction can undercount the distinct 32-byte
        // sectors served together. Try half a K iteration, up to one cache line.
        const double row_step = (pitch / sets / k) * (kiter / 2) * B;
        visited = std::max(visited, std::min(128.0, 32.0 * std::ceil(row_step / 32.0)));
    }
    const double cap    = c.ceil * (lane_bytes > 0.0 ? visit_share(c.visit, visited) : 1.0);
    const auto share_of = [&](double cps, double nc) {
        const double b   = bcta / (trips * warps);
        const auto gives = [&](double x) {
            return std::min(cap, (nc / cps) * cps * warps * b * pattern(cps) / trip_at(cps, nc, x) /
                                     bus);
        };
        double lo = 0.0, hi = cap;
        if (gives(hi) >= hi) return hi;
        for (int i = 0; i < 48; ++i) {
            const double mid              = 0.5 * (lo + hi);
            (gives(mid) >= mid ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    };
    const auto sides = [&](double cps, double nc, double o) {
        const double x = share_of(cps, nc);
        return std::pair{nc * bcta * pattern(cps) / (x * bus), o / std::max(cps, 1.0)};
    };
    const auto rnd = [&](double cps, double nc, double o) {
        const auto [bytes, outside] = sides(cps, nc, o);
        return bytes + outside;
    };
    const auto part = [&](double x) { return std::max(std::min(std::ceil(x / sms), occ), 1.0); };
    const double ln = launch_ns(c, s, ctas);
    if (g_terms != nullptr) {
        note("launch", ln);
        note("ctas", ctas);
        note("ctas an SM", occ);
        note("warp chain (stall clocks)", chain);
        note("K trips a warp", trips);
        note("weight bytes a warp a trip", bcta / (trips * warps));
        note("weight bytes a CTA", bcta);
        note("exposed weight waits a trip", wl.waits);
        note("their load-to-wait gap (ns)", gap);
        note("code outside the loop", out);
        const auto noted = [&](const char* kind, double count, double cps, double nc) {
            const double x              = share_of(cps, nc);
            const auto [bytes, outside] = sides(cps, nc, out);
            note(std::string(kind) + " share of the bus", x);
            note(std::string(kind) + " loaded latency (ns)", c.latency_ns(x));
            note(std::string(kind) + " warp trip (ns)", trip_at(cps, nc, x));
            note_round(kind, count, outside, bytes, bytes + outside);
        };
        if (nfull < 1) {
            noted("round (partial)", 1, part(ctas), tail);
        } else {
            noted("round (full)", nfull, occ, slots);
            if (tail > 0) noted("round (tail)", 1, part(tail), tail);
        }
    }
    if (finite_grid) {
        // A short grid must expose one prologue and drain. Over a long grid, allow
        // the resident CTAs to hide each other's outside-loop work, including a thin
        // final round. Cluster barriers and rank reads keep their original price.
        const double rounds  = nfull + (tail > 0 ? 1 : 0);
        const double full_ns = nfull > 0 ? nfull * rnd(occ, slots, 0) : 0;
        const double last_ns = tail > 0 ? rnd(part(tail), tail, 0) : 0;
        return ln + full_ns + last_ns + out * std::max(1.0, rounds / occ);
    }
    if (nfull < 1) return ln + rnd(part(ctas), tail, out);
    return ln + rnd(occ, slots, out) + (nfull - 1.0) * rnd(occ, slots, out) +
           (tail > 0 ? rnd(part(tail), tail, out) : 0.0);
}

// ---- a register-MMA call as a closed network of queues ----
//
// The round law above takes the longest of a round's sides, so a tile's price does not move with
// the columns in it, and calls of 9 to 32 columns cost 1.3-1.9 times what it says. Here a warp's
// trip of the K loop is a lap past six stations: the tensor cores and the dispatch port of its SM
// partition, the SM's L1, the SM's port to the L2, the card's DRAM, and the DRAM banks of its
// CTA's rows. No warp leaves the ring before its CTA ends, so of W warps at a station that works D
// for each, one stays there R = D (1 + (W - 1) R / t), t being the lap (the mean value analysis of
// a closed network, Schweitzer's approximation), and no lap is shorter than W D. The lap is the
// sum of the stays, of the stall clocks the static schedule has beside the warp's own work (none
// where its work at the pipes is longer than they are: a warp waits for nothing less than no time),
// and of the loads it waits for one after another (loads_in_line).
//
// The tensor cores put the warps out of step. While they are held a share phi of the lap, that
// share of the activations an SM's CTAs could have taken from each other's lines in the L1 comes
// from the L2 again (counted, RTX 3090, T 8: phi 0.21 / 0.39 / 0.75 at n1 / n2 / n4 w1x4, read
// again 0.03 / 0.28 / 0.72), and that share of a weight row's pieces opens the row anew.
//
// Fitted: the two below, over the fastest schedule of each raced call at 1 to 32 columns, eight
// boards (RTX 2080 Ti, 3060, 3090, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti, 5090), Q4, BF16 and
// ggml's Q4_K, Q5_K, Q6_K, IQ2_XXS and IQ3_XXS (DECISIONS 450). The rest are facts of the board and
// of the kernel.
constexpr double kRowCycleNs = 42.0; // a DRAM bank's time for one opening of a row
constexpr double kRowMerge   = 0.5;  // a row's other pieces read at one opening, by the free banks

// What a call takes beside an empty kernel's launch and the law of its family, raced as a round
// runs it, behind what pushes its code and its weight out of the caches: the same from 2 to 50 MB
// of weight. An RTX 40 takes about 1 us at 6 MB and less and nothing above, an RTX 50 none: no rows
// (DECISIONS 450).
struct CallStart {
    int cc;
    double r8_ns, rmma_ns;
};

constexpr CallStart kCallStart[] = {{75, 4000.0, 2700.0}, {86, 1950.0, 1500.0}};

CallStart call_start(const Card& c) {
    for (const CallStart& row : kCallStart)
        if (row.cc == c.cc) return row;
    return {c.cc, 0.0, 0.0};
}

constexpr double kRowPageBytes = 8192.0; // the consecutive bytes that lie in one open DRAM row
constexpr double kL2Held       = 0.7;    // of the L2, what a call's weight or its spills may fill

// Whether the law was scored on the call's weights (the engine's own formats, and ggml's blocks
// where the snapshot has their chain: 560,000 raced calls and the exact experts of a mixture,
// DECISIONS 317) and on its kernel (sm_70 has other ones).
bool queue_scored(const Card& c, QType q, const KernelFacts& r) {
    if (c.cc < 75 || !r.loop || !r.loop->stream || emulated(r)) return false;
    return q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16 ||
           q == QType::BF16 || (is_ggml_block(q) && r.loop->stream->chain);
}

// The loads of a K trip that wait for the DRAM one after another: a lone warp's trip beside its
// stall clocks, in unloaded latencies (512 rows at K 4096 and 12288, T 8, w4x1). Two, a wait for
// each half trip, whatever waits the loop has beside them (RTX 4070 Ti SUPER 2.0-2.1; the RTX 5070
// Ti's Q4 2.4 at six waits); BF16 has a third on sm_120a (3.0). There Q5 and Q6 load their planes
// in turn, too: 5.4. The kernels of ggml's blocks read more planes, in as many ways as there are
// blocks and generations: theirs is read off their code (kernel_facts weight_chain).
double loads_in_line(const Card& c, QType q, const kf::StreamCounts& stream) {
    const double waits = stream.waits;
    if (is_ggml_block(q) && stream.chain) return *stream.chain / 100.0;
    if (q == QType::BF16) return std::min(waits, 3.0);
    if (c.cc >= 120 && (q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16)) return 5.0;
    return std::min(waits, 2.0);
}

// The memory a price by numbers alone does not carry (card_of's last form): that of the facts row
// with these numbers, else two GB/s a bank, as the GDDR6 and GDDR7 boards have, and no L2.
struct RowMemory {
    double banks = 0, l2 = 0;
};

int row_banks(const GpuFactsRow& row) {
    return detail::generic::ring_dram_banks(
        row.bus_bits,
        dram_channel_bits(row.memory_type, static_cast<int>(std::lround(row.gbps * 5e5))));
}

RowMemory memory_of(const Card& c) {
    if (c.banks > 0) return {static_cast<double>(c.banks), c.l2};
    for (const GpuFactsRow& row : gpu_facts_table())
        if (row.major * 10 + row.minor == c.cc && row.sms == static_cast<int>(c.sms) &&
            std::abs(row.bus_bits * row.gbps / 8.0 / c.bus - 1.0) < 0.005)
            return {static_cast<double>(row_banks(row)), row.l2_mib * 1024 * 1024};
    return {c.bus / 2.0, 0.0};
}

double price_rmma_queue(const Card& c, const Settings& s, const KernelFacts& r, QType q, double n,
                        double k, double T, double pitch, int M, int N, int A, int B, int C,
                        double sets) {
    const RowMemory memory = memory_of(c);
    const double clk = c.run_clk, warps = A * B, rows = 16.0 * M * A;
    const double passes = std::ceil(T / (8.0 * N));
    const double pass = std::ceil(n / rows) * C, ctas = pass * passes; // CTAs
    // The slots of a launch: price_rmma's, a cluster's whole clusters.
    const Card::ClusterSize* cl = C > 1 ? c.cluster(C) : nullptr;
    double occ                  = occupancy(c, warps, r.registers);
    if (cl)
        occ = std::min(occ, C * std::max(1.0, std::floor(cl->slots_sm * c.sms / C + 0.5)) / c.sms);
    const double slots = c.sms * occ, full = std::floor(ctas / slots), tail = ctas - full * slots;

    // A warp's work a trip.
    const double kiter = loop_i(r, &LoopCounts::k_iter), trips = k / (B * C * kiter);
    const double ints = loop_i(r, &LoopCounts::int_alu), fps = loop_i(r, &LoopCounts::fp_alu);
    const double tensor = loop_i(r, &LoopCounts::mma) * c.hmma / clk;
    const double port =
        (ints * c.int_cyc + fps * c.fp_cyc + (loop_i(r, &LoopCounts::total) - ints - fps)) / clk;
    const double spill  = loop_z(r, &LoopCounts::local_bytes);
    const double loaded = loop_z(r, &LoopCounts::ldg_bytes) + loop_z(r, &LoopCounts::ld_bytes);
    const double lines  = (loaded + spill) * c.l1cyc / 128.0 / clk;
    const double weight = rows * pitch / C / (trips * warps); // bytes, as the next
    const double act    = kiter * 2.0 * T / passes;
    // Of one weight row: a load's part, half a trip's (all of it in BF16, whose lanes load 16 B).
    const double loads = q == QType::BF16 ? 1.0 : 2.0;
    const double piece = kiter / loads * (pitch / sets / k);
    const double chain = std::max(0.0, sched(r, &StaticSchedule::stall_sum) / clk - tensor - port);
    const double waits = loads_in_line(c, q, *r.loop->stream);
    const double out   = (sched(r, &StaticSchedule::outside_stall) +
                        c.shfl * sched(r, &StaticSchedule::outside_waits)) /
                           clk +
                       (cl ? 2.0 * cl->sync + (C - 1) * (sets > 1.5 ? cl->rank2 : cl->rank1) : 0.0);

    // A round of `nc` CTAs, `cps` an SM, that take the share `dram` of their weight from the DRAM
    // and the rest from the L2; `outside`: the code beside the loop, a trip's part of it.
    const double pages = std::max(1.0, kRowPageBytes * sets / pitch); // weight rows in one page
    const auto round   = [&](const char* kind, double count, double cps, double nc, double dram,
                           double outside) {
        const double W = cps * warps, all = nc * warps;
        const double most =
            std::max(loads * B * pages - 1.0, 1e-9); // a CTA's other pieces of one open row
        const double free = pages * memory.banks / (nc * M * A * sets);
        const double some = most * (1.0 - std::exp(-kRowMerge * free * std::sqrt(B) / most));
        const double lost =
            spill * (1.0 - std::min(1.0, kL2Held * memory.l2 / std::max(all * spill, 1.0)));
        const std::array<double, 6> at = {W / kPartitions, W / kPartitions, W, W, all, double(B)};
        const double base =
            chain + waits * (dram > 0 ? c.latency.front().second : c.l2lat_ns) + outside;
        const auto works = [&](double t) {
            const double phi   = std::min(1.0, tensor * at[0] / t);
            const double fresh = act * (1.0 / cps + (1.0 - 1.0 / cps) * phi);
            // The bus and the row openings overlap in part: the root of the squares of their times.
            const double x =
                memory.banks * piece * (1.0 + some * (1.0 - phi)) / (kRowCycleNs * c.bus);
            return std::array<double, 6>{tensor,
                                         port,
                                         lines,
                                         (weight + fresh + spill) / c.l2bpc / clk,
                                         (dram * weight + lost) /
                                             (c.bus * c.ceil * x / std::hypot(1.0, x)),
                                         2.0 * kRowCycleNs * std::min(dram, 1.0)};
        };
        // The lap a warp makes among warps whose laps take t: no work grows with t, so the lap
        // falls as t rises, and one t is its own lap.
        const auto lap = [&](double t) {
            const auto work = works(t);
            double sum = base, least = 0;
            for (std::size_t i = 0; i < work.size(); ++i) {
                const double open = 1.0 - std::max(0.0, at[i] - 1.0) * work[i] / t;
                if (open <= 0) return std::numeric_limits<double>::infinity();
                sum += work[i] / open;
                least = std::max(least, work[i] * at[i]);
            }
            return std::max(sum, least);
        };
        double lo = std::max(tensor * at[0], 1e-3), hi = std::max(base, 0.0);
        const auto widest = works(lo);
        for (std::size_t i = 0; i < widest.size(); ++i) hi += widest[i] * std::max(at[i], 1.0);
        hi *= 2.0;
        for (int i = 0; i < 60; ++i) {
            const double mid           = 0.5 * (lo + hi);
            (lap(mid) > mid ? lo : hi) = mid;
        }
        const double t = 0.5 * (lo + hi);
        if (g_terms != nullptr) {
            constexpr std::string_view kStations[] = {
                "tensor cores", "dispatch port", "L1", "port to the L2", "DRAM", "a row's bank"};
            const auto work = works(t);
            note(std::string(kind) + " warp trip (ns)", t);
            for (std::size_t j = 0; j < work.size(); ++j)
                note(std::string(kind) + " held: " + std::string(kStations[j]),
                       work[j] * at[j] / t);
            note_round(kind, count, trips * (t - outside), trips * outside, trips * t);
        }
        return trips * t;
    };

    // The CTAs that hold a call's first read of the weight; the later ones find it in the L2 where
    // it fits there.
    const double first = std::max(pass, std::min(slots, ctas));
    const double again = pass * rows * pitch / C < kL2Held * memory.l2 ? 0.0 : 1.0;
    const bool later   = ctas > first + 0.5;
    const double begin = std::min(full, first / slots); // rounds
    const double start = call_start(c).rmma_ns;
    double ns          = launch_ns(c, s, ctas) + start;
    if (g_terms != nullptr) {
        note("launch", ns - start);
        note("the call beside it", start);
        note("ctas", ctas);
        note("ctas an SM", occ);
        note("K trips a warp", trips);
        note("code outside the loop", out);
    }
    if (full > 0)
        ns += begin * round("round (first read)", begin, occ, slots, pass / first, out / trips);
    if (full > begin)
        ns += (full - begin) *
              round("round (read again)", full - begin, occ, slots, again, out / trips);
    if (tail > 0) {
        const double cps = std::max(1.0, std::min(std::ceil(tail / c.sms), occ));
        ns += round("round (last)", 1, cps, tail, later ? again : pass / first, 0.0);
    }
    return ns + (tail > 0 ? out : 0.0);
}

// The wavefronts of a warp's lookup in a table of `entries` in shared memory. A pass reads as many
// lanes as 128 bytes hold, from 32 banks of 4 bytes; the lanes' entries have nothing to do with
// each other, so several fall into one bank and each row of it takes a wavefront. The mean of 512
// draws of a fixed generator (xorshift64). Counters of an RTX 2080 Ti: 5.84 a lookup of IQ2_XXS
// (here 5.8), 3.15 of IQ3_XXS (3.1).
double lookup_wavefronts(int entries, int bytes) {
    constexpr int kDraws = 512, kBank = 4, kBanks = 32;
    const int lanes = std::min(32, kBank * kBanks / bytes);
    std::uint64_t x = 88172645463325252ULL;
    int sum         = 0;
    for (int draw = 0; draw < kDraws; ++draw) {
        std::array<std::uint64_t, kBanks> rows{}; // of 8 KiB, the widest table
        for (int lane = 0; lane < lanes; ++lane) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            const auto entry = static_cast<int>((x >> 20) % static_cast<unsigned>(entries));
            for (int word = entry * bytes / kBank; word < (entry + 1) * bytes / kBank; ++word)
                rows[static_cast<std::size_t>(word % kBanks)] |= 1ULL << (word / kBanks);
        }
        int most = 0;
        for (const std::uint64_t bank : rows) most = std::max(most, std::popcount(bank));
        sum += most;
    }
    return static_cast<double>(sum) / kDraws * (32 / lanes);
}

// A codebook block's table (IQ1 to IQ3); no bytes where the block has none.
struct Codebook {
    int bytes         = 0;
    int weights       = 0; // one lookup decodes
    double wavefronts = 0; // of a warp's lookup
};

Codebook codebook_of(QType q) {
    static const std::map<QType, Codebook> table = [] {
        const auto book = [](int entries, int bytes, int weights) {
            return Codebook{entries * bytes, weights, lookup_wavefronts(entries, bytes)};
        };
        return std::map<QType, Codebook>{
            {QType::GGML_IQ1_S, book(2048, 4, 8)},  {QType::GGML_IQ1_M, book(2048, 4, 8)},
            {QType::GGML_IQ2_XXS, book(256, 8, 8)}, {QType::GGML_IQ2_XS, book(512, 8, 8)},
            {QType::GGML_IQ2_S, book(1024, 8, 8)},  {QType::GGML_IQ3_XXS, book(256, 4, 4)},
            {QType::GGML_IQ3_S, book(512, 4, 4)}};
    }();
    const auto it = table.find(q);
    return it == table.end() ? Codebook{} : it->second;
}

int mmq_j(double T) { return T <= 16 ? 16 : T <= 32 ? 32 : T <= 64 ? 64 : 128; }

bool mmq_takes(const Call& call) {
    return call.n % ggml_mmq::kRowMultiple == 0 && call.k % ggml_mmq::kKMultiple == 0;
}

double mmq_fixup_ns(const Card& c, const Settings& s, const mmq_columns::ColumnLaunch& l, int j) {
    if (!l.fixup) return 0.0;
    const double ctas =
        std::min(std::max(l.split_tiles * (kMmqTile / 32), 1), static_cast<int>(c.sms));
    const double bytes_ns =
        (l.partials + 2.0 * l.split_tiles) * kMmqTile * j * 4.0 / (c.l2bpc * ctas * c.clk);
    const double walk_ns = l.rounds > 0 ? (l.rounds + 1) * c.l2trip / c.clk : 0.0;
    return launch_ns(c, s, static_cast<double>(l.blocks) * (kMmqTile / 32)) +
           std::max(bytes_ns, walk_ns);
}

double price_mmq(const Card& c, const Settings& s, const KernelFacts& r, double n, double k,
                 double T, double bits, double sets, Epilogue ep, int j) {
    const double sms = c.sms, clk = c.clk, bus = c.bus;
    const auto quant = [&](double ctas, double out_per_value) {
        return launch_ns(c, s, ctas) + c.l0 + second_kernel(c) +
               T * k * (2.0 + out_per_value) / (c.l2bpc * std::min(ctas, sms) * clk);
    };
    const double out   = c.lat * sched(r, &StaticSchedule::outside_stall) / clk;
    const double pre   = quant(T * std::ceil(k / 512.0), 288.0 / 256.0);
    const double nt    = std::ceil(n / 128.0);
    const auto launch  = mmq_columns::launch_of(static_cast<int>(n), static_cast<int>(k),
                                                static_cast<int>(T), j, static_cast<int>(sms));
    const double ctas  = launch.blocks;
    const double per   = launch.units * sets / std::ceil(ctas / sms);
    const double cyc   = mma_shape(r).find("16832") != std::string::npos ? *c.imma_w : *c.imma_n;
    const double chain = (sched(r, &StaticSchedule::stall_sum) +
                          pipe(r, &PipeCounts::sb_waits_shared) * c.smem_lat) /
                         clk;
    const double issue =
        std::max(kMmqWarps * loop_i(r, &LoopCounts::mma) * cyc / kPartitions / clk, chain);
    const double resident = launch.split ? ctas : std::min<double>(launch.tiles, std::floor(sms));
    const double weight_tiles =
        std::min(resident, std::ceil(nt * std::max(1.0, std::ceil(k / 256.0)) / launch.units));
    const double l2_ns     = resident * (4096.0 * bits + j * 288.0) / (c.l2bpc * resident * clk);
    const double load      = std::max(4096.0 * bits * weight_tiles / bus, l2_ns) + c.dramlat / clk;
    // A tile's load and its MMAs overlap in part across the CTA's eight warps: a unit costs
    // hypot(issue, load), the composition the vector kernels and the rmma rounds use (02.12). The
    // form is a selection by measurement among the three compositions, not derived: the sum
    // over-priced mmq 5-28 % against rmma at T 9-16; the full overlap (max) under-priced it on the
    // large calls (the 248320 x 4096 head at T 16 picked mmq at 1.05-1.12x rmma's time on four
    // dies). hypot: the T 9-16 exam of eight dies at or below the tables but GA106 (held), the
    // head right on every die, the T 1-8 regret unchanged on every chip (a few picks move: GB206
    // iq2xxs 28672 x 8192 at T 8 goes from rmma to mmq).
    const double unit      = per * (s.mmq_apart ? issue + load : std::hypot(issue, load));
    const double epi_bytes = n * T * (4.0 * sets + 2.0 + (ep == Epilogue::AddResidual ? 2.0 : 0.0));
    const double epi =
        launch_ns(c, s, std::ceil(n / 1024.0) * T) + epi_bytes / (c.l2bpc * sms * clk);
    const double fix = mmq_fixup_ns(c, s, launch, j);
    if (g_terms != nullptr) {
        note("pre-pass (quantizer)", pre);
        note("weight sets (a launch each)", sets);
        note("launch", launch_ns(c, s, ctas));
        note("waves", std::ceil(ctas / sms));
        note("unit: issue", issue);
        note("unit: load", load);
        note("units a wave", per);
        note("code outside the loop", out);
        note("stream-k fixup", fix);
        note("epilogue kernel", epi);
    }
    return pre +
           sets * (launch_ns(c, s, ctas) + fix + std::ceil(ctas / sms) * (unit / sets + out)) + epi;
}

// The board as r8 and vec price it: a step's time at the clock its SMs run at, as the register
// MMA's queues have it; an order at the boost clock the ranking was fitted on
// (Settings::queue_law).
Card clocked(const Card& c, const Settings& s) {
    Card at = c;
    if (s.queue_law) at.clk = c.run_clk;
    return at;
}

double price_r8(const Card& c, const Settings& s, const KernelFacts& r, double n, double k,
                double T, double bits, double sets, int Wp, int R, double act, double smem,
                bool finite_launch, const Codebook& book) {
    const double sms = c.sms, clk = c.clk, bus = c.bus, pitch = sets * k * bits / 8.0;
    const auto quant = [&](double ctas, double out_per_value) {
        return launch_ns(c, s, ctas) + c.l0 + second_kernel(c) +
               T * k * (2.0 + out_per_value) / (c.l2bpc * std::min(ctas, sms) * clk);
    };
    const double pre   = quant(std::ceil(T * k / 8192.0), 1.0 + 8.0 / 32.0);
    const double out   = c.lat * sched(r, &StaticSchedule::outside_stall) / clk;
    const double ctas  = std::ceil(n / static_cast<double>(Wp * R));
    const double slots = sms * occupancy(c, Wp, r.registers, smem);
    const double trips = k / std::max(loop_i(r, &LoopCounts::k_iter), 1.0);
    const double gw    = pro(r, &PrologueCounts::loop_global_waits);
    const double trip  = sched(r, &StaticSchedule::stall_sum) / clk +
                        gw * window(c, loop_z(r, &LoopCounts::ldg_bytes) / std::max(gw, 1.0));
    double chain = trips * trip;
    if (T <= 1) {
        chain += k / 1024.0 / Wp *
                 (pro(r, &PrologueCounts::stall_sum) / clk +
                  pro(r, &PrologueCounts::global_waits) * c.l2lat_ns);
    }
    const double rounds = std::ceil(ctas / slots);
    const double last   = ctas - (rounds - 1) * slots;
    // A round's weights at the bus and its warps' L1 requests on the SMs the round fills: the
    // activation's, one wavefront each, and in a step's price the codebook's lookups
    // (Settings::queue_law; the stored ranking was fitted on the price without them).
    const double lookups =
        s.queue_law && book.bytes > 0
            ? R * sets * loop_i(r, &LoopCounts::k_iter) / (32.0 * book.weights) * book.wavefronts
            : 0.0;
    const auto dram = [&](double nc) { return nc * Wp * R * pitch / bus; };
    const auto l1   = [&](double nc) {
        return nc * Wp * trips * (act + lookups) * c.nr_wf / (std::min(nc, sms) * clk);
    };
    // The code outside the loop once a CTA, but with several CTAs an SM one CTA's epilogue runs
    // under the others' loops: a round's chain carries out / (the CTAs the round puts on an SM, at
    // most the occupancy) (#1207, #1219).
    const auto rnd = [&](double nc) {
        const double here = std::max(1.0, std::min(std::ceil(nc / sms), slots / sms));
        return std::hypot(chain + out / here, dram(nc));
    };
    // Two bounds (#1287): the warps' chain against the weights, round by round; and the load path,
    // which the weights' DRAM bytes and the activation's L1 requests share: their totals
    // over the launch compose by hypot (ncu, GA102 / AD104 at T 2 / 4: each one's busy share of the
    // call is its hypot share, e.g. RTX 3090 T 2 DRAM 72 % with L1 65 %).
    const double start = s.queue_law ? call_start(c).r8_ns : 0.0; // a step's price, as the lookups
    const double lat = (rounds - 1) * rnd(slots) + rnd(last);
    const double mem =
        std::hypot((rounds - 1) * dram(slots) + dram(last), (rounds - 1) * l1(slots) + l1(last));
    if (g_terms != nullptr) {
        note("launch", launch_ns(c, s, ctas));
        note("the call beside it", start);
        note("pre-pass (quantizer)", T <= 1 ? 0.0 : pre);
        note("rounds", rounds);
        note("warp chain", chain);
        note("code outside the loop", out);
        note("chain bound (rounds of hypot(chain, DRAM))", lat);
        note("load path: DRAM", (rounds - 1) * dram(slots) + dram(last));
        note("load path: activation and codebook L1", (rounds - 1) * l1(slots) + l1(last));
        note("load-path bound (hypot)", mem);
    }
    const double ns = launch_ns(c, s, ctas) + start + (T <= 1 ? 0.0 : pre) + std::max(lat, mem);
    if (finite_launch && rounds == 1) {
        // A single residency round has no following round to cover the drain.
        // The chain above already accounts for one resident CTA's share.
        const double here = std::max(1.0, std::min(std::ceil(ctas / sms), slots / sms));
        return ns + out * (1.0 - 1.0 / here);
    }
    return ns;
}

// ---- ggml_vec ----
int vec_ks(Epilogue ep, int k, std::string_view inst) {
    const bool gated  = ep == Epilogue::SwiGlu;
    const bool listed = std::find(std::begin(kVecKs), std::end(kVecKs), k) != std::end(kVecKs);
    return inst != "loop" && listed && (!gated || k == 5120) ? k : 0;
}

struct VecRow {
    KernelFacts f;
    int ks = 0;
};

std::optional<VecRow> vec_row(const Card& c, QType q, Epilogue ep, int k, int T, bool bounded,
                              std::string_view inst) {
    const FormatFacts& ff = format_facts(q);
    if (ff.ggml_type < 0) return std::nullopt; // the format's ggml type: mmq's and vec's
    const int ks = vec_ks(ep, k, inst);
    const auto r = kf::vec_facts(
        c.arch, kf::VecKernelKey{ff.ggml_type, T, ks, ep == Epilogue::SwiGlu, bounded});
    if (!r || r->registers <= 0) return std::nullopt;
    return VecRow{*r, ks};
}

int vec_occ(const Card& c, const KernelFacts& r) {
    const long long regs = static_cast<long long>(std::ceil(r.registers * 32.0 / 256.0) * 256.0);
    long long occ =
        std::min<long long>({(c.regs_sm / regs) / kVecWarps, c.thr_sm / (kVecWarps * 32),
                             static_cast<long long>(c.blk_sm)});
    const double sh = static_cast<double>(r.static_shared_bytes);
    if (sh > 0)
        occ = std::min<long long>(occ, static_cast<long long>(c.smem_sm / (sh + c.smem_res)));
    return static_cast<int>(std::max<long long>(occ, 1));
}

struct VecLaunch {
    VecRow row;
    int ctas = 0, groups = 0;
};

std::optional<VecLaunch> vec_launch(const Card& c, QType q, Epilogue ep, double n, int k, int T,
                                    std::string_view inst) {
    auto r = vec_row(c, q, ep, k, T, false, inst);
    if (!r) return std::nullopt;
    const int groups =
        static_cast<int>(std::ceil(n / (kVecWarps * (ep == Epilogue::SwiGlu ? 1.0 : 2.0))));
    int slots = vec_occ(c, r->f) * static_cast<int>(c.sms);
    if (ep != Epilogue::SwiGlu && r->ks == 0) {
        const auto tw = vec_row(c, q, ep, k, T, true, inst); // 4 columns; on Volta 3 as well
        if (tw && tw->f.local_bytes == 0 && tw->f.stack_bytes == 0) {
            const int ts = std::min(vec_occ(c, tw->f), kVecTwinBlocks) * static_cast<int>(c.sms);
            if (std::ceil(static_cast<double>(groups) / ts) <
                    std::ceil(static_cast<double>(groups) / slots) &&
                (T == 4 || groups <= ts)) {
                r     = tw;
                slots = ts;
            }
        }
    }
    return VecLaunch{*r, std::min(groups, slots), groups};
}

// ggml_vec.cu Decoder<type>::decode, one row of one 1024-value slice: (bytes a lane, bytes a
// block in that plane, offsets by u = lane % (lanes a block)). The plane letter is not priced.
struct VecLoad {
    int width, block;
    std::array<int, 8> offs;
};

struct VecLoads {
    int per;
    std::vector<VecLoad> loads;
};

std::array<int, 8> offsets(int (*f)(int)) {
    std::array<int, 8> a{};
    for (int u = 0; u < 8; ++u) a[static_cast<std::size_t>(u)] = f(u);
    return a;
}

const VecLoads* vec_loads(QType q) {
    static const std::map<QType, VecLoads> table = [] {
        std::map<QType, VecLoads> t;
        const auto zero = offsets([](int) { return 0; });
        const auto k8   = [](int base, int blk) {
            return VecLoad{
                1,
                blk,
                  {base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7}};
        };
        const auto k4 = [](int base, int blk) {
            return VecLoad{
                1, blk, {base, base + 1, base + 2, base + 3, base, base + 1, base + 2, base + 3}};
        };
        const auto pair32 = [](int base, int blk) {
            std::array<int, 8> a{};
            for (int u = 0; u < 8; ++u) a[static_cast<std::size_t>(u)] = base + 32 * (u / 2);
            return VecLoad{16, blk, a};
        };
        const auto quad32 = [](int base, int blk) {
            std::array<int, 8> a{};
            for (int u = 0; u < 8; ++u) a[static_cast<std::size_t>(u)] = base + 32 * (u / 4);
            return VecLoad{16, blk, a};
        };
        const auto scale_h = [](int e, int blk) {
            std::array<int, 8> a{};
            for (int u = 0; u < 8; ++u)
                a[static_cast<std::size_t>(u)] = 8 * (u / 4) + 2 * (u % 4) + e;
            return VecLoad{1, blk, a};
        };
        const auto stride = [](int width, int blk, int step, int base) {
            std::array<int, 8> a{};
            for (int u = 0; u < 8; ++u) a[static_cast<std::size_t>(u)] = base + step * u;
            return VecLoad{width, blk, a};
        };
        t[QType::GGML_Q4_K] = {8,
                               {{4, 144, zero},
                                k8(4, 144),
                                k8(8, 144),
                                k4(4, 144),
                                k4(8, 144),
                                pair32(16, 144),
                                pair32(32, 144)}};
        t[QType::GGML_Q5_K] = {8,
                               {{4, 176, zero},
                                k8(4, 176),
                                k8(8, 176),
                                k4(4, 176),
                                k4(8, 176),
                                {16, 176, offsets([](int) { return 16; })},
                                {16, 176, offsets([](int) { return 32; })},
                                pair32(48, 176),
                                pair32(64, 176)}};
        t[QType::GGML_Q2_K] = {
            8, {{4, 4, zero}, scale_h(0, 16), scale_h(1, 16), quad32(0, 64), quad32(16, 64)}};
        {
            VecLoads q6{8, {{2, 2, zero}, scale_h(0, 16), scale_h(1, 16)}};
            for (int i = 0; i < 8; ++i)
                for (const int d : {0, 2}) {
                    std::array<int, 8> a{};
                    for (int u = 0; u < 8; ++u)
                        a[static_cast<std::size_t>(u)] = 64 * (u / 4) + 32 * (u & 1) + 4 * i + d;
                    q6.loads.push_back({2, 192, a});
                }
            for (int i = 0; i < 8; ++i)
                for (const int d : {0, 2}) {
                    std::array<int, 8> a{};
                    for (int u = 0; u < 8; ++u)
                        a[static_cast<std::size_t>(u)] = 128 + 32 * (u / 4) + 4 * i + d;
                    q6.loads.push_back({2, 192, a});
                }
            t[QType::GGML_Q6_K] = q6;
        }
        t[QType::GGML_IQ3_XXS] = {8, {stride(8, 64, 8, 0), stride(4, 32, 4, 0), {2, 2, zero}}};
        t[QType::GGML_IQ3_S]   = {8,
                                  {stride(8, 104, 8, 0),
                                   stride(1, 104, 1, 64),
                                   stride(4, 104, 4, 72),
                                   {1, 4, offsets([](int u) { return u / 2; })},
                                   {2, 2, zero}}};
        {
            VecLoads q3{8, {{2, 2, zero}}};
            for (const int e : {0, 1}) {
                std::array<int, 8> a{};
                for (int u = 0; u < 8; ++u)
                    a[static_cast<std::size_t>(u)] = (8 * (u / 4) + 2 * (u % 4) + e) % 8;
                q3.loads.push_back({1, 12, a});
            }
            for (const int e : {0, 1}) {
                std::array<int, 8> a{};
                for (int u = 0; u < 8; ++u)
                    a[static_cast<std::size_t>(u)] = 8 + (8 * (u / 4) + 2 * (u % 4) + e) % 4;
                q3.loads.push_back({1, 12, a});
            }
            q3.loads.push_back({16, 96, offsets([](int) { return 0; })});
            q3.loads.push_back({16, 96, offsets([](int) { return 16; })});
            q3.loads.push_back(quad32(32, 96));
            q3.loads.push_back(quad32(48, 96));
            t[QType::GGML_Q3_K] = q3;
        }
        t[QType::GGML_IQ2_XXS] = {8, {stride(8, 64, 8, 0), {2, 2, zero}}};
        t[QType::GGML_IQ2_XS]  = {8, {stride(8, 64, 8, 0), {2, 2, zero}, stride(1, 8, 1, 0)}};
        t[QType::GGML_IQ2_S]   = {8,
                                  {stride(4, 72, 4, 0),
                                   stride(4, 72, 4, 32),
                                   stride(1, 72, 1, 64),
                                   {2, 2, zero},
                                   stride(1, 8, 1, 0)}};
        t[QType::GGML_IQ1_S]   = {8, {stride(4, 32, 4, 0), stride(2, 16, 2, 0), {2, 2, zero}}};
        t[QType::GGML_IQ1_M]   = {8,
                                  {{2, 8, zero},
                                   {2, 8, offsets([](int) { return 2; })},
                                   {2, 8, offsets([](int) { return 4; })},
                                   {2, 8, offsets([](int) { return 6; })},
                                   stride(4, 32, 4, 0),
                                   stride(2, 16, 2, 0)}};
        t[QType::GGML_IQ4_XS]  = {8,
                                  {{2, 4, zero},
                                   {2, 4, offsets([](int) { return 2; })},
                                   {1, 4, offsets([](int u) { return u / 2; })},
                                   stride(8, 128, 16, 0),
                                   stride(8, 128, 16, 8)}};
        t[QType::GGML_Q4_0]    = {1, {{16, 16, zero}, {2, 2, zero}}};
        t[QType::GGML_IQ4_NL]  = {1, {{16, 16, zero}, {2, 2, zero}}};
        t[QType::GGML_Q4_1]    = {1, {{16, 16, zero}, {4, 4, zero}}};
        t[QType::GGML_Q5_0]    = {1, {{16, 16, zero}, {4, 4, zero}, {2, 2, zero}}};
        t[QType::GGML_Q5_1]    = {1, {{16, 16, zero}, {4, 4, zero}, {4, 4, zero}}};
        return t;
    }();
    const auto it = table.find(q);
    return it == table.end() ? nullptr : &it->second;
}

double load_clocks(const Card& c, const std::vector<std::pair<int, int>>& lanes) {
    std::map<int, std::set<int>> by;
    const int bank = c.nr_bank;
    for (const auto& [a, w] : lanes) {
        for (int b = a / bank; b <= (a + w - 1) / bank; ++b)
            by[b % (128 / bank)].insert(b * bank / 128);
    }
    std::size_t most = 0;
    for (const auto& [b, v] : by) most = std::max(most, v.size());
    return std::max(c.nr_cap, static_cast<double>(most) * c.nr_wf);
}

std::optional<std::pair<double, double>> vec_load_unit(const Card& c, QType q) {
    static std::mutex mu;
    static std::map<std::tuple<double, double, int, QType>, std::pair<double, double>> cache;
    const auto key = std::make_tuple(c.nr_cap, c.nr_wf, c.nr_bank, q);
    {
        std::lock_guard lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) return it->second;
    }
    const VecLoads* L = vec_loads(q);
    if (L == nullptr) return std::nullopt;
    double uw = 0.0;
    for (const VecLoad& ld : L->loads) {
        double tot = 0.0;
        for (int al = 0; al < 128; al += 4) {
            std::vector<std::pair<int, int>> lanes;
            for (int l = 0; l < 32; ++l)
                lanes.emplace_back(al + (l / L->per) * ld.block +
                                       ld.offs[static_cast<std::size_t>(l % L->per)],
                                   ld.width);
            tot += load_clocks(c, lanes);
        }
        uw += tot / 32.0;
    }
    // A token's activation loads: ds, the two int4 of qs.
    double ua                       = 0.0;
    const std::pair<int, int> act[] = {{4, 4}, {16, 32}, {16, 32}};
    for (int i = 0; i < 3; ++i) {
        std::vector<std::pair<int, int>> lanes;
        for (int l = 0; l < 32; ++l)
            lanes.emplace_back(act[i].second * l + (i == 2 ? 16 : 0), act[i].first);
        ua += load_clocks(c, lanes);
    }
    std::lock_guard lock(mu);
    return cache[key] = {uw, ua};
}

// The vector kernels' SM side of a round: the warp's chain (the loop's and the outside code's
// stall clocks, a DRAM window a trip), at least the issue of the CTAs an SM holds and, with
// `load_bound`, their load unit.
double sm_side(const Card& c, bool load_bound, double tot, double stall, double o_tot,
               double o_stall, double trips, double cps, double dram_trips, double bw,
               double ld_clk, double warps = kVecWarps) {
    const double clk = c.clk;
    double sm        = (trips * stall + o_stall) / clk + dram_trips * window(c, bw);
    sm               = std::max(sm, cps * (trips * tot + o_tot) / clk);
    if (load_bound) sm = std::max(sm, cps * warps * ld_clk / clk);
    return sm;
}

std::optional<double> price_vec(const Card& c, const Settings& s, QType q, Epilogue ep, double n,
                                int k, int T, double bits, double sets, std::string_view inst) {
    const auto L = vec_launch(c, q, ep, n, k, T, inst);
    if (!L) return std::nullopt;
    VecRow qrow = L->row;
    if (loop_i(qrow.f, &LoopCounts::total) <= 0) { // unknown flow: the plain instance's counts
        const auto p = vec_row(c, q, Epilogue::Store, k, T, false, inst);
        if (!p) return std::nullopt;
        qrow = *p;
    }
    const double bg      = n * sets * k * bits / 8.0 / L->groups;
    const double rounds  = std::ceil(static_cast<double>(L->groups) / L->ctas);
    const double last    = L->groups - (rounds - 1) * L->ctas;
    const KernelFacts& r = qrow.f;
    const double tot = loop_i(r, &LoopCounts::total), stall = sched(r, &StaticSchedule::stall_sum);
    const double o_tot   = sched(r, &StaticSchedule::outside_total),
                 o_stall = sched(r, &StaticSchedule::outside_stall);
    const bool unrolled  = qrow.ks != 0;
    const double slices  = k / 1024.0;
    const double trips   = unrolled ? 1.0 : slices;
    const double nld     = loop_i(r, &LoopCounts::ldg) + loop_i(r, &LoopCounts::lds);
    double ld;
    const auto lu = vec_load_unit(c, q);
    if (!lu) {
        ld = trips * nld * c.l1cyc;
    } else {
        // The loop's shared loads are its codebook's lookups; as r8's, theirs is a step's price.
        const Codebook book = codebook_of(q);
        const double lookup = s.queue_law && book.bytes > 0 ? book.wavefronts * c.nr_wf : c.nr_cap;
        ld                  = slices * (2.0 * lu->first + T * lu->second) +
             trips * loop_i(r, &LoopCounts::lds) * lookup;
    }
    const double bw = bg / kVecWarps / (k / 1024.0);
    // The round's bytes at the die's read ceiling (#1219): no kernel streams faster, and vec's SM
    // side is too small on most formats to keep the hypot above it.
    const auto rnd = [&](double nc) {
        const double d   = nc * bg / (c.bus * c.ceil);
        const double cps = std::ceil(nc / c.sms);
        const double sm =
            sm_side(c, true, tot, stall, o_tot, o_stall, trips, cps, k / 1024.0, bw, ld);
        return std::hypot(sm, d);
    };
    if (g_terms != nullptr) {
        note("launch (product)", launch_ns(c, s, L->ctas));
        note("launch (quantizer)", launch_ns(c, s, std::ceil(k / 256.0) * T));
        note("second kernel", second_kernel(c));
        note("DRAM latency L0", c.l0);
        const auto noted = [&](const char* kind, double count, double nc) {
            const double d   = nc * bg / (c.bus * c.ceil);
            const double cps = std::ceil(nc / c.sms);
            const double sm =
                sm_side(c, true, tot, stall, o_tot, o_stall, trips, cps, k / 1024.0, bw, ld);
            note_round(kind, count, sm, d, std::hypot(sm, d));
        };
        noted("round (full)", rounds - 1, L->ctas);
        noted("round (last)", 1, last);
    }
    return launch_ns(c, s, L->ctas) + launch_ns(c, s, std::ceil(k / 256.0) * T) + second_kernel(c) +
           c.l0 + (rounds - 1) * rnd(L->ctas) + rnd(last);
}

std::optional<double> price_vec_mma(const Card& c, const Settings& s, QType q, Epilogue ep,
                                    double n, double k, int T, double bits, double sets) {
    if ((q != QType::GGML_Q4_K && q != QType::GGML_Q5_K && q != QType::GGML_Q6_K) || c.cc < 80) {
        return std::nullopt;
    }
    const auto row = kf::vec_mma_facts(c.arch, ggml_type(q), ep == Epilogue::SwiGlu);
    if (!row || row->registers <= 0 || loop_i(*row, &LoopCounts::mma) <= 0) return std::nullopt;
    const KernelFacts& r  = *row;
    const double rows_cta = ep == Epilogue::SwiGlu ? 8.0 : 16.0;
    const double ctas     = std::ceil(n / rows_cta);
    const double occ      = vec_occ(c, r);
    const double slots    = c.sms * occ;
    const double trips    = k / 256.0 / kVecWarps;
    const double bw       = loop_z(r, &LoopCounts::ldg_bytes) + loop_z(r, &LoopCounts::ld_bytes);
    const double bc       = rows_cta * sets * k * bits / 8.0;
    const double rounds   = std::ceil(ctas / slots);
    const double last     = ctas - (rounds - 1) * slots;
    const auto rnd        = [&](double nc) {
        const double d = nc * bc / c.bus;
        const double sm = sm_side(
            c, false, loop_i(r, &LoopCounts::total), sched(r, &StaticSchedule::stall_sum),
            sched(r, &StaticSchedule::outside_total), sched(r, &StaticSchedule::outside_stall),
            trips, std::min(std::ceil(nc / c.sms), occ), trips, bw,
            trips * (loop_i(r, &LoopCounts::ldg) + loop_i(r, &LoopCounts::lds)) * c.l1cyc);
        return std::hypot(sm, d);
    };
    if (g_terms != nullptr) {
        note("launch (product)", launch_ns(c, s, ctas));
        note("launch (quantizer)", launch_ns(c, s, std::ceil(k / 256.0) * T));
        note("second kernel", second_kernel(c));
        note("DRAM latency L0", c.l0);
        const auto noted = [&](const char* kind, double count, double nc) {
            const double d  = nc * bc / c.bus;
            const double sm = sm_side(
                c, false, loop_i(r, &LoopCounts::total), sched(r, &StaticSchedule::stall_sum),
                sched(r, &StaticSchedule::outside_total), sched(r, &StaticSchedule::outside_stall),
                trips, std::min(std::ceil(nc / c.sms), occ), trips, bw,
                trips * (loop_i(r, &LoopCounts::ldg) + loop_i(r, &LoopCounts::lds)) * c.l1cyc);
            note_round(kind, count, sm, d, std::hypot(sm, d));
        };
        noted("round (full)", rounds - 1, slots);
        noted("round (last)", 1, last);
    }
    return launch_ns(c, s, ctas) + launch_ns(c, s, std::ceil(k / 256.0) * T) + second_kernel(c) +
           c.l0 + (rounds - 1) * rnd(slots) + rnd(last);
}

// ---- the ring tile (generic_ring.cuh) ----

// The schedule of a ring route's name, nullopt for another family's.
std::optional<int> ring_schedule_of(std::string_view route) {
    const auto r = detail::generic::parse_route(route);
    return r && r->family == detail::generic::Family::RingMma ? std::optional<int>(r->schedule)
                                                              : std::nullopt;
}

// One pass of the tile over the weight, `T` tokens, as its launch cuts it (ring_grid) in the build
// of the board's architecture, whichever build asks the price: its CTAs stay to the end, each with
// one share of the units, so a call has no rounds. It takes the tile's launch, the quantizer's
// before it where the tile does not quantize its activation itself, a DRAM latency, the share, and
// the sums the CTA a tile begins in reads of the other CTAs the tile is cut over (ring_part_clocks;
// of 16-bit activations the one word an output they all add to).
//
// The share has two sides: the SM's, its units' instructions, one a clock on each of its four
// partitions, with the partitions' MMAs; and the read of the weight at the die's ceiling. A CTA
// reads a unit while it multiplies the one before, so the first unit's read and the last one's
// product stand alone, a unit's product more ends the call (the sums, the slowest CTA), and the
// rest take both at once: their 4-norm, the longer side and little more (other kernels' rounds take
// the root of squares).
//
// An MMA of 16 values holds its partition for half of what one of 32 does. Alone it takes 16
// clocks on an RTX 50 and 8 on an RTX 30 or 40 (isa_probe 19), but other warps' instructions go on
// meanwhile: beside 24 of them an MMA, with two warps a partition, it adds 11.9 clocks and 10.4,
// with four 6.6 and 5.8.
//
// Over 38 matrices of nine formats at 8 to 32 tokens, calls of 25 us and more on seven boards, RTX
// 3060 to 5090, in a graph (2026-12-25), the price is 5.9 % off with int8 activations and 9.9 with
// 16-bit ones, 3.8 and 7.1 within a board. With the MMA's own 16 clocks, the reference clock
// (kRingClock) and no unit more: 6.9 and 9.4, 4.7 and 7.1, and an RTX 5070 Ti, whose DRAM brings an
// SM the most bytes a clock of the RTX 40 and 50, has 24 int8 tokens 6.4 % over 16; measured they
// take 2.2 more, here 4.9. Q3_K at 32 tokens of 16 bits is a third too cheap on an RTX 50.
//
// What the SMs of an RTX 40 or 50 do of it in a clock of the board's reference rate: under the tile
// they run a tenth over that, 1.06 to 1.17 of it in these calls and 1.05 to 1.14 in a server's
// rounds. An RTX 30's do as well: in a round's price they have it (Settings::queue_law), and the
// order of routes was scored without.
constexpr double kRingClock = 1.1;

// What a round's time adds to that (Settings::queue_law). An SM that runs one CTA of four warps has
// a warp alone on each partition: nothing hides what it waits for, so its codec's instructions
// count twice and its MMAs hold the partition in full, as the launch counts its CTAs by
// (ring_lone_clocks). Such are the 16-bit tiles of 56 and 64 columns on an RTX 40 and 50, calls of
// 25 to 32 tokens. And beside another warp an MMA of an RTX 50 adds the 11.9 clocks above, not its
// 16. Q4_K in exact rounds' races on an RTX 5070 Ti, measured over priced, at 24, 28, 32, 36 and 40
// tokens: 0, +8, +12, -10 and -11 % without the two (2026-12-31). The 10.4 clocks of an RTX 30 and
// 40 are not taken: with them the exact rounds of the step exam are priced 12.6 % off in their
// level, for 9.4.
constexpr double kRingBesideMma = 11.9;

// What the tile's launch and its quantizer's take in a round past an empty kernel's, ns. Raced as
// in a round, with the code out of the caches, they take 1.3 and 1.6 us more than the rest of this
// price: 2,043 calls of 1 to 64 tokens on six boards, RTX 3060 to 5090, which it then has 8.0 % off
// for 12.4. In a served round, where a model's layers launch the same quantizer a hundred times,
// that one begins sooner: the rounds of the step exam say 0.6 (DECISIONS 453).
constexpr double kRingStart = 1200, kRingQuantizerStart = 600;

// Passes that go in one launch (ring_passes_together), `most_passes` of T tokens at most, bring the
// weight from the DRAM once and start once: `launched` is how many did.
double price_ring_pass(const Card& c, const Settings& s, WeightCodec codec, double rows, int k,
                       int T, double bytes, int schedule, int most_passes, int& launched) {
    namespace g              = detail::generic;
    const g::RingCodec shape = g::ring_codec(codec);
    const g::RingWork work   = g::ring_work(codec);
    const g::RingTile tile =
        g::ring_schedule_tile(shape, schedule, g::ring_columns(schedule, T), k, c.cc);
    const g::RingBoard board{static_cast<int>(c.sms), static_cast<int>(c.smem_sm), c.bpc, c.banks,
                             c.cc};
    g::RingGrid grid = g::ring_grid(shape, work, tile, static_cast<int>(rows), k, board);
    const g::RingTogether together = g::ring_passes_together(
        grid, g::ring_most_ctas(shape, work, tile, board, grid.tiles), most_passes);
    launched               = together.passes;
    grid.ctas              = together.ctas / launched; // the shares of the weight
    const double eights    = tile.columns / 8.0;
    const double products  = g::ring_products(work);
    const double narrow    = std::min(*c.imma_n, *c.imma_w / 2);
    const double mma =
        eights * (products * (work.group == 32 ? *c.imma_w : narrow) + shape.mins / 8.0 * c.hmma);
    const double beside    = s.queue_law && c.cc >= 100 ? kRingBesideMma / *c.imma_w : 1.0;
    const double share     = std::ceil(static_cast<double>(grid.tiles) * grid.steps / grid.ctas);
    g::RingLoad load       = g::ring_load(grid, grid.ctas, static_cast<int>(c.sms));
    if (launched > 1) {
        load.on_an_sm = static_cast<int>(std::ceil(together.ctas / c.sms));
        load.units    = static_cast<int>(share) * load.on_an_sm;
    }
    const bool direct = g::ring_direct(shape, tile, c.cc) &&
                        (tile.planes == 2 || g::ring_hides_quantizer(shape, work, tile, board));
    const double instructions =
        g::ring_warp_instructions(work, tile) + (direct ? g::kRingQuantizeInstructions : 0);
    const double clock = c.cc >= 89 || s.queue_law ? kRingClock * c.clk : c.clk;
    const double fed   = (tile.threads() / 32.0) / kPartitions * (instructions + mma * beside);
    const double alone = s.queue_law ? (instructions + work.decode + mma) / load.on_an_sm : 0.0;
    const double sm    = load.units * std::max(fed, alone) / clock;
    const double read = bytes / (c.bus * c.ceil);
    // The memory of the CTAs' sums, which the tiles of a long call's passes set back themselves.
    const int parts = launched > 1 ? 0 : together.ctas * tile.columns * tile.rows / 4;
    // The quantizer's launch and the tile's behind it, each at the mode's: a graph's node is half a
    // stream's launch.
    const double behind = s.launch == LaunchMode::Graph ? c.node : second_kernel(c);
    const double quantizer = direct
                                 ? 0.0
                                 : launch_ns(c, s, g::ring_quantizer_ctas(k, launched * T, parts)) +
                                       behind + (s.queue_law ? kRingQuantizerStart : 0.0);
    const double launch    = launch_ns(c, s, together.ctas) + (s.queue_law ? kRingStart : 0.0);
    const double gather = tile.planes == 2 ? std::min(load.others, 1) * tile.rows * tile.columns *
                                                 4.0 / (c.l2bpc * c.clk)
                                           : load.others * g::ring_part_clocks(tile) / c.clk;
    const double both   = std::sqrt(std::hypot(sm * sm, read * read));
    // What the CTAs wait for before their first product: a DRAM latency and the first unit. The
    // companion has read those into the L2 while the kernels before the call ran.
    const double first = s.read_ahead ? 0.0 : c.l0 + read / share;
    if (g_terms != nullptr) {
        note("ctas", together.ctas);
        note("passes", launched);
        note("launch (tile)", launch);
        note("launch (quantizer)", quantizer);
        note("first unit's read", first);
        note("sums of a tile's other CTAs", gather);
        note_round("share", share, sm / share, read / share, both / share);
    }
    return launch + quantizer + first + gather + (2 * sm + (share - 1) * both) / share;
}

// A call of any width: the passes of the schedule's widest tile, then the rest. The features of the
// fitted order (ScheduleEvidence) are those of the races it was fitted to, a launch a pass.
std::optional<double> price_ring(const Card& c, const Settings& s, const Call& call, double bits,
                                 int schedule) {
    namespace g      = detail::generic;
    const auto codec = codec_of(call.qtype);
    if (!codec || !g::ring_supports(call.qtype) || !c.imma_n || !c.imma_w || c.cc < 80 ||
        call.k % g::kRingStageK != 0 || call.k < 2 * g::kRingStageK) {
        return std::nullopt;
    }
    const bool gated   = call.epilogue == Epilogue::SwiGlu;
    const double rows  = gated ? std::ceil(call.n / 8.0) * 16.0 : call.n;
    const double bytes = call.n * (gated ? 2.0 : 1.0) * call.k * bits / 8.0;
    double ns = 0;
    for (int left = std::max(call.tokens, 1), passes = 0, pass = 0; left > 0;
         left -= passes * pass) {
        pass            = g::ring_next_pass(schedule, left);
        const auto tile = g::ring_schedule_tile(g::ring_codec(*codec), schedule,
                                                g::ring_columns(schedule, pass), call.k, c.cc);
        const int most =
            call.kernels == KernelView::ScheduleEvidence
                ? 1
                : g::ring_batch_passes(
                      schedule, left, g::ring_pass_bytes(g::ring_codec(*codec), tile, call.k, c.cc),
                      static_cast<std::size_t>(c.l2));
        ns += price_ring_pass(c, s, *codec, rows, call.k, pass, bytes, schedule, most, passes);
    }
    return ns;
}

// ---- Volta's substitutes (generic_routes.cpp volta_hmma_takes / volta_gemv_takes) ----
enum class VoltaKind { None, Hmma, Gemv };

VoltaKind volta_takes(QType q, int k, int T) {
    namespace g      = detail::generic;
    const auto codec = codec_of(q);
    if (!codec) return VoltaKind::None;
    if (g::volta_hmma_codec(*codec) && T >= g::kVoltaHmmaMinTokens && T <= g::kVoltaHmmaMaxTokens &&
        k % g::volta_hmma_k_multiple(*codec) == 0)
        return VoltaKind::Hmma;
    const bool gemv = g::compiled(g::Variant::VoltaGemv, *codec);
    if (gemv && T >= 1 && T <= 4 && k % (*codec == WeightCodec::Bf16 ? 8 : 256) == 0)
        return VoltaKind::Gemv;
    return VoltaKind::None;
}

// The formats' names in the kernels' rows (compiled_codecs.h).
std::string_view volta_fmt(WeightCodec codec, VoltaKind kind) {
    if (kind == VoltaKind::Hmma) return detail::generic::volta_hmma_format(codec);
    switch (codec) {
#define NINFERNO_VOLTA_NAME(CODEC, TYPE)                                                           \
    case WeightCodec::CODEC:                                                                       \
        return #TYPE;
        NINFERNO_VOLTA_GEMV_CODECS(NINFERNO_VOLTA_NAME)
#undef NINFERNO_VOLTA_NAME
    default:
        return "";
    }
}

std::optional<KernelFacts> section_row(const Card& c, std::string_view family,
                                       const std::string& key) {
    static std::mutex mu;
    static std::map<std::pair<std::string, std::string>, std::map<std::string, KernelFacts>> cache;
    std::lock_guard lock(mu);
    auto [it, fresh] = cache.try_emplace({c.arch, std::string(family)});
    if (fresh)
        for (auto& [k, f] : kf::section_rows(c.arch, family)) it->second.emplace(k, f);
    const auto r = it->second.find(key);
    if (r == it->second.end()) return std::nullopt;
    return r->second;
}

std::optional<double> volta_sub_price(const Card& c, const Settings& s, double n, double k,
                                      double T, double bits, double sets, QType q, Epilogue ep,
                                      VoltaKind kind) {
    namespace g         = detail::generic;
    const std::string E = std::to_string(epi_of(ep));
    const auto codec    = codec_of(q);
    if (!codec) return std::nullopt;
    const std::string fmt(volta_fmt(*codec, kind));
    double warps = 0, rows_cta = 0, ctas = 0, depth = 1.0, iters = std::ceil(k / 256.0);
    double stage = 0.0; // the launch that stages the activation
    std::optional<KernelFacts> r;
    if (kind == VoltaKind::Hmma) {
        // A wide call: launches of kVoltaHmmaColumns columns, then one of what is left.
        if (T > g::kVoltaHmmaColumns) {
            const double whole = std::floor((T - 1) / g::kVoltaHmmaColumns);
            const auto a =
                volta_sub_price(c, s, n, k, g::kVoltaHmmaColumns, bits, sets, q, ep, kind);
            const auto b = volta_sub_price(c, s, n, k, T - whole * g::kVoltaHmmaColumns, bits, sets,
                                           q, ep, kind);
            if (!a || !b) return std::nullopt;
            return whole * *a + *b;
        }
        const int t = static_cast<int>(T), groups = g::volta_hmma_groups(t);
        const bool sides = g::volta_hmma_sides(*codec, ep, groups);
        const auto [halves, own] =
            groups == 1 ? g::volta_hmma_form(*codec, ep, static_cast<int>(n), static_cast<int>(k),
                                             t, static_cast<int>(c.sms))
                        : g::VoltaHmmaForm{};
        warps = 4.0 * (halves ? 2 : 1) * (sides ? 2 : 1), rows_cta = kVoltaCtaRows;
        ctas = std::ceil(n / rows_cta);
        r    = section_row(c, "vhmma",
                           fmt + ' ' + E + ' ' + std::to_string(groups) + (halves ? " 1" : " 0") +
                               (sides ? " 1" : " 0") + (own ? " 1" : " 0"));
        // The superblocks of weights a warp loads ahead, and the one it works on.
        depth = groups == 1 ? 3.0 : 2.0;
        if (!own) stage = launch_ns(c, s, std::min(std::ceil(iters * groups * 4), 640.0)) + c.l0;
        if (halves) iters = std::ceil(iters / 2);
        if (sides) sets = 1.0;
    } else {
        const int R = ep == Epilogue::Store && std::ceil(n / 32) >= 4 * c.sms ? 4 : 1;
        warps = 8, rows_cta = 8.0 * R;
        ctas                 = std::ceil(n / rows_cta);
        const std::string nt = T <= 1 ? "1" : T <= 2 ? "2" : "4";
        r = R > 1 ? section_row(c, "vgemvr", fmt + ' ' + E + ' ' + nt + ' ' + std::to_string(R))
                  : section_row(c, "vgemv", fmt + ' ' + E + ' ' + nt);
    }
    if (!r) return std::nullopt;
    double occ          = occupancy(c, warps, r->registers);
    const double shared = static_cast<double>(r->static_shared_bytes);
    if (shared > 0)
        occ = std::max(std::min(occ, std::floor(c.smem_sm / (shared + c.smem_res))), 1.0);
    const double tot        = loop_i(*r, &LoopCounts::total),
                 stall      = sched(*r, &StaticSchedule::stall_sum);
    const double rows_warp  = kind == VoltaKind::Hmma ? 8.0 : rows_cta / warps;
    const double bytes_iter = rows_warp * 256.0 * bits / 8.0 * sets;
    const double kloops =
        kind == VoltaKind::Hmma ? 1.0 : std::max(loop_i(*r, &LoopCounts::loops), 1.0);
    double t = stage + launch_ns(c, s, ctas) + c.l0;
    note("launch + L0", t);
    note("ctas", ctas);
    note("ctas an SM", occ);
    double left = ctas;
    int rounds  = 0;
    while (left > 0) {
        ++rounds;
        const double nc    = std::min(left, occ * c.sms);
        const double w_sm  = std::ceil(nc / c.sms) * warps;
        const double issue = w_sm * tot / kPartitions / c.clk;
        const double chain = (tot + stall) / c.clk;
        const double dram  = nc * warps * bytes_iter / c.bus;
        t += iters * kloops * std::max({issue, chain, c.l0 / depth + dram / kloops});
        if (g_terms != nullptr && (rounds == 1 || left - nc <= 0)) {
            // The first and the last round's sides over the K loop: issue, the dependent chain,
            // and the bytes behind L0 / depth; a round costs the largest.
            const std::string head = "round " + std::to_string(rounds) + " (" +
                                     std::to_string(static_cast<long long>(nc)) + " CTAs)";
            note(head + " issue", iters * kloops * issue);
            note(head + " chain", iters * kloops * chain);
            note(head + " L0 / depth + DRAM", iters * kloops * (c.l0 / depth + dram / kloops));
        }
        left -= nc;
    }
    note("rounds (each K-loop iters x max(issue, chain, L0 / depth + DRAM))", rounds);
    return t;
}

// ---- route names ----
struct RmmaName {
    int M = 1, N = 1, A = 1, B = 1, C = 1;
};

std::optional<RmmaName> parse_rmma(std::string_view r) {
    // rmma.m<M>.n<N>.w<A>x<B>[.c<C>]
    if (r.substr(0, 6) != "rmma.m") return std::nullopt;
    RmmaName x;
    std::size_t i  = 6;
    const auto num = [&](int& out) {
        const std::size_t b = i;
        int v               = 0;
        while (i < r.size() && r[i] >= '0' && r[i] <= '9') v = v * 10 + (r[i++] - '0');
        out = v;
        return i > b;
    };
    const auto lit = [&](std::string_view s) {
        if (r.substr(i, s.size()) != s) return false;
        i += s.size();
        return true;
    };
    if (!num(x.M) || !lit(".n") || !num(x.N) || !lit(".w") || !num(x.A) || !lit("x") || !num(x.B)) {
        return std::nullopt;
    }
    if (i < r.size()) {
        if (!lit(".c") || !num(x.C) || i != r.size()) return std::nullopt;
    }
    return x;
}

std::optional<std::pair<int, int>> parse_r8(std::string_view r) {
    if (r.substr(0, 4) != "r8.w") return std::nullopt;
    std::size_t i = 4;
    int w = 0, rows = 0;
    const std::size_t b = i;
    while (i < r.size() && r[i] >= '0' && r[i] <= '9') w = w * 10 + (r[i++] - '0');
    if (i == b || i >= r.size() || r[i] != 'r') return std::nullopt;
    const std::size_t c = ++i;
    while (i < r.size() && r[i] >= '0' && r[i] <= '9') rows = rows * 10 + (r[i++] - '0');
    if (i == c || i != r.size()) return std::nullopt;
    return std::make_pair(w, rows);
}

bool q3_full_launch(const Card& c, const Call& call, const RmmaName& m) {
    return call.qtype == QType::GGML_Q3_K && call.epilogue == Epilogue::Store &&
           call.kernels == KernelView::Execution &&
           detail::generic::rmma_q3_store_full(c.cc, call.n, call.k, call.tokens, m.A, m.B, m.M,
                                               m.N, m.C);
}

// Resolve the same instance for both price and residency. A packet variant is a
// post-selection optimization. Its plain instance remains the relative fit's
// schedule reference until that fit is trained with the new implementation, as the plain tile
// does for the complete Q3_K one.
std::optional<KernelFacts> launched_rmma_row(const Card& c, const Call& call, const RmmaName& m,
                                             bool adds, int* actual_tiles = nullptr) {
    const std::string dec = rmma_decoder(c, call.qtype, call.k);
    if (dec.empty()) return std::nullopt;
    const Epilogue ep = call.epilogue;
    if (call.qtype == QType::GGML_IQ1_S && ep != Epilogue::AddResidual &&
        detail::generic::rmma_iq1_half_arch(c.cc) &&
        detail::generic::rmma_iq1_half_shape(m.A, m.B, m.M, m.N, m.C)) {
        const bool packet = call.kernels == KernelView::Execution &&
                            detail::generic::rmma_iq1_half_width(call.tokens);
        return rmma_row(c, dec, m.A, m.B, m.M, m.N, m.C, ep, packet);
    }
    if (q3_full_launch(c, call, m)) {
        return rmma_row(c, detail::generic::kQ3StoreFullName, m.A, m.B, 2, m.N, m.C, ep, false);
    }
    if (call.kernels == KernelView::Execution && call.qtype == QType::FP8_E4M3FN_ROW_F32 &&
        ep == Epilogue::Store && detail::generic::rmma_fp8_packet_arch(c.cc) &&
        detail::generic::rmma_fp8_packet_shape(m.A, m.B, m.M, m.N, m.C) &&
        detail::generic::rmma_fp8_three_width(call.tokens)) {
        const auto plain    = rmma_row(c, dec, m.A, m.B, m.M, m.N, m.C, ep, false);
        const auto three    = rmma_row(c, dec, m.A, m.B, m.M, 3, m.C, ep, true);
        const auto resident = [&](const std::optional<KernelFacts>& f) {
            if (!f || f->spill_bytes() != 0) return 0;
            return static_cast<int>(occupancy(c, m.A * m.B, f->registers, f->static_shared_bytes));
        };
        if (!detail::generic::rmma_fp8_three_grid(call.n, static_cast<int>(c.sms), resident(plain),
                                                  resident(three)))
            return plain;
        if (actual_tiles) *actual_tiles = 3;
        return three;
    }
    if (call.kernels == KernelView::Execution && call.qtype == QType::FP8_E4M3FN_ROW_F32 &&
        ep == Epilogue::AddResidual && detail::generic::rmma_fp8_packet_arch(c.cc) &&
        detail::generic::rmma_fp8_packet_shape(m.A, m.B, m.M, m.N, m.C) &&
        detail::generic::rmma_fp8_packet_width(call.tokens)) {
        return rmma_row(c, dec, m.A, m.B, m.M, m.N, m.C, ep, true);
    }
    // The fitted features retain the original decoder. Execution needs
    // the compact kernel's own instruction and shared-memory costs.
    if ((call.qtype == QType::GGML_Q4_K || call.qtype == QType::GGML_Q5_K) &&
        ep == Epilogue::Store && call.kernels == KernelView::Execution &&
        detail::generic::rmma_q45_store(c.cc, static_cast<int>(c.sms), call.n, call.k, call.tokens,
                                        m.A, m.B, m.M, m.N, m.C)) {
        const auto* name = call.qtype == QType::GGML_Q4_K ? detail::generic::kQ4StoreName
                                                          : detail::generic::kQ5StoreName;
        return rmma_row(c, name, m.A, m.B, m.M, m.N, m.C, ep, false);
    }
    auto r = rmma_row(c, dec, m.A, m.B, m.M, m.N, m.C, ep, false,
                      adds && rmma_adds_launched(c, call.qtype, call.k, m.N));
    if (r && m.N == 1) {
        const auto lr = rmma_row(c, dec, m.A, m.B, m.M, m.N, m.C, ep, true);
        if (latency_launched(c, ep, m.A, m.B, m.M, call.n, *r, lr, m.C)) r = lr;
    }
    return r;
}

std::optional<double> price(const Card& c, const Call& call, std::string_view route,
                            const Settings& s, bool issue = false, bool finite_launch = false);

// ---- the staged tile of BF16 weights (generic_staged.cuh) ----

// The tokens a staged route takes in a pass, 0 for another family's.
int staged_tokens_of(std::string_view route) {
    const auto r = detail::generic::parse_route(route);
    return r && r->family == detail::generic::Family::StagedMma
               ? detail::generic::staged_schedule_info(r->schedule).tokens
               : 0;
}

// A pass reads the weight once for all its tokens, and at BF16's bytes that is its time: raced on
// eight boards, matrices of 256 MB and more take 0 to 4 % longer over 64 tokens than over 32, at
// 1.08 to 1.18 times the memory's time. So does the register MMA over the 32 tokens of its
// four-tile strip, whose price a pass takes. Past them that strip reads the weight again, and the
// staged tile does not: an output head of a round of 48 rows was priced at twice its time (#2254).
std::optional<double> price_staged(const Card& c, const Call& call, int tokens, const Settings& s) {
    constexpr int kStrip = 32;
    std::optional<double> pass;
    for (const std::string_view strip : {"rmma.m1.n4.w1x8", "rmma.m1.n4.w1x4"}) {
        Call one   = call;
        one.tokens = std::min(call.tokens, kStrip);
        if (const auto t = price(c, one, strip, s); t && (!pass || *t < *pass)) { pass = t; }
    }
    if (!pass) return std::nullopt;
    return *pass * ((std::max(call.tokens, 1) + tokens - 1) / tokens);
}

std::optional<double> price(const Card& c, const Call& call, std::string_view route,
                            const Settings& s, bool issue, bool finite_launch) {
    const FormatRow* fr = format_row(call.qtype);
    if (fr == nullptr) return std::nullopt;
    const double n = call.n, k = call.k, T = std::max<double>(call.tokens, 1.0);
    const int ik = call.k, iT = static_cast<int>(T);
    const Epilogue ep = call.epilogue;
    const double bits = fr->bits, sets = ep == Epilogue::SwiGlu ? 2.0 : 1.0;
    if (ik % format_k(call.qtype) != 0) return std::nullopt;
    if (const int tokens = staged_tokens_of(route)) return price_staged(c, call, tokens, s);
    if (const auto m = parse_rmma(route)) {
        const auto codec = codec_of(call.qtype);
        if (!codec || ik % detail::generic::k_multiple(*codec) != 0) return std::nullopt;
        if (c.cc == 70) {
            const VoltaKind vk = volta_takes(call.qtype, ik, iT);
            if (vk != VoltaKind::None)
                return volta_sub_price(c, s, n, k, T, bits, sets, call.qtype, ep, vk);
        }
        // Clusters are sm_90+, and a cN schedule is priced from its cluster facts.
        if (m->C > 1 && (c.cc < 90 || c.cluster(m->C) == nullptr)) return std::nullopt;
        int tiles           = m->N;
        const int row_tiles = q3_full_launch(c, call, *m) ? 2 : m->M;
        const auto r        = launched_rmma_row(c, call, *m, s.allow_rmma_adds, &tiles);
        if (!r) return std::nullopt;
        if (s.queue_law && queue_scored(c, call.qtype, *r)) {
            return price_rmma_queue(c, s, *r, call.qtype, n, k, T, sets * k * bits / 8.0, row_tiles,
                                    tiles, m->A, m->B, m->C, sets);
        }
        return price_rmma(c, s, *r, n, k, T, sets * k * bits / 8.0, row_tiles, tiles, m->A, m->B,
                          m->C, issue, sets, finite_launch);
    }
    if (const auto m = parse_r8(route)) {
        if (c.nr_bank == 0) return std::nullopt;
        const auto [Wp, R] = *m;
        if (ik % detail::generic::r8_k_values(call.qtype) != 0) return std::nullopt;
        if (T > 8) return std::nullopt;
        const std::string codec = r8_codec(call.qtype);
        const int nt            = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
        const auto r            = r8_row(c, codec, Wp, R, nt, ep, T > 1);
        double act              = 0.0;
        if (T > 1) {
            int order[4] = {1, 2, 4, 8};
            std::stable_sort(std::begin(order), std::end(order),
                             [&](int a, int b) { return std::abs(a - nt) < std::abs(b - nt); });
            for (const int nt2 : order) {
                const auto a1 = nt2 == nt ? r : r8_row(c, codec, Wp, R, nt2, ep, true);
                const auto a0 = r8_row(c, codec, Wp, R, nt2, ep, false);
                if (a1 && a0) {
                    if (r) {
                        // The activation's loads run for the call's tokens only (generic_r8.cuh
                        // compute_block: n < a.tokens), not the tile's nt.
                        const double scale = T / static_cast<double>(nt2);
                        const double n_add =
                            std::max(loop_i(*a1, &LoopCounts::ldg) - loop_i(*a0, &LoopCounts::ldg),
                                     0.0) *
                            scale;
                        const double b_add = std::max(loop_z(*a1, &LoopCounts::ldg_bytes) -
                                                          loop_z(*a0, &LoopCounts::ldg_bytes),
                                                      0.0) *
                                             scale;
                        const double codes =
                            std::max(std::min((b_add - 128.0 * n_add) / 384.0, n_add), 0.0);
                        // The activation is laid group-major (r8_group_blocks, #1248): a warp's
                        // 16-byte code loads read 32 consecutive blocks of 32 bytes, 8 lines
                        // whatever the codec's group (laid by row they were the group's blocks
                        // apart: 32 lines for Q6_K), and its scale and sum loads one line.
                        act = codes * 8.0 + (n_add - codes);
                    }
                    break;
                }
            }
        }
        // Its dynamic shared memory: at T 1 the CTA's quantized activation; below sm_80 a codebook
        // codec's grid.
        const bool sums = codec == "W4a8Q45K<4>" || codec == "W4a8Q45K<5>" ||
                          codec == "W4a8Ggml32<1>" || codec == "W4a8Ggml32<3>";
        double smem = T <= 1 ? std::ceil(k / 32.0 * (sums ? 40.0 : 36.0) / 8.0) * 8.0 : 0.0;
        const Codebook book = codebook_of(call.qtype);
        if (c.cc < 80 && book.bytes > 0) smem += book.bytes + 4.0;
        if (T <= 1 && smem > kR8StaticSmem) return std::nullopt;
        if (!r) return std::nullopt;
        return price_r8(clocked(c, s), s, *r, n, k, T, bits, sets, Wp, R, act, smem, finite_launch,
                        book);
    }
    if (route == "ggml_mmq") {
        const FormatFacts& ff = format_facts(call.qtype);
        if (!c.imma_n || !c.imma_w || !mmq_takes(call) || ff.ggml_type < 0) return std::nullopt;
        const int j = s.mmq_columns > 0 ? s.mmq_columns : mmq_j(T);
        auto r      = kf::mmq_facts(c.arch, kf::MmqKernelKey{ff.ggml_type, j, false, 30});
        if (r && !has_loop(*r)) r.reset();
        if (!r) return std::nullopt;
        return price_mmq(c, s, *r, n, k, T, bits, sets, ep, j);
    }
    if (const auto schedule = ring_schedule_of(route)) {
        return price_ring(c, s, call, bits, *schedule);
    }
    if (route == "ggml_vec.mma") {
        if (c.nr_bank == 0) return std::nullopt;
        return T <= 8 ? price_vec_mma(clocked(c, s), s, call.qtype, ep, n, k, iT, bits, sets)
                      : std::nullopt;
    }
    if (route == "ggml_vec" || route == "ggml_vec.ks" || route == "ggml_vec.loop") {
        if (c.nr_bank == 0) return std::nullopt;
        const std::string_view inst = route == "ggml_vec.loop" ? "loop"
                                      : route == "ggml_vec.ks" ? "ks"
                                                               : "";
        if (!vec_row(c, call.qtype, ep, ik, iT, false, inst)) return std::nullopt;
        if (inst == "ks" && vec_ks(ep, ik, inst) == 0) return std::nullopt;
        return price_vec(clocked(c, s), s, call.qtype, ep, n, ik, iT, bits, sets, inst);
    }
    return std::nullopt;
}

} // namespace

std::string_view format_name(QType qtype) {
    const FormatRow* f = format_row(qtype);
    return f ? f->name : std::string_view{};
}

std::optional<QType> format_of_name(std::string_view name) {
    for (const FormatRow& f : kFormats)
        if (f.name == name) return f.q;
    return std::nullopt;
}

void set_board_limits(Card& c, int cc, int sms, double mhz, double bus_bytes_ns) {
    const auto& lim = arch_registry::find(cc);
    c.cc            = cc;
    c.sms           = sms;
    c.clk           = mhz * 1e-3;
    c.bus           = bus_bytes_ns;
    c.bpc           = c.bus / (c.sms * c.clk);
    c.regs_sm       = lim.registers_per_sm;
    c.thr_sm        = lim.max_threads_per_sm;
    c.blk_sm        = lim.max_blocks_per_sm;
    c.smem_sm       = static_cast<double>(lim.smem_per_sm);
    c.l1            = c.smem_sm + kL1MinKib * 1024.0;
    c.smem_res      = lim.smem_reserved_per_block;
}

std::optional<Card> card_of(const GpuFactsRow& row) {
    const int mhz =
        row.form == FormFactor::Laptop && row.boost_min_mhz > 0 ? row.boost_min_mhz : row.boost_mhz;
    auto card = card_from(row.major * 10 + row.minor, row.sms, mhz, row.bus_bits * row.gbps / 8.0,
                          row.chip);
    if (card) {
        card->banks = row_banks(row);
        card->l2    = row.l2_mib * 1024 * 1024;
    }
    return card;
}

std::optional<Card> card_of(int compute_capability, int sms, double clock_mhz, double dram_gb_s) {
    if (compute_capability <= 0 || sms <= 0 || clock_mhz <= 0 || dram_gb_s <= 0)
        return std::nullopt;
    return card_from(compute_capability, sms, clock_mhz, dram_gb_s,
                     gpu_chip(0, compute_capability / 10, compute_capability % 10, sms));
}

std::optional<Card> card_of(const DeviceClass& device) {
    // The board's resolved facts (machine_facts: the row of its id and subsystem, a laptop's clock,
    // the driver's values on the facts grid for an unknown id): for a stock board the row's.
    const MachineFacts& f = device.facts;
    if (f.reference_clock_khz <= 0 || f.dram_gbps() <= 0) return std::nullopt;
    auto card = card_from(device.compute_capability(), device.sms, f.reference_clock_khz * 1e-3,
                          f.dram_gbps(),
                          gpu_chip(device.pci_device_id, device.compute_capability() / 10,
                                   device.compute_capability() % 10, device.sms));
    if (card) {
        card->banks = detail::generic::ring_board(device).banks;
        card->l2    = static_cast<double>(device.l2_bytes);
    }
    return card;
}

// A launch takes the CTAs its SMs hold in rounds: as many as the kernel's registers and shared
// memory leave room for. A round lasts as long as the fullest SM needs to issue its CTAs'
// instructions, a clock each on one of four partitions, or one CTA's own chain of stalls, and then
// what its reads of the activations take: every row of the weights reads the CTA's slice of every
// column out of shared memory, kMixStaged times 128 bytes a clock. The weights come over the bus.
// The time of one mix over one to eight columns in five pairs of formats: 5 % rms, 6 % with a pair
// or a width left out of the fit (DECISIONS 400).
std::optional<double> mix_ns(const Card& c, MixSide side, QType qtype, std::int32_t n,
                             std::int32_t k, std::int32_t tokens, const Settings& s) {
    // The mix's own form at up to eight columns of a round, linear() for both sides above
    // (qwen4_hc.cu qwen4_hc_form); the kernels take a down of 256 + 4 rows and an up of 256
    // columns.
    constexpr int kFusedColumns = 8, kRank = 256, kStreams = 4;
    const bool down = side == MixSide::Down;
    if (c.arch != "70" || tokens < 1 || tokens > kFusedColumns ||
        (down ? n != kRank + kStreams || k < 1 || k % 512 != 0
              : k != kRank || n < 1 || n % 32 != 0)) {
        return std::nullopt;
    }
    const auto codec = codec_of(qtype);
    if (!codec) { return std::nullopt; }
    // As hc::Fmt counts them.
    constexpr std::array kFormats{WeightCodec::Q8, WeightCodec::Bf16, WeightCodec::GgmlQ4K,
                                  WeightCodec::GgmlQ5K, WeightCodec::GgmlQ6K};
    const auto fmt       = std::find(kFormats.begin(), kFormats.end(), *codec) - kFormats.begin();
    const FormatRow* row = format_row(qtype);
    if (fmt == std::ssize(kFormats) || row == nullptr) { return std::nullopt; }
    // qwen4_hc.cu: a down CTA has 20 rows by a slice of 512 of K, an up CTA 8 channels of the four
    // streams by the 256 of K, both 8 warps.
    constexpr int kWarps = 8, kDownRows = 20, kDownSlice = 512, kUpRows = 8 * kStreams;
    const int columns = static_cast<int>(std::bit_ceil(static_cast<unsigned>(tokens)));
    const auto r      = section_row(c, "vmix",
                                    std::string(down ? "down " : "up ") + std::to_string(fmt) + ' ' +
                                        std::to_string(columns));
    if (!r) { return std::nullopt; }
    const double ctas =
        down ? std::ceil(double(n) / kDownRows) * (k / kDownSlice) : double(n) / kUpRows;
    const double occ =
        occupancy(c, kWarps, r->registers, static_cast<double>(r->static_shared_bytes));
    const double instructions =
        loop_i(*r, &LoopCounts::total) + sched(*r, &StaticSchedule::outside_total);
    const double stalls =
        sched(*r, &StaticSchedule::stall_sum) + sched(*r, &StaticSchedule::outside_stall);
    const double launch = launch_ns(c, s, ctas);
    const double bytes  = double(n) * k * row->bits / 8.0 / c.bus;
    // The clocks a CTA reads its activations for, FP32.
    const double staged =
        kMixStaged * (down ? kDownRows * kDownSlice : kUpRows * kRank) * columns * 4.0 / 128.0;
    double rounds = 0;
    for (double left = ctas; left > 0; left -= occ * c.sms) {
        const double held = std::ceil(std::min(left, occ * c.sms) / c.sms);
        rounds += (std::max(held * kWarps * instructions / kPartitions, stalls) + held * staged) /
                  (kMixClock * c.clk);
    }
    note("launch", launch);
    note("ctas", ctas);
    note("ctas an SM", occ);
    note("rounds", rounds);
    note("weights over the bus", bytes);
    return launch + rounds + bytes;
}

std::optional<double> price_ns(const Card& card, const Call& call, std::string_view route,
                               const Settings& s, bool finite_launch) {
    // The pair (round 11): q8 n4.w1x8 = the price of n2.w1x4 x the ratio of the two with the
    // issue bound.
    if (route == "rmma.m1.n4.w1x8" && call.qtype == QType::Q8_G32_FP16) {
        note("q8 pair: a x b / ai (a = n2.w1x4, b = this route with the issue bound, ai = n2.w1x4 "
             "with it); their terms follow",
             0.0);
        note("-- a: rmma.m1.n2.w1x4", 0.0);
        const auto a = price(card, call, "rmma.m1.n2.w1x4", s, false);
        note("-- b: rmma.m1.n4.w1x8 with the issue bound", 0.0);
        const auto b = price(card, call, route, s, true);
        note("-- ai: rmma.m1.n2.w1x4 with the issue bound", 0.0);
        const auto ai = price(card, call, "rmma.m1.n2.w1x4", s, true);
        if (a && b && ai && *ai > 0) {
            const double t = *a * *b / *ai;
            return std::isfinite(t) && t > 0 ? std::optional<double>(t) : std::nullopt;
        }
    }
    // The pair above is a ratio of three prices, with no single drain to replace.
    const auto t = price(card, call, route, s, false, finite_launch);
    // A price the facts cannot give (a zero count in a row) is no price, never inf or NaN.
    return t && std::isfinite(*t) && *t > 0 ? t : std::nullopt;
}

std::optional<double> resident_ctas(const Card& card, const Call& call, std::string_view route) {
    const auto m = parse_rmma(route);
    if (!m) return std::nullopt;
    const auto r = launched_rmma_row(card, call, *m, true);
    if (!r) return std::nullopt;
    return occupancy(card, m->A * m->B, r->registers, static_cast<double>(r->static_shared_bytes));
}

std::optional<double> explain_ns(const Card& card, const Call& call, std::string_view route,
                                 std::vector<Term>& terms, const Settings& s) {
    terms.clear();

    // Reset on every way out, a throw included: no later price on this thread writes to `terms`.
    struct Sink {
        explicit Sink(std::vector<Term>* t) { g_terms = t; }

        ~Sink() { g_terms = nullptr; }

        Sink(const Sink&)            = delete;
        Sink& operator=(const Sink&) = delete;
    } sink(&terms);

    return price_ns(card, call, route, s);
}

namespace {

// The routes an architecture's kernels give each decoder (the register MMA's) and each R8 codec, by
// name: read once from the keys of its snapshot's rows, some thousand of them.
struct ArchRoutes {
    std::map<std::string, std::set<std::string>> rmma, clustered, r8; // clustered: sm_90's
};

const ArchRoutes& arch_routes(const std::string& arch) {
    static std::mutex mutex;
    static std::map<std::string, ArchRoutes> read;
    const std::lock_guard lock(mutex);
    const auto [it, first] = read.try_emplace(arch);
    if (!first) return it->second;
    // Key: decoder w_m w_k m n cluster epilogue latency sums.
    for (const std::string& key : kf::rmma_row_keys(arch)) {
        std::istringstream in(key);
        std::string d;
        int wm = 0, wk = 0, m = 0, nn = 0, cl = 0, epi = 0, lat = 0, sums = 0;
        in >> d >> wm >> wk >> m >> nn >> cl >> epi >> lat >> sums;
        if (lat != 0 || sums != 0) continue;
        std::string name = "rmma.m" + std::to_string(m) + ".n" + std::to_string(nn) + ".w" +
                           std::to_string(wm) + "x" + std::to_string(wk);
        if (cl != 1) name += ".c" + std::to_string(cl);
        (cl == 1 ? it->second.rmma : it->second.clustered)[d].insert(std::move(name));
    }
    for (const auto& [key, f] : kf::section_rows(arch, "r8")) {
        (void)f;
        std::istringstream in(key);
        std::string codec;
        int w = 0, rows = 0;
        in >> codec >> w >> rows;
        it->second.r8[codec].insert("r8.w" + std::to_string(w) + "r" + std::to_string(rows));
    }
    return it->second;
}

// The routes that take a call and have a price on the card, by name.
std::vector<Priced> priced_routes(const Card& card, const Call& call, const Settings& s) {
    std::set<std::string> names;
    const auto add = [&](const std::map<std::string, std::set<std::string>>& of,
                         const std::string& codec) {
        if (const auto it = of.find(codec); !codec.empty() && it != of.end())
            names.insert(it->second.begin(), it->second.end());
    };
    const double T = std::max<double>(call.tokens, 1.0);
    if (T >= 5 && mmq_takes(call)) names.insert("ggml_mmq");
    if (T <= 8) names.insert("ggml_vec");
    const ArchRoutes& routes = arch_routes(card.arch);
    const std::string dec    = rmma_decoder(card, call.qtype, call.k);
    add(routes.rmma, dec);
    if (card.cc >= 90) add(routes.clustered, dec);
    if (T <= 8) add(routes.r8, r8_codec(call.qtype));
    std::vector<Priced> out;
    for (const std::string& r : names)
        if (const auto t = price_ns(card, call, r, s)) out.push_back({r, *t});
    return out;
}

} // namespace

std::vector<std::string> candidates(const Card& card, const Call& call, const Settings& s) {
    std::vector<std::string> out;
    for (Priced& p : priced_routes(card, call, s)) out.push_back(std::move(p.route));
    return out;
}

std::vector<detail::generic::Route> device_routes(const detail::generic::Problem& problem,
                                                  std::int32_t tokens) {
    if (tokens < 1 || tokens > kMaxTokens || route_policy() == RoutePolicy::Legacy) return {};
    const FormatRow* format = format_row(problem.qtype);
    if (format == nullptr || !format->ordered) return {};
    // The analyzer prices A16 calls (the exam grids'); an A4 call (NVFP4 under --activations a4)
    // keeps its measured A4 bands and the rules. Those bands begin with a prefill's: below them no
    // kernel of 4-bit activations takes a call (candidate_speed_width), and it is what AllowA8
    // makes of it.
    if (tokens >= detail::generic::kPrefillBandMinTokens &&
        detail::generic::compute_class(problem.qtype, problem.policy) !=
            detail::generic::ComputeClass::A16)
        return {};
    const DeviceClass* dp = nullptr;
    try {
        dp = &device_class();
    } catch (const std::exception&) {
        return {}; // no device and no substitute (a CPU-only context): the older authorities answer
    }
    const DeviceClass& d = *dp;
    for (const std::string_view chip : kHeldChips)
        if (d.chip == chip && tokens <= kDecodeMaxTokens) return {};
    for (const QType held : kHeldFormats)
        if (problem.qtype == held && tokens <= kDecodeMaxTokens) return {};
    if (!answers_width(d.chip, tokens)) return {};
    // The architectures the switch scored (sm_75, sm_86, sm_89, sm_120a) on boards with tensor
    // cores. Volta keeps its HMMA authority: the analyzer prices its substitutes, but they are not
    // scored yet (the GV100's HMMA priced 11.8 us where it takes 20, the sealed exam 25.11).
    const int cc = d.compute_capability();
    if ((cc != 75 && cc != 86 && cc != 89 && cc != 120) || d.facts.mma_slow) return {};
    const auto kernels = kf::sass_arch_of(d, substituted_device_class() != nullptr);
    // Keyed by every number the price reads of the board (its SMs, clock and bus), not its name:
    // two classes of one chip and SM count on other clocks or memory price apart.
    std::string key =
        d.id() + '|' + std::to_string(d.sms) + '|' + std::to_string(d.facts.reference_clock_khz) +
        '|' + std::to_string(d.facts.dram_gbps()) + '|' + kernels.value_or("-") + '|' +
        std::to_string(static_cast<int>(problem.qtype)) + '|' +
        std::to_string(static_cast<int>(problem.epilogue)) + '|' + std::to_string(problem.n) + '|' +
        std::to_string(problem.k) + '|' + std::to_string(tokens);
    static std::mutex mu;
    static std::unordered_map<std::string, std::vector<detail::generic::Route>> memo;
    {
        std::lock_guard lock(mu);
        if (const auto it = memo.find(key); it != memo.end()) return it->second;
    }
    std::vector<detail::generic::Route> out;
    const auto card = card_of(d);
    if (card && kernels && *kernels == card->arch) {
        // The evidence walk consumes a schedule order, just as the relative
        // trees consume schedule features. Keep its tested implementations
        // until we can replace both together. Pricing the compact body in
        // this walk also flips unrelated R8 calls to ggml_vec, including
        // regressions on warm two-column calls. Standalone rank(), price_ns()
        // and execution reports still use the launched kernel's actual facts.
        const Call plan{problem.qtype, problem.epilogue, problem.n,
                        problem.k,     tokens,           KernelView::ScheduleEvidence};
        for (const Priced& p : rank(*card, plan)) {
            if (const auto r = detail::generic::parse_route(p.route)) out.push_back(*r);
            if (p.route.rfind("rmma.", 0) == 0) break;
        }
    }
    std::lock_guard lock(mu);
    return memo.emplace(std::move(key), std::move(out)).first->second;
}

std::vector<Priced> rank(const Card& card, const Call& call, const Settings& settings) {
    Settings s            = settings;
    s.queue_law           = false; // an order is the round law's (Settings::queue_law)
    std::vector<Priced> v = priced_routes(card, call, s);
    std::stable_sort(v.begin(), v.end(), [](const Priced& a, const Priced& b) {
        return a.ns < b.ns || (a.ns == b.ns && a.route < b.route);
    });
    return v;
}

} // namespace ninferno::ops::route_analyzer
