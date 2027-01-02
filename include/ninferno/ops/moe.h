#pragma once

// ninferno::ops - the generic sparse Mixture-of-Experts Op: any expert count, top-k, hidden width,
// expert width, router scoring, activation and weight format, with an optional shared expert.
//
// The shape-owned MoE Ops stay the fast paths for the geometries they register (sparse_moe:
// Qwen3.5/3.6-MoE 256x512 top-8; gemma4_moe: Gemma 4 26B-A4B 128x704 top-8). Every other MoE
// geometry runs here.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/linear.h"
#include "ninferno/option_enums.h"

#include "core/cuda_stream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>

namespace ninferno::ops {

/// How router logits become scores, and which scores select experts.
enum class MoeScoring : std::uint8_t {
    Softmax, ///< s = softmax(logits) over all E experts (Qwen-MoE, Mixtral, gpt-oss, Granite-MoE)
    Sigmoid, ///< s = sigmoid(logits) (DeepSeek-V3 / GLM-style routers)
};

/// The expert activation between gate/up and down, with g = gate row, u = up row (bias included).
enum class MoeActivation : std::uint8_t {
    SwiGlu,        ///< silu(g) * u
    GeGluTanh,     ///< gelu_tanh(g) * u
    ClampedSwiGlu, ///< gpt-oss: g' = min(g, limit), u' = clamp(u, -limit, limit),
                   ///< (u' + 1) * g' * sigmoid(alpha * g')
    Relu2,         ///< NemotronH: relu(u)^2 of a non-gated expert (gate_up holds up rows only:
                   ///< [E * F, H]; the shared expert is non-gated too: shared_gate_up [Fs, H])
    Situ,          ///< Inkling 2: alpha tanh(g / alpha) sigmoid(g) * limit tanh(u / limit), a
                   ///< soft-capped SiLU gate times a soft-capped up (alpha = the gate's cap 4,
                   ///< limit = the up's cap 25; llama.cpp LLM_FFN_SITU)
};

/// Row order of one expert's 2F gate/up rows in the stacked gate_up plane.
enum class MoeGateUpLayout : std::uint8_t {
    Concatenated, ///< rows [0, F) gate, [F, 2F) up (Qwen, Mixtral, Gemma)
    Interleaved,  ///< row 2i gate i, row 2i+1 up i (gpt-oss)
};

enum class MoeEpilogue : std::uint8_t {
    Store,       ///< out = MoE(x)
    AddResidual, ///< out += MoE(x) (out holds the residual on entry)
};

/**
 * The stored form of one MoE layer. E experts over hidden width H, each with an F-wide
 * intermediate, stacked expert-major. Every Weight is a complete matrix in any format the generic
 * projection path computes (BF16, FP8 row, NVFP4 with one divisor per stacked source, MXFP4,
 * Q4/Q5/Q6 G64, Q8 G32).
 *
 * - router: [E, H]. router_bias: optional FP32 or BF16 [E], added to the logits.
 * - selection_bias: optional FP32 [E], added to the scores for selection only (Sigmoid routers'
 *   correction bias); it never enters a weight.
 * - expert_scale: optional FP32 [E], multiplies the route weight of a selected expert.
 * - gate_up: [E * 2F, K], expert e's rows at [e * 2F, (e + 1) * 2F) in `gate_up_layout` order.
 *   K is H, or wider when the stored bank's reduction axis is zero-padded to a block multiple (a
 *   GGUF whose H no 256-value block divides, padded so its K/IQ formats apply): the Op feeds the
 *   bank x widened with zeros, which the padded columns multiply, so the result is unchanged.
 *   gate_up_bias: optional FP32 or BF16 [E * 2F], same row order.
 * - down: [E * H, F], expert e's rows at [e * H, (e + 1) * H). down_bias: optional [E * H].
 * - shared_gate_up [2Fs, H] (concatenated), shared_down [H, Fs]: an optional always-selected
 *   shared expert with the SwiGlu activation and unit route weight; shared_gate: optional [1, H],
 *   whose sigmoid(shared_gate . x) multiplies the shared expert's output. shared_up [Fs, H]: the
 *   up rows where the file stores gate and up in two formats; shared_gate_up then holds the gate
 *   rows [Fs, H] alone. Empty Weights (qdata null) are absent.
 */
/// The planes an expert is moved by, in this order: gate/up's code, high and scale, down's, then
/// those of the ups where they are a bank of their own (MoeWeights::up; else empty).
inline constexpr int kExpertPlanes = 9;

/// The assignments after which having been routed counts half (MoeDeviceCache::heat): 24 tokens of
/// eight experts each.
inline constexpr int kExpertHeatHalf = 192;

/// The expert offload's device-side cache of one MoE layer: a staged call copies each missed
/// expert it sends over PCIe straight into a slot, that of the coldest expert the call does not
/// route, and rewrites both experts' table entries. An expert's heat is how many of the layer's
/// admitting calls routed it, one kExpertHeatHalf assignments ago counting half. Over
/// the routing of 14,000 answered tokens that is 4 to 14 % fewer misses than a CLOCK with half the
/// experts held (Qwen3.6-35B, Gemma 4 26B; decision 344).
struct MoeDeviceCache {
    int* slot_of                = nullptr; // [E] slot or -1 (device)
    int* expert_of              = nullptr; // [slots] expert or -1 (device)
    float* heat                 = nullptr; // [E], in units that grow with `routed` (device)
    int* routed                 = nullptr; // assignments since the heats were scaled down (device)
    int slots                   = 0;
    std::uint8_t* slot_base     = nullptr;
    std::size_t slot_bytes      = 0;
    const std::uint8_t* bank[kExpertPlanes] = {}; // the mapped banks' planes
    std::size_t plane[kExpertPlanes]        = {}; // one expert's bytes in each
    // A prompt's call (ops::prefill_routes_active) of more assignments stages without admitting: it
    // routes nearly every expert of every layer, so admitting it thrashes the cache (admitting
    // all: prefill -4..0 %, RTX 5090 / 3090 / 4070 Ti). A decode's round admits at any width.
    int admit_assignments = 256;
    // The slots are lent (moe_lend): no call admits.
    bool lent = false;
};

/// The bytes of a staged call's copy plan (MoeWeights::stage_plan): a count, then each copy's
/// source planes and its slot, for the most experts a staged layer has.
inline constexpr int kMoeStageMaxExperts = 1024;
inline constexpr std::size_t kMoeStagePlanBytes =
    16 + kMoeStageMaxExperts * (kExpertPlanes + 1) * sizeof(void*);

/// The expert offload's prestaging (#1578), shared by a trunk's MoE layers: once a prefill-width
/// call (at least min_assignments_per_expert assignments an expert: nearly every expert routed) of
/// layer L has launched its expert stages, it copies layer L + 1's missed experts into the bank
/// (the layers' staging, MoeWeights::staging) on `stream`, beside layer L + 1's attention; layer L
/// + 1's call then reads them from the bank instead of copying them itself. Host state: `pending`,
/// the layer whose copies the bank holds and has not taken yet, and `recorded`, that a kernel
/// recording (core/kernel_recording.h) put them there, which copies nothing.
struct MoePrestage {
    std::uint8_t* bank               = nullptr;
    int slots                        = 0; // slots of slot_bytes in the bank
    std::size_t slot_bytes           = 0;
    int* slot_of                     = nullptr; // [E] expert -> its bank slot or -1 (device)
    void* plan                       = nullptr; // the copy plan, kMoeStagePlanBytes (device)
    cudaStream_t stream              = nullptr;
    cudaEvent_t fork                 = nullptr;
    cudaEvent_t join                 = nullptr;
    int min_assignments_per_expert   = 8;
    const struct MoeWeights* pending = nullptr;
    bool recorded                    = false;
};

/// The most tokens of an offloaded call (MoeWeights::offloaded) whose experts are computed
/// together: a wider prompt call copies the missed experts once for all of its tokens (DECISIONS
/// 339), and its workspace stays that of 4096, by which every expert has the rows its tiles take.
inline constexpr std::int32_t kMoeOffloadTile = 4096;

/// The width of the tiles of `tokens`: even ones, so that none is short.
[[nodiscard]] constexpr std::int32_t moe_offload_tile(std::int32_t tokens) noexcept {
    const std::int32_t tiles = (tokens + kMoeOffloadTile - 1) / kMoeOffloadTile;
    return ((tokens + tiles - 1) / tiles + 63) / 64 * 64;
}

struct MoeWeights {
    Weight router;
    Tensor router_bias;
    Tensor selection_bias;
    Tensor expert_scale;
    Weight gate_up;
    Tensor gate_up_bias;
    Weight down;
    Tensor down_bias;
    Weight shared_gate_up;
    Weight shared_down;
    Weight shared_gate;
    Weight shared_up;
    /// The shared expert's projections run on the generic projection path under this policy (the
    /// artifact's, where both of them allow it; moe_policy). Under AllowA8 an NVFP4 projection
    /// takes the generic int8 W4A8 from 17 tokens on every build, except that a speed-profile call
    /// (decode batch, speculative verify) of 17-32 tokens where the BF16 MMA is native runs the
    /// A16 register MMA (W4A8 from 33 tokens);
    /// R8 at decode only without the native NVFP4 kernels. Under
    /// AllowA4 (either projection recorded for A4) they run as under AllowA8, except an NVFP4
    /// projection where the build has the W4A4 kernels (sm_120a), which runs A16 at every width
    /// (moe.cpp shared_projection_policy).
    LinearPolicy shared_policy = LinearPolicy::A16Only;
    /// The routed experts' policy (the artifact's, where both banks allow it; moe_policy). NVFP4
    /// banks under AllowA8 (A8 without A4) take the grouped int8 W4A8 on a prefill call of 17
    /// tokens or more (the prefill route profile) on every build; on builds without the native
    /// NVFP4 kernels also on a wide call of the speed profile (past narrow_mean_slots), which
    /// sm_120a keeps on its A16 plan. AllowA4 (either bank recorded for A4) keeps NVFP4 banks on
    /// A16 at every width where the build has W4A4 kernels (sm_120a) and otherwise reads as
    /// AllowA8. Under AllowA8 a codebook bank (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) may compute
    /// a decode call (T <= 4, as the dense R8) with the activation quantized to int8 per 32 values
    /// (the generic path's R8 arithmetic), on the GPU classes whose default route lists it. A
    /// prefill call of at most four tokens (a prompt that short) is a decode width too; a longer
    /// prompt's chunking never leaves such a tail. Every other call (T >= 5, K too wide for a CTA's
    /// quantized activation: above 10922 at T = 3 or 4, a route-table band marked A16), and every
    /// call under A16Only, computes A16.
    LinearPolicy expert_policy = LinearPolicy::A16Only;
    /// A prompt's calls (the prefill route profile) take the experts at AllowA8 whatever
    /// expert_policy says: NVFP4 banks whose publisher marked them for 16-bit activations, where
    /// what shorter ones cost was measured (models/common/prompt_activations.h).
    bool prompt_a8 = false;
    /// Expert relocation (optional; expert offload). Device arrays of 3E pointers, plane-major:
    /// expert e's rows of a bank (gate/up: its 2F rows, or F for a non-gated expert; down: its H
    /// rows) start at table[e] in the code plane, table[E + e] in the high plane and table[2E + e]
    /// in the scale plane (entries of a plane the bank lacks are not read), each laid out as in
    /// the bank (the same row bytes per plane and order), instead of at its place in the bank.
    /// gate_up and down still give each bank's format and geometry. A table entry may point at
    /// device memory or at mapped pinned host memory, and may change between calls (it is read on
    /// the device at every call, so a captured graph follows it). An NVFP4 bank's
    /// divisors stay the bank's, at weight_divisors. Both null: the banks as stored. The result is
    /// the same with or without a table whose rows hold the bank's bytes.
    const std::uint8_t* const* gate_up_experts = nullptr;
    const std::uint8_t* const* down_experts    = nullptr;
    /// `up`'s, where the ups are a bank of their own (gate_up_experts then holds the gates' rows).
    const std::uint8_t* const* up_experts = nullptr;
    /// Miss staging (optional, with the relocation tables). A call of at most 256 (token, expert)
    /// assignments first copies the planes of each routed expert whose code-plane entry lies
    /// outside [held_begin, held_end) (the cache's VRAM) into a slot of `staging` at a copy
    /// kernel's full PCIe rate, writes the call's own tables into `call_tables` (kExpertPlanes * E
    /// entries: 3E gate/up, 3E down, 3E up) and runs the expert stages on those. A miss beyond
    /// `staging`'s slots of moe_expert_slot's bytes (and the device cache's) is read in place. All
    /// are device memory the caller owns; the result is the same.
    const std::uint8_t* held_begin   = nullptr;
    const std::uint8_t* held_end     = nullptr;
    std::uint8_t* staging            = nullptr;
    std::size_t staging_bytes        = 0;
    const std::uint8_t** call_tables = nullptr;
    /// The banks lie in host memory (expert offload): a call past kMoeOffloadTile tokens routes all
    /// of them and stages their misses once, then computes in tiles of at most that many.
    bool offloaded = false;
    /// CPU experts (with staging; ops/host_moe): of a staged call's misses the share
    /// pcie_share256 / 256 with the most tokens is copied over PCIe, the rest is computed by the
    /// host pool behind `cpu_mailbox` (a mapped host_moe::Mailbox, its device pointer) and added
    /// after the combine. `cpu_state`: two device words the caller zeroes once; `zero_expert`:
    /// device bytes, zero, of at least one plane of an expert. The CPU experts' arithmetic is
    /// ggml's, so such a call is close to the all-GPU one, not equal.
    void* cpu_mailbox        = nullptr;
    std::size_t cpu_x_offset = 0, cpu_y_offset = 0;
    unsigned* cpu_state             = nullptr;
    const std::uint8_t* zero_expert = nullptr;
    int pcie_share256               = 256;
    int cpu_min_misses = 4; ///< a staged call with fewer misses sends them all over PCIe
    int cpu_layer                   = 0; ///< this layer's id to the host's pool and readers
    /// Staged calls' counters (device, 4 words): calls, distinct routed experts, staged, CPU.
    unsigned long long* stage_stats = nullptr;
    /// The device-side cache (optional, with staging): misses are admitted into it.
    const MoeDeviceCache* device_cache = nullptr;
    /// Device scratch the staging's two kernels hand the copies over in (kMoeStagePlanBytes).
    void* stage_plan = nullptr;
    /// Prestaging (optional, with staging and the device cache; #1578): the trunk's shared state,
    /// the next MoE layer (null: none) and this layer's bank (its trunk index % 2).
    MoePrestage* prestage           = nullptr;
    /// A prefetch's plan scratch (moe_prefetch; kMoeStagePlanBytes, its own: a prefetch runs beside
    /// another layer's call, whose plan is `stage_plan`).
    void* prefetch_plan             = nullptr;
    const MoeWeights* prestage_next = nullptr;
    int prestage_bank               = 0;
    /// A file-resident layer (#1574; with staging): its banks stay in the artifact's file, its
    /// expert tables point at nothing it does not hold. Every expert a call misses is read by the
    /// host's readers behind `fetch_box` (a mapped host_moe::FetchBox, its device pointer) into
    /// `fetch_bounce` (mapped pinned, a staging slot a copy index) and copied from there; such a
    /// layer is never prestaged, read in place or given CPU experts. `fetch_state`: two device
    /// words the caller zeroes once. The bytes are the bank's: the result is the same.
    void* fetch_box                  = nullptr;
    const std::uint8_t* fetch_bounce = nullptr;
    unsigned* fetch_state            = nullptr;
    /// A gated bank whose gate and up rows have two formats (a GGUF mixed tensor by tensor:
    /// unsloth's Qwen4 IQ1 and IQ2 files): gate_up then holds the gate rows alone, [E * F, K], and
    /// this one the up rows, likewise. The first stage runs as two launches. Formats of GGUF
    /// tensors only; no expert biases.
    Weight up;
};

/// One expert's bytes in each plane of a relocatable bank (MoeWeights::gate_up_experts): {code,
/// high, scale}, 0 for a plane the bank lacks; rows / experts rows at the bank's row bytes per
/// plane. The bank's planes start at qdata, qhigh and scales, expert e's rows of a plane at e times
/// its bytes there, but for the scales of a bank whose experts share scale tiles
/// (moe_shares_scale_tiles). Throws for a layout an expert is not one run of per plane.
[[nodiscard]] std::array<std::size_t, 3> moe_expert_plane_bytes(const Weight& bank,
                                                                std::int32_t experts);

/// Whether the experts of an NVFP4 bank end inside a scale tile of 128 rows (Nemotron 3.5's have
/// 1,856): the tile holds the scales of two, and neither moves alone. Its scales for that, every
/// expert's in tiles of its own, the last one filled up: moe_expert_plane_bytes says how many, and
/// moe_own_scale_tiles writes them to host memory, expert after expert, from those of the bank.
[[nodiscard]] bool moe_shares_scale_tiles(const Weight& bank, std::int32_t experts) noexcept;
void moe_own_scale_tiles(const Weight& bank, std::int32_t experts, const std::uint8_t* scales,
                         std::uint8_t* out);

/// A staged or cached expert of a layer: one expert's bytes in each of its planes
/// (moe_expert_plane_bytes of the layer's banks) and where each starts, on a 256-byte boundary.
struct MoeExpertSlot {
    std::array<std::size_t, kExpertPlanes> plane{};
    std::array<std::size_t, kExpertPlanes> at{};
    std::size_t bytes = 0;
};

[[nodiscard]] MoeExpertSlot moe_expert_slot(const MoeWeights& weights, std::int32_t experts);
/// A MoE pair's policy from its two projections' (the routed banks, or the shared expert's gate/up
/// and down): A16Only unless both allow A8; then AllowA4 where either allows A4, else AllowA8.
/// Where the build has W4A4 kernels (sm_120a) an AllowA4 pair's NVFP4 projections stay A16 at every
/// width (no W4A4 on this path, no int8 W4A8); elsewhere AllowA4 reads as AllowA8.
LinearPolicy moe_policy(LinearPolicy gate_up, LinearPolicy down);

/// The shared expert's policy from its projections': moe_policy.
LinearPolicy shared_moe_policy(LinearPolicy gate_up, LinearPolicy down);

/// The routing and activation choices of a layer; everything else comes from the weights.
struct MoeConfig {
    std::int32_t top_k           = 0;
    MoeScoring scoring           = MoeScoring::Softmax;
    bool renormalize             = true; ///< w_k = s_k / sum over the selected scores
    float routed_scale           = 1.0F; ///< multiplies every routed weight
    MoeActivation activation     = MoeActivation::SwiGlu;
    float alpha                    = 1.702F; ///< ClampedSwiGlu; Situ: the gate's soft cap
    float limit                    = 7.0F;   ///< ClampedSwiGlu; Situ: the up's soft cap
    /// Relu2: when positive, the up sum is soft-capped first, relu(c tanh(u / c))^2 (Mistral 5's
    /// clamped squared ReLU, c = 16); 0 keeps plain relu(u)^2.
    float relu2_clamp              = 0.0F;
    MoeGateUpLayout gate_up_layout = MoeGateUpLayout::Concatenated;
    /// Programmatic dependent launches through the decode chain where the device and the layer
    /// take them; false keeps a pass's chain on plain launches (a drafter's: Nemotron 3.5 MTP).
    bool pdl = true;
    /// Read the final router logits directly from router_input, bypassing the
    /// router matrix. The activation used by the experts remains x.
    bool router_input_logits = false;
};

/**
 * Whether a prompt reads these expert banks faster on activations shorter than 16 bits
 * (MoeWeights::prompt_a8): two NVFP4 banks on a build with the FP4 block-scaled MMA (sm_120a).
 */
[[nodiscard]] bool moe_short_prompt_tier(const MoeWeights& weights);

/**
 * Transient capacity moe needs for every T in [min_tokens, max_tokens], under either route profile
 * and whatever plan the route table gives. Invalid layers, configs or intervals throw.
 */
[[nodiscard]] std::size_t moe_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                              std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * The bytes of the experts' weights a call of `tokens` columns is expected to read: of those that
 * some column takes where each takes its top_k at random. moe() tells them the companion of the
 * graph it is captured in (core/weight_walk.h, passes) on its own stream; a family that has it run
 * beside its other calls tells them on the stream that waits for it.
 */
[[nodiscard]] std::uint64_t moe_expected_bytes(const MoeWeights& weights, const MoeConfig& config,
                                               std::int32_t tokens);

/// Expert offload: the experts `ids` routes (device, `assignments` entries in [0, E)) that the
/// layer's device cache misses are copied into it (admitted by its rule), nothing computed: a
/// prefetch of a predicted routing, on its own stream beside another layer's call (whose call
/// tables, staging and plan it never touches). `ctas` copy CTAs (0: a quarter of the SMs, at
/// least 16: the link's rate beside the other stream's work). False, nothing launched, where
/// the layer has no device cache or its banks stay in the file.
bool moe_prefetch(const MoeWeights& weights, const MoeConfig& config, const int* ids,
                  int assignments, int ctas, cudaStream_t stream);

/// Loan prefixes from distinct layers of the same cache, on one
/// stream. Each layer retains its own table and device-side owner map.
inline constexpr int kMoeLoanLayers = 16;

struct MoeLoan {
    const MoeWeights* weights;
    int count;
};

void moe_lend_batch(std::span<const MoeLoan> layers, cudaStream_t stream);

/// The slots [first, first + count) of a layer's device cache lent to other work (#2335): their
/// experts' table entries point at the bank until moe_take_back, which copies them into their slots
/// again (`ctas` copy CTAs) and puts the entries right. Between the two no call may admit into the
/// cache (MoeDeviceCache::lent): the slots stay their experts' in its books. Both run
/// in the stream's order. For a layer with a device cache whose banks are in host memory.
void moe_lend(const MoeWeights& weights, int first, int count, cudaStream_t stream);
void moe_take_back(const MoeWeights& weights, int first, int count, cudaStream_t stream);

/**
 * Op: moe
 *
 * Math / indexing, per column t of x [H, T] (every column independent):
 *
 *   l        = router . x[:,t] + router_bias                       (E logits)
 *   s        = softmax(l)  |  sigmoid(l)                           (per MoeScoring)
 *   top      = the top_k experts by s + selection_bias; at an exact tie the lower id wins
 *   w_e      = (renormalize ? s_e / sum_{top} s : s_e) * routed_scale * expert_scale[e]
 *   g, u     = the gate / up rows of expert e: GateUp_e . x[:,t] + gate_up_bias_e
 *   y_e      = Down_e . act(g, u) + down_bias_e                    (act per MoeActivation)
 *   r        = sum_{e in top} w_e y_e
 *              + [shared] sigmoid(shared_gate . x[:,t]) * SharedDown . swiglu(SharedGateUp . x)
 *   out[:,t] = r   (Store)   |   out[:,t] + r   (AddResidual)
 *
 * with silu(z) = z / (1 + e^-z), gelu_tanh(z) = z/2 (1 + tanh(sqrt(2/pi)(z + 0.044715 z^3))).
 *
 * Supported domain: 1 <= top_k <= min(E, 32), E <= 1024, H and F positive with every weight's
 * format K rule (MXFP4 K % 32, NVFP4 K % 64 and N % 128, ...); x and out contiguous BF16 [H, T],
 * T >= 1, x (and router_input) 16-byte aligned. Anything else throws std::invalid_argument before
 * a launch.
 *
 * Numeric: the oracle evaluates the formula in FP64 from the represented BF16 inputs and the exact
 * stored-weight decode. Logits, scores and route weights are FP32; the gate/up product and each
 * selected expert's output are rounded to BF16 once each (as the published reference kernels
 * do); the sum over experts is FP32 and rounded once into out. A grouped stage that computes A8
 * (expert_policy) reads its activation (x for gate/up, act(g, u) for down) quantized per 32
 * values as the generic path's R8 does: the oracle takes that quantization, and the criterion is
 * the A16 one.
 *
 * Token invariance: under the prefill route profile (ops::ScopedPrefillRoutes) every call sums
 * every dot product in one fixed order and the experts in rank order, so a column's bytes do not
 * depend on T or on its position in the call. A shared expert is a dense linear: of a GGUF block
 * format under an int8 policy its kernel goes by the call's width (ninferno/ops/prefill_routes.h).
 *
 * Effects: out is the only observable mutation. x, out, every weight plane and live workspace are
 * pairwise non-overlapping. Stream-ordered, no host synchronisation, CUDA-graph capturable; the
 * launch geometry depends only on T and the layer, never on routing.
 *
 * router_input, when given, is what the router reads instead of x (contiguous BF16 [H, T], the
 * same T): a family whose router sees a differently normalized stream (Gemma 4) passes it.
 * With router_input_logits, router_input is required and instead contains the final logits
 * as contiguous BF16 [E,T], promoted to FP32 before selection. No router bias is allowed.
 * The router weight still defines the layer geometry and plan, but its values are not read.
 */
void moe(const Tensor& x, const MoeWeights& weights, const MoeConfig& config, MoeEpilogue epilogue,
         Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
         const Tensor* router_input = nullptr);

/// What tune_moe did for one layer (summary: one line for the startup log).
struct MoeTuneReport {
    bool ran      = false; ///< plans are in place for the layer (timed now or read from the cache)
    bool cached   = false; ///< read from the cache (or tuned earlier in this process)
    int improved  = 0;     ///< widths whose plan the timing changed
    std::string summary;
};

/// The MoE tuner's mode (MaintainerOptions::moe_tune; TuneMode::Off by default: tune_moe times
/// nothing) and where its file lives (MaintainerOptions::tune_cache: <dir>/moe_tune.json; empty:
/// NInferno's cache directory). The engine sets both at construction.
void set_moe_tune(TuneMode mode, const std::filesystem::path& cache_dir);

/**
 * Tunes this layer's decode routes on this GPU: at T = 1..max_tokens (at most 16), every widths a
 * route table does not cover, the plan of the least time on the layer's own weights (each call
 * after an L2 flush, the median of nine), where it is at least 3 % under the default one; moe()
 * then takes it. Prefill routes (T >= 17, token-invariant) are not touched. The choices persist
 * per GPU class and layer (<tune cache>/moe_tune.json, set_moe_tune), so a restart takes the same
 * plans and gives the same bytes without timing. Off (the default) keeps the default plans;
 * Retune times again. Call it at load, outside
 * any stream capture, before the free memory is measured: it allocates its own buffers (x, out,
 * workspace, an L2 flush where it fits) and frees them on return. A layer tuned before (the same
 * key) returns at once. Invalid layers throw as moe() does; a failure while timing leaves the
 * default plans and says so in the summary.
 */
MoeTuneReport tune_moe(const MoeWeights& weights, const MoeConfig& config, std::int32_t max_tokens,
                       cudaStream_t stream);

/// The file tune_moe's plans come from, for the decision fingerprint: "moe_tune.user", the user's
/// own cache, which is read only while --moe-tune times ("<file name> sha256:<hex of its
/// bytes>", "absent" when it does not exist yet). Empty while the tuner is off.
[[nodiscard]] std::map<std::string, std::string> moe_tune_sources();

} // namespace ninferno::ops
