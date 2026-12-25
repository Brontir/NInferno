// The companion of a decode graph (weight_walk.h).

#include "core/weight_walk.h"

#include "core/device.h"
#include "core/device_class.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ninferno {

namespace {

// The device's words: a mark a share, the graphs that have ended, the graph before which no
// companion waits, one that only keeps the reads alive, the CTAs of companions that have begun, and
// the last companion on each SM.
constexpr int kEndsWord = kWalkMostShares, kQuietWord = kEndsWord + 1, kSinkWord = kEndsWord + 2,
              kBegunWord = kEndsWord + 3, kSmWords = 1024, kMostSms = 512;
constexpr int kWords     = kSmWords + kMostSms;
// Words that say which companion of a plan gave up: plans that far apart share one.
constexpr std::size_t kGaveUpWords = 1024;
constexpr int kShareDone = 0xffff;
// The longest a companion stays, 70 to 100 ms. One that is still there most likely waits for a
// graph that waits for it: something runs the kernels one after another (CUDA_LAUNCH_BLOCKING, a
// profiler, a driver with one hardware queue), or a kernel of the graph finds no SM to start on. Or
// the graph is late, as at its first launch. So it gives up, and none comes before twice as many
// graphs.
constexpr long long kMostCycles = 200'000'000;
// The longest a graph waits for its companion to begin, some 0.4 ms. The longest wait of 2751
// rounds was 27 us, but one for good would stop the server, and without its companion a graph runs
// too.
constexpr long long kMostWait = 1'000'000;
// The words a lane reads of a piece: of four rows a sector of every four, up to twenty a row. A
// format of several planes has eight sectors of the first, and the others' words take the places of
// the third and the fourth.
constexpr int kRowsOfLane = 4, kWordsOfRow = 5, kLoads = kRowsOfLane * kWordsOfRow;
constexpr std::size_t kMostCalls = 0x7ffe; // a mark holds the call's number in fifteen bits

// A call as the companion reads it from the device.
struct Followed {
    WalkCall call;
    float before = 0; // the bytes the followed calls have read when it begins
    float after  = 0; // and when it ends
    float unit   = 0; // and what one more unit of every share adds
    float others = 0; // the bytes other kernels have read when it begins (WeightWalk::passes)

    friend constexpr bool operator==(const Followed&, const Followed&) = default;
};

// Between two looks at a word that says how far the graph is: a CTA that looks without a pause
// holds up the loads of the others on its SM. A microsecond, a tenth of a dense call, made the
// rounds of Gemma 4 E4B 0.6 % shorter on an RTX 5090, of 12B 0.7 % on a 4090 and 0.3 % on a 5070
// Ti; half of it and twice as much came within 0.4 % of that.
__device__ __forceinline__ void nap() { __nanosleep(1000); }

__device__ __forceinline__ int mark_at(const int* p) {
    int v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// A node behind the last call a graph's companion follows: the companion ends, and the next one's
// marks are clean.
__global__ void weight_walk_end_kernel(std::int32_t* words) {
    if (threadIdx.x < static_cast<unsigned>(kWalkMostShares)) words[threadIdx.x] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        words[kEndsWord] += 1;
    }
}

// Each warp follows a group of shares: unit d of every one in turn, 32 rows of it at a time, a word
// of every DRAM sector of those rows. One such piece is on its way at a time. More of them bring
// more, and slow the light kernels beside it by more than they save.
//
// Real loads, not prefetch.global.L2: an SM drops up to a third of the prefetches that follow one
// another closely.
//
// It has to be thin: a dense tile of three CTAs to an SM leaves one warp of the companion 128
// registers a thread (Totals::registers). Beside a companion of 151 two of the three fitted, the
// tile's other CTAs ran in a second wave, and an RTX 4070 Ti SUPER gained 0.3 % of a round, not 6.
struct Follower {
    const Followed* calls;
    int count;
    std::int32_t* words;
    int graph;
    float ahead;
    std::uint32_t* gave_up;
    unsigned sink             = 0;
    unsigned long long pieces = 0;

    __device__ __forceinline__ void run(int follower, int followers);
};

__device__ __forceinline__ void Follower::run(int follower, int followers) {
    const int lane        = threadIdx.x & 31;
    const long long start = clock64();
    const auto given_up   = [&] {
        if (clock64() - start <= kMostCycles) return false;
        words[kQuietWord] = 2 * graph + 16;
        *gave_up          = static_cast<std::uint32_t>(graph) + 1;
        return true;
    };
    const auto ended = [&] { return mark_at(words + kEndsWord) > graph || given_up(); };
    if (mark_at(words + kQuietWord) > graph) return;
    while (mark_at(words + kEndsWord) < graph) { // the graph before this one still runs
        if (given_up()) return;
        nap();
    }
    if (ended()) return;

    unsigned held[kLoads] = {};
    int looks             = 0;
    for (int i = 0; i < count; ++i) {
        // In registers what every piece needs, the rest from the L1: a copy of the whole call would
        // take 28 of them.
        const Followed& next      = calls[i];
        const WalkCall& a         = next.call;
        const std::uint8_t* codes = a.planes[0].data;
        const int row_bytes = a.planes[0].row_bytes, first_row = a.first_row, last_row = a.rows - 1;
        const int gated = a.gated, up_offset = a.up_offset;
        const int units = a.tiles * a.steps;
        const int from  = follower * a.shares / followers;
        const int group = min((follower + 1) * a.shares / followers - from, 32);
        const bool last = i == count - 1;
        if (group <= 0) continue;
        const auto share = [&](int s) { // as the CTAs cut the row
            return static_cast<int>(static_cast<unsigned>(s) * static_cast<unsigned>(units) /
                                    static_cast<unsigned>(a.shares));
        };
        bool begun = false;
        for (int d = 0; d < (units + a.shares - 1) / a.shares && !begun; ++d) {
            // Go on while the call has not begun and the L2 still holds what was brought.
            for (int look = 0;; ++look) {
                if ((look > 0 || (++looks & 15) == 0) && ended()) return;
                const int mark = mark_at(words + from + min(lane, group - 1));
                const int call = mark >> 16, unit = mark & 0xffff;
                bool early = false;
                if (mark < 0 || call < i) {
                    float at = 0, others = 0;
                    if (mark >= 0) {
                        const auto& on = calls[call];
                        at             = unit == kShareDone ? on.after : on.before + unit * on.unit;
                        others         = on.others;
                    }
                    const float between = next.before + d * next.unit - at;
                    early = between > ahead || between + (next.others - others) > 2 * ahead;
                }
                begun = __any_sync(0xffffffffU, mark >= 0 && call >= i);
                if (begun || !__any_sync(0xffffffffU, early)) break;
                // The window is full and the call before the last is done: the last begins without
                // a companion beside it. A clean mark is that of a call before the first, done.
                if (last && __all_sync(0xffffffffU, call == i - 1 && unit == kShareDone)) return;
                nap();
            }
            for (int s = 0; s < group && !begun; ++s) {
                const int u = share(from + s) + d;
                if (u >= share(from + s + 1)) continue;
                const int tile = u / a.steps, step = u - tile * a.steps;
                const int first = step * a.step_blocks, last = min(first + a.step_blocks, a.blocks);
                const int block   = a.planes[0].block_bytes;
                const int begin   = first * block / 32 * 32;
                const int end     = last == a.blocks ? row_bytes : last * block / 32 * 32;
                const int sectors = min((end - begin + 31) / 32, 4 * kWordsOfRow);
                const int second  = (last - first) * a.planes[1].block_bytes; // bytes of a row
                const int third   = (last - first) * a.planes[2].block_bytes;
                for (int base = tile * a.tile_rows; base < (tile + 1) * a.tile_rows; base += 32) {
                    // The parent row behind row r of the piece. A gated tile's rows are eight of
                    // the gate, then the same eight of up.
                    const auto parent = [&](int r) {
                        const int eight = r >> 3, row = (base >> gated) + ((eight >> gated) << 3);
                        return first_row + min(row + (r & 7), last_row) +
                               (eight & gated) * up_offset;
                    };
                    // The piece before has come once its words are used. By volatile instructions:
                    // the compiler would use them right after their loads, and wait there.
#pragma unroll
                    for (int j = 0; j < kLoads; ++j) {
                        asm volatile("xor.b32 %0, %0, %1;\n" : "+r"(sink) : "r"(held[j]));
                    }
                    // Four lanes a row and four sectors side by side a load: one address for all
                    // the words of a row's plane.
#pragma unroll
                    for (int g = 0; g < kRowsOfLane; ++g) {
                        const std::size_t row = parent(8 * g + lane / 4);
                        const int side        = lane % 4;
                        const auto* word      = codes + row * row_bytes + begin + 32 * side;
#pragma unroll
                        for (int j = 0; j < kWordsOfRow; ++j) {
                            if (4 * j + side < sectors) {
                                asm volatile("ld.global.cg.u32 %0, [%1];\n"
                                             : "=r"(held[g * kWordsOfRow + j])
                                             : "l"(word + 128 * j));
                            }
                        }
                        if (32 * side < second) {
                            const WalkCall::Plane& plane = a.planes[1];
                            word = plane.data + row * plane.row_bytes + first * plane.block_bytes +
                                   32 * side;
                            asm volatile("ld.global.cg.u32 %0, [%1];\n"
                                         : "=r"(held[g * kWordsOfRow + 2])
                                         : "l"(word));
                        }
                        // The scales, two bytes each, start at any even byte: their first word and
                        // their last, which may lie in the next sector.
                        if (side < 2 && third != 0) {
                            const WalkCall::Plane& plane = a.planes[2];
                            word = plane.data + row * plane.row_bytes + first * plane.block_bytes +
                                   side * (third - 2);
                            asm volatile(
                                "ld.global.cg.u32 %0, [%1];\n"
                                : "=r"(held[g * kWordsOfRow + 3])
                                : "l"(reinterpret_cast<std::uintptr_t>(word) & ~std::uintptr_t{3}));
                        }
                    }
                    ++pieces;
                }
            }
        }
        while (begun && !last && mark_at(words + from) < (i << 16 | kShareDone)) {
            if (ended()) return;
            nap();
        }
    }
}

// What the companions share besides the words.
struct Counters {
    unsigned long long pieces; // read by all of them
    unsigned long long places; // graph << 32 | the CTAs that have taken their place beside it
    unsigned long long missed; // graphs that waited for one in vain
};

// The place of this CTA among the graph's companions, or `places` for one too many: there is one on
// each of the board's last `places` SMs.
//
// The last, for the light kernels' sake. The hardware gives a kernel the free SMs in the order of
// their numbers, and the CTAs left over to the first SMs again, whoever is there. Beside a
// companion a CTA waits behind its loads: 39 CTAs that read the L2 took 23 us on an RTX 5070 Ti
// with a reader on its last 39 SMs of 70, and 165 us with one on the first. Where the companion
// took the SMs it came to first, a third to a half of the rounds of Gemma 4 E4B were 3 to 12 %
// longer on an RTX 5090.
//
// One, because the hardware may put several of the kernel's CTAs on one SM where it starts beside
// others. There they would stay for the whole graph, with too few registers left for the CTAs of
// its dense calls, and Qwen3.8-27B took 28 % longer a round on an RTX 4090.
__device__ __forceinline__ int take_place(std::int32_t* words, Counters* counters, int graph,
                                          int places, int sms) {
    unsigned sm = 0;
    asm volatile("mov.u32 %0, %%smid;\n" : "=r"(sm));
    if (atomicExch(words + kSmWords + sm % kMostSms, graph) == graph) return places;
    const unsigned long long first = static_cast<unsigned long long>(graph) << 32;
    atomicMax(&counters->places, first);
    atomicAdd(&counters->places, 1ULL);
    const int place = static_cast<int>(sm) - (sms - places);
    return place < 0 ? places : place;
}

__global__ void weight_walk_kernel(const Followed* calls, int count, std::int32_t* words, int graph,
                                   int blocks, int sms, float ahead, Counters* counters,
                                   std::uint32_t* gave_up) {
    __shared__ int place;
    if (threadIdx.x == 0) {
        place = take_place(words, counters, graph, blocks, sms);
        atomicAdd(words + kBegunWord, 1);
    }
    __syncthreads();
    if (place >= blocks) return;
    const int warps = blockDim.x / 32;
    Follower f{calls, count, words, graph, ahead, gave_up};
    f.run(place * warps + threadIdx.x / 32, blocks * warps);
    if (f.sink == 0x12345678U) words[kSinkWord] = 1;
    if (threadIdx.x % 32 == 0) atomicAdd(&counters->pieces, f.pieces);
}

// Ahead of a graph on its own stream: until every CTA of its companion stands on its SM, `begun` of
// them since the first companion.
//
// An SM keeps one split of its memory between L1 and shared as long as a CTA stands on it. The
// companion is launched first, but on another stream, and a short kernel of the graph can reach an
// SM a microsecond before it. There the companion joined that kernel's split and kept it to the
// graph's end. No dense tile found the shared memory it needs on such an SM, and the CTAs meant for
// it ran in a second wave. With eight requests to Qwen3.8-27B an RTX 5090 lost 12 to 15 % of its
// rounds that way, 13.6 ms and not 11.1, and none behind this kernel, which takes 1 to 1.5 us
// (DECISIONS 204; no round is lost while other processes keep the host busy and it is late itself).
__global__ void weight_walk_wait_kernel(const std::int32_t* words, std::int32_t begun,
                                        Counters* counters) {
    const long long start = clock64();
    while (mark_at(words + kBegunWord) - begun < 0) {
        if (clock64() - start <= kMostWait) continue;
        atomicAdd(&counters->missed, 1ULL);
        return;
    }
}

} // namespace

std::optional<WeightWalkShape> weight_walk_rule(const DeviceClass& board) noexcept {
    constexpr double kLeastL2MiB = 32;
    if (board.compute_capability() < 89 || board.facts.l2_mib < kLeastL2MiB) return std::nullopt;
    // Four warps, one for each register file of an SM. The best counts of blocks were 0.50 of the
    // SMs (RTX 5090, 5070 Ti), 0.57 (4070 Ti) and 0.62 (4090, 4070 Ti SUPER), and 9/16 costs at
    // most 0.3 % of a round against each: more of them leave the light kernels that fill an SM too
    // few free ones, fewer read less. Half or twice the window changes a round by 1 % at most. The
    // L2 keeps what was read until about its own size has come after it (a probe: a knee there), so
    // two windows are what it holds for sure.
    return WeightWalkShape{.blocks = std::max(board.sms * 9 / 16, 1),
                           .warps  = 4,
                           .ahead_bytes =
                               static_cast<std::int64_t>(board.facts.l2_mib * 1024 * 1024 * 0.4),
                           .trial = 96};
}

struct WeightWalk::Impl {
    WeightWalkShape shape;
    cudaStream_t stream    = nullptr; // the companions'
    cudaEvent_t turn       = nullptr; // the graph's, on its own stream
    std::int32_t* words    = nullptr; // on the device
    Counters* counters     = nullptr; // on the device
    int sms                = 0;       // the board's
    std::uint64_t replays  = 0; // of the graphs with a plan, which count their ends (kEndsWord)
    std::uint64_t launches = 0; // of a companion beside one

    // A word a plan, in the host's memory: one more than the replay whose companion gave up last.
    std::uint32_t* gave_up_at = nullptr;
    std::size_t plans_made    = 0;
    std::atomic<std::uint64_t> gave_up_replays{0}, gave_up_graphs{0};

    cudaStream_t captured = nullptr;  // between begin and close
    bool ended            = false;    // the companion, at this point of the capture
    int held              = 0;        // the SMs it takes beside the captured graph
    std::vector<Followed> calls;      // of the capture
    std::vector<std::int32_t> tokens; // of each of them
    float bytes = 0, others = 0;      // they read so far, and the kernels between them
    std::vector<std::weak_ptr<const Plan>> plans;

    // The companion's end in the capture, once: none without a call it follows.
    void end() {
        if (std::exchange(ended, true) || calls.empty()) return;
        weight_walk_end_kernel<<<1, 1024, 0, captured>>>(words);
        CUDA_CHECK(cudaGetLastError());
    }

    static thread_local Impl* following;
};

thread_local WeightWalk::Impl* WeightWalk::Impl::following = nullptr;

// Whether the companion shortens a graph's replays, by their own times on the device. The outputs
// are the same bytes with it and without it, so a trial costs no more than the difference. Of every
// eight replays two run with it, four without and two with it, and only those of one eight are
// compared: a text leads the rounds of a model with experts to more of them for a while and then to
// fewer, and a start's first rounds, over short contexts at clocks that still climb, are unlike the
// later ones. Quarters of 24 replays took up to 2 % of a round from that where nothing differed,
// groups of eight 0.2 (Qwen4 35B, eight sequences, RTX 5090).
class WalkTrial {
public:
    explicit WalkTrial(int replays) : replays_(replays) {
        if (replays_ <= 0) return;
        for (Times& times : eight_) {
            CUDA_CHECK(cudaEventCreate(&times.from));
            CUDA_CHECK(cudaEventCreate(&times.to));
        }
    }

    ~WalkTrial() {
        for (const Times& times : eight_) {
            if (times.from != nullptr) (void)cudaEventDestroy(times.from);
            if (times.to != nullptr) (void)cudaEventDestroy(times.to);
        }
    }

    WalkTrial(const WalkTrial&)            = delete;
    WalkTrial& operator=(const WalkTrial&) = delete;

    // Before a replay on `stream`: whether it runs with the companion.
    bool begin(cudaStream_t stream) {
        if (replays_ <= 0) return true;
        const int replay = next_;
        next_            = (next_ + 1) % kWalkTrialEvery;
        if (replay > 0 && replay <= replays_ && replay % kEight == 0) take_eight();
        if (replay == replays_) decide();
        timed_ = replay < replays_ ? &eight_[replay % kEight] : nullptr;
        if (timed_ == nullptr) return verdict_.stays;
        CUDA_CHECK(cudaEventRecord(timed_->from, stream));
        return with(replay);
    }

    // After it.
    void end(cudaStream_t stream) {
        if (timed_ != nullptr) CUDA_CHECK(cudaEventRecord(timed_->to, stream));
    }

    [[nodiscard]] std::optional<WeightWalk::Verdict> verdict() const {
        return tried_ ? std::optional(verdict_) : std::nullopt;
    }

    // The verdict, once, where it is the first or not the one before.
    [[nodiscard]] std::optional<WeightWalk::Verdict> news() {
        return std::exchange(news_, false) ? std::optional(verdict_) : std::nullopt;
    }

private:
    static constexpr int kEight = 8;

    struct Times {
        cudaEvent_t from = nullptr, to = nullptr;
    };

    static constexpr bool with(int replay) { return (replay / 2 + 1) / 2 % 2 == 0; }

    // The eight replays before this one. A round's tokens are read before the next round, so they
    // have ended; only a round of several steps waits here.
    void take_eight() {
        CUDA_CHECK(cudaEventSynchronize(eight_.back().to));
        WeightWalk::Group group;
        for (int replay = 0; replay < kEight; ++replay) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, eight_[replay].from, eight_[replay].to));
            (with(replay) ? group.with_ms : group.without_ms) += ms / (kEight / 2);
        }
        groups_.push_back(group);
    }

    void decide() {
        if (groups_.empty()) return;
        const bool stayed = verdict_.stays;
        verdict_          = WeightWalk::judge(std::exchange(groups_, {}));
        news_             = !tried_ || verdict_.stays != stayed;
        tried_            = true;
    }

    const int replays_;
    int next_ = 0; // the replay to come, of kWalkTrialEvery
    std::array<Times, kEight> eight_;
    Times* timed_ = nullptr; // of the replay under way
    bool tried_ = false, news_ = false;
    std::vector<WeightWalk::Group> groups_;
    WeightWalk::Verdict verdict_;
};

WeightWalk::Verdict WeightWalk::judge(const std::vector<Group>& groups) {
    constexpr double kLeastGain = 0.005;
    const auto median           = [&](const auto& of) {
        std::vector<double> all;
        for (const Group& group : groups) all.push_back(of(group));
        std::ranges::sort(all);
        return (all[(all.size() - 1) / 2] + all[all.size() / 2]) / 2;
    };
    const auto saves    = [](const Group& group) { return group.without_ms - group.with_ms; };
    const double saved  = median(saves);
    const double spread = median([&](const Group& g) { return std::abs(saves(g) - saved); });
    // The error of the median of n groups is 1.2533 s / sqrt(n), and s, their standard deviation,
    // 1.4826 median distances from it.
    const double error = 1.2533 * 1.4826 * spread / std::sqrt(static_cast<double>(groups.size()));
    Verdict out;
    out.without_ms = median([](const Group& group) { return group.without_ms; });
    out.with_ms    = out.without_ms - saved;
    out.least_ms   = std::max(kLeastGain * out.without_ms, 2 * error);
    out.stays      = saved > out.least_ms;
    return out;
}

class WeightWalk::Plan {
public:
    Plan(const std::vector<Followed>& followed, const std::vector<std::int32_t>& followed_tokens,
         std::uint32_t graph_kernels, int sms, cudaStream_t companions, int trial_replays,
         std::uint32_t* gave_up_word)
        : calls(followed), tokens(followed_tokens), kernels(graph_kernels), blocks(sms),
          stream(companions), gave_up_at(gave_up_word), gave_up_seen(*gave_up_word),
          trial(trial_replays) {
        const std::size_t bytes = calls.size() * sizeof(Followed);
        CUDA_CHECK(cudaMalloc(&table, bytes));
        const cudaError_t copied =
            cudaMemcpyAsync(table, calls.data(), bytes, cudaMemcpyHostToDevice, stream);
        if (copied != cudaSuccess) {
            (void)cudaFree(table);
            CUDA_CHECK(copied);
        }
    }

    ~Plan() {
        (void)cudaStreamSynchronize(stream); // a companion may still read the table
        (void)cudaFree(table);
    }

    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;

    const std::vector<Followed> calls;
    const std::vector<std::int32_t> tokens; // of each of them
    const std::uint32_t kernels;            // of the graph
    const int blocks;                       // the companion's CTAs, one an SM
    const cudaStream_t stream;              // the companions'
    void* table = nullptr;                  // the calls on the device
    volatile std::uint32_t* const gave_up_at;
    mutable std::uint32_t gave_up_seen; // of that word
    mutable bool gave_up = false;       // ever
    mutable WalkTrial trial;
};

WeightWalk::WeightWalk(const WeightWalkShape& shape) : impl_(std::make_unique<Impl>()) {
    if (shape.blocks <= 0 || shape.warps <= 0) {
        throw std::invalid_argument("a weight walk needs blocks and warps");
    }
    impl_->shape = shape;
    int device   = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&impl_->sms, cudaDevAttrMultiProcessorCount, device));
    // Kernels of the driver's own split of an SM's memory between L1 and shared stand beside one
    // that asks for all of it as shared, whatever they need themselves. Beside one of the driver's
    // split no kernel with shared memory starts on its SM.
    for (const auto* kernel : {reinterpret_cast<const void*>(weight_walk_kernel),
                               reinterpret_cast<const void*>(weight_walk_wait_kernel)}) {
        CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->turn, cudaEventDisableTiming));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&impl_->gave_up_at),
                              kGaveUpWords * sizeof(std::uint32_t)));
    std::fill_n(impl_->gave_up_at, kGaveUpWords, 0U);
    std::vector<std::int32_t> words(kWords, -1);
    words[kEndsWord] = words[kBegunWord] = 0;
    constexpr std::size_t kWordBytes = kWords * sizeof(std::int32_t);
    CUDA_CHECK(cudaMalloc(&impl_->words, kWordBytes + sizeof(Counters)));
    impl_->counters = reinterpret_cast<Counters*>(impl_->words + kWords);
    CUDA_CHECK(cudaMemcpyAsync(impl_->words, words.data(), kWordBytes, cudaMemcpyHostToDevice,
                               impl_->stream));
    CUDA_CHECK(cudaMemsetAsync(impl_->counters, 0, sizeof(Counters), impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream)); // the graphs write the words on their stream
}

WeightWalk::~WeightWalk() {
    if (Impl::following == impl_.get()) Impl::following = nullptr;
    if (impl_->stream != nullptr) {
        (void)cudaStreamSynchronize(impl_->stream); // a companion reads the weights
        (void)cudaStreamDestroy(impl_->stream);
    }
    if (impl_->turn != nullptr) (void)cudaEventDestroy(impl_->turn);
    (void)cudaFree(impl_->words);
    if (impl_->gave_up_at != nullptr) (void)cudaFreeHost(impl_->gave_up_at);
}

void WeightWalk::begin(cudaStream_t stream) {
    impl_->captured = stream;
    impl_->calls.clear();
    impl_->tokens.clear();
    impl_->bytes = impl_->others = 0;
    impl_->ended                 = false;
    impl_->held                  = impl_->shape.blocks;
    Impl::following              = impl_.get();
}

void WeightWalk::close() {
    Impl::following = nullptr;
    impl_->end();
}

std::shared_ptr<const WeightWalk::Plan> WeightWalk::plan(std::uint32_t kernels) {
    std::shared_ptr<const Plan> plan;
    std::erase_if(impl_->plans, [](const auto& held) { return held.expired(); });
    for (const auto& held : impl_->plans) {
        const auto made = held.lock();
        if (made->kernels == kernels && made->blocks == impl_->held &&
            made->tokens == impl_->tokens && made->calls == impl_->calls) {
            plan = made;
        }
    }
    if (plan == nullptr && !impl_->calls.empty()) {
        plan = std::make_shared<const Plan>(impl_->calls, impl_->tokens, kernels, impl_->held,
                                            impl_->stream, impl_->shape.trial,
                                            impl_->gave_up_at + impl_->plans_made++ % kGaveUpWords);
        impl_->plans.push_back(plan);
    }
    abandon();
    return plan;
}

void WeightWalk::abandon() noexcept {
    if (Impl::following == impl_.get()) Impl::following = nullptr;
    impl_->captured = nullptr;
    impl_->calls.clear();
    impl_->tokens.clear();
}

bool WeightWalk::follows(cudaStream_t stream) noexcept {
    return Impl::following != nullptr && stream == Impl::following->captured;
}

WalkMarks WeightWalk::marks(cudaStream_t stream, const WalkCall& call, bool room,
                            std::int32_t tokens) {
    if (!follows(stream)) return {};
    Impl* const walk = Impl::following;
    if (!room) walk->end();
    if (walk->ended) return {};
    const std::int64_t units = std::int64_t{call.tiles} * call.steps;
    const int block =
        call.planes[0].block_bytes + call.planes[1].block_bytes + call.planes[2].block_bytes;
    const float unit_bytes = static_cast<float>(call.tile_rows) * call.step_blocks * block;
    const float before     = walk->bytes;
    walk->bytes += unit_bytes * static_cast<float>(units);
    if (call.shares > kWalkMostShares || units / call.shares >= kWalkMostUnits ||
        walk->calls.size() >= kMostCalls) {
        return {};
    }
    walk->calls.push_back({call, before, walk->bytes, unit_bytes * call.shares, walk->others});
    walk->tokens.push_back(tokens);
    return {walk->words, static_cast<std::int32_t>(walk->calls.size()) - 1};
}

void WeightWalk::passes(cudaStream_t stream, std::uint64_t bytes) noexcept {
    if (follows(stream)) { Impl::following->others += static_cast<float>(bytes); }
}

std::uint64_t WeightWalk::passed(cudaStream_t stream) noexcept {
    return follows(stream) ? static_cast<std::uint64_t>(Impl::following->others) : 0;
}

int WeightWalk::sms_held(cudaStream_t stream, int most) noexcept {
    if (!follows(stream) || Impl::following->ended) return 0;
    int& held   = Impl::following->held;
    return held = std::max(std::min(held, most), 1);
}

WeightWalk::GaveUp WeightWalk::gave_up() const noexcept {
    return {impl_->gave_up_replays, impl_->gave_up_graphs};
}

void WeightWalk::launch(const Plan& plan, cudaStream_t stream) {
    if (const std::uint32_t last = *plan.gave_up_at; last != plan.gave_up_seen) {
        plan.gave_up_seen = last;
        ++impl_->gave_up_replays;
        if (!std::exchange(plan.gave_up, true)) ++impl_->gave_up_graphs;
    }
    const auto graph = static_cast<int>(impl_->replays++);
    const bool joins = plan.trial.begin(stream);
    if (const auto told = plan.trial.news()) {
        std::fprintf(stderr,
                     "weight walk | rounds of T = %d: %.3f ms without the companion, %.3f with it: "
                     "%s (it has to save %.3f)\n",
                     *std::ranges::max_element(plan.tokens), told->without_ms, told->with_ms,
                     told->stays ? "on" : "off", told->least_ms);
    }
    if (!joins) return;
    // Not beside what was launched there before the graph, a prompt's chunk: its kernels need whole
    // SMs too.
    CUDA_CHECK(cudaEventRecord(impl_->turn, stream));
    CUDA_CHECK(cudaStreamWaitEvent(impl_->stream, impl_->turn));
    // A CTA for every SM: those one too many leave at once (take_place).
    const auto grid = static_cast<unsigned>(std::max(impl_->shape.blocks, impl_->sms));
    weight_walk_kernel<<<grid, static_cast<unsigned>(32 * impl_->shape.warps), 0, impl_->stream>>>(
        static_cast<const Followed*>(plan.table), static_cast<int>(plan.calls.size()), impl_->words,
        graph, plan.blocks, impl_->sms, static_cast<float>(impl_->shape.ahead_bytes),
        impl_->counters, const_cast<std::uint32_t*>(plan.gave_up_at));
    CUDA_CHECK(cudaGetLastError());
    const auto begun = static_cast<std::int32_t>(++impl_->launches * grid);
    weight_walk_wait_kernel<<<1, 1, 0, stream>>>(impl_->words, begun, impl_->counters);
    CUDA_CHECK(cudaGetLastError());
}

void WeightWalk::launched(const Plan& plan, cudaStream_t stream) { plan.trial.end(stream); }

int WeightWalk::warps() const noexcept { return impl_->shape.blocks * impl_->shape.warps; }

std::vector<WeightWalk::Verdict> WeightWalk::verdicts() const {
    std::vector<Verdict> out;
    for (const auto& held : impl_->plans) {
        const auto plan = held.lock();
        if (plan == nullptr) continue;
        if (auto verdict = plan->trial.verdict()) {
            verdict->calls = plan->calls.size();
            out.push_back(*verdict);
        }
    }
    return out;
}

WeightWalk::Totals WeightWalk::totals() const {
    Counters counters{};
    CUDA_CHECK(cudaMemcpyAsync(&counters, impl_->counters, sizeof(counters), cudaMemcpyDeviceToHost,
                               impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    cudaFuncAttributes kernel{};
    CUDA_CHECK(cudaFuncGetAttributes(&kernel, weight_walk_kernel));
    return {impl_->launches, counters.pieces, counters.missed,
            static_cast<int>(counters.places & 0xffffffffU), kernel.numRegs};
}

} // namespace ninferno
