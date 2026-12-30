// The companion of a decode graph (core/weight_walk.h) over the int8 ring tile's calls: the graph's
// outputs are the same bytes with it and without it, it reads weights while a light kernel runs and
// no unit twice, and it ends with its graph, or by itself where that does not come. Then the calls
// it does not follow, a body that throws, the race for the SMs with a graph's first kernel, a graph
// it does not pay for, and the boards the rule gives one: there every tile here leaves room for it.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/tensor.h"
#include "core/weight_walk.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
namespace generic = ninferno::ops::detail::generic;
namespace qw      = ninferno::test::quantized_weight;

int failures = 0;

void expect(bool holds, const std::string& what) {
    if (holds) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

// The dispatcher's own record of the routes it ran, in a file of this process. The dispatcher asks
// for it once, at its first call.
struct RouteRecord {
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                       ("ninferno_weight_walk_" + std::to_string(::getpid()));

    RouteRecord() { ::setenv("NINFERNO_PROJECTION_RECORD", path.c_str(), 1); }

    ~RouteRecord() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }

    RouteRecord(const RouteRecord&)            = delete;
    RouteRecord& operator=(const RouteRecord&) = delete;

    // The last one.
    static std::string last() {
        std::ifstream in(std::getenv("NINFERNO_PROJECTION_RECORD"));
        std::string op, route, out;
        for (int tokens = 0, n = 0, k = 0; in >> op >> route >> tokens >> n >> k;) out = route;
        return out;
    }
};

// A kernel without a DRAM read of its own, as long as a round's attention and norms.
__global__ void light_kernel(int cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

// A kernel whose CTAs wait until all of them are on the board: `met` counts those that saw it.
// Where they have no room for that, the ones that have a place give up after some 10 ms, and the
// others run behind them. No clock of the board or the host decides which it was.
struct Meeting {
    int here = 0, met = 0;
};

// A graph's first kernel: a light one, and nobody is here yet.
__global__ void opening_kernel(Meeting* meeting) {
    if (blockIdx.x == 0 && threadIdx.x == 0) meeting->here = 0;
    const long long start = clock64();
    while (clock64() - start < 150'000) {}
}

__global__ void meeting_kernel(Meeting* meeting) {
    if (threadIdx.x == 0) {
        const long long start = clock64();
        volatile int* here    = &meeting->here;
        atomicAdd(&meeting->here, 1);
        bool all = false, late = false;
        while (!all && !late) {
            all  = *here == static_cast<int>(gridDim.x);
            late = clock64() - start > 25'000'000;
        }
        if (all) atomicAdd(&meeting->met, 1);
    }
    __syncthreads(); // the whole CTA stays until then
}

// The dense calls of a small model's round, a light kernel before each.
struct Round {
    struct Layer {
        qw::PackedWeight packed;
        std::unique_ptr<DeviceBuffer> payload;
        Weight weight;
        int rows;
        generic::Epilogue epilogue;
        std::unique_ptr<DeviceBuffer> x, out;
    };

    std::vector<Layer> layers;
    int tokens;
    std::unique_ptr<DeviceArena> workspace;

    explicit Round(int t) : tokens(t) {
        struct Shape {
            QType format;
            int rows, k;
            bool gated;
        };

        // Large enough that an SM's CTAs have several units each; K of an odd number of blocks too.
        constexpr Shape shapes[] = {
            {QType::GGML_Q4_K, 8192, 2560, false},   {QType::GGML_Q4_K, 4096, 3840, true},
            {QType::GGML_Q6_K, 3840, 4096, false},   {QType::GGML_IQ4_XS, 6144, 3328, false},
            {QType::GGML_IQ3_XXS, 6144, 2560, true}, {QType::Q8_G32_FP16, 2048, 4096, false}};
        std::mt19937 rng(7);
        std::size_t bytes = 0;
        for (const Shape& s : shapes) {
            Layer& l   = layers.emplace_back();
            l.rows     = s.rows;
            l.epilogue = s.gated ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
            l.packed   = qw::make_patterned_weight(s.format, s.gated ? 2 * s.rows : s.rows, s.k,
                                                   static_cast<unsigned>(rng()));
            l.payload  = std::make_unique<DeviceBuffer>(l.packed.payload.size());
            l.payload->copy_from_host(l.packed.payload.data(), l.payload->bytes);
            l.weight = l.packed.device_weight(l.payload->p);
            std::vector<std::uint16_t> x(static_cast<std::size_t>(s.k) * t);
            for (auto& v : x)
                v = f32_to_bf16(static_cast<float>(static_cast<int>(rng() % 2001) - 1000) /
                                1000.0F);
            l.x   = std::make_unique<DeviceBuffer>(x.size() * 2);
            l.out = std::make_unique<DeviceBuffer>(static_cast<std::size_t>(s.rows) * t * 2);
            l.x->copy_from_host(x.data(), l.x->bytes);
            bytes = std::max(bytes, generic::ring_workspace_bytes(generic::kRingA8,
                                                                  generic::codec_of(l.weight), s.k,
                                                                  s.rows, l.epilogue, t));
        }
        workspace = std::make_unique<DeviceArena>(bytes + 4096, generic::ring_signal_bytes());
    }

    void launch(cudaStream_t stream) {
        for (Layer& l : layers) {
            light_kernel<<<1, 32, 0, stream>>>(100'000);
            cuda_check(cudaGetLastError(), "light kernel");
            Tensor x(l.x->p, DType::BF16, {l.weight.k, tokens}),
                out(l.out->p, DType::BF16, {l.rows, tokens});
            generic::Call call;
            call.x               = &x;
            call.weight          = &l.weight;
            call.rows            = l.rows;
            call.up_offset       = l.epilogue == generic::Epilogue::SwiGlu ? l.rows : 0;
            call.epilogue        = l.epilogue;
            call.out[0]          = &out;
            call.segment_rows[0] = l.rows;
            auto scope           = workspace->scope();
            generic::run_route({generic::Family::RingMma, generic::kRingA8}, call, workspace.get(),
                               stream);
        }
    }

    // The outputs, then cleared.
    std::vector<std::uint16_t> take() {
        std::vector<std::uint16_t> all;
        for (Layer& l : layers) {
            std::vector<std::uint16_t> part(l.out->bytes / 2);
            l.out->copy_to_host(part.data(), l.out->bytes);
            all.insert(all.end(), part.begin(), part.end());
            l.out->fill(0xA5);
        }
        return all;
    }

    // The pieces of 32 rows of a unit all the calls hold.
    [[nodiscard]] std::uint64_t pieces() const {
        std::uint64_t n = 0;
        for (const Layer& l : layers) {
            const auto r = generic::ring_launch(generic::kRingA8, generic::codec_of(l.weight),
                                                l.weight.k, l.rows, l.epilogue, tokens);
            n += static_cast<std::uint64_t>(r.grid.tiles) * r.grid.steps * (r.tile.rows / 32);
        }
        return n;
    }
};

void check_graph(const DeviceContext& device, int tokens) {
    const std::string at = " at " + std::to_string(tokens) + " tokens";
    Round round(tokens);
    WeightWalk walk(WeightWalkShape{.blocks      = std::max(device.multiprocessor_count() / 2, 1),
                                    .warps       = 4,
                                    .ahead_bytes = 1 << 28});
    DecodeGraphDefinition alone, followed;
    alone.capture(device.stream, [&] { round.launch(device.stream); });
    followed.capture(device.stream, [&] { round.launch(device.stream); }, &walk);
    if (followed.kernel_nodes() == alone.kernel_nodes() &&
        !weight_walk_rule(device.device_class())) {
        // An RTX 3090's tile of 6 tokens. Its rounds have no companion anyway.
        std::cout << tokens << " tokens: a tile leaves no room for a companion here\n";
        return;
    }
    expect(followed.kernel_nodes() == alone.kernel_nodes() + 1,
           "the followed graph has the end node and no more" + at);

    DecodeGraphExecutable plain, beside;
    plain.instantiate(alone);
    beside.instantiate(followed);
    plain.launch(device.stream);
    device.synchronize();
    const auto want = round.take();
    for (int replay = 1; replay <= 3; ++replay) {
        beside.launch(device.stream);
        device.synchronize();
        expect(round.take() == want,
               "replay " + std::to_string(replay) + " beside the companion gives other bytes" + at);
    }
    const auto after = walk.totals(); // waits for the companions
    expect(after.launches == 3, "a companion a replay" + at);
    expect(after.missed == 0, "no replay waits for one in vain" + at);
    expect(after.pieces > 0 && after.pieces <= 3 * round.pieces(),
           "the companions read " + std::to_string(after.pieces) + " of 3 x " +
               std::to_string(round.pieces()) + " pieces" + at);
    // An executable runs the companion of the definition it holds, and none with one that has none.
    beside.update(followed);
    expect(!beside.try_update(alone), "a graph with an end node takes one without");
    std::cout << tokens << " tokens: " << after.pieces / 3 << " of " << round.pieces()
              << " pieces a replay read ahead\n";
}

void check_abandoned(const DeviceContext& device) {
    WeightWalk walk(WeightWalkShape{.blocks = 1, .warps = 1, .ahead_bytes = 1});
    const WalkCall call{.blocks      = 2,
                        .rows        = 64,
                        .tile_rows   = 32,
                        .step_blocks = 2,
                        .tiles       = 2,
                        .steps       = 1,
                        .shares      = 2};
    DecodeGraphDefinition graph;
    WalkMarks inside;
    try {
        graph.capture(
            device.stream,
            [&] {
                inside = WeightWalk::marks(device.stream, call);
                throw std::runtime_error("a body that fails");
            },
            &walk);
        expect(false, "the body's error reaches the caller");
    } catch (const std::runtime_error&) {}
    expect(inside.words != nullptr, "a call in a followed capture gets marks");
    expect(WeightWalk::marks(device.stream, call).words == nullptr,
           "no marks after a capture that failed");
    expect(!graph.ready(), "no graph of it either");
    graph.capture(
        device.stream,
        [&] {
            expect(WeightWalk::marks(nullptr, call).words == nullptr, "no marks on another stream");
            WalkCall many = call;
            many.shares   = kWalkMostShares + 1;
            expect(WeightWalk::marks(device.stream, many).words == nullptr,
                   "no marks for more CTAs than words");
            light_kernel<<<1, 32, 0, device.stream>>>(1);
        },
        &walk);
    expect(graph.kernel_nodes() == 1, "a graph without a followed call gets no end node");
    const auto none = walk.totals();
    expect(none.launches == 0, "and no companion");
    expect(none.registers <= 96,
           "a companion of " + std::to_string(none.registers) +
               " registers leaves a tile of three CTAs no room for the third");
}

// A weight of two units of one share each, or as many of `shares` shares, and its call.
struct SmallCall {
    static constexpr int kTileRows = 32, kRowBytes = 288;
    DeviceBuffer weight;
    WalkCall call;

    explicit SmallCall(int tiles = 2, int shares = 2)
        : weight(static_cast<std::size_t>(tiles) * kTileRows * kRowBytes),
          call{.blocks      = 2,
               .rows        = tiles * kTileRows,
               .tile_rows   = kTileRows,
               .step_blocks = 2,
               .tiles       = tiles,
               .steps       = 1,
               .shares      = shares} {
        call.planes[0] = {static_cast<const std::uint8_t*>(weight.p), kRowBytes, kRowBytes / 2};
    }
};

// A matrix of too little work for the tile (ring_verify_pays) at twelve tokens, through the
// dispatch: the tile's in a followed capture, the ranking's in another and past the companion's
// end.
void check_dispatch(const DeviceContext& device) {
    constexpr int kTokens = 12, kRows = 256, kCols = 2048;
    const qw::PackedWeight packed = qw::make_patterned_weight(QType::GGML_Q4_K, kRows, kCols, 5U);
    DeviceBuffer payload(packed.payload.size()), x(std::size_t{kCols} * kTokens * 2),
        y(std::size_t{kRows} * kTokens * 2);
    payload.copy_from_host(packed.payload.data(), payload.bytes);
    x.fill(0);
    const Weight weight = packed.device_weight(payload.p);
    Tensor in(x.p, DType::BF16, {kCols, kTokens}), out(y.p, DType::BF16, {kRows, kTokens});
    generic::Call call;
    call.x               = &in;
    call.weight          = &weight;
    call.rows            = kRows;
    call.out[0]          = &out;
    call.segment_rows[0] = kRows;
    const generic::Problem problem{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, kRows, kCols,
                                   generic::Epilogue::Store};
    DeviceArena workspace(generic::workspace_capacity_bytes(problem, &weight, kTokens, kTokens) +
                              4096,
                          generic::ring_signal_bytes());
    WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = 1 << 20});
    const auto on_the_tile = [] {
        const std::string route = RouteRecord::last();
        expect(!route.empty(), "the dispatcher's record of the call");
        return route.starts_with("ring");
    };
    // Whether the companion of a graph of the call alone has a call to follow.
    const auto followed = [&](bool ended) {
        DecodeGraphDefinition graph;
        graph.capture(
            device.stream,
            [&] {
                if (ended) (void)WeightWalk::marks(device.stream, {}, false);
                auto scope = workspace.scope();
                generic::run(call, ops::LinearPolicy::AllowA8, &workspace, device.stream);
            },
            &walk);
        DecodeGraphExecutable executable;
        executable.instantiate(graph);
        const auto before = walk.totals().launches;
        executable.launch(device.stream);
        return walk.totals().launches > before;
    };
    expect(!generic::ring_verify_route(problem, weight, kTokens, false),
           "a matrix of too little work for the tile alone");
    if (weight_walk_rule(device.device_class())) {
        expect(followed(false) && on_the_tile(),
               "a companion's calls are the tile's, whatever their work");
    }
    expect(!followed(true) && !on_the_tile(), "but not once it has ended");
}

// Behind other work on the graph's stream, longer than a companion waits: it begins with its graph.
void check_behind(const DeviceContext& device) {
    WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = 1 << 20});
    const SmallCall small;
    WalkMarks marks;
    DecodeGraphDefinition definition;
    definition.capture(
        device.stream,
        [&] {
            light_kernel<<<1, 32, 0, device.stream>>>(1'000'000);
            marks = WeightWalk::marks(device.stream, small.call);
        },
        &walk);
    expect(marks.words != nullptr, "marks for the call");
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.launch(device.stream);
    const auto alone = walk.totals();
    expect(alone.pieces > 0, "a companion reads its graph's call");
    expect(alone.sms >= 2, "its two CTAs on two SMs");
    light_kernel<<<1, 32, 0, device.stream>>>(600'000'000);
    graph.launch(device.stream);
    const auto behind = walk.totals();
    expect(behind.pieces == 2 * alone.pieces && behind.sms >= 2,
           "and does so behind long work before the graph");
}

// A graph beside a companion on every SM: a short kernel of `first` CTAs, the followed calls, by
// `calls`, and a kernel of `ctas` CTAs an SM that wait for each other.
struct Crowd {
    static constexpr int kWarps = 4;

    cudaStream_t stream;
    int sms, shares, all;
    WeightWalk walk;
    SmallCall small; // two units a share, more shares than the companion has warps
    DeviceBuffer meeting;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;

    template <class Calls>
    Crowd(const DeviceContext& device, int trial, int first, int ctas, int threads,
          std::size_t shared, Calls&& calls)
        : stream(device.stream), sms(device.multiprocessor_count()),
          shares(std::min(3 * sms * kWarps / 2, kWalkMostShares)), all(ctas * sms),
          walk(WeightWalkShape{.blocks = sms, .warps = kWarps, .ahead_bytes = 1, .trial = trial}),
          small(2 * shares, shares), meeting(sizeof(Meeting)) {
        definition.capture(
            stream,
            [&] {
                auto* const at = static_cast<Meeting*>(meeting.p);
                opening_kernel<<<static_cast<unsigned>(first), 32, 0, stream>>>(at);
                calls(*this);
                meeting_kernel<<<static_cast<unsigned>(all), static_cast<unsigned>(threads), shared,
                                 stream>>>(at);
            },
            &walk);
        graph.instantiate(definition);
    }

    // Two calls that never begin, and a window that holds one of them: the companion reads that one
    // and waits for it to the graph's end.
    void two_calls() {
        for (int i = 0; i < 2; ++i) {
            expect(WeightWalk::marks(stream, small.call).words != nullptr,
                   "marks for a call with room beside it");
        }
    }

    // Replays one right behind the other: whether each time the last kernel's CTAs were all on the
    // board at once.
    bool meets(int replays = 1) {
        meeting.fill(0);
        for (int i = 0; i < replays; ++i) { graph.launch(stream); }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Meeting now;
        meeting.copy_to_host(&now, sizeof(now));
        expect(now.here == all, "every CTA of the last kernel ran");
        return now.met == replays * all; // one of them can see the others come as it gives up
    }
};

// Three CTAs an SM of 512 threads each take every warp the board has: beside a companion there is
// no room for all of them.
constexpr int kEveryWarp = 512;

// So the companion goes after the trial's replays, half of which ran with it.
void check_trial(const DeviceContext& device) {
    constexpr int kTrial = 16, kAfter = 8;
    Crowd crowd(device, kTrial, 1, 3, kEveryWarp, 0, [](Crowd& c) { c.two_calls(); });
    const WeightWalk& walk = crowd.walk;
    std::uint64_t two      = 0;
    for (int replay = 0; replay < kTrial + kAfter; ++replay) {
        if (replay == 2) two = walk.totals().pieces;
        if (replay == kTrial) expect(walk.verdicts().empty(), "no verdict within the trial");
        const int of_eight = replay % 8;
        const bool with    = replay < kTrial && (of_eight < 2 || of_eight >= 6);
        expect(crowd.meets() == !with,
               "of eight replays two with a companion, which takes a light "
               "kernel's SMs, four without, two with; none after the trial");
    }
    const auto totals = walk.totals();
    expect(totals.launches == kTrial / 2, "a companion for half of the trial");
    expect(two > 0 && totals.pieces == kTrial / 4 * two,
           "it reads as much after the replays without one as before them");
    const auto verdicts = walk.verdicts();
    expect(verdicts.size() == 1 && !verdicts[0].stays && verdicts[0].calls == 2 &&
               verdicts[0].with_ms > verdicts[0].without_ms,
           "and goes for it");
}

// The companion takes no shared memory of its SMs: there is room for two CTAs of 40 KiB beside it.
// Nor does it come to them after the graph's first kernel, whose split of an SM's memory it would
// keep, with no room for the two. Where no graph waits for its companion it comes too late in 97 %
// of these replays on RTX 50: a first kernel on half of the SMs, behind a trial's event.
void check_shared_memory(const DeviceContext& device) {
    constexpr int kReplays = 32, kTimes = 8;
    // Half of a trial's replays have a companion.
    Crowd crowd(device, 2 * kTimes * kReplays, device.multiprocessor_count() / 2, 2, 128,
                std::size_t{40} << 10, [](Crowd& c) { c.two_calls(); });
    for (int time = 0; time < 2 * kTimes; ++time) {
        expect(crowd.meets(kReplays), "a kernel finds the shared memory of a companion's SMs free");
    }
    const auto totals = crowd.walk.totals();
    expect(totals.launches == kTimes * kReplays && totals.pieces > 0 && totals.sms == crowd.sms,
           "a companion on every SM");
    expect(totals.missed == 0, "no graph waits for one in vain");
}

// The CTAs of a followed call as the companion sees them, done.
__global__ void done_kernel(WalkMarks marks, int shares) {
    const int share = static_cast<int>(threadIdx.x);
    if (share < shares) marks.words[share] = marks.call << 16 | 0xffff;
}

// The companion leaves a graph's last call alone: once the call before it is done, there is room
// for the kernel of every warp.
void check_last(const DeviceContext& device) {
    constexpr int kReplays = 8;
    Crowd crowd(device, 0, 1, 3, kEveryWarp, 0, [](Crowd& c) {
        const WalkMarks first = WeightWalk::marks(c.stream, c.small.call);
        done_kernel<<<1, 1024, 0, c.stream>>>(first, c.shares);
        (void)WeightWalk::marks(c.stream, c.small.call);
        light_kernel<<<1, 32, 0, c.stream>>>(150'000);
    });
    for (int replay = 0; replay < kReplays; ++replay) {
        expect(crowd.meets(), "no companion beside the last call");
    }
    const auto totals = crowd.walk.totals();
    expect(totals.pieces == std::uint64_t{kReplays} * 2 * static_cast<unsigned>(crowd.shares),
           "a unit a share of either call, all that the window holds");
}

// A call whose CTAs leave the companion no place on their SMs ends it: behind such a call there is
// room for the kernel of every warp. A graph that begins with such a call has no companion.
void check_crowded(const DeviceContext& device) {
    Crowd crowd(device, 0, 1, 3, kEveryWarp, 0, [](Crowd& c) {
        expect(WeightWalk::follows(c.stream), "a capture that asks for a companion");
        c.two_calls();
        expect(WeightWalk::sms_held(c.stream) == c.sms && WeightWalk::sms_held(nullptr) == 0,
               "it holds its SMs, on the graph's stream");
        expect(WeightWalk::sms_held(c.stream, c.sms - 1) == c.sms - 1 &&
                   WeightWalk::sms_held(c.stream) == c.sms - 1,
               "less one for a kernel that needs it");
        expect(WeightWalk::marks(c.stream, c.small.call, false).words == nullptr,
               "none for one without");
        expect(WeightWalk::sms_held(c.stream) == 0, "and gives them back before that call");
        expect(WeightWalk::marks(c.stream, c.small.call).words == nullptr,
               "none for those after it");
    });
    expect(!WeightWalk::follows(device.stream), "nothing is followed after the capture");
    expect(crowd.definition.kernel_nodes() == 3, "one end node, before the call without room");
    for (int replay = 0; replay < 8; ++replay) {
        expect(crowd.meets(), "no companion beside the calls after it");
    }
    expect(crowd.walk.totals().pieces > 0, "but one beside those before it");

    DecodeGraphDefinition first;
    first.capture(
        device.stream,
        [&] {
            (void)WeightWalk::marks(device.stream, crowd.small.call, false);
            light_kernel<<<1, 32, 0, device.stream>>>(1);
        },
        &crowd.walk);
    expect(first.kernel_nodes() == 1, "a graph without a companion gets no end node");
}

// At a seam the graph is cut: what follows has a companion of its own, whatever became of the one
// before. Without a walk it stays whole.
void check_seam(const DeviceContext& device) {
    Crowd crowd(device, 0, 1, 3, kEveryWarp, 0, [](Crowd& c) {
        (void)WeightWalk::marks(c.stream, c.small.call, false);
        DecodeGraphDefinition::seam(nullptr); // not this capture's stream
        expect(WeightWalk::marks(c.stream, c.small.call).words == nullptr, "no marks ahead of it");
        DecodeGraphDefinition::seam(c.stream);
        c.two_calls();
    });
    expect(crowd.definition.graphs() == 2, "cut at the seam");
    expect(crowd.definition.kernel_nodes() == 3, "one end node, the second graph's");
    for (int replay = 0; replay < 8; ++replay) {
        expect(!crowd.meets(), "a companion beside the calls behind the seam");
    }
    const auto totals = crowd.walk.totals();
    expect(totals.launches == 8 && totals.pieces > 0, "one a replay, and it reads");

    DecodeGraphDefinition whole;
    whole.capture(device.stream, [&] {
        light_kernel<<<1, 32, 0, device.stream>>>(1);
        DecodeGraphDefinition::seam(device.stream);
        light_kernel<<<1, 32, 0, device.stream>>>(1);
    });
    expect(whole.graphs() == 1 && whole.kernel_nodes() == 2, "one graph without a walk");
    DecodeGraphDefinition half;
    half.capture(device.stream, [&] {
        opening_kernel<<<1, 32, 0, device.stream>>>(static_cast<Meeting*>(crowd.meeting.p));
    });
    expect(!crowd.graph.try_update(half), "its first graph alone is another topology");
    expect(crowd.graph.try_update(crowd.definition), "the same graphs are not");

    bool threw = false;
    try {
        whole.capture(
            device.stream,
            [&] {
                light_kernel<<<1, 32, 0, device.stream>>>(1);
                DecodeGraphDefinition::seam(device.stream);
                throw std::runtime_error("a body that fails behind the seam");
            },
            &crowd.walk);
    } catch (const std::runtime_error&) { threw = true; }
    cudaStreamCaptureStatus capturing{};
    CUDA_CHECK(cudaStreamIsCapturing(device.stream, &capturing));
    expect(threw && !whole.ready() && capturing == cudaStreamCaptureStatusNone,
           "leaves no graph and no capture");
}

// The SM of each CTA. With all of an SM's shared memory it finds no room beside a companion.
__global__ void where_kernel(int* sms) {
    extern __shared__ int whole[];
    unsigned sm = 0;
    asm volatile("mov.u32 %0, %%smid;\n" : "=r"(sm));
    if (threadIdx.x == 0) sms[blockIdx.x] = whole[0] = static_cast<int>(sm);
}

// The companion sits on the board's last SMs. The hardware starts a small kernel on the first free
// ones, and those of a round run where no companion is.
void check_places(const DeviceContext& device) {
    int sms = 0, shared = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CUDA_CHECK(
        cudaFuncSetAttribute(where_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    constexpr int kWarps = 4;
    const int blocks = std::max(sms / 2, 1), free = sms - blocks;
    WeightWalk walk(WeightWalkShape{.blocks = blocks, .warps = kWarps, .ahead_bytes = 1});
    const SmallCall waiting(2 * blocks * kWarps, blocks * kWarps);
    DeviceBuffer on(static_cast<std::size_t>(free) * sizeof(int));
    DecodeGraphDefinition definition;
    definition.capture(
        device.stream,
        [&] {
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
            for (int i = 0; i < 2; ++i) { (void)WeightWalk::marks(device.stream, waiting.call); }
            where_kernel<<<static_cast<unsigned>(free), 32, static_cast<std::size_t>(shared),
                           device.stream>>>(static_cast<int*>(on.p));
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
        },
        &walk);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.launch(device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::vector<int> found(static_cast<std::size_t>(free));
    on.copy_to_host(found.data(), on.bytes);
    const int last = *std::max_element(found.begin(), found.end());
    expect(last < free, "a kernel beside a companion on the last " + std::to_string(blocks) +
                            " SMs of " + std::to_string(sms) + " ran on SM " +
                            std::to_string(last));
}

// What another kernel reads counts as still to come until the next followed call begins: where it
// comes to more than two windows the companion reads nothing past it. Neither call ever begins
// here, so what is read is what the window holds from the graph's start.
void check_passed(const DeviceContext& device) {
    constexpr std::int64_t kWindow = 1 << 20;
    WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = kWindow});
    const SmallCall small;
    const auto read = [&](std::int64_t first, std::int64_t between) {
        DecodeGraphDefinition definition;
        definition.capture(
            device.stream,
            [&] {
                light_kernel<<<1, 32, 0, device.stream>>>(1'000'000);
                WeightWalk::passes(device.stream, first);
                (void)WeightWalk::marks(device.stream, small.call);
                WeightWalk::passes(device.stream, between);
                (void)WeightWalk::marks(device.stream, small.call);
            },
            &walk);
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        const auto before = walk.totals().pieces;
        graph.launch(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        return walk.totals().pieces - before;
    };
    const auto both = read(0, 0);
    expect(both > 0 && read(0, 3 * kWindow / 2) == both, "both calls lie in the window");
    expect(2 * read(0, 3 * kWindow) == both, "the second lies past another kernel's call");
    expect(read(3 * kWindow, 0) == 0, "and both past one before them");
    WeightWalk::passes(device.stream, kWindow); // outside a capture: nothing
}

// What a trial makes of its replays' times.
void check_verdict() {
    // Twelve groups whose rounds grow by `drift` and that save `ms`, give or take `spread`.
    const auto verdict = [](float ms, float spread, float drift = 0) {
        std::vector<WeightWalk::Group> groups;
        for (int i = 0; i < 12; ++i) {
            const float without = 10 + drift * static_cast<float>(i) / 11;
            const float saves   = ms + spread * static_cast<float>(i * 5 % 12 - 6) / 6;
            groups.push_back({.with_ms = without - saves, .without_ms = without});
        }
        return WeightWalk::judge(groups);
    };
    expect(verdict(0.1F, 0.01F).stays, "a hundredth less stays where the groups are alike");
    expect(verdict(0.1F, 0.01F, 2).stays, "and where the rounds grow by a fifth meanwhile");
    expect(!verdict(0.03F, 0.01F).stays, "three thousandths do not");
    expect(!verdict(0.1F, 0.3F).stays, "nor a hundredth among groups 6 % apart");
    expect(verdict(0.5F, 0.3F).stays, "a twentieth stays there too");
    expect(!verdict(-0.5F, 0.01F).stays, "a companion that costs time goes");
}

// Graphs of the same calls among other kernels, a plain step of six sequences and a verify of one
// with five drafts, have a trial each: their replays in turn would mix two times in one. So do
// graphs of the same calls by more tokens: the tiles of 24 to 64 columns cut a weight alike. Two
// captures of one graph share a trial.
void check_trials_apart(const DeviceContext& device) {
    constexpr int kTrial = 8;
    WeightWalk walk(
        WeightWalkShape{.blocks = 1, .warps = 1, .ahead_bytes = 1 << 20, .trial = kTrial});
    const SmallCall small;
    const auto capture = [&](DecodeGraphDefinition& definition, int lights, int tokens = 24) {
        definition.capture(
            device.stream,
            [&] {
                (void)WeightWalk::marks(device.stream, small.call, true, tokens);
                for (int i = 0; i < lights; ++i) {
                    light_kernel<<<1, 32, 0, device.stream>>>(20'000);
                }
            },
            &walk);
    };
    DecodeGraphDefinition shorter, longer, again;
    capture(shorter, 1);
    capture(longer, 3);
    capture(again, 3);
    DecodeGraphExecutable first, second;
    first.instantiate(shorter);
    second.instantiate(longer);
    const auto replay = [&](DecodeGraphExecutable& graph) {
        graph.launch(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    };
    for (int i = 0; i <= kTrial; ++i) { replay(first); }
    expect(walk.verdicts().size() == 1, "one graph's trial has ended");
    for (int i = 0; i < kTrial / 2; ++i) { replay(second); }
    second.update(again);
    for (int i = kTrial / 2; i < kTrial; ++i) { replay(second); }
    expect(walk.verdicts().size() == 1, "the other graph's trial goes on");
    replay(second);
    expect(walk.verdicts().size() == 2, "and ends after as many replays of its own");
    DecodeGraphDefinition wider;
    capture(wider, 3, 32);
    second.update(wider);
    for (int i = 0; i < kTrial; ++i) { replay(second); }
    expect(walk.verdicts().size() == 2, "a graph of more tokens has not that trial's verdict");
    replay(second);
    expect(walk.verdicts().size() == 3, "but one of its own");
    // The steps of one round are launched one right behind the other.
    DecodeGraphDefinition steps;
    capture(steps, 3, 40);
    second.update(steps);
    for (int i = 0; i <= kTrial; ++i) { second.launch(device.stream); }
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    expect(walk.verdicts().size() == 4, "replays under way as the next begins are timed too");
}

// A companion that comes after its graph, as where kernels run one after another, does not wait.
void check_late(const DeviceContext& device) {
    WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = 1 << 20});
    const SmallCall small;
    walk.begin(device.stream);
    expect(WeightWalk::marks(device.stream, small.call).words != nullptr, "marks for the call");
    walk.close(); // the graph's last node, here a launch of its own
    device.synchronize();
    const auto plan = walk.plan(1);
    walk.launch(*plan, device.stream);
    expect(walk.totals().pieces == 0, "a companion behind its graph's end reads nothing");
}

// Companions whose graphs are never launched: the first reads all it may and ends, the second waits
// for the first one's graph to end and gives up, and those after it do not wait at all, until twice
// as many have come: the second gives up before the 18th, 2 x 1 + 16. One that waits does so for
// 60 ms or more by the board's clock. The host's clock counts what else holds up the host too, so
// the least time of three goes.
void check_gives_up(const DeviceContext& device) {
    const SmallCall small;
    std::vector<double> least(20, 1.0);
    for (int time = 0; time < 3; ++time) {
        WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = 1 << 20});
        walk.begin(device.stream);
        expect(WeightWalk::marks(device.stream, small.call).words != nullptr, "marks for the call");
        const auto plan = walk.plan(1);
        for (double& seconds : least) {
            const auto start = std::chrono::steady_clock::now();
            walk.launch(*plan, device.stream);
            (void)walk.totals(); // waits for it
            const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
            seconds                                  = std::min(seconds, took.count());
        }
        // Each launch counts the one before.
        const WeightWalk::GaveUp gave_up = walk.gave_up();
        expect(gave_up.replays == 2 && gave_up.graphs == 1,
               "two companions of one graph gave up, counted " + std::to_string(gave_up.replays) +
                   " of " + std::to_string(gave_up.graphs));
    }
    for (int i = 0; i < 20; ++i) {
        const double seconds = least[static_cast<std::size_t>(i)];
        const bool waits     = i == 1 || i == 18;
        expect(waits ? seconds > 0.04 && seconds < 1.0 : seconds < 0.04,
               "companion " + std::to_string(i) + (waits ? " waits, to a limit: " : " waits: ") +
                   std::to_string(seconds) + " s");
    }
}

void check_rule() {
    const auto shape = [](std::uint32_t pci, int major, int sms, double l2_mib) {
        DeviceClass board;
        board.major         = major;
        board.minor         = major == 8 ? (l2_mib < 32 ? 6 : 9) : 0;
        board.sms           = sms;
        board.pci_device_id = pci;
        board.facts.l2_mib  = l2_mib;
        return weight_walk_rule(board);
    };
    expect(shape(0x2684, 8, 128, 72)->blocks == 72, "RTX 4090");
    expect(shape(0x2b85, 12, 170, 96)->blocks == 95, "RTX 5090");
    expect(!shape(0x2204, 8, 82, 6), "RTX 3090: an L2 smaller than one call's weight");
    // Where the companion of a graph stops, in units of its window: before a tail behind more than
    // two windows of others' reads that is less than what the others read there, and no sooner.
    const std::vector<WalkReads> layers{{0, 5, 0}, {5, 10, 1}, {10, 15, 2}};
    expect(walk_reach(layers, 50, 1) == 3,
           "to a round's last followed call, whatever comes behind");
    auto drafting = layers; // behind a head of 40, four small calls of a drafter
    for (int i = 0; i < 4; ++i) drafting.push_back({15 + .2 * i, 15.2 + .2 * i, 42 + .3 * i});
    expect(walk_reach(drafting, 43.2, 1) == 3, "not across the head into the drafter");
    const std::vector<WalkReads> long_context{{0, 5, 0}, {5, 10, 15}, {10, 15, 30}};
    expect(walk_reach(long_context, 45, 1) == 3, "over a layer's keys and values to its weight");
    expect(walk_reach({}, 5, 1) == 0, "a graph without a followed call");
    // A wide 16-bit tile of 256 threads writes no marks where its registers leave a companion no
    // room (generic_ring_shape.h ring_marks): past 64 columns in no build, to them on sm_120 where
    // the companion has something to give. One of 128 threads has all of its registers beside it.
    const auto marks = [](generic::RingTile tile) {
        return generic::ring_marks(generic::ring_codec(generic::WeightCodec::GgmlQ4K),
                                   generic::ring_work(generic::WeightCodec::GgmlQ4K), tile);
    };
    expect(!marks({96, 128, 1, 2}) && marks({96, 64, 1, 2}) == generic::kRingMarks &&
               marks({64, 128, 1, 2}) == (generic::kRingBuildArch >= 120) &&
               marks({64, 128, 1, 1}) == generic::kRingMarks,
           "the marks of a build, but for the wide 16-bit tiles of 256 threads");
}

} // namespace

int main() {
    const RouteRecord record;
    try {
        const DeviceContext device(0);
        check_rule();
        check_verdict();
        const qw::PackedWeight probe = qw::make_patterned_weight(QType::GGML_Q4_K, 64, 512, 1U);
        if (generic::ring_refusal(generic::kRingA8, probe.weight, ops::LinearPolicy::AllowA8) ==
            generic::ScheduleRefusal::Instruction) {
            std::cout << "the board has no ring tile: only the rule was checked\n";
            return failures == 0 ? 0 : 1;
        }
        if (!generic::kRingMarks) {
            std::cout << "the build's ring tiles leave no marks: only the rule was checked\n";
            return failures == 0 ? 0 : 1;
        }
        for (const int tokens : {6, 12, 32}) check_graph(device, tokens);
        check_abandoned(device);
        check_behind(device);
        check_places(device);
        check_trial(device);
        check_shared_memory(device);
        check_trials_apart(device);
        check_last(device);
        check_crowded(device);
        check_seam(device);
        check_passed(device);
        check_dispatch(device);
        check_late(device);
        check_gives_up(device);
    } catch (const std::exception& error) {
        std::cerr << "weight walk test failed: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) std::cout << "weight walk: ok\n";
    return failures == 0 ? 0 : 1;
}
