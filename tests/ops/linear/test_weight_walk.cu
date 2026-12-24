// The companion of a decode graph (core/weight_walk.h) over the int8 ring tile's calls: the graph's
// outputs are the same bytes with it and without it, it reads weights while a light kernel runs and
// no unit twice, and it ends with its graph, or by itself where that does not come. Then the calls
// it does not follow, a body that throws, a graph it does not pay for, and the boards the rule
// gives one: there every tile here leaves room for it.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/tensor.h"
#include "core/weight_walk.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/round_timer.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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

// A kernel without a DRAM read of its own, as long as a round's attention and norms.
__global__ void light_kernel(int cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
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

// A graph with a kernel that fills every SM: beside a companion on each it takes a second wave, so
// the companion goes after the trial's replays, half of which ran with it. Two calls that never
// begin, a share of two units of each for every warp, and a window that holds one of them: the
// warps wait for the first call to the graph's end. A short kernel of one CTA first: the companion
// has its places by the time the other one starts.
void check_trial(const DeviceContext& device) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    constexpr int kTrial = 16;
    constexpr int kWarps = 4;
    WeightWalk walk(
        WeightWalkShape{.blocks = sms, .warps = kWarps, .ahead_bytes = 1, .trial = kTrial});
    const SmallCall followed(2 * sms * kWarps, sms * kWarps);
    DecodeGraphDefinition definition;
    definition.capture(
        device.stream,
        [&] {
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
            for (int i = 0; i < 2; ++i) { (void)WeightWalk::marks(device.stream, followed.call); }
            // 48 warps an SM, all it holds.
            light_kernel<<<static_cast<unsigned>(3 * sms), 512, 0, device.stream>>>(500'000);
        },
        &walk);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    std::uint64_t quarter = 0;
    for (int replay = 0; replay < kTrial + 8; ++replay) {
        if (replay == kTrial / 4) quarter = walk.totals().pieces;
        if (replay == kTrial) expect(walk.verdicts().empty(), "no verdict within the trial");
        graph.launch(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }
    const auto totals = walk.totals();
    expect(totals.launches == kTrial / 2, "a companion for half of the trial, none after");
    expect(quarter > 0 && totals.pieces == 2 * quarter,
           "it reads as much after the replays without one as before them");
    const auto verdicts = walk.verdicts();
    expect(verdicts.size() == 1 && !verdicts[0].stays && verdicts[0].calls == 2 &&
               verdicts[0].with_ms > 1.5 * verdicts[0].without_ms,
           "a companion that takes a light kernel's SMs goes");
}

// The CTAs of a followed call as the companion sees them, done.
__global__ void done_kernel(WalkMarks marks, int shares) {
    const int share = static_cast<int>(threadIdx.x);
    if (share < shares) marks.words[share] = marks.call << 16 | 0xffff;
}

// The companion leaves a graph's last call alone. The graph is check_trial's, but its first call is
// done before the kernel of every warp starts, which takes one wave.
void check_last(const DeviceContext& device) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    constexpr int kTrial = 8;
    constexpr int kWarps = 4;
    const int shares     = std::min(sms * kWarps, kWalkMostShares);
    WeightWalk walk(
        WeightWalkShape{.blocks = sms, .warps = kWarps, .ahead_bytes = 1, .trial = kTrial});
    const SmallCall small(2 * shares, shares);
    DecodeGraphDefinition definition;
    definition.capture(
        device.stream,
        [&] {
            const WalkMarks first = WeightWalk::marks(device.stream, small.call);
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
            done_kernel<<<1, 1024, 0, device.stream>>>(first, shares);
            (void)WeightWalk::marks(device.stream, small.call);
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
            light_kernel<<<static_cast<unsigned>(3 * sms), 512, 0, device.stream>>>(500'000);
        },
        &walk);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    for (int replay = 0; replay <= kTrial; ++replay) {
        graph.launch(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }
    const auto totals = walk.totals();
    expect(totals.pieces == static_cast<std::uint64_t>(totals.launches) * 2 * shares,
           "a unit a share of either call, all that the window holds");
    const auto verdicts = walk.verdicts();
    expect(verdicts.size() == 1 && verdicts[0].with_ms < 1.2 * verdicts[0].without_ms,
           "no companion beside the last call");
}

// A call whose CTAs leave the companion no place on their SMs ends it: the graph is check_trial's,
// and its kernel of every warp, behind such a call, takes one wave. A graph that begins with such a
// call has no companion.
void check_crowded(const DeviceContext& device) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    constexpr int kTrial = 8;
    constexpr int kWarps = 4;
    WeightWalk walk(
        WeightWalkShape{.blocks = sms, .warps = kWarps, .ahead_bytes = 1, .trial = kTrial});
    const SmallCall small(2 * sms * kWarps, sms * kWarps);
    DecodeGraphDefinition definition, first;
    definition.capture(
        device.stream,
        [&] {
            expect(WeightWalk::follows(device.stream), "a capture that asks for a companion");
            light_kernel<<<1, 32, 0, device.stream>>>(150'000);
            for (int i = 0; i < 2; ++i) {
                expect(WeightWalk::marks(device.stream, small.call).words != nullptr,
                       "marks for a call with room beside it");
            }
            expect(WeightWalk::marks(device.stream, small.call, false).words == nullptr,
                   "none for one without");
            expect(WeightWalk::marks(device.stream, small.call).words == nullptr,
                   "none for those after it");
            light_kernel<<<static_cast<unsigned>(3 * sms), 512, 0, device.stream>>>(500'000);
        },
        &walk);
    expect(!WeightWalk::follows(device.stream), "nothing is followed after the capture");
    expect(definition.kernel_nodes() == 3, "one end node, before the call without room");
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    for (int replay = 0; replay <= kTrial; ++replay) {
        graph.launch(device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }
    expect(walk.totals().pieces > 0, "a companion beside the calls before it");
    const auto verdicts = walk.verdicts();
    expect(verdicts.size() == 1 && verdicts[0].with_ms < 1.2 * verdicts[0].without_ms,
           "and none beside those after it");

    first.capture(
        device.stream,
        [&] {
            (void)WeightWalk::marks(device.stream, small.call, false);
            light_kernel<<<1, 32, 0, device.stream>>>(1);
        },
        &walk);
    expect(first.kernel_nodes() == 1, "a graph without a companion gets no end node");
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
// as many have come.
void check_gives_up(const DeviceContext& device) {
    WeightWalk walk(WeightWalkShape{.blocks = 2, .warps = 2, .ahead_bytes = 1 << 20});
    const SmallCall small;
    walk.begin(device.stream);
    expect(WeightWalk::marks(device.stream, small.call).words != nullptr, "marks for the call");
    const auto plan = walk.plan(1);
    std::vector<double> seconds;
    for (int i = 0; i < 20; ++i) {
        const auto start = std::chrono::steady_clock::now();
        walk.launch(*plan, device.stream);
        (void)walk.totals(); // waits for it
        seconds.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    // The second gives up before the 18th comes: 2 x 1 + 16.
    for (int i = 0; i < 20; ++i) {
        const bool waits = i == 1 || i == 18;
        expect(waits ? seconds[i] > 0.01 && seconds[i] < 1.0 : seconds[i] < 0.01,
               "companion " + std::to_string(i) + (waits ? " waits, to a limit: " : " waits: ") +
                   std::to_string(seconds[i]) + " s");
    }
}

// A race's rows beside the board's companion (ops/generic/round_timer.h). It keeps its places from
// a row's start to its end though the row's kernel leaves no marks: one of 48 warps an SM, all it
// holds, takes a second wave there. And it leaves every SM the room that it had: a kernel of two
// CTAs an SM, each of 40 KiB of shared memory, takes one.
void check_race(const DeviceContext& device) {
    if (!weight_walk_rule(device.device_class())) return;
    constexpr int kTokens = 6, kLaunches = 4;
    const Round round(kTokens);
    const Round::Layer& layer = round.layers.front();
    generic::TimedCall timed;
    timed.problem  = {layer.weight.qtype, ops::LinearPolicy::AllowA8, layer.rows, layer.weight.k,
                      layer.epilogue};
    timed.tokens   = kTokens;
    timed.x_values = layer.weight.k;
    timed.out_values[0]        = layer.rows;
    timed.call.rows            = layer.rows;
    timed.call.segment_rows[0] = layer.rows;
    timed.weights              = {layer.weight};
    generic::RoundTimer timer(device.stream, generic::ring_signal_bytes());
    const auto waves = [&](const char* name, int an_sm, int threads, std::size_t shared) {
        const auto grid = static_cast<unsigned>(an_sm * device.multiprocessor_count());
        timed.own       = [=](const generic::Call&, cudaStream_t stream) {
            light_kernel<<<grid, static_cast<unsigned>(threads), shared, stream>>>(200'000);
            cuda_check(cudaGetLastError(), name);
        };
        double us[2];
        for (const bool beside : {false, true}) {
            generic::RoundRace race(timer, timed, kLaunches, beside);
            race.add_own();
            const auto row = race.time(std::array<std::size_t, 1>{0});
            us[beside]     = (row[1] - row[0]) / kLaunches;
        }
        std::cout << name << ": " << us[0] << " us, " << us[1] << " beside a companion\n";
        expect(us[0] > 20, name);
        return us[1] / us[0];
    };
    expect(waves("a kernel of every warp", 3, 512, 0) > 1.5,
           "a companion holds its places to a row's end");
    expect(waves("two CTAs of 40 KiB an SM", 2, 128, std::size_t{40} << 10) < 1.5,
           "and no SM's shared memory");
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
    // A 16-bit tile wider than a pass of 8-bit columns, of 256 threads, writes no marks in any
    // build: its registers leave a companion no room (generic_ring_shape.h ring_marks).
    expect(!generic::ring_marks(generic::RingTile{96, 128, 1, 2}) &&
               generic::ring_marks(generic::RingTile{96, 64, 1, 2}) == generic::kRingMarks &&
               generic::ring_marks(generic::RingTile{64, 128, 1, 2}) == generic::kRingMarks &&
               generic::ring_marks(generic::RingTile{64, 128, 1, 1}) == generic::kRingMarks,
           "the marks of a build, but for the wide 16-bit tiles of 256 threads");
}

} // namespace

int main() {
    try {
        const DeviceContext device(0);
        check_rule();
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
        check_trials_apart(device);
        check_last(device);
        check_crowded(device);
        check_passed(device);
        check_race(device);
        check_late(device);
        check_gives_up(device);
    } catch (const std::exception& error) {
        std::cerr << "weight walk test failed: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) std::cout << "weight walk: ok\n";
    return failures == 0 ? 0 : 1;
}
