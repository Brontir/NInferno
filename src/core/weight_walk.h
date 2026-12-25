#pragma once

// The companion of a decode graph: a kernel beside it that reads the weights of the next dense
// calls into the L2 while the light kernels of a round (norms, attention, the ends of the dense
// calls themselves) leave the DRAM idle, so that a call finds a part of its weight there.
//
// At one sequence the DRAM is busy for about 60 % of a round (Gemma 4 12B Q4_K_M: 4.0 of 7.1 ms on
// an RTX 5090, 6.8 of 11.4 on an RTX 4090), and a dense kernel already reads as fast as the DRAM
// goes. What is left is the time between the reads.
//
// It needs to know where the graph is. The CTAs of a followed call leave marks (WalkMarks): the
// call's number and the units of work begun. The companion runs on a stream of its own, a warp for
// a group of CTAs, and reads a unit of each CTA in turn, so that what it gets done helps every CTA
// alike. Once the call has begun it leaves the rest to the call and goes on with the next one when
// this one ends: reading beside a call that reads at full speed only slows both. A dense call of
// another kernel leaves no marks: its weight counts as still to come until the next followed call
// begins (WeightWalk::passes), so where that is more than the window nothing is read beside it.
//
// It writes nothing the graph reads, so it cannot change a result. It is launched right before its
// graph and begins with it, on the board's last SMs, one CTA each (take_place), and it ends with
// the graph, or after kMostCycles where that does not come.
//
// Whether it pays is the graph's own matter: where few of the dense calls are followed, or a light
// kernel needs whole SMs, it can cost more than it saves. So the first replays of a graph are a
// trial, half of them without it, and it stays where they are shorter with it
// (WeightWalkShape::trial).

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace ninferno {

struct DeviceClass;

// How much of a device the companion takes, by the device's facts (weight_walk_rule).
struct WeightWalkShape {
    std::int32_t blocks = 0; // CTAs, one an SM
    std::int32_t warps  = 0; // of a CTA
    // The window: the weight it may be ahead of the graph's own reads. With what other kernels read
    // in between, twice as much.
    std::int64_t ahead_bytes = 0;
    // The replays of a graph's trial, after which it stays or goes; none: it always runs.
    std::int32_t trial = 0;

    friend constexpr bool operator==(const WeightWalkShape&, const WeightWalkShape&) = default;
};

// The companion's shape on a board, none where it does not pay.
[[nodiscard]] std::optional<WeightWalkShape> weight_walk_rule(const DeviceClass& board) noexcept;

// A dense call as its CTAs read the weight. Unit u of the call's row of units is step u % steps of
// tile u / steps; share i of `shares`, a CTA's, is the units [i U / shares, (i + 1) U / shares).
struct WalkCall {
    // The weight as it lies, up to three planes: the bytes of a row and of its 256-value blocks.
    struct Plane {
        const std::uint8_t* data = nullptr;
        std::int32_t row_bytes   = 0;
        std::int32_t block_bytes = 0;

        friend constexpr bool operator==(const Plane&, const Plane&) = default;
    } planes[3];

    std::int32_t blocks = 0; // of a row

    std::int32_t rows      = 0; // of the call: gated, of the gate and of the up factor each
    std::int32_t first_row = 0;
    std::int32_t up_offset = 0;
    std::int32_t gated     = 0; // a tile's rows are eight of the gate, then the same eight of up

    std::int32_t tile_rows   = 0; // a multiple of 32
    std::int32_t step_blocks = 0;
    std::int32_t tiles = 0, steps = 0, shares = 0;

    friend constexpr bool operator==(const WalkCall&, const WalkCall&) = default;
};

// Where a followed call's CTAs leave their marks: word `share` gets call << 16 | units begun, and
// 0xffff for the units once the share is done. No words: nobody follows the call.
struct WalkMarks {
    std::int32_t* words = nullptr;
    std::int32_t call   = 0;
};

// A graph's replays between the starts of two trials: a longer context, another program on the
// board or a lower power limit can turn the outcome round.
inline constexpr std::int32_t kWalkTrialEvery = 4096;

// The most units a mark can tell, and the most CTAs of a followed call.
inline constexpr std::int32_t kWalkMostUnits = 0xfffe, kWalkMostShares = 1000;

class WeightWalk {
public:
    // The calls of a captured graph, on the device, and the graph's trial. The captures of one
    // graph for several context lengths share one: the same calls, of as many tokens, among as many
    // kernels.
    class Plan;

    explicit WeightWalk(const WeightWalkShape& shape);
    ~WeightWalk();
    WeightWalk(const WeightWalk&)            = delete;
    WeightWalk& operator=(const WeightWalk&) = delete;

    // Around the body of a graph captured on `stream` (DecodeGraphDefinition::capture): between
    // the two, `marks` follows the calls launched there. `close` ends the companion with the
    // graph's last node, unless a call has ended it before; `plan`, after the capture of a graph of
    // `kernels`, is empty where it held no call to follow.
    void begin(cudaStream_t stream);
    void close();
    [[nodiscard]] std::shared_ptr<const Plan> plan(std::uint32_t kernels);
    // After a body that threw.
    void abandon() noexcept;

    // Around the launch of one replay of the graph on `stream`: its companion, if this replay runs
    // with one. It comes after all that was launched there before, and the graph after it: once its
    // CTAs stand on their SMs. A replay without one launches nothing here.
    void launch(const Plan& plan, cudaStream_t stream);
    void launched(const Plan& plan, cudaStream_t stream);

    // Whether what is launched on `stream` belongs to a capture that asks for a companion.
    [[nodiscard]] static bool follows(cudaStream_t stream) noexcept;
    // The marks of a call launched on `stream`: none outside such a capture, and none for a call
    // it cannot follow. `room`: whether the call's CTAs leave a CTA of the companion a place on
    // their SMs. The companion ends before the first call that leaves none, most often a model's
    // head: beside it the call would run on the other SMs alone (Gemma 4 12B under exact
    // activations, seven sequences with three drafts, RTX 4060 Ti: 43.0 ms a round for 35.6).
    // `tokens`: the call's. The companion reads the same for any count, but the graph takes another
    // time.
    [[nodiscard]] static WalkMarks marks(cudaStream_t stream, const WalkCall& call,
                                         bool room = true, std::int32_t tokens = 0);
    // Another call launched on `stream` that brings `bytes` through the L2: a dense one that leaves
    // no marks, its weight; attention, its keys and values; one with experts, those it is expected
    // to read (ops::moe_expected_bytes). A weight read past them stays only while they fit the L2
    // with all that was read between, so the companion waits for the next followed call to begin
    // where they come to more than two windows. Qwen3.8-27B at 28 thousand tokens on an RTX 4090,
    // 115 MB of keys and values a layer and 72 of L2, spent as much on weights read twice as the
    // companion saves. Gemma 4 26B-A4B on an RTX 5090, a plain step of 1, 2, 4 and 8 sequences:
    // 2.79, 3.44, 4.19 and 5.41 ms without a companion, 2.69, 3.54, 4.55 and 5.58 with one that was
    // not told of the experts, 2.70, 3.27, 4.08 and 5.31 with one that was.
    static void passes(cudaStream_t stream, std::uint64_t bytes) noexcept;
    // What they have told so far; 0 outside such a capture.
    [[nodiscard]] static std::uint64_t passed(cudaStream_t stream) noexcept;
    // The SMs a companion holds at this point of the capture on `stream`, until the graph ends; 0
    // where none runs. For a grid whose CTAs all have to stand at once: launch_cooperative
    // (core/cooperative_launch.cuh) keeps it to the others. One that needs more of them than the
    // companion leaves says so by `most`: the graph's companion then holds no more than that, one
    // at least.
    static int sms_held(cudaStream_t stream, int most = std::numeric_limits<int>::max()) noexcept;

    // The warps of a companion, over all its CTAs.
    [[nodiscard]] int warps() const noexcept;

    // What the companions of this object have done: their launches, and the pieces they read, 32
    // rows of a unit each; the graphs that waited in vain for theirs to begin; the SMs the last of
    // them found free of its other CTAs; and the registers a thread of theirs holds. Waits for the
    // last of them.
    struct Totals {
        std::uint64_t launches = 0, pieces = 0, missed = 0;
        int sms = 0, registers = 0;
    };

    [[nodiscard]] Totals totals() const;

    // The last trial of each graph that has had one: a replay's time without the companion and with
    // it, what it had to save to stay, and whether it stayed. The first of a graph and every one
    // that turns the outcome round are told on stderr.
    struct Verdict {
        std::size_t calls = 0;
        double without_ms = 0, with_ms = 0, least_ms = 0;
        bool stays = true;
    };

    [[nodiscard]] std::vector<Verdict> verdicts() const;

    // Replays of a trial that follow one another: the mean time of those with the companion and of
    // those without it.
    struct Group {
        float with_ms = 0, without_ms = 0;
    };

    // The verdict on a trial's groups. The companion stays where it saves, by their median, more
    // than 0.5 % of a replay, below which it is not worth its power, and more than two errors of
    // that median as the groups' own spread gives it.
    [[nodiscard]] static Verdict judge(const std::vector<Group>& groups);

    // The replays whose companion gave up, 70 to 100 ms after it began, and the graphs they were
    // of. Such a replay took that long by itself, or a kernel of it waited for the companion. Of
    // each graph as of its latest launch; any thread may ask.
    struct GaveUp {
        std::uint64_t replays = 0, graphs = 0;
    };

    [[nodiscard]] GaveUp gave_up() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninferno
