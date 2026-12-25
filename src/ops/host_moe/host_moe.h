#pragma once
// The expert offload's CPU experts (step 1b; the design follows Strata and Basalt, see
// ОТЧЁТ_ninfer_Strata_Basalt_Ngram). A short MoE call (ops/moe/moe_stage.cu) hands the routed
// experts it neither holds in VRAM nor copies over PCIe to this pool through a mailbox in mapped
// pinned memory: the GPU writes the (expert, token, weight) entries and the call's activations,
// then the sequence word; the pool's threads, spinning on that word, compute each expert from its
// bank in host memory with ggml's own CPU dot products (third_party/ggml-cpu-dots), write the
// weighted sum per token and the done word; a kernel after the call's combine waits for it and
// adds the sum into the layer's output.
//
// A CPU expert's arithmetic is ggml's (activations quantized to its vec_dot type, FP32 sums), not
// the GPU kernels', so a call with CPU experts is close to, not equal to, the all-GPU one.
#include "core/arena.h"
#include "core/weight.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <thread>
#include <vector>

namespace ninferno::ops::host_moe {

inline constexpr int kMaxEntries = 64; // (token, expert) assignments a call hands over
inline constexpr int kMaxTokens  = 16;

// One stored bank of a layer: its planes in host memory, one expert's bytes in each.
struct Bank {
    QType format                 = QType::BF16;
    QuantLayout layout           = QuantLayout::GgmlPlanes;
    std::int64_t k               = 0;  // values a row
    std::int64_t rows            = 0;  // rows an expert
    const std::uint8_t* plane[3] = {}; // code, high, scale
    std::size_t plane_bytes[3]   = {}; // one expert's
};

struct Layer {
    Bank gate_up, down; // gate_up: rows [0, F) gate, [F, 2F) up (Concatenated), SwiGLU
    int hidden = 0, inter = 0;
    // relu2: gate_up holds the F up rows alone and the activation is relu(c tanh(u / c))^2
    // (c = relu2_clamp; 0: plain relu^2), as ops::MoeActivation::Relu2 with MoeConfig::relu2_clamp.
    bool relu2        = false;
    float relu2_clamp = 0.0F;
};

// The mailbox's header; the activations (BF16 [tokens][hidden]) and the sums (FP32
// [tokens][hidden]) follow at x_offset / y_offset.
struct alignas(128) Mailbox {
    volatile std::uint32_t seq;
    std::uint32_t pad0[31];
    volatile std::uint32_t done;
    std::uint32_t pad1[31];
    std::int32_t layer, tokens, entries, pad2;
    std::int32_t expert[kMaxEntries];
    std::int32_t token[kMaxEntries];
    float weight[kMaxEntries];
};

// Whether this CPU and build run the pool (x86-64 with AVX2, FMA and F16C).
[[nodiscard]] bool available() noexcept;
// Whether every bank of `layer` has a CPU dot product.
[[nodiscard]] bool supported(const Layer& layer) noexcept;

class Pool {
public:
    // `threads` workers (0: half the hardware threads), spinning on the mailbox.
    Pool(std::vector<Layer> layers, int threads);
    ~Pool();
    Pool(const Pool&)            = delete;
    Pool& operator=(const Pool&) = delete;

    // The mailbox (host view) and its device pointer; x and y offsets from its start.
    [[nodiscard]] Mailbox* mailbox() const noexcept { return box_; }

    [[nodiscard]] void* device_mailbox() const { return box_memory_->device(); }

    [[nodiscard]] std::size_t x_offset() const noexcept { return x_offset_; }

    [[nodiscard]] std::size_t y_offset() const noexcept { return y_offset_; }

    [[nodiscard]] int threads() const noexcept { return threads_; }

    [[nodiscard]] std::uint64_t calls() const noexcept { return calls_.load(); }

    [[nodiscard]] std::uint64_t experts_computed() const noexcept { return experts_.load(); }

    // One call computed on the calling thread (tests): the mailbox's entries into its y.
    void compute_now();

private:
    void work(int id);
    void run_call(int id, int n);

    std::vector<Layer> layers_;
    std::optional<PinnedHostBuffer> box_memory_;
    Mailbox* box_         = nullptr;
    std::size_t x_offset_ = 0, y_offset_ = 0, max_hidden_ = 0;
    int threads_ = 0;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> calls_{0}, experts_{0};
    // A call's shared state (written by the phase that owns it, read after a barrier).
    struct Call;
    Call* call_ = nullptr;
};

} // namespace ninferno::ops::host_moe
