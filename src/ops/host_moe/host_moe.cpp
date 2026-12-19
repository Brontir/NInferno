#include "ops/host_moe/host_moe.h"

#include "core/device.h"
#include "core/format_facts.h"
#include "core/ggml_block_layout.h"

#include <cuda_runtime.h>

#if NINFERNO_HAVE_GGML_CPU
#    include "basalt/ggml/ggml.h"
#    include <immintrin.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    endif
#    if defined(_WIN32)
#        ifndef NOMINMAX
#            define NOMINMAX
#        endif
#        ifndef WIN32_LEAN_AND_MEAN
#            define WIN32_LEAN_AND_MEAN
#        endif
#        include <windows.h>
#    elif defined(__linux__)
#        include <fstream>
#        include <sched.h>
#        include <string>
#    endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ninferno::ops::host_moe {

#if NINFERNO_HAVE_GGML_CPU
namespace {

const ggml_type_traits_cpu* traits_of(QType q) {
    const int t = format_facts(q).ggml_type;
    if (t < 0) return nullptr;
    const auto* tr = ggml_get_type_traits_cpu(static_cast<ggml_type>(t));
    return tr != nullptr && tr->vec_dot != nullptr ? tr : nullptr;
}

const ggml_type_traits_cpu* activation_traits(const ggml_type_traits_cpu* weight) {
    return ggml_get_type_traits_cpu(weight->vec_dot_type);
}

float bf16_to_f32(std::uint16_t v) {
    const std::uint32_t u = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void relax() { _mm_pause(); }

// A hybrid CPU's workers on its performance cores: run_call's barriers wait for the slowest
// worker, and the scheduler puts some on efficiency cores (i7-14700KF, Windows, RTX 4070 Ti,
// Qwen4-35B-A3B UD-Q4_K_M: 60-63 tok/s with the CPU experts against 75 without; held to the
// P-cores 75-80). Nothing on a CPU whose cores are all one kind, and never wider than the
// placement the process inherited (a process held to some cores keeps them).
void prefer_performance_cores() {
#    if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || process != system) {
        return; // placed by its caller: the caller's cores
    }
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    if (bytes == 0) return;
    std::vector<char> buffer(bytes);
    auto* first = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data());
    if (!GetSystemCpuSetInformation(first, bytes, &bytes, GetCurrentProcess(), 0)) return;
    BYTE best = 0, worst = 255;
    for (ULONG at = 0; at < bytes;) {
        const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + at);
        if (e->Type == CpuSetInformation) {
            best  = std::max(best, e->CpuSet.EfficiencyClass);
            worst = std::min(worst, e->CpuSet.EfficiencyClass);
        }
        at += e->Size;
    }
    if (best == worst) return;
    std::vector<ULONG> ids;
    for (ULONG at = 0; at < bytes;) {
        const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + at);
        if (e->Type == CpuSetInformation && e->CpuSet.EfficiencyClass == best) {
            ids.push_back(e->CpuSet.Id);
        }
        at += e->Size;
    }
    SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), static_cast<ULONG>(ids.size()));
#    elif defined(__linux__)
    // Intel hybrid parts list their P-cores' logical CPUs here ("0-15"); others have no file.
    std::ifstream file("/sys/devices/cpu_core/cpus");
    std::string list;
    if (!file || !std::getline(file, list) || list.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    std::size_t at = 0;
    try {
        while (at < list.size()) {
            std::size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string range = list.substr(at, end - at);
            const std::size_t dash  = range.find('-');
            const int lo            = std::stoi(range.substr(0, dash));
            const int hi = dash == std::string::npos ? lo : std::stoi(range.substr(dash + 1));
            for (int c = lo; c <= hi && c < CPU_SETSIZE; ++c) CPU_SET(c, &set);
            at = end + 1;
        }
    } catch (const std::exception&) { return; } // not the list this reads: leave the scheduler's
    cpu_set_t inherited;
    if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0) return;
    CPU_AND(&set, &set, &inherited);
    if (CPU_COUNT(&set) > 0) (void)sched_setaffinity(0, sizeof(set), &set);
#    endif
}

} // namespace

bool available() noexcept {
#    if defined(_MSC_VER)
    // CPUID: FMA (leaf 1 ECX 12), F16C (ECX 29), OSXSAVE (ECX 27) with the YMM state enabled
    // (XCR0 bits 1-2), AVX2 (leaf 7 EBX 5).
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const unsigned ecx = static_cast<unsigned>(r[2]);
    if ((ecx & (1U << 12)) == 0 || (ecx & (1U << 29)) == 0 || (ecx & (1U << 27)) == 0) return false;
    if ((_xgetbv(0) & 6U) != 6U) return false;
    __cpuidex(r, 7, 0);
    return (static_cast<unsigned>(r[1]) & (1U << 5)) != 0;
#    else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#    endif
}

bool supported(const Layer& l) noexcept {
    for (const Bank* b : {&l.gate_up, &l.down}) {
        const bool mxfp4 = b->format == QType::MXFP4 && b->layout == QuantLayout::BlockScaleK32E8M0;
        if (!is_ggml_block(b->format) && !mxfp4) return false;
        if (!mxfp4 && b->layout != QuantLayout::GgmlPlanes &&
            b->layout != QuantLayout::GgmlBlocks && b->layout != QuantLayout::GgmlFrag) {
            return false;
        }
        const auto* t = traits_of(b->format);
        if (t == nullptr) return false;
        const auto* a = activation_traits(t);
        if (a == nullptr || a->from_float == nullptr) return false;
        if (b->k % ggml_blck_size(t->vec_dot_type) != 0) return false;
    }
    return l.gate_up.k == l.hidden && l.down.k == l.inter &&
           l.gate_up.rows == (l.relu2 ? 1 : 2) * l.inter && l.down.rows == l.hidden;
}

struct Pool::Call {
    // Parsed entries: distinct experts, and each one's (token, weight) pairs.
    int layer = 0, tokens = 0, experts = 0, pairs = 0;
    int expert[kMaxEntries];
    int first[kMaxEntries + 1]; // pairs of expert i: [first[i], first[i + 1])
    int pair_token[kMaxEntries];
    float pair_weight[kMaxEntries];
    std::vector<std::uint8_t> qx; // tokens x the gate/up activation rows
    std::vector<float> h;         // pairs x 2F
    std::vector<std::uint8_t> qa; // pairs x the down activation rows
    std::size_t qx_row = 0, qa_row = 0;
    // A sense-reversing barrier.
    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};

    void barrier(int n) {
        const int g = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            arrived.store(0, std::memory_order_relaxed);
            generation.store(g + 1, std::memory_order_release);
            return;
        }
        while (generation.load(std::memory_order_acquire) == g) relax();
    }
};

Pool::Pool(std::vector<Layer> layers, int threads) : layers_(std::move(layers)) {
    if (!available()) throw std::runtime_error("host_moe: this CPU lacks AVX2, FMA or F16C");
    for (const auto& l : layers_) {
        if (!supported(l))
            throw std::invalid_argument("host_moe: a layer's banks have no CPU path");
        max_hidden_ = std::max<std::size_t>(max_hidden_, static_cast<std::size_t>(l.hidden));
    }
    x_offset_ = (sizeof(Mailbox) + 255) & ~std::size_t(255);
    y_offset_ = x_offset_ + ((kMaxTokens * max_hidden_ * 2 + 255) & ~std::size_t(255));
    const std::size_t bytes = y_offset_ + kMaxTokens * max_hidden_ * 4;
    void* p                 = nullptr;
    CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
    std::memset(p, 0, bytes);
    box_ = static_cast<Mailbox*>(p);
    CUDA_CHECK(cudaHostGetDevicePointer(&device_box_, p, 0));
    call_                    = new Call();
    std::size_t widest_inter = 0;
    for (const auto& l : layers_) widest_inter = std::max<std::size_t>(widest_inter, l.inter);
    call_->h.resize(kMaxEntries * 2 * widest_inter);
    // Activation rows: the widest any layer's vec_dot type takes (Q8_K: 292 bytes per 256).
    call_->qx.resize(kMaxTokens * (max_hidden_ / 32 + 1) * 40 + 4096);
    call_->qa.resize(kMaxEntries * (widest_inter / 32 + 1) * 40 + 4096);
    // Default: a worker a physical core, at most 6 (the misses are bound by the RAM's bandwidth,
    // which PCIe reads share: 12 workers gave nothing over 6 on the RTX 3090 and 4070 stands).
    if (threads <= 0)
        threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 6);
    // A worker starts from the mailbox's first sequence (0, zeroed above), never from what it reads
    // when it is first scheduled: a call published before then is still its to run. The count is
    // fixed before any worker starts (run_call's barrier counts on it).
    threads_ = threads;
    workers_.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i) workers_.emplace_back([this, i] { work(i); });
}

Pool::~Pool() {
    stop_.store(true);
    for (auto& t : workers_) t.join();
    delete call_;
    if (box_ != nullptr) (void)cudaFreeHost(box_);
}

void Pool::work(int id) {
    prefer_performance_cores();
    std::uint32_t last = 0;
    auto idle_since    = std::chrono::steady_clock::now();
    while (!stop_.load(std::memory_order_relaxed)) {
        const std::uint32_t s = box_->seq;
        if (s == last) {
            relax();
            // Hot while calls come (a decode round's layers are microseconds apart); after a
            // quiet 100 ms each poll sleeps, which a request's first call pays once.
            if (std::chrono::steady_clock::now() - idle_since > std::chrono::milliseconds(100)) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        last = s;
        std::atomic_thread_fence(std::memory_order_acquire);
        run_call(id, threads_);
        if (id == 0) {
            std::atomic_thread_fence(std::memory_order_release);
            box_->done = s;
            calls_.fetch_add(1, std::memory_order_relaxed);
        }
        idle_since = std::chrono::steady_clock::now();
    }
}

void Pool::compute_now() { run_call(0, 1); }

void Pool::run_call(int id, int n) {
    Call& c = *call_;
    // A. Entries -> distinct experts and their pairs (thread 0).
    if (id == 0) {
        c.layer           = box_->layer;
        c.tokens          = box_->tokens;
        const int entries = std::min<int>(box_->entries, kMaxEntries);
        c.experts         = 0;
        c.pairs           = 0;
        int order[kMaxEntries];
        for (int i = 0; i < entries; ++i) order[i] = i;
        std::stable_sort(order, order + entries,
                         [&](int a, int b) { return box_->expert[a] < box_->expert[b]; });
        for (int j = 0; j < entries; ++j) {
            const int i = order[j];
            if (c.experts == 0 || c.expert[c.experts - 1] != box_->expert[i]) {
                c.first[c.experts]  = c.pairs;
                c.expert[c.experts] = box_->expert[i];
                ++c.experts;
            }
            c.pair_token[c.pairs]  = box_->token[i];
            c.pair_weight[c.pairs] = box_->weight[i];
            ++c.pairs;
        }
        c.first[c.experts] = c.pairs;
        experts_.fetch_add(static_cast<std::uint64_t>(c.experts), std::memory_order_relaxed);
    }
    c.barrier(n);
    const Layer& L           = layers_.at(static_cast<std::size_t>(c.layer));
    const auto* tg           = traits_of(L.gate_up.format);
    const auto* td           = traits_of(L.down.format);
    const auto* ag           = activation_traits(tg);
    const auto* ad           = activation_traits(td);
    const std::size_t qx_row = ggml_row_size(tg->vec_dot_type, L.hidden);
    const std::size_t qa_row = ggml_row_size(td->vec_dot_type, L.inter);
    const int H = L.hidden, F = L.inter, T = c.tokens;
    auto* base    = reinterpret_cast<std::uint8_t*>(box_);
    const auto* x = reinterpret_cast<const std::uint16_t*>(base + x_offset_);
    auto* y       = reinterpret_cast<float*>(base + y_offset_);
    // B. The tokens' activations quantized to the gate/up vec_dot type.
    {
        std::vector<float> row(static_cast<std::size_t>(H));
        for (int t = id; t < T; t += n) {
            for (int i = 0; i < H; ++i)
                row[i] = bf16_to_f32(x[static_cast<std::size_t>(t) * H + i]);
            ag->from_float(row.data(), c.qx.data() + t * qx_row, H);
        }
    }
    c.barrier(n);
    std::uint8_t published[16384];
    const auto row_of = [&](const Bank& b, int e, std::int64_t r) {
        const auto E = static_cast<std::size_t>(e);
        ggml_published_row(b.format, b.layout, static_cast<std::uint64_t>(b.k),
                           b.plane[0] + E * b.plane_bytes[0],
                           b.plane[1] ? b.plane[1] + E * b.plane_bytes[1] : nullptr,
                           b.plane[2] ? b.plane[2] + E * b.plane_bytes[2] : nullptr,
                           static_cast<std::uint64_t>(r), published);
        return static_cast<const void*>(published);
    };
    // C. Gate/up rows, all CPU experts' rows split over the threads.
    {
        const std::int64_t rows = L.relu2 ? F : 2LL * F, total = rows * c.experts;
        const std::int64_t lo = total * id / n, hi = total * (id + 1) / n;
        for (std::int64_t u = lo; u < hi; ++u) {
            const int i   = static_cast<int>(u / rows);
            const auto r  = u % rows;
            const void* w = row_of(L.gate_up, c.expert[i], r);
            for (int p = c.first[i]; p < c.first[i + 1]; ++p) {
                tg->vec_dot(H, &c.h[static_cast<std::size_t>(p) * 2 * F + r], 0, w, 0,
                            c.qx.data() + c.pair_token[p] * qx_row, 0, 1);
            }
        }
    }
    c.barrier(n);
    // D. SwiGLU (or relu^2) and the down activation, per pair.
    {
        std::vector<float> a(static_cast<std::size_t>(F));
        for (int p = id; p < c.pairs; p += n) {
            const float* g = &c.h[static_cast<std::size_t>(p) * 2 * F];
            if (L.relu2) {
                const float cl = L.relu2_clamp;
                for (int j = 0; j < F; ++j) {
                    const float u = std::max(cl > 0.0F ? cl * std::tanh(g[j] / cl) : g[j], 0.0F);
                    a[j]          = u * u;
                }
            } else {
                for (int j = 0; j < F; ++j) a[j] = g[j] / (1.0F + std::exp(-g[j])) * g[F + j];
            }
            ad->from_float(a.data(), c.qa.data() + p * qa_row, F);
        }
    }
    c.barrier(n);
    // E. Down rows, split over the threads: each row's weighted sum per token, into y.
    {
        const int lo = H * id / n, hi = H * (id + 1) / n;
        float acc[kMaxTokens];
        for (int r = lo; r < hi; ++r) {
            for (int t = 0; t < T; ++t) acc[t] = 0.0F;
            for (int i = 0; i < c.experts; ++i) {
                const void* w = row_of(L.down, c.expert[i], r);
                for (int p = c.first[i]; p < c.first[i + 1]; ++p) {
                    float s = 0.0F;
                    td->vec_dot(F, &s, 0, w, 0, c.qa.data() + p * qa_row, 0, 1);
                    acc[c.pair_token[p]] += c.pair_weight[p] * s;
                }
            }
            for (int t = 0; t < T; ++t) y[static_cast<std::size_t>(t) * H + r] = acc[t];
        }
    }
    c.barrier(n);
}

#else // !NINFERNO_HAVE_GGML_CPU

bool available() noexcept { return false; }

bool supported(const Layer&) noexcept { return false; }

struct Pool::Call {};

Pool::Pool(std::vector<Layer>, int) {
    throw std::runtime_error("host_moe: this build has no CPU expert kernels");
}

Pool::~Pool() = default;

void Pool::work(int) {}

void Pool::run_call(int, int) {}

void Pool::compute_now() {}

#endif

} // namespace ninferno::ops::host_moe
