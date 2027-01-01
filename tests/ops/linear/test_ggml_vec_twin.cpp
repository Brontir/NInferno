// The 4-column runtime-K plain instance of ggml's vector kernel has a twin bounded to the registers
// of 3 columns (ggml_vec.cu); on Volta the one of 3 columns has such a twin too. Two properties:
// the twin's bytes equal the plain instance's at shapes below and above the plain instance's slot
// count (a bound moves registers, never the sums), and the launch's choice is the documented one:
// the twin when it does not spill and saves a round of row groups, the plain instance otherwise,
// read from the launch's own description.
#include "ops/generic/ggml_mmq/ggml_mmq.h"

#include "core/device_class.h"
#include "core/kernel_occupancy.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/selector_facts.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <algorithm>
#include <random>
#include <vector>

using namespace ninferno::ops::ggml_mmq;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL: " << what << '\n';
    }
}

void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::cout << "CUDA error in " << what << ": " << cudaGetErrorString(e) << '\n';
        std::exit(1);
    }
}

int columns              = 4; // of the launches under test; on Volta 3 have a twin as well
constexpr int kQ4KBlock  = 144;
constexpr int kBlockVals = 256;

struct Problem {
    int rows;
    int k;
};

struct Device {
    void* weight     = nullptr;
    void* activation = nullptr;
    float* out       = nullptr;
};

Device make(const Problem& p, bool describe_only) {
    Device d;
    const int bpr            = p.k / kBlockVals;
    const std::size_t wbytes = std::size_t(p.rows) * bpr * kQ4KBlock;
    const std::size_t abytes = vec_activation_bytes(p.k, columns);
    cuda(cudaMalloc(&d.weight, describe_only ? 16 : wbytes), "weight");
    cuda(cudaMalloc(&d.activation, abytes), "activation");
    cuda(cudaMalloc(reinterpret_cast<void**>(&d.out), sizeof(float) * columns * p.rows), "out");
    if (describe_only) return d;
    std::mt19937 rng(7);
    std::vector<std::uint8_t> w(wbytes);
    for (auto& b : w) b = std::uint8_t(rng());
    for (std::size_t blk = 0; blk < wbytes / kQ4KBlock; ++blk) { // d, dmin: small finite halves
        w[blk * kQ4KBlock + 0] = 0x00;
        w[blk * kQ4KBlock + 1] = 0x2C;
        w[blk * kQ4KBlock + 2] = 0x00;
        w[blk * kQ4KBlock + 3] = 0x28;
    }
    cuda(cudaMemcpy(d.weight, w.data(), wbytes, cudaMemcpyHostToDevice), "weight copy");
    std::vector<std::uint16_t> x(std::size_t(columns) * p.k);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : x) {
        const float f = dist(rng);
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        v = std::uint16_t(u >> 16);
    }
    void* xd = nullptr;
    cuda(cudaMalloc(&xd, x.size() * 2), "x");
    cuda(cudaMemcpy(xd, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x copy");
    vec_quantize_activation(static_cast<const __nv_bfloat16*>(xd), p.k, p.k, columns, d.activation,
                            nullptr);
    cuda(cudaDeviceSynchronize(), "quantize");
    cudaFree(xd);
    return d;
}

void free_all(Device& d) {
    cudaFree(d.weight);
    cudaFree(d.activation);
    cudaFree(d.out);
}

void product(const Problem& p, const Device& d) {
    Planes w;
    w.codes = d.weight;
    VecOut o;
    o.epilogue = VecOut::Epilogue::StoreF32;
    o.f32      = d.out;
    o.f32_ld   = p.rows;
    vec_product(Type::Q4_K, w, w, p.k / kBlockVals, p.rows, p.k, d.activation, columns, o, nullptr);
}

std::vector<float> run(const Problem& p, Device& d, VecInstance which) {
    cuda(cudaMemset(d.out, 0xFF, sizeof(float) * columns * p.rows), "clear");
    {
        ScopedVecInstance force(which);
        product(p, d);
    }
    cuda(cudaDeviceSynchronize(), "product");
    std::vector<float> r(std::size_t(columns) * p.rows);
    cuda(cudaMemcpy(r.data(), d.out, r.size() * 4, cudaMemcpyDeviceToHost), "read");
    return r;
}

LaunchShape describe(const Problem& p, const Device& d, VecInstance which) {
    LaunchShape shape;
    ScopedDescribe scope(shape);
    ScopedVecInstance force(which);
    product(p, d);
    return shape;
}

// Median time of one launch, microseconds, the L2 flushed before each (a launch repeated on a hot
// 72 MB L2 would not be the DRAM-bound decode launch). Only with NINFERNO_VEC_TWIN_TIMING=1 (the
// measuring board must be idle).
double time_us(const Problem& p, const Device& d, VecInstance which) {
    ScopedVecInstance force(which);
    int device = 0, l2 = 0;
    cuda(cudaGetDevice(&device), "device");
    cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "l2 size");
    const std::size_t flush_bytes = std::size_t(l2) * 3;
    void* flush                   = nullptr;
    cuda(cudaMalloc(&flush, flush_bytes), "flush");
    cudaEvent_t a, b;
    cuda(cudaEventCreate(&a), "event");
    cuda(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) product(p, d);
    std::vector<double> t;
    for (int rep = 0; rep < 41; ++rep) {
        cuda(cudaMemset(flush, rep, flush_bytes), "flush");
        cuda(cudaEventRecord(a), "record");
        product(p, d);
        cuda(cudaEventRecord(b), "record");
        cuda(cudaEventSynchronize(b), "sync");
        float ms = 0;
        cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
        t.push_back(1000.0 * ms);
    }
    std::sort(t.begin(), t.end());
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(flush);
    return t[t.size() / 2];
}

// The bytes and the choice of both instances at `columns`; the twin's slots.
unsigned check_instances() {
    std::printf("%d columns\n", columns);
    // Bytes: the two instances at shapes below, at and above the plain slot count of an 82-SM board
    // (480 groups: 410 plain slots) and a 128-SM one (1024 groups: 640 plain slots).
    for (const Problem p : {Problem{3840, 15360}, Problem{4096, 3840}, Problem{8192, 4096}}) {
        Device d         = make(p, false);
        const auto plain = run(p, d, VecInstance::Plain);
        const auto twin  = run(p, d, VecInstance::Twin);
        const auto autos = run(p, d, VecInstance::Auto);
        expect(std::memcmp(plain.data(), twin.data(), plain.size() * 4) == 0,
               "twin bytes equal plain bytes");
        expect(std::memcmp(plain.data(), autos.data(), plain.size() * 4) == 0,
               "auto bytes equal plain bytes");
        bool finite = true;
        for (float v : plain) finite = finite && v == v && v != 0.0f;
        expect(finite, "the product is a finite non-trivial result");
        free_all(d);
    }
    // Choice: read the slots of both instances off a launch with more groups than any board holds,
    // then check what Auto describes at each shape against the documented rule.
    const Problem huge{1 << 20, 256};
    Device dh                    = make(huge, true);
    const LaunchShape plain_huge = describe(huge, dh, VecInstance::Plain);
    const LaunchShape twin_huge  = describe(huge, dh, VecInstance::Twin);
    free_all(dh);
    const unsigned plain_slots = plain_huge.grid_x;
    // A twin that spilled has the plain instance's grid (and is never taken); otherwise its own.
    const bool twin_spills    = twin_huge.local_bytes != 0;
    const unsigned twin_slots = twin_spills ? plain_slots : twin_huge.grid_x;
    std::printf("plain: %d regs, %zu B local, %u slots; twin: %d regs, %zu B local, %u slots\n",
                plain_huge.registers, plain_huge.local_bytes, plain_slots, twin_huge.registers,
                twin_huge.local_bytes, twin_slots);
    expect(twin_huge.registers <= plain_huge.registers, "the twin uses no more registers");
    // Bytes again at a shape sized from the measured slots: more groups than the plain instance
    // holds and half the twin's slots more, so the multi-round path runs on every board.
    {
        const Problem p{int(8 * (plain_slots + twin_slots / 2)), 4096};
        Device d         = make(p, false);
        const auto plain = run(p, d, VecInstance::Plain);
        const auto twin  = run(p, d, VecInstance::Twin);
        const auto autos = run(p, d, VecInstance::Auto);
        expect(std::memcmp(plain.data(), twin.data(), plain.size() * 4) == 0,
               "multi-round: twin bytes equal plain bytes");
        expect(std::memcmp(plain.data(), autos.data(), plain.size() * 4) == 0,
               "multi-round: auto bytes equal plain bytes");
        free_all(d);
    }
    for (const Problem p : {Problem{3840, 15360}, Problem{4096, 12288}, Problem{8192, 4096},
                            Problem{2048, 3840}, Problem{1 << 20, 256}}) {
        Device d              = make(p, true);
        const unsigned groups = unsigned((p.rows + 7) / 8);
        const auto rounds     = [&](unsigned n) { return (groups + n - 1) / n; };
        const bool want_twin  = !twin_spills && rounds(twin_slots) < rounds(plain_slots) &&
                               (columns == 4 || rounds(twin_slots) == 1);
        const LaunchShape got = describe(p, d, VecInstance::Auto);
        const LaunchShape ref = describe(p, d, want_twin ? VecInstance::Twin : VecInstance::Plain);
        std::printf(
            "rows %d k %d: groups %u, plain rounds %u, twin rounds %u -> %s (grid %u, %d regs)\n",
            p.rows, p.k, groups, rounds(plain_slots), rounds(twin_slots),
            want_twin ? "twin" : "plain", got.grid_x, got.registers);
        expect(got.registers == ref.registers && got.grid_x == ref.grid_x &&
                   got.local_bytes == ref.local_bytes,
               "Auto launches the instance the rule names");
        if (want_twin) expect(got.local_bytes == 0, "a twin taken has no local memory");
        free_all(d);
    }
    return twin_slots;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !vec_supported(Type::Q4_K)) {
        std::cout << "no CUDA device: skipped\n";
        return 0;
    }
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
    columns = 3;
    check_instances();
    columns = 4;
#endif
    const unsigned twin_slots = check_instances();
    // A substituted board (#1033) is described from its instance's committed facts, as its slots
    // are priced: registers, local and static shared memory of the vec row (Q4_K, T 4, the
    // runtime K, ungated; plain and bounded twin), never this build's kernel on the host GPU.
    {
        namespace generic = ninferno::ops::detail::generic;
        namespace kf      = generic::kernel_facts;
        const Problem p{8192, 4096};
        Device d      = make(p, true);
        int described = 0, threads_only = 0;
        const unsigned groups = unsigned((p.rows + 7) / 8);
        for (const auto& board : generic::kFactsBoards) {
            const ninferno::DeviceClass board_class = generic::board_device_class(board);
            const ninferno::ScopedDeviceClass scoped(board_class);
            const std::optional<std::string> arch = kf::sass_arch();
            if (!arch) {
                // No release snapshot for its code (the GB10's sm_121): priced by threads alone
                // (the CTAs the thread and block limits allow), described with no resources, never
                // refused (#1033).
                const LaunchShape got = describe(p, d, VecInstance::Plain);
                const int by_threads  = board_class.max_threads_per_sm / 128;
                const int per_sm      = board_class.max_blocks_per_sm > 0
                                            ? std::min(by_threads, board_class.max_blocks_per_sm)
                                            : by_threads;
                const unsigned want   = std::min(groups, unsigned(std::max(per_sm, 1) * board.sms));
                if (got.grid_x != want) {
                    std::printf("%s: grid %u by threads alone, expected %u\n", board.name,
                                got.grid_x, want);
                }
                expect(got.registers == 0 && got.threads > 0 && got.grid_x == want,
                       "a board with no snapshot is described by threads alone");
                ++threads_only;
                continue;
            }
            for (const bool bounded : {false, true}) {
                const auto facts = kf::vec_facts(*arch, kf::VecKernelKey{12, 4, 0, false, bounded});
                expect(facts.has_value(), "a release arch has the Q4_K T 4 vec row");
                if (!facts) continue;
                const LaunchShape got =
                    describe(p, d, bounded ? VecInstance::Twin : VecInstance::Plain);
                bool same = got.registers == facts->registers &&
                            got.local_bytes == facts->spill_bytes() &&
                            got.static_smem == facts->static_shared_bytes && got.threads > 0;
                if (!bounded) {
                    // The plain instance's grid: its CTAs an SM holds by the facts, times the SMs.
                    const int per_sm = ninferno::resident_ctas_per_sm(
                        board_class, ninferno::KernelShape{facts->registers,
                                                           facts->static_shared_bytes, 128, 0});
                    same = same && got.grid_x ==
                                       std::min(groups, unsigned(std::max(per_sm, 1) * board.sms));
                }
                if (!same) {
                    std::printf("%s (sm_%s) %s: described %d regs %zu B local %zu B static grid "
                                "%u, the facts %d regs %zu B local %zu B static\n",
                                board.name, arch->c_str(), bounded ? "twin" : "plain",
                                got.registers, got.local_bytes, got.static_smem, got.grid_x,
                                facts->registers, facts->spill_bytes(), facts->static_shared_bytes);
                }
                expect(same, "a substituted board's vec description is its committed facts");
                ++described;
            }
        }
        free_all(d);
        std::printf("substituted: %d vec descriptions from committed facts, %d by threads alone\n",
                    described, threads_only);
        expect(described > 0, "some substituted board describes a vec launch");
        expect(threads_only > 0, "the GB10 (no release snapshot) is among the boards");
    }
    if (const char* timing = std::getenv("NINFERNO_VEC_TWIN_TIMING"); timing && *timing == '1') {
        // Rows that put the groups just under the twin's slots (the twin saves a round on this
        // board), and the shapes of the issue.
        const int between = int((twin_slots * 97 / 100) * 8);
        for (const Problem p : {Problem{between, 12288}, Problem{3840, 15360}, Problem{4096, 12288},
                                Problem{8192, 4096}}) {
            Device d              = make(p, false);
            const unsigned groups = unsigned((p.rows + 7) / 8);
            const double tp       = time_us(p, d, VecInstance::Plain);
            const double tt       = time_us(p, d, VecInstance::Twin);
            std::printf("TIMING rows %d k %d groups %u: plain %.1f us, twin %.1f us (%+.1f %%)\n",
                        p.rows, p.k, groups, tp, tt, 100.0 * (tt / tp - 1.0));
            free_all(d);
        }
    }
    if (failures == 0) std::cout << "ok\n";
    return failures == 0 ? 0 : 1;
}
