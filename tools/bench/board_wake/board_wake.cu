// board_wake: what a board's clocks do around a rest of its work, the facts behind wake_board
// (src/core/tune_timer.h). Two kernels back to back, each timed by events of the stream: `g`, a
// warp a multiprocessor of register arithmetic (its time goes with one over the core clock), and
// `m`, a read of 64 MB (the memory). Every time is a share of the kernel's own after half a second
// of unbroken work.
//
//   board_wake rest R...             for each rest of R ms: the board works for half a second,
//                                    rests, and works again; g and m by the millisecond of the
//                                    work behind the rest.
//   board_wake duty W G T            T ms of W ms of work and G ms of rest in turn: g and m by the
//                                    quarter second. A board keeps its clocks at W = G and loses
//                                    them at G = 2 W, after two seconds.
//   board_wake lift THREADS R X...   behind a rest of R ms, THREADS threads of one block hold the
//                                    stream for X ms; g by the millisecond of the work behind the
//                                    hold: has it brought the board back?
//   board_wake hold BLOCKS THREADS R...
//                                    a kernel of BLOCKS x THREADS threads spins on a stream of its
//                                    own through a rest of R ms and the work behind it: does it
//                                    keep the board's clocks, and what does it take from g and m?
//
// Build: nvcc -O2 -std=c++17 -o board_wake tools/bench/board_wake/board_wake.cu
// Run with the GPU otherwise idle; a mode takes R plus a second for each rest.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

__global__ void gauge_kernel(float* out, int turns) {
    float a = 1.0f + threadIdx.x * 1e-7f;
    for (int i = 0; i < turns; ++i) a = fmaf(a, 0.999999f, 1e-7f);
    if (a != a) out[blockIdx.x] = a; // never: the loop stays, and nothing of memory is touched
}

__global__ void memory_kernel(const unsigned long long* p, size_t n, unsigned long long* out) {
    const size_t step    = (size_t)gridDim.x * blockDim.x;
    unsigned long long s = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) s += p[i];
    if (s == 0x123456789ULL) out[0] = s;
}

// Register arithmetic until *stop is set, `most` times 4096 turns at most.
__global__ void spin_kernel(volatile const int* stop, long long most) {
    float a = 1.0f + threadIdx.x * 1e-7f;
    for (long long n = 0; n < most && *stop == 0; ++n) {
        for (int i = 0; i < 4096; ++i) a = fmaf(a, 0.999999f, 1e-7f);
    }
    if (a != a) *(int*)stop = 2;
}

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));                          \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

struct Lab {
    int sms = 0;
    cudaStream_t stream{};
    float* out               = nullptr;
    unsigned long long* data = nullptr;
    size_t words             = (64u << 20) / 8;
    int turns                = 5000; // of the gauge: main() makes it last about 100 us
    std::vector<cudaEvent_t> events;

    struct Pair {
        double at_ms, g_us, m_us;
    };

    // `pairs` of the two kernels back to back; each one's time and when it began, by the device.
    std::vector<Pair> work(int pairs) {
        const size_t need = 2 * (size_t)pairs + 1;
        while (events.size() < need) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            events.push_back(e);
        }
        CK(cudaEventRecord(events[0], stream));
        for (int i = 0; i < pairs; ++i) {
            gauge_kernel<<<sms, 32, 0, stream>>>(out, turns);
            CK(cudaEventRecord(events[2 * i + 1], stream));
            memory_kernel<<<sms * 4, 256, 0, stream>>>(data, words, (unsigned long long*)out);
            CK(cudaEventRecord(events[2 * i + 2], stream));
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<Pair> timed((size_t)pairs);
        float ms  = 0;
        double at = 0;
        for (int i = 0; i < pairs; ++i) {
            timed[i].at_ms = at;
            CK(cudaEventElapsedTime(&ms, events[2 * i], events[2 * i + 1]));
            timed[i].g_us = ms * 1e3;
            at += ms;
            CK(cudaEventElapsedTime(&ms, events[2 * i + 1], events[2 * i + 2]));
            timed[i].m_us = ms * 1e3;
            at += ms;
        }
        return timed;
    }
};

// The median of a kernel's share of its time at work over the pairs that began in [from, to) ms.
static void print_share(const std::vector<Lab::Pair>& timed, double from, double to, bool memory,
                        double at_work_us) {
    std::vector<double> in;
    for (const auto& p : timed) {
        if (p.at_ms >= from && p.at_ms < to) in.push_back((memory ? p.m_us : p.g_us) / at_work_us);
    }
    if (in.empty()) {
        std::printf("      -");
    } else {
        std::printf(" %6.3f", median(in));
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "board_wake rest R... | duty W G T | lift THREADS R X... | hold "
                             "BLOCKS THREADS R...\n");
        return 2;
    }
    Lab lab;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    lab.sms = prop.multiProcessorCount;
    CK(cudaStreamCreate(&lab.stream));
    CK(cudaMalloc(&lab.out, 4096 * sizeof(float)));
    CK(cudaMalloc(&lab.data, lab.words * 8));
    CK(cudaMemset(lab.data, 1, lab.words * 8));
    std::printf("board %s, %d SMs\n", prop.name, lab.sms);
    {
        // The gauge lasts about 100 us, many grains of the events' clock.
        std::vector<double> first;
        for (const auto& p : lab.work(2500)) first.push_back(p.g_us);
        lab.turns = std::max(5000, static_cast<int>(5000 * 100.0 / std::max(median(first), 1.0)));
    }
    // The pair's time on a board at work: half a second of it first.
    const auto warm = lab.work(2500);
    std::vector<double> g, m;
    for (size_t i = warm.size() / 2; i < warm.size(); ++i) {
        g.push_back(warm[i].g_us);
        m.push_back(warm[i].m_us);
    }
    const double g0 = median(g), m0 = median(m), pair_ms = (g0 + m0) / 1e3;
    std::printf("at work: g %.2f us (%d turns), m %.2f us\n", g0, lab.turns, m0);
    const auto rest = [](double ms) {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
    };
    const auto pairs_of    = [&](double ms) { return std::max(1, static_cast<int>(ms / pair_ms)); };
    const std::string mode = argv[1];
    if (mode == "rest") {
        const double edges[] = {0,   2,   5,   10,  20,  30,  40,  60,  80,
                                100, 125, 150, 175, 200, 250, 300, 400, 1e9};
        const size_t bins    = sizeof(edges) / sizeof(edges[0]) - 2;
        std::printf("rest ms | g by the ms of the work behind it (then m)\n        ");
        for (size_t b = 0; b < bins; ++b) std::printf(" %6.0f", edges[b]);
        std::printf("\n");
        for (int a = 2; a < argc; ++a) {
            const double r = std::atof(argv[a]);
            (void)lab.work(pairs_of(500));
            rest(r);
            const auto timed = lab.work(pairs_of(400));
            for (int memory = 0; memory < 2; ++memory) {
                std::printf("%6.0f %c", r, memory ? 'm' : 'g');
                for (size_t b = 0; b < bins; ++b) {
                    print_share(timed, edges[b], edges[b + 1], memory != 0, memory ? m0 : g0);
                }
                std::printf("\n");
            }
            std::fflush(stdout);
        }
    } else if (mode == "lift" && argc >= 5) {
        const int threads = std::atoi(argv[2]);
        const double r    = std::atof(argv[3]);
        int* stop         = nullptr;
        CK(cudaMalloc(&stop, sizeof(int)));
        CK(cudaMemset(stop, 0, sizeof(int)));
        const double turn_ns = g0 * 1e3 / lab.turns;
        std::printf("a rest of %.0f ms, then %d thread(s) hold the stream: g by the ms of the work "
                    "behind the hold\nhold ms |    0-5   5-20  20-50 50-100 100-200\n",
                    r, threads);
        for (int a = 4; a < argc; ++a) {
            const double x = std::atof(argv[a]);
            (void)lab.work(pairs_of(500));
            rest(r);
            if (x > 0) {
                spin_kernel<<<1, threads, 0, lab.stream>>>(
                    stop, static_cast<long long>(x * 1e6 / (4096 * turn_ns)));
            }
            const auto timed = lab.work(pairs_of(200));
            std::printf("%7.0f ", x);
            const double edges[] = {0, 5, 20, 50, 100, 1e9};
            for (int b = 0; b < 5; ++b) print_share(timed, edges[b], edges[b + 1], false, g0);
            std::printf("\n");
            std::fflush(stdout);
        }
    } else if (mode == "hold" && argc >= 5) {
        const int blocks = std::atoi(argv[2]), threads = std::atoi(argv[3]);
        cudaStream_t side, flag;
        CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&flag, cudaStreamNonBlocking));
        int* stop = nullptr;
        CK(cudaMalloc(&stop, sizeof(int)));
        const int zero = 0, one = 1;
        std::printf("a kernel of %d x %d threads spins beside\nrest ms | beside it, by the ms of "
                    "the work: 0-20 20-100 100-200 200-400 | then without it: 0-20 20-100\n",
                    blocks, threads);
        for (int a = 4; a < argc; ++a) {
            const double r = std::atof(argv[a]);
            (void)lab.work(pairs_of(500));
            CK(cudaMemcpyAsync(stop, &zero, sizeof(int), cudaMemcpyHostToDevice, flag));
            CK(cudaStreamSynchronize(flag));
            spin_kernel<<<blocks, threads, 0, side>>>(stop, 1LL << 40);
            rest(r);
            const auto beside = lab.work(pairs_of(400));
            CK(cudaMemcpyAsync(stop, &one, sizeof(int), cudaMemcpyHostToDevice, flag));
            CK(cudaStreamSynchronize(flag));
            CK(cudaStreamSynchronize(side));
            const auto alone = lab.work(pairs_of(100));
            for (int memory = 0; memory < 2; ++memory) {
                const double at_work = memory ? m0 : g0;
                std::printf("%6.0f %c", r, memory ? 'm' : 'g');
                print_share(beside, 0, 20, memory != 0, at_work);
                print_share(beside, 20, 100, memory != 0, at_work);
                print_share(beside, 100, 200, memory != 0, at_work);
                print_share(beside, 200, 1e9, memory != 0, at_work);
                std::printf(" |");
                print_share(alone, 0, 20, memory != 0, at_work);
                print_share(alone, 20, 1e9, memory != 0, at_work);
                std::printf("\n");
            }
            std::fflush(stdout);
        }
    } else if (mode == "duty" && argc >= 5) {
        const double w = std::atof(argv[2]), gap = std::atof(argv[3]), total = std::atof(argv[4]);
        const auto start = std::chrono::steady_clock::now();
        const auto now   = [&] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               start)
                .count();
        };
        (void)lab.work(pairs_of(500));
        std::printf("%.0f ms of work and %.0f ms of rest in turn: g and m by the quarter second\n",
                    w, gap);
        std::vector<Lab::Pair> seen;
        double from        = now();
        const double began = from;
        while (now() - began < total) {
            for (const auto& p : lab.work(pairs_of(w))) seen.push_back({0, p.g_us, p.m_us});
            rest(gap);
            if (now() - from >= 250) {
                std::printf(" %5.0f ms: g", now() - began);
                print_share(seen, 0, 1, false, g0);
                std::printf(" m");
                print_share(seen, 0, 1, true, m0);
                std::printf("\n");
                seen.clear();
                from = now();
            }
        }
    } else {
        std::fprintf(stderr, "unknown mode %s\n", argv[1]);
        return 2;
    }
    return 0;
}
