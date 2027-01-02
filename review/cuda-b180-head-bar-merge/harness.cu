#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    undef small
#endif
#include "kernels.cuh"
#include <vector>
#include <random>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <numeric>
#include <cstring>
#include <tuple>
using namespace ninferno::ops;
using namespace ninferno::ops::detail;
using BF = __nv_bfloat16;
using std::vector;
#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t err = (x);                                                                     \
        if (err != cudaSuccess) {                                                                  \
            fprintf(stderr, "L%d %s\n", __LINE__, cudaGetErrorString(err));                        \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "audit failure at %s line %d: %s\n", label.c_str(), __LINE__, #x);     \
            exit(3);                                                                               \
        }                                                                                          \
    } while (0)
unsigned seed;
int trials, sm;
cudaStream_t s;
cudaEvent_t e0, e1;
unsigned* flush;
std::mt19937 rng;
std::string label = "start";

template <class T>
T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <class T>
void up(T* p, const vector<T>& v) {
    CK(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
}

template <class T>
vector<T> get(T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template <class T>
bool bytes(const vector<T>& a, const vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class... T>
void release(T*... p) {
    auto one = [](void* q) { CK(cudaFree(q)); };
    (one((void*)p), ...);
}

struct Graph {
    cudaGraphExec_t exe{};
    cudaGraph_t g{};

    template <class Fn>
    void init(Fn fn, int repeat = 1) {
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < repeat; i++) fn();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&exe, g, nullptr, nullptr, 0));
    }

    ~Graph() {
        if (exe) CK(cudaGraphExecDestroy(exe));
        if (g) CK(cudaGraphDestroy(g));
    }

    void run() {
        CK(cudaGraphLaunch(exe, s));
        CK(cudaStreamSynchronize(s));
    }

    float once() {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(exe, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float t;
        CK(cudaEventElapsedTime(&t, e0, e1));
        return t * 1000.f;
    }
};

void cell(int r, int h, int t, int mode, int variant = 0) {
    label = std::to_string(r) + "_" + std::to_string(h) + "_" + std::to_string(t) + "_" +
            std::to_string(mode) + "_" + std::to_string(variant);
}

template <class Reset>
void timing(const char* tag, Graph& a, Graph& b, int loops, size_t audits, Reset reset,
            bool cold = false) {
    for (int i = 0; i < trials; i++) {
        int flip = rng() & 1;
        float u[2][2];
        for (int j = 0; j < 4; j++) {
            int arm = flip ^ (j == 1 || j == 2);
            reset();
            if (cold) CK(cudaMemsetAsync(flush, 1 + i + j, 128 << 20, s));
            u[arm][j >> 1] = (arm ? b : a).once() / loops;
        }
        printf("%s,%s,%u,%d,%.7f,%.7f,%llu,%.7f,%.7f,%.7f,%.7f,%d,%d\n", tag, label.c_str(), seed,
               i, (u[0][0] + u[0][1]) * .5f, (u[1][0] + u[1][1]) * .5f, (unsigned long long)audits,
               u[0][0], u[1][0], u[0][1], u[1][1], flip, cold ? 1 : 0);
    }
}

uint16_t pack(float f) {
    unsigned w;
    std::memcpy(&w, &f, 4);
    return (w + 0x7fffu + ((w >> 16) & 1u)) >> 16;
}

float unpack(uint16_t b) {
    unsigned w = (unsigned)b << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

__device__ __host__ int integer_at(unsigned i, unsigned key) {
    unsigned x = i + key;
    x          = (x ^ (x >> 16)) * 0x7feb352dU;
    x          = (x ^ (x >> 15)) * 0x846ca68bU;
    x ^= x >> 16;
    return (int)(x % 17) - 8;
}

__global__ void init(BF* a, int n, unsigned key) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        a[i] = __float2bfloat16_rn(float(integer_at(i, key)) / 64);
}

void test_bar(BF* w, BF* x) {
    fprintf(stderr, "bar audit\n");
    constexpr int R = 262144, T = 32;
    auto best = alloc<int>(R / 16 * T), tmp = alloc<int>(4 + T * 2), slots = alloc<int>(T * 64);
    auto cfg = alloc<SamplingConfig>(T);
    auto ids = alloc<int>(T), counts = alloc<int>(R);
    vector<int> freq(R);
    for (int i = 0; i < R; i += 17) freq[i] = 1;
    up(counts, freq);
    vector<int> id(T);
    std::iota(id.begin(), id.end(), 111);
    up(ids, id);
    for (auto [r, h] : vector<std::pair<int, int>>{
             {248320, 2048}, {262144, 3840}, {262144, 2816}, {196608, 4096}, {4088, 1088}})
        for (int t : {1, 4, 8, 16, 24, 32})
            for (int mode = 0; mode < 9; mode++) {
                bool bench = r > 4096 && mode <= 3;
                if (!bench && t != 8 && t != 24) continue;
                cell(r, h, t, mode);
                PrunedHeadCall a{};
                a.rows                 = r;
                a.k                    = h;
                a.columns              = t;
                a.turns                = head_bound_turns(r);
                a.best                 = best;
                a.hidden               = x;
                a.head.codes           = (uint8_t*)w;
                a.kept                 = slots;
                a.rest                 = tmp;
                a.count                = tmp + 1;
                a.bars                 = reinterpret_cast<float*>(tmp + 4);
                a.norms                = a.bars + t;
                a.reading.configs      = cfg;
                a.reading.ids          = ids;
                a.reading.lane_columns = 1;
                a.reading.token_domain = mode == 6 ? 113 : r - 7;
                int domain             = a.reading.token_domain;
                vector<int> v(t * a.turns);
                for (auto& z : v)
                    z = mode == 4   ? int(0xbf800000U)
                        : mode == 5 ? INT_MIN
                        : mode == 7 ? int(0x3f800000)
                                    : int((rng() % 2 ? 0x3d000000U : 0xbc000000U) |
                                          ((rng() % 1100) << 16) | (rng() % 16));
                vector<SamplingConfig> cf(t);
                for (int i = 0; i < t; i++) {
                    auto& c       = cf[i];
                    c.top_k       = mode == 1 ? 20 : mode == 8 ? 1 + (rng() % 64) : 64;
                    c.temperature = mode == 0 ? 0.f : .8f;
                    if (mode == 3) {
                        c.token_counts     = counts;
                        c.presence_penalty = .25f;
                    }
                }
                if (mode == 3) {
                    a.reading.suppressed_count = 2;
                    a.reading.suppressed[0]    = 2307;
                    a.reading.suppressed[1]    = 123;
                    a.reading.softcap          = 30;
                }
                up(cfg, cf);
                up(best, v);
                CK(cudaDeviceSynchronize());
                vector<int> cpu(t * 64, -1);
                size_t audited = 0;
                for (int col = 0; col < t; col++) {
                    const int cap = mode == 0 ? 1 : cf[col].top_k;
                    std::pair<int, int> lists[256][4];
                    for (auto& l : lists)
                        for (auto& it : l) it = {INT_MIN, -1};
                    for (int u = 0; u < a.turns; u++) {
                        int val = v[col * a.turns + u], row = u * 16 + (val & 15);
                        if (row >= domain) continue;
                        if (mode == 3 && (row == 2307 || row == 123 || row == id[col] || freq[row]))
                            continue;
                        auto& l = lists[(u / 4) % 256];
                        // Reproduce the input shortlist, including its nonstable tie displacement.
                        // The across-thread ranking below is an independent stable CPU sort.
                        for (auto& it : l)
                            if (val > it.first) {
                                std::swap(val, it.first);
                                std::swap(row, it.second);
                            }
                    }
                    vector<std::pair<int, int>> all;
                    for (auto& l : lists)
                        for (auto& it : l) all.push_back(it);
                    std::stable_sort(all.begin(), all.end(),
                                     [](auto u, auto v) { return u.first > v.first; });
                    for (int i = 0; i < cap; i++) cpu[col * 64 + i] = all[i].second;
                    audited += cap;
                }
                CK(cudaMemsetAsync(tmp, 0, 4 * (4 + 2 * t), s));
                CK(cudaMemsetAsync(slots, 0xff, 4 * 64 * t, s));
                vproof0::head_bar_kernel<4><<<t, 256, 0, s>>>(a);
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(s));
                auto stock = get(slots, 64 * t);
                CK(cudaMemsetAsync(tmp, 0, 4 * (4 + 2 * t), s));
                CK(cudaMemsetAsync(slots, 0xff, 4 * 64 * t, s));
                vproof::head_bar_kernel<4><<<t, 256, 0, s>>>(a);
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(s));
                auto result = get(slots, 64 * t);
                if (cpu != result)
                    for (int i = 0; i < 64 * t; i++)
                        if (cpu[i] != result[i]) {
                            fprintf(stderr, "seed at index %d want=%d got=%d\n", i, cpu[i],
                                    result[i]);
                            break;
                        }
                CHECK(stock == result);
                CHECK(cpu == result);
                using K     = void (*)(PrunedHeadCall);
                K kernels[] = {vstock::head_bar_kernel<4>, vbar::head_bar_kernel<4>};
                for (int cold = 0; cold < (bench && (t == 4 || t == 16) ? 2 : 1); cold++) {
                    Graph g[2];
                    int loops = cold || !bench ? 1 : 5;
                    vector<int> expected;
                    for (int j = 0; j < 2; j++) {
                        CK(cudaMemsetAsync(tmp, 0, 4 * (4 + 2 * t), s));
                        CK(cudaMemsetAsync(tmp + 4, 0x33 + j, 8 * t, s));
                        g[j].init([&] { kernels[j]<<<t, 256, 0, s>>>(a); }, loops);
                        g[j].run();
                        auto actual = get(tmp, 4 + 2 * t);
                        if (!j) expected = actual;
                        CHECK(actual == expected);
                    }
                    if (!bench) continue;
                    auto reset = [] {};
                    timing("bar", g[0], g[1], loops, audited, reset, cold);
                    rng.discard(3 * trials); // three rejected timing arms
                }
            }
    release(best, tmp, slots, cfg, ids, counts);
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    std::string group = argv[3];
    seed              = unsigned(std::strtoul(argv[1], nullptr, 10));
    trials            = std::atoi(argv[2]);
    rng.seed(seed);
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    cudaDeviceProp dev{};
    CK(cudaGetDeviceProperties(&dev, 0));
    fprintf(stderr, "device=%s sm=%d%d sms=%d seed=%u trials=%d\n", dev.name, dev.major, dev.minor,
            sm, seed, trials);
    printf("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_"
           "second,after_second,flip,cold\n");
    flush           = alloc<unsigned>(32 << 20);
    constexpr int n = 262144 * 4096;
    auto w = alloc<BF>(n), x = alloc<BF>(32 * 4096);
    init<<<2048, 256, 0, s>>>(w, n, seed);
    init<<<512, 256, 0, s>>>(x, 32 * 4096, seed + 7);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    test_bar(w, x);
    release(w, x);
    release(flush);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
