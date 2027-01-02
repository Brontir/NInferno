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
    CK(cudaMemcpyAsync(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
}

template <class T>
vector<T> get(T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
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
        float u[2][2]{};
        for (int j = 0; j < 4; j++) {
            int arm = flip ^ (j == 1 || j == 2);
            reset();
            if (cold) CK(cudaMemsetAsync(flush, 1 + i + j, 128 << 20, s));
            u[arm][j >> 1] = (arm ? b : a).once() / loops;
            CHECK(u[arm][j >> 1] > 0);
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

#include <algorithm>
#include <limits>
using namespace ninferno::ops::detail;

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
    auto bias_ptr = alloc<float>(R + 1);
    for (auto [r, h] : vector<std::pair<int, int>>{
             {248320, 2048}, {262144, 3840}, {262144, 2816}, {196608, 4096}, {4088, 1088}})
        for (int t : {1, 4, 8, 16, 24, 32})
            for (int mode = 0; mode < 11; mode++) {
                bool bench = r > 4096;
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
                a.reading.token_domain = mode == 9 ? r : r - 7;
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
                auto* table = bias_ptr + (mode == 6);
                vector<float> bias(domain, 0.0f);
                for (int i = 1; i < domain; i += 997) bias[i] = -0.5f;
                if (mode == 0) bias[0] = 1.25f;
                if (mode == 1) bias[domain / 2] = 0.5f;
                if (mode == 2 || mode == 6 || mode == 9 || mode == 10) bias[domain - 1] = 1.0f;
                if (mode == 3)
                    for (int j = 1; j < domain; j += 811) bias[j] = 0.25f;
                if (mode == 5) bias[domain / 7] = std::numeric_limits<float>::quiet_NaN();
                if (mode <= 6 || mode >= 9)
                    for (int row = 0; row < t; ++row)
                        if (mode != 10 || row == t - 1) cf[row].logit_bias = table;
                up(table, bias);
                if (mode == 3) {
                    a.reading.suppressed_count = 2;
                    a.reading.suppressed[0]    = 2307;
                    a.reading.suppressed[1]    = 123;
                    a.reading.softcap          = 30;
                }
                up(cfg, cf);
                up(best, v);
                CK(cudaStreamSynchronize(s));
                using K     = void (*)(PrunedHeadCall);
                K kernels[] = {vstock::head_bar_kernel<4>, vvector::head_bar_kernel<4>};
                const bool raised =
                    std::any_of(bias.begin(), bias.end(), [](float f) { return f > 0; });
                Graph g[2];
                int loops = 3;
                vector<int> expected;
                for (int j = 0; j < 2; j++) {
                    CK(cudaMemsetAsync(tmp, 0, 4 * (4 + 2 * t), s));
                    CK(cudaMemsetAsync(tmp + 4, 0x33 + j, 8 * t, s));
                    g[j].init([&] { kernels[j]<<<t, 256, 0, s>>>(a); }, loops);
                    g[j].run();
                    auto actual = get(tmp, 4 + 2 * t);
                    if (!j) expected = actual;
                    CHECK(actual == expected);
                    for (int col = 0; col < t; col++) {
                        if (raised && cf[col].logit_bias) CHECK(actual[4 + col] == int(0xff800000));
                        float norm;
                        std::memcpy(&norm, actual.data() + 4 + t + col, 4);
                        CHECK(norm > 0.0f && std::isfinite(norm));
                    }
                    CHECK(actual[0] == 0 && actual[1] == 0);
                }
                CHECK(!std::memcmp(bias.data(), get(table, bias.size()).data(),
                                   domain * sizeof(float)));
                timing("vector", g[0], g[1], loops, 2 * t + 2, [] {});
            }
    release(best, tmp, slots, cfg, ids, counts, bias_ptr);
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
    cudaDeviceProp dev{};
    CK(cudaGetDeviceProperties(&dev, 0));
    fprintf(stderr, "device=%s sm=%d%d sms=%d seed=%u trials=%d group=%s\n", dev.name, dev.major,
            dev.minor, dev.multiProcessorCount, seed, trials, group.c_str());
    constexpr int n = 262144 * 4096;
    auto w = alloc<BF>(n), x = alloc<BF>(32 * 4096);
    init<<<2048, 256, 0, s>>>(w, n, seed);
    init<<<512, 256, 0, s>>>(x, 32 * 4096, seed + 7);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    test_bar(w, x);
    release(w, x);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
