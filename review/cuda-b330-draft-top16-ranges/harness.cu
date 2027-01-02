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
#include <cmath>

vector<int> oracle(const uint16_t* d, int n, int top) {
    vector<std::pair<float, int>> leaders;
    leaders.reserve(top + 1);
    for (int i = 0; i < n; i++) {
        const float f   = unpack(d[i]);
        const auto test = std::make_pair(std::isnan(f) ? -INFINITY : f, -i);
        if ((int)leaders.size() == top && test <= leaders.back()) continue;
        leaders.insert(std::lower_bound(leaders.begin(), leaders.end(), test,
                                        std::greater<std::pair<float, int>>{}),
                       test);
        if ((int)leaders.size() > top) leaders.pop_back();
    }
    vector<int> out;
    for (auto& it : leaders) out.push_back(-it.second);
    return out;
}

void test_stripe() {
    fprintf(stderr, "top16 audit\n");
    using namespace ninferno::ops::detail;
    constexpr int R = 262144 + 16, T = 128;
    auto lists  = alloc<std::uint64_t>(T * 32 * 16 + 8);
    auto src    = alloc<uint16_t>(R * T + 2);
    auto ids    = alloc<int>(T * 16);
    auto scores = alloc<float>(T * 16);
    for (int r : {16, 511, 512, 513, 1031, 32769, 65535, 65536, 65537, 131072, 151936, 202048,
                  248077, 248320, 262144})
        for (int t : {1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16, 17, 32, 33, 64, 65, 120})
            for (int mode = 0; mode < 6; mode++) {
                if (mode > 1 && t > 4) continue;
                if (t > 16 && r < 65535) continue;
                int pitch = r + (mode == 4 ? 1 : 0), shift = (mode == 4);
                cell(r, pitch, t, mode);
                vector<uint16_t> data(t * pitch);
                vector<int> ref;
                for (int c = 0; c < t; c++) {
                    uint16_t* d = data.data() + pitch * c;
                    for (int i = 0; i < r; i++) {
                        int v = int(rng() % 2049) - 1024;
                        d[i]  = mode == 2   ? uint16_t(rng())
                                : mode == 3 ? (rng() & 1 ? 0x0000u : 0x8000u)
                                            : pack(float(v) / 256);
                        if (mode == 5 && i >= r - 16) d[i] = pack(8.0f);
                        if (mode == 1 && i % 1024 == 3) d[i] = pack(9.0f);
                    }
                    auto ord = oracle(d, r, 16);
                    ref.insert(ref.end(), ord.begin(), ord.end());
                }
                up(src + shift, data);

                Graph g[2];
                int loops = 5;
                for (int j = 0; j < 2; j++) {
                    g[j].init(
                        [&] {
                            switch (j) {
                            case 1:
                                if (r >= 65536 && vtshort::top16_ranges(t) > 1) {
                                    vtshort::Tensor dest{ids, {16, t}}, val{scores, {16, t}};
                                    vtshort::logits_top16_ranges_launch({src + shift, {pitch, t}},
                                                                        r, dest, val, lists, s);
                                    return;
                                }
                                break;
                            }
                            vstock::Tensor dest{ids, {16, t}}, val{scores, {16, t}};
                            vstock::logits_top16_launch({src + shift, {pitch, t}}, r, dest, val, s);
                        },
                        loops);
                    CK(cudaMemsetAsync(lists, 0x9d, (t * 32 * 16 + 8) * sizeof(std::uint64_t), s));
                    CK(cudaMemsetAsync(ids, 0xff, t * 64, s));
                    g[j].run();
                    auto order = get(ids, t * 16);
                    CHECK(ref == order);
                    CHECK(get(src + shift, data.size()) == data);
                    for (auto v : get(lists + (r >= 65536 && vtshort::top16_ranges(t) > 1 && j
                                                   ? t * vtshort::top16_ranges(t) * 16
                                                   : 0),
                                      8))
                        CHECK(v == 0x9d9d9d9d9d9d9d9dull);
                    auto v = get(scores, t * 16);
                    for (int i = 0; i < t * 16; i++) {
                        float u = unpack(data[(i / 16) * pitch + ref[i]]);
                        CHECK(!memcmp(&u, &v[i], 4));
                    }
                }
                if (r >= 32769) {
                    timing("tshort", g[0], g[1], loops, t * 16, [] {});
                }
            }
    release(src, ids, scores, lists);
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
    cudaDeviceProp dev{};
    CK(cudaGetDeviceProperties(&dev, 0));
    fprintf(stderr, "device=%s sm=%d%d sms=%d seed=%u trials=%d group=%s\n", dev.name, dev.major,
            dev.minor, dev.multiProcessorCount, seed, trials, group.c_str());
    test_stripe();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
