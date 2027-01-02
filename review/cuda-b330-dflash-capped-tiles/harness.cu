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
using namespace ninferno::ops::detail;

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

void test_draft() {
    fprintf(stderr, "draft audit\n");
    constexpr int R = 262144, T = 64;
    auto fresh = alloc<uint16_t>(R * T);
    auto src   = alloc<uint16_t>(R * T);
    auto cfg   = alloc<SamplingConfig>(T);
    auto next = alloc<int>(T), tokens = alloc<int>(T * 8), arr = alloc<int>(T), ids = alloc<int>(R),
         pos   = alloc<int>(T);
    auto probs = alloc<float>(T * 8), bias = alloc<float>(R);
    auto ws = alloc<unsigned>(T * 256 * 12);
    vector<int> map(R), position(T);
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), rng);
    vector<float> bias0(R);
    for (auto& v : position) v = rng() % 2048;
    for (auto& v : bias0) v = (int(rng() % 7) - 3) * .125f;
    up(ids, map);
    up(pos, position);
    up(bias, bias0);
    for (int r : {131072, 151936, 202048, 248077, 248320, 262144})
        for (int t : {1, 7, 8, 9, 12, 15, 16, 21, 24, 32, 48, 56})
            for (int m : {0, 1, 2})
                for (int mode = 0; mode < 4; mode++) {
                    if ((t > 32 && r != 248077 && r != 262144) || (mode == 0 && t > 16) ||
                        (mode == 3 && (m == 0 || t > 12)) || mode == 1)
                        continue;
                    const float cap   = m == 0   ? 0.f
                                        : m == 1 ? 30.f
                                                 : 20.f,
                                scale = m == 2 ? .19611614f : 1.f;
                    cell(r, m, t, mode, 8);
                    vector<uint16_t> d(r * t);
                    vector<SamplingConfig> c(t);
                    for (auto& v : d) v = pack((int(rng() % 8192) - 4096) / 1024.f);
                    for (int col = 0; col < t; col++) {
                        d[r * col]     = 0xffa0;
                        d[r * col + 1] = 0xff80;
                        for (int u = 3; u < 20; u++) d[r * col + u] = pack(5.f);
                    }
                    auto raw = d;
                    up(src, d);
                    up(fresh, d);
                    if (cap > 0) {
                        vsoft::Tensor y{fresh, r * t};
                        vsoft::logit_softcap_launch(y, cap, scale, s);
                        d = get(fresh, r * t);
                    }
                    for (int col = 0; col < t; ++col)
                        for (int u : {1, 12, 119}) {
                            double input  = u == 1 ? -INFINITY : double(unpack(raw[col * r + u]));
                            double actual = unpack(d[col * r + u]);
                            if (cap > 0)
                                CHECK(std::abs(actual - cap * std::tanh(input * scale / cap)) <=
                                      .004 * cap);
                        }
                    for (auto& v : c) {
                        v.temperature = mode ? .75f : 0.f;
                        v.seed        = rng();
                        if (mode >= 2) v.logit_bias = bias;
                    }
                    bool remap = mode == 3;
                    vector<vector<int>> reference;
                    vector<double> denominator(t, 0.0);
                    for (int j = 0; j < t; j++) {
                        if (mode == 0)
                            for (int v = 0; v < r; v++)
                                if (!std::isnan(unpack(d[j * r + v])))
                                    denominator[j] += std::exp(double(unpack(d[j * r + v])));
                        auto order = oracle(d.data() + j * r, r, 8);
                        if (remap)
                            for (auto& v : order) v = map[v];
                        reference.push_back(order);
                    }
                    up(cfg, c);
                    CK(cudaStreamSynchronize(s));
                    bool active = cap > 0 && (r / 4096) * t >= 512;
                    Graph g[2];
                    int loops = 1, tiles = (r + 4095) / 4096;
                    vector<int> n0, t0;
                    vector<float> p0;
                    for (int j = 0; j < 2; j++) {
                        g[j].init(
                            [&] {
                                const dim3 grid(tiles, t);
                                if ((!j || !active) && cap > 0) {
                                    vsoft::Tensor y{fresh, r * t};
                                    vsoft::logit_softcap_launch(y, cap, scale, s);
                                }
#define DRAFT(V, X, C)                                                                             \
    V::draft_choices_kernel<<<grid, 256, 0, s>>>((BF*)X, r, r, tiles, remap ? ids : nullptr, next, \
                                                 tokens, probs, arr, (V::TileRecord*)ws,           \
                                                 mode ? cfg : nullptr, pos, 1, 1.0f, C)
                                if (!j)
                                    DRAFT(vstock, fresh, 1);
                                else if (active) {
                                    vdcwide::CappedColumns cols{1, cap, scale / cap};
                                    DRAFT(vdcwide, src, cols);
                                } else
                                    DRAFT(vdcwide, fresh, 1);
#undef DRAFT
                            },
                            loops);
                        CK(cudaMemsetAsync(arr, 0, 4 * t, s));
                        CK(cudaMemsetAsync(next, 0xff, 4 * t, s));
                        CK(cudaMemsetAsync(probs, 0xff, 32 * t, s));
                        CK(cudaMemcpyAsync(fresh, src, r * t * 2, cudaMemcpyDeviceToDevice, s));
                        g[j].run();
                        CHECK(get(arr, t) == vector<int>(t));
                        auto n = get(next, t), m = get(tokens, t * 8);
                        auto p = get(probs, t * 8);
                        if (!j) {
                            n0 = n;
                            t0 = m;
                            p0 = p;
                        }
                        CHECK(n0 == n && t0 == m && bytes(p0, p));
                        for (int col = 0; col < t; col++) {
                            CHECK(m[8 * col] == n[col]);
                            vector<int> q(m.begin() + 8 * col, m.begin() + 8 * (col + 1)),
                                ref = reference[col];
                            if (mode) {
                                std::sort(q.begin(), q.end());
                                std::sort(ref.begin(), ref.end());
                            }
                            CHECK(q == ref);
                            float sum = 0;
                            for (int a = 0; a < 8; a++) {
                                float u = p[col * 8 + a];
                                CHECK(u >= 0 && u <= 1);
                                sum += u;
                            }
                            CHECK(sum <= 1.0001f);
                            if (!mode)
                                for (int a = 0; a < 8; a++) {
                                    double truth = std::exp(double(unpack(d[col * r + ref[a]]))) /
                                                   denominator[col];
                                    CHECK(std::abs(p[8 * col + a] - truth) <= 2e-6 * truth + 1e-10);
                                }
                        }
                    }
                    CHECK(get(src, t * r) == raw);
                    if (r >= 8) {
                        timing("dcwide", g[0], g[1], loops, t * 8, [&] {
                            CK(cudaMemcpyAsync(fresh, src, r * t * 2, cudaMemcpyDeviceToDevice, s));
                        });
                    }
                }
    release(fresh, src, cfg, next, tokens, arr, ids, pos, probs, bias, ws);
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
    test_draft();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
