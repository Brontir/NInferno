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

void test_path() {
    constexpr int N = 131072, T = 120, K = 256;
    vector<uint8_t> codes(N * K * 2);
    for (auto& c : codes) c = rng();
    vector<uint16_t> scales(N * 8 * 2);
    for (auto& v : scales) v = (rng() & 1) ? 0x2000 : 0xa000;
    auto d = alloc<uint8_t>(codes.size()), sd = alloc<uint8_t>(scales.size() * 2);
    up(d, codes);
    CK(cudaMemcpyAsync(sd, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice, s));
    auto i = alloc<int>(T * 16), p = alloc<int>(8), a = alloc<int>(8), dr = alloc<int>(T + 2);
    auto h = alloc<uint16_t>(T * K);
    auto u = alloc<float>(T * 16), q = alloc<float>(T * 16 + 2), g = alloc<float>(N);
    vector<float> bias(N);
    for (auto& z : bias) z = float(int(rng() % 13) - 6) / 32.f;
    up(g, bias);
    vector<uint16_t> dense(2 * N * K);
    for (size_t j = 0; j < dense.size(); ++j) dense[j] = pack(float(int(codes[j]) - 128) / 128.f);
    auto book = alloc<uint16_t>(dense.size());
    up(book, dense);
    auto edges = alloc<float>(T * 256 + 2);
    auto f     = alloc<SamplingConfig>(8);
    for (int kind : {0, 1, 2})
        for (int steps : {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})
            for (int batch : {1, 2, 3, 4, 5, 6, 7, 8})
                for (int mode : {0, 1, 2, 3, 4, 5, 6}) {
                    cell(steps, kind, batch, mode);
                    const int count = steps * batch;
                    vector<int> ids(count * 16), pos(batch), anchors(batch);
                    vector<uint16_t> hidden(count * K);
                    vector<float> unary(count * 16);
                    vector<SamplingConfig> cfg(batch);
                    for (auto& v : hidden)
                        v = pack(mode == 1 ? 0.f : float(int(rng() % 31) - 15) / 128.f);
                    for (auto& v : unary) v = mode == 1 ? 0.f : float(int(rng() % 41) - 20) / 32.f;
                    for (auto& v : ids) v = rng() % N;
                    for (auto& v : pos) v = rng() % 8192;
                    for (auto& v : anchors) v = rng() % N;
                    for (auto& v : cfg) {
                        v.seed        = rng();
                        v.temperature = mode >= 3 ? .78f : 0.f;
                        if (mode == 2 || mode == 5) v.logit_bias = g;
                    }
                    up(i, ids);
                    up(p, pos);
                    up(a, anchors);
                    up(h, hidden);
                    up(u, unary);
                    up(f, cfg);
                    const bool noisy = mode == 4 || mode == 5;
                    float cap        = mode == 2 || mode == 6 ? 3.5f : 0.f;
                    Graph graph[2];
                    int loops = 5;
                    vector<float> q0;
                    vector<int> d0;
                    auto go = [&](auto z, auto run) {
                        z.ids                             = i;
                        z.positions                       = p;
                        z.anchors                         = a;
                        z.hidden                          = (BF*)h;
                        z.unary                           = u;
                        z.steps                           = steps;
                        z.q                               = q + 1;
                        z.drafts                          = dr + 1;
                        z.configs                         = mode ? f : nullptr;
                        z.noised                          = noisy;
                        z.noise_weight                    = .5f;
                        z.softcap                         = cap;
                        z.predecessor_args.codes          = d;
                        z.successor_args.codes            = d + N * K;
                        z.predecessor_args.scales         = sd;
                        z.successor_args.scales           = sd + N * 8 * 2;
                        z.predecessor_args.groups_per_row = z.successor_args.groups_per_row = 8;
                        z.predecessor = (BF*)book;
                        z.successor   = (BF*)(book + N * K);
                        run(z, kind, batch, s, edges + 1);
                    };
                    auto decode = [&](int side, int row, int x) {
                        if (kind == 2) return double(unpack(dense[side * N * K + row * K + x]));
                        int group = row * 8 + x / 32;
                        int value;
                        if (kind == 0)
                            value = int(int8_t(codes[side * N * K + group * 32 + x % 32]));
                        else
                            value = int((codes[side * N * K + group * 16 + x % 16] >>
                                         (x % 32 >= 16 ? 4 : 0)) &
                                        15) -
                                    8;
                        return value * ((scales[side * N * 8 + group] & 0x8000) ? -1. : 1.) / 128.;
                    };
                    for (int arm = 0; arm < 2; ++arm) {
                        graph[arm].init(
                            [&] {
                                if (!arm)
                                    go(vstock::DeviceArgs{}, vstock::test);
                                else if (arm == 1)
                                    go(vpltfix::DeviceArgs{}, vpltfix::test);
                            },
                            loops);
                        CK(cudaMemsetAsync(q, 0xfa, (16 * count + 2) * 4, s));
                        CK(cudaMemsetAsync(dr, 0xfa, (count + 2) * 4, s));
                        CK(cudaMemsetAsync(edges, 0xfa, (count * 256 + 2) * 4, s));
                        graph[arm].run();
                        for (auto at : {edges, edges + 1 + count * 256})
                            CHECK(get((unsigned*)at, 1)[0] == 0xfafafafau);
                        auto pr  = get(q + 1, count * 16);
                        auto got = get(dr + 1, count);
                        for (auto z : {(unsigned*)q, (unsigned*)(q + 1 + count * 16), (unsigned*)dr,
                                       (unsigned*)(dr + 1 + count)})
                            CHECK(get(z, 1)[0] == 0xfafafafau);
                        if (!arm) {
                            q0 = pr;
                            d0 = got;
                        }
                        CHECK(bytes(q0, pr) && d0 == got);
                        for (int row = 0; row < batch; ++row) {
                            int prev = anchors[row];
                            for (int k = 0; k < steps; ++k) {
                                int col = row * steps + k;
                                auto at = ids.data() + col * 16;
                                CHECK(std::find(at, at + 16, got[col]) != at + 16);
                                double total = 0, scores[16] = {};
                                for (int j = 0; j < 16; ++j) {
                                    CHECK(pr[16 * col + j] >= 0 && pr[16 * col + j] <= 1);
                                    total += pr[16 * col + j];
                                    if (!noisy) {
                                        double val = unary[16 * col + j];
                                        for (int x = 0; x < K; ++x)
                                            val += decode(0, prev, x) * decode(1, at[j], x) *
                                                   unpack(hidden[col * K + x]);
                                        if (cap) val = cap * std::tanh(val / cap);
                                        if (mode == 2) val += bias[at[j]];
                                        scores[j] =
                                            val /
                                            (cfg[row].temperature > 0 ? cfg[row].temperature : 1.f);
                                    }
                                }
                                CHECK(std::abs(total - 1.) < 2e-6);
                                if (!noisy) {
                                    int win = std::max_element(scores, scores + 16) - scores;
                                    if (mode < 2) CHECK(got[col] == at[win]);
                                    double den = 0;
                                    for (auto val : scores) den += std::exp(val - scores[win]);
                                    for (int j = 0; j < 16; ++j)
                                        CHECK(std::abs(pr[col * 16 + j] -
                                                       std::exp(scores[j] - scores[win]) / den) <
                                              1e-5);
                                }
                                prev = got[col];
                            }
                        }
                    }
                    timing("pltfix", graph[0], graph[1], loops, count * 17, [] {});
                }
    release(book, edges, d, sd, i, p, a, dr, h, u, q, g, f);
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
    test_path();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
