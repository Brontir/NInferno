#include <set>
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

void packs(int sms) {
    vstock::facts.capacity   = sms;
    vmtpower::facts.capacity = sms;

    for (int d : {1024, 1026, 1536, 2048, 2560, 2816, 3072, 3074, 3584, 4096, 4608, 5120, 5376,
                  6144, 7168, 8190, 8192}) {
        const int nt = d * 1024;
        auto *src = alloc<uint16_t>(nt * 2 + 2 * d + 64), *y = alloc<uint16_t>(nt * 2 + 64);
        for (int mode = 0; mode < 2; ++mode) {
            int off = mode ? 18 : 16;
            std::mt19937 values(seed + d + mode * 11000);
            vector<uint16_t> xx(nt * 2 + 2 * d + 64, 0);
            for (int i = 0; i < nt * 2 + 2 * d; i++) {
                float scale = i >= nt * 2 ? .002f : (mode ? 0.25f : .001f);
                xx[off + i] = pack(scale * (int(values() % 1025) - 512));
            }
            if (!mode) std::fill(xx.begin() + off, xx.begin() + off + d, 0);
            up(src, xx);
            auto *x = src + off, *h = x + nt, *a = h + nt, *b = a + d;
            float eps = mode ? 1e-5f : 1e-6f;
            std::set<int> counts{1,   2,   4,   8,    16,          32,      64,
                                 128, 256, 512, 1024, sms / 2 - 1, sms / 2, sms / 2 + 1};
            for (int n : counts) {
                if (n < 1 || n > 1024) continue;
                cell(d, sms, n, mode, off);
                int loops = n <= 64 ? 32 : 8;
                Graph g[2];
                vector<uint16_t> gold;
                size_t checked = 0;
                for (int j = 0; j < 2; j++) {
                    g[j].init(
                        [&] {
                            switch (j) {
                            case 0: {
                                {
                                    vstock::Tensor dst{y + off, {d * 2, n}};
                                    vstock::mtp_norm_pack_launch({x, {d, n}}, {h, {d, n}},
                                                                 {a, {d, 1}}, {b, {d, 1}}, eps, dst,
                                                                 s);
                                    break;
                                }
                            }
                            case 1: {
                                {
                                    vmtpower::Tensor dst{y + off, {d * 2, n}};
                                    vmtpower::mtp_norm_pack_launch({x, {d, n}}, {h, {d, n}},
                                                                   {a, {d, 1}}, {b, {d, 1}}, eps,
                                                                   dst, s);
                                    break;
                                }
                            }
                            }
                        },
                        loops);
                    CK(cudaMemsetAsync(y, 0x55, (2 * n * d + off + 16) * 2, s));
                    g[j].run();
                    auto out = get(y, 2 * n * d + off + 16);
                    if (j == 0) {
                        for (size_t i = 0; i < out.size(); i++)
                            if (i < off || i >= off + 2 * n * d) CHECK(out[i] == 0x5555);
                        gold = out;
                        for (int r = 0; r < n; r++) {
                            for (int p = 0; p < 2; p++) {
                                const auto *v = xx.data() + off + nt * p + r * d,
                                           *w = xx.data() + off + 2 * nt + d * p;
                                double sum    = 0;
                                for (int k = 0; k < d; ++k) {
                                    double z = unpack(v[k]);
                                    sum += z * z;
                                }
                                double den = sqrt(sum / d + double(eps));
                                for (int k = 0; k < d; ++k) {
                                    double z = unpack(v[k]) * (1. + unpack(w[k])) / den;
                                    CHECK(std::abs(unpack(out[off + (r * 2 + p) * d + k]) - z) <=
                                          0.004 * std::abs(z) + 1e-20);
                                    ++checked;
                                }
                            }
                        }
                    } else
                        CHECK(out == gold);
                }
                timing("mtpower", g[0], g[1], loops, gold.size() + checked, [] {});
            }
        }
        release(src, y);
    }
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
    packs(dev.multiProcessorCount);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
