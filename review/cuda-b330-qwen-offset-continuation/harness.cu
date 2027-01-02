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

#include <cmath>

void run() {
    for (int d : {512, 768, 1024, 1536, 2048, 2304, 2560, 2816, 3072, 3584, 4096, 4608, 5120, 5376,
                  6144, 7168, 8192, 4095})
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8})
            for (int m : {0, 1})
                for (int off : {0, 1}) {
                    if (off && (d != 2048 && d != 5376)) continue;
                    cell(d, 0, n, m, off);
                    int begin = 16 + off, slots = n * 2 + 1;
                    vector<int> idx(n);
                    for (int j = 0; j < n; ++j) idx[j] = m ? 2 * n - j * 2 : j;
                    int size = d * n;
                    vector<uint16_t> src(size + 64), frame(size + 64, 0xa5ad),
                        dst(d * slots + 64, 0xc0ad);
                    vector<uint16_t> gain(d);
                    for (auto& v : src) v = pack(float(int(rng() % 8192) - 4096) / 512.f);
                    for (auto& v : gain) v = pack(float(int(rng() % 8192) - 4096) / 4096.f);
                    auto w = alloc<uint16_t>(d);
                    up(w, gain);
                    const float eps = m ? 1e-5f : 1e-6f;


                    auto x = alloc<uint16_t>(src.size()), f = alloc<uint16_t>(frame.size()),
                         y   = alloc<uint16_t>(dst.size());
                    auto ids = alloc<int>(n);
                    up(ids, idx);
                    up(x, src);
                    Graph g[2];
                    const int reps = 24;
                    for (int j = 0; j < 2; j++) {
                        g[j].init(
                            [&] {
                                ninferno::Tensor X{}, W{}, F{}, I{}, D{};
                                X.data  = x + begin;
                                X.ne[0] = d;
                                X.ne[1] = n;
                                W.data  = w;
                                W.ne[0] = d;
                                F       = X;
                                F.data  = f + begin;
                                I.data  = ids;
                                D.data  = y + begin;
                                if (j && d % 2 == 0 && !off)
                                    vrstore::rmsnorm_offset_store_launch(X, W, eps, F, I, D, s);
                                else {
                                    vstock::launch_rmsnorm<RmsEpilogue::Offset>(
                                        X, W, nullptr, F, d, n, eps, d % 2 == 0 && !off,
                                        ninferno::facts.sms, 0, 0, s);
                                    vsc::Tensor yy{y + begin, {d, slots}};
                                    vsc::scatter_launch({f + begin, {d, n}}, {ids, {n, 1}}, yy, s);
                                }
                            },
                            reps);
                        up(f, vector<uint16_t>(frame.size(), 0xa5ad));
                        up(y, vector<uint16_t>(dst.size(), 0xc0ad));
                        g[j].run();
                        if (!j) {
                            auto got = get(f, frame.size());
                            for (int col = 0; col < n; ++col) {
                                double sum = 0;
                                for (int k = 0; k < d; k++) {
                                    double u = unpack(src[begin + col * d + k]);
                                    sum += u * u;
                                }
                                double inv = 1 / std::sqrt(sum / d + eps);
                                for (int k = 0; k < d; k++) {
                                    double want = unpack(src[begin + col * d + k]) * inv *
                                                  (1. + unpack(gain[k]));
                                    auto actual = got[begin + col * d + k];
                                    CHECK(std::abs(unpack(actual) - want) <=
                                          .0045 * (.1 + std::abs(want)));
                                    dst[begin + idx[col] * d + k] = frame[begin + col * d + k] =
                                        actual;
                                }
                            }
                        }
                        CHECK(get(f, frame.size()) == frame);
                        CHECK(get(y, dst.size()) == dst);
                        CHECK(get(ids, n) == idx);
                        CHECK(get(x, src.size()) == src);
                    }
                    timing("rstore", g[0], g[1], reps, frame.size() + dst.size(), [] {});
                    release(x, f, y, ids, w);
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
    ninferno::facts.sms          = dev.multiProcessorCount;
    ninferno::facts.features.pdl = dev.major >= 9;
    run();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
