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

void test_walk() {
    fprintf(stderr, "lattice walk audit\n");
    constexpr int T = 16 * 8;
    auto ids = alloc<int>(T * 16), drafts = alloc<int>(T);
    auto q = alloc<float>(T * 16), edges = alloc<float>(T * 256);
    for (int steps = 1; steps <= 15; steps++)
        for (int b : {1, 2, 4, 8}) {
            int t = steps * b;
            cell(16, 256, steps, b);
            vector<int> d(t * 16);
            vector<float> e(t * 256, NAN), p(t * 16);
            vector<int> a(t);
            for (auto& v : d) v = rng() % 248320u;
            for (int row = 0; row < b; row++) {
                int prev = 0;
                for (int i = 0; i < steps; i++) {
                    int col      = row * steps + i;
                    auto* choice = e.data() + row * steps * 256 + (i + 1) * 16;
                    for (int j = 0; j < (i == 0 ? 1 : 16); j++) {
                        choice[j] = float(rng() % 16);
                        for (int k = 0; k < 16; k++)
                            e[col * 256 + j * 16 + k] = float(rng() % 4096) / 4096;
                    }
                    for (int k = 0; k < 16; k++) p[col * 16 + k] = e[col * 256 + prev * 16 + k];
                    prev   = int(choice[prev]);
                    a[col] = d[col * 16 + prev];
                }
            }
            up(ids, d);
            up(edges, e);
            CK(cudaDeviceSynchronize());
            Graph g[2];
            int loops = 25;
            for (int j = 0; j < 2; j++) {
                g[j].init(
                    [&] {
                        if (j) {
                            vwalk1::DeviceArgs z{};
                            z.ids    = ids;
                            z.drafts = drafts;
                            z.q      = q;
                            z.steps  = steps;
                            vwalk1::selector_lattice_walk_kernel<<<b, 32, 0, s>>>(z, edges);
                        } else {
                            vwalk0::DeviceArgs z{};
                            z.ids    = ids;
                            z.drafts = drafts;
                            z.q      = q;
                            z.steps  = steps;
                            vwalk0::selector_lattice_walk_kernel<<<b, 32, 0, s>>>(z, edges);
                        }
                    },
                    loops);
                CK(cudaMemsetAsync(drafts, 0xff, t * 4, s));
                CK(cudaMemsetAsync(q, 0xff, t * 64, s));
                g[j].run();
                CHECK(get(drafts, t) == a);
                CHECK(get(q, t * 16) == p);
            }
            rng.discard(trials);
            timing("staged", g[0], g[1], loops, t * 17, [] {});
            rng.discard(trials);
        }
    release(ids, drafts, q, edges);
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
    test_walk();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
