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

void testhidden(bool just) {
    constexpr int maxd = 8192, nb = 64, nt = 32;
    auto *src = alloc<uint16_t>(maxd * nb * nt + 64), *y = alloc<uint16_t>(maxd * nb + 64),
         *store = alloc<uint16_t>(maxd * (nb + 5) + 64);
    auto *ix = alloc<int>(nb), *dest = alloc<int>(nb);
    for (int d : {2048, 2560, 2816, 3072, 4096, 4608, 5120, 6144, 8192, 4097}) {
        vector<uint16_t> data(size_t(d) * nb * nt + 64);
        std::mt19937 host(seed + d);
        for (auto& z : data) z = uint16_t(host());
        up(src, data);
        for (int cols : {2, 4, 8, 16, 32})
            for (int b : {1, 2, 4, 8, 16, 32, 64})
                for (int mode = 0; mode < (just ? 3 : 4); mode++) {
                    if ((mode >= 2 || d == 4097) && (cols != 8 || (b != 4 && b != 16))) continue;
                    int off = mode == 2 ? 17 : 16;
                    cell(d, cols, b, mode, off);
                    int n = d * b, cap = b + 5;
                    vector<int> chosen(b), slots(b);
                    vector<uint16_t> expect(n + 64, 0xdddd), state(cap * d + 64, 0xabab);
                    for (int r = 0; r < b; r++) {
                        int p     = mode == 1   ? cols - 1
                                    : mode == 3 ? (r % 2 ? cols : -1)
                                                : int(host() % cols);
                        chosen[r] = p;
                        slots[r]  = (b + 2 - r + cap) % cap;
                        if (p >= 0 && p < cols)
                            std::copy_n(data.data() + off + (r * cols + p) * d, d,
                                        expect.data() + off + r * d);
                        if (just)
                            std::copy_n(expect.data() + off + r * d, d,
                                        state.data() + off + slots[r] * d);
                    }
                    up(ix, chosen);
                    up(dest, slots);
                    Tensor h{src + off, {d, cols, b}}, i{ix, {b}}, v{dest, {b}}, o{y + off, {d, b}},
                        w{store + off, {d, cap}};
                    int loops = b <= 8 ? 32 : 12;
                    Graph g[3];
                    for (int j = 0; j < 3; j++) {
                        g[j].init(
                            [&] {
                                switch (j) {
                                case 0:
                                    vstock::speculative_select_accepted_hidden_launch(h, i, o, s);
                                    break;
                                case 1:
                                    detail::speculative_select_scatter_hidden_launch(h, i, v, o, w,
                                                                                     s);
                                    break;
                                case 2:
                                    vhid8::speculative_select_accepted_hidden_launch(h, i, o, s);
                                    detail::scatter_launch(o, v, w, s);
                                    break;
                                }
                                if (just && j == 0) detail::scatter_launch(o, v, w, s);
                            },
                            loops);
                        CK(cudaMemsetAsync(y, 0xdd, (n + 64) * 2, s));
                        CK(cudaMemsetAsync(store, 0xab, (cap * d + 64) * 2, s));
                        g[j].run();
                        CHECK(get(y, n + 64) == expect);
                        CHECK(get(store, cap * d + 64) == state);
                        CHECK(get(ix, b) == chosen);
                        CHECK(get(dest, b) == slots);
                    }
                    timing("hidfuse", g[0], g[1], loops, d * b * (1 + int(just)), [] {});
                    timing("hidcomp", g[2], g[1], loops, d * b * 2, [] {});
                }
        CHECK(get(src, data.size()) == data);
    }
    release(src, y, store, ix, dest);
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
    testhidden(true);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
