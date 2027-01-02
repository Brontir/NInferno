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

static void evaluate(int count, int pitch, int columns, int mode, int shift, bool bench) {
    cell(count, pitch, columns, mode, shift);
    vector<uint16_t> logits(pitch * columns + shift, 0x7f80);
    vector<int> truth(columns, 0), initial(columns);
    std::mt19937 host(seed + pitch);
    for (int i = 0; i < columns; i++) {
        uint16_t* p = logits.data() + shift + i * pitch;
        float best  = -INFINITY;
        for (int j = 0; j < count; j++) {
            uint16_t u = pack(float(int(host() % 200001) - 100000) / 65536.f);
            if (mode == 1 && (j == 511 || j == 512 || j == 1023 || j == 2048 || j == count - 1))
                u = pack(42.f);
            if (mode == 3) u = host() & 65535;
            if (mode == 4) u = (j & 1) ? 0x7fff : 0xff80;
            if (mode == 5) u = j % 4 == 0 ? 0x8000 : 0;
            p[j]    = u;
            float f = unpack(u);
            if (f > best) {
                best     = f;
                truth[i] = j;
            }
        }
        initial[i] = mode == 2    ? truth[i]
                     : i % 4 == 0 ? -1
                     : i % 4 == 1 ? count + 1
                     : i % 4 == 2 ? count - 1
                                  : 0;
    }
    auto ptr           = alloc<uint16_t>(logits.size());
    auto x             = reinterpret_cast<BF*>(ptr + shift);
    constexpr int reps = 16;
    auto ys = alloc<int>(columns * reps), prev = alloc<int>(columns * reps);
    for (int j = 1; j < reps; ++j)
        for (int k = 0; k < columns; k++) initial.push_back(initial[k]);
    up(ptr, logits);
    up(prev, initial);
    auto reset = [&] {
        CK(cudaMemcpyAsync(ys, prev, reps * columns * sizeof(int), cudaMemcpyDeviceToDevice, s));
    };
    vector<int> mapping(count);
    for (int j = 0; j < count; ++j) mapping[j] = (count - 1 - j + int(seed % 17)) % count + 101;
    for (auto& v : truth) v = mapping[v];
    auto ids = alloc<int>(count);
    up(ids, mapping);
    Graph g[2];
    for (int j = 0; j < 2; j++) {
        g[j].init([&] {
            for (int lane = 0; lane < reps; lane++) {
                auto y     = ys + lane * columns;
                bool fused = false;
                switch (j) {
                case 1: {
                    vonemap::Tensor dst{y, {columns, 1}};
                    fused =
                        vonemap::argmax_mapped_launch({x, {pitch, columns}}, dst, count, ids, s);
                    break;
                }
                }
                if (!fused) {
                    vstock::Tensor dst{y, {columns, 1}};
                    vstock::argmax_launch({x, {pitch, columns}}, dst, count, s);
                    proposal_remap_token_ids_kernel<<<(columns + 255) / 256, 256, 0, s>>>(
                        y, columns, ids, count);
                }
            }
        });
        reset();
        g[j].run();
        auto results = get(ys, columns * reps);
        for (int k = 0; k < columns * reps; k++) CHECK(results[k] == truth[k % columns]);
    }
    CHECK(get(ptr, logits.size()) == logits);
    CHECK(get(ids, count) == mapping);
    if (bench) { timing("onemap", g[0], g[1], reps, columns * reps, reset); }
    release(ids);
    release(ptr, ys, prev);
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
    for (int n :
         {1, 257, 512, 513, 2047, 2048, 2049, 8192, 16381, 16384, 32768, 65537, 131071, 131073})
        for (int m : {3, 4, 5}) evaluate(n, (n + 7) / 8 * 8, 32, m, 0, false);
    for (int m : {3, 4, 5})
        for (int j : {1, 2, 4, 8}) evaluate(131075, 131083, 4, m, j, false);
    for (int n : {256,  512,  520,  1016, 1024,  1032,  2048,  3072,  4088,  4096,  4104,
                  6144, 8184, 8192, 8200, 12288, 16384, 24576, 32768, 65536, 131072})
        for (int c : {1, 2, 4, 8, 16, 32})
            for (int m : {0, 1, 2}) evaluate(n, n, c, m, 0, true);
    for (int n : {4096, 8191, 16384})
        for (int c : {1, 4, 16})
            for (int m : {0, 1, 2})
                for (int off : {0, 1, 2, 4})
                    if (off || n % 8) evaluate(n, n + off, c, m, off, true);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
