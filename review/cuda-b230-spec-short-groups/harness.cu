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
using Key = unsigned long long;

Key refkey(float x, int id) {
    unsigned u;
    std::memcpy(&u, &x, 4);
    return (Key(u >> 31 ? ~u : u ^ 0x80000000u) << 32) | unsigned(~id);
}

void groups() {
    const int B = 4, K = 15, C = B * (K + 1);
    auto drafts = alloc<int>(C), extent = alloc<int>(B), state = alloc<int>(C + 4 * B);
    auto cfg     = alloc<SamplingConfig>(B);
    auto bias    = alloc<float>(524288);
    auto scratch = alloc<Key>(C * 1056 * 64 + B * 4096);
    CK(cudaMemsetAsync(bias, 0, 524288 * 4, s));
    for (int rows : {131072, 151936, 248320, 262144, 524288})
        for (int k : {1, 7, 15})
            for (int b : {1, 4}) {
                if (rows == 524288 && (b != 1 || k != 7)) continue;
                const int parts = (rows + 511) / 512, group_count = (parts + 31) / 32;
                const int cols = k + 1, num = b * cols;
                size_t partial = cols * (parts + group_count) * 64;
                size_t stride  = partial + 4096;
                SamplingWorkspace ws{};
                ws.partial_keys               = scratch;
                ws.partial_stride             = parts + group_count;
                auto* base                    = (int*)(scratch + partial);
                ws.dist_idx                   = base;
                ws.dist_prob                  = (float*)base + 1024;
                ws.dist_support               = base + 2048;
                ws.group_done                 = base + 2080;
                ws.speculative_finalize_count = base + 2112;
                for (int mode = 0; mode < 4; mode++) {
                    if (mode == 2 && (b != 1 || k != 7)) continue;
                    vector<Key> storage(stride * b, 0xa5a5a5a5a5a5a5a5ull), expected;
                    vector<int> d(b * k, rows - 1), ex(b, k);
                    vector<SamplingConfig> cf(b);
                    vector<vector<Key>> tops(num);
                    for (int a = 0; a < b; a++) {
                        auto* x   = storage.data() + stride * a;
                        int* tail = (int*)(x + partial);
                        for (int col = 0; col < cols; col++) {
                            tail[2080 + col] = 0;
                            tail[2112]       = 0;
                            int origin       = int((unsigned(a * 13 + col * 7) + seed) % parts);
                            vector<Key> top;
                            for (int g = 0; g < group_count; g++) {
                                vector<Key> local;
                                for (int p = g * 32; p < std::min(parts, (g + 1) * 32); p++)
                                    for (int j = 0; j < 64; j++) {
                                        float score =
                                            (origin == p ? 8.f : float(integer_at(p, seed)) / 8.f) -
                                            .125f * j;
                                        if (mode == 1)
                                            score = -1.f - float((p + seed + col) % 13) / 16.f -
                                                    .125f * j;
                                        if (mode == 2) score = 0.f;
                                        if (mode == 3) score += float(integer_at(p, seed)) / 1777.f;
                                        Key key = refkey(score, 512 * p + j);
                                        x[(col * (parts + group_count) + p) * 64 + j] = key;
                                        local.push_back(key);
                                    }
                                std::partial_sort(local.begin(), local.begin() + 64, local.end(),
                                                  std::greater<Key>());
                                for (int j = 0; j < 64; j++) {
                                    expected.push_back(local[j]);
                                    top.push_back(local[j]);
                                }
                            }
                            std::partial_sort(top.begin(), top.begin() + 64, top.end(),
                                              std::greater<Key>());
                            tops[a * cols + col].assign(top.begin(), top.begin() + 64);
                        }
                    }
                    for (int cap : {1, 2, 5, 8, 9, 20, 32, 33, 64}) {
                        if ((cap == 33 || cap == 2 || cap == 9) && k != 7) continue;
                        cell(rows, b, k, mode, cap);
                        for (int a = 0; a < b; a++) {
                            auto& c       = cf[a];
                            c.top_k       = cap;
                            c.temperature = .8f;
                            c.seed        = seed + a;
                            if (mode == 3) c.logit_bias = bias;
                        }
                        up(cfg, cf);
                        up(extent, ex);
                        up(drafts, d);
                        CK(cudaStreamSynchronize(s));
                        Graph g[2];
                        vector<int> before;
                        bool busy  = group_count * num >= 256;
                        auto reset = [&] { CK(cudaMemsetAsync(state, 0, (num + 4 * b) * 4, s)); };
                        size_t checked = 0;
                        for (int j = 0; j < 2; j++) {
                            auto launch = [&] {

#define FIN(N)                                                                                     \
    do {                                                                                           \
        auto fn   = busy ? N::speculative_sampling_group_finalize_kernel<false, true>              \
                         : N::speculative_sampling_group_finalize_kernel<false, false>;            \
        auto grid = busy ? dim3(group_count, b, cols) : dim3(group_count, cols, b);                \
        fn<<<grid, busy ? 512 : 1024, 0, s>>>(state, drafts, nullptr, nullptr, extent,             \
                                              state + num, state + num + b, state,                 \
                                              state + num + 2 * b, state + num + 3 * b, cfg, rows, \
                                              cols, parts, group_count, ws, stride * 8, {});       \
    } while (0)
                                if (!j)
                                    FIN(vstock);
                                else if (j == 1)
                                    FIN(vnarrow);
#undef FIN
                            };
                            Graph audit;
                            audit.init(launch);
                            g[j].init(launch, 4);
                            up(scratch, storage);
                            CK(cudaStreamSynchronize(s));
                            reset();
                            audit.run();
                            auto actual = get(state, num + 4 * b);
                            auto got    = get(scratch, stride * b);
                            checked     = 0;
                            for (int a = 0; a < b; a++) {
                                auto* tail = (int*)(got.data() + a * stride + partial);
                                CHECK(tail[2112] == 0);
                                CHECK(actual[num + a] == 1 && actual[num + 2 * b + a] == 1 &&
                                      actual[num + 3 * b + a] == 0);
                                CHECK(actual[a * cols] == actual[num + b + a] &&
                                      actual[a * cols] == tail[2048]);
                                actual.insert(actual.end(), tail, tail + 2113);
                                for (int col = 0; col < cols; col++) {
                                    int i = a * cols + col;
                                    CHECK(tail[2080 + col] == 0);
                                    bool found = false;
                                    for (int r = 0; r < cap; r++)
                                        found |= unsigned(~tops[i][r]) == tail[2048 + col];
                                    CHECK(found);
                                    size_t off = a * stride + col * (parts + group_count) * 64;
                                    CHECK(std::equal(got.begin() + off,
                                                     got.begin() + off + parts * 64,
                                                     storage.begin() + off));
                                    if (cap > 1) {
                                        for (int p = 0; p < group_count; p++) {
                                            size_t key  = off + (parts + p) * 64;
                                            size_t want = (i * group_count + p) * 64;
                                            CHECK(std::equal(got.begin() + key,
                                                             got.begin() + key + cap,
                                                             expected.begin() + want));
                                            CHECK(std::equal(got.begin() + key + cap,
                                                             got.begin() + key + 64,
                                                             storage.begin() + key + cap));
                                            checked += cap;
                                        }
                                    } else
                                        checked++;
                                }
                            }
                            if (!j)
                                before = actual;
                            else
                                CHECK(before == actual);
                        }
                        timing("narrow", g[0], g[1], 4, checked, reset);
                    }
                }
            }
    release(drafts, extent, state, cfg, bias, scratch);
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
    groups();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
