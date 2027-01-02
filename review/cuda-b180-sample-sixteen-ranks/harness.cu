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

using Key = unsigned long long;

Key ref_key(float score, int token) {
    if (std::isnan(score)) score = -INFINITY;
    if (score == 0) score = 0;
    uint32_t bits;
    std::memcpy(&bits, &score, 4);
    bits = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (Key(bits) << 32) | uint32_t(~token);
}

struct Reference {
    vector<Key> tiles, groups, finalists;

    void compute(vector<uint16_t>& data, vector<float>& bias, int rows, int t, int mode, int prob) {
        int partial = (rows + 511) / 512, group = (partial + 31) / 32;
        vector<Key> tmp(64 * 32);
        auto reduce = [&](int n, vector<Key>& v) {
            int k = std::min(n, 64);
            std::partial_sort(tmp.begin(), tmp.begin() + k, tmp.begin() + n, std::greater<Key>());
            v.insert(v.end(), tmp.begin(), tmp.begin() + k);
            v.resize(v.size() + 64 - k, 0);
        };
        for (int col = 0; col < t; col++) {
            for (int part = 0; part < partial; part++) {
                if (prob && part % 17 != 0 && part != partial - 1) {
                    tiles.resize(tiles.size() + 64);
                    continue;
                }
                const int base = part * 512, n = std::min(rows - base, 512);
                for (int i = 0; i < n; i++)
                    tmp[i] = ref_key(unpack(data[col * rows + base + i]) +
                                         (mode == 1 ? bias[base + i] : 0),
                                     base + i);
                reduce(n, tiles);
            }
            for (int g = 0; g < group; g++) {
                int n = std::min(32, partial - g * 32);
                std::copy_n(tiles.data() + (col * partial + g * 32) * 64, n * 64, tmp.data());
                reduce(n * 64, groups);
            }
            std::copy_n(groups.data() + col * group * 64, group * 64, tmp.data());
            reduce(group * 64, finalists);
        }
    }
};

void tests(bool tile) {
    const int R = 524288, T = 16;
    auto x      = alloc<uint16_t>(R * T);
    auto logits = (BF*)x;
    auto cfg    = alloc<SamplingConfig>(T);
    auto bias   = alloc<float>(R);
    auto ids = alloc<int>(T), positions = alloc<int>(T), counts = alloc<int>(T);
    auto backing = alloc<Key>(T * 1056 * 64 + 128);
    for (int rows : {257, 513, 1539, 16384, 16385, 131072, 151936, 248077, 262144, 524288}) {
        int parts = (rows + 511) / 512, groups = (parts + 31) / 32, stride = parts + groups;
        for (int t : {1, 4, 16})
            for (int mode = 0; mode < 5; mode++) {
                bool bench = rows >= 131072 && rows <= 262144 && mode <= 2;
                if (!bench && t != 4) continue;
                if (mode >= 2 && t == 16) continue;
                std::mt19937 gen(seed ^ unsigned(rows * 41 + t * 3 + mode));
                vector<int> p(t);
                for (auto& v : p) v = gen() % 16384;
                vector<float> b(rows);
                for (auto& v : b) v = (int(gen() % 13) - 6) / 32.f;
                vector<uint16_t> data(t * rows);
                for (auto& v : data)
                    v = mode == 3   ? (gen() % 3 == 0 ? 0x8000 : 0)
                        : mode == 4 ? (gen() % 11 == 0 ? 0x7fc0u : 0xbf80u)
                                    : pack((int(gen() % 16384) - 8192) / 1024.f);
                up(x, data);
                up(positions, p);
                up(bias, b);
                CK(cudaDeviceSynchronize());
                Reference expected;
                expected.compute(data, b, rows, t, mode, 0);
                SamplingWorkspace ws{};
                ws.partial_keys    = backing + 64;
                ws.group_done      = counts;
                ws.partial_stride  = stride;
                const size_t words = size_t(stride) * 64 * t + 128;
                for (int cap : {1, 2, 4, 8, 16, 20, 32, 33, 64}) {
                    if (mode > 2 && rows > 65536 && cap != 1 && cap != 16 && cap != 64) continue;
                    vector<SamplingConfig> cf(t);
                    cell(rows, parts, t, mode, cap);
                    for (auto& v : cf) {
                        v.temperature = cap == 1 ? 0 : .8f;
                        v.top_k       = cap;
                        v.seed        = gen();
                        if (mode == 1) v.logit_bias = bias;
                        if (mode == 2) {
                            v.min_p = .65f;
                            v.top_p = .48f;
                        }
                    }
                    up(cfg, cf);
                    CK(cudaDeviceSynchronize());
                    const dim3 grid1(parts, t), grid2(groups, t);
                    auto step1 = [&](int j) {
                        auto fn = j ? vshorttile::sampling_partial_topk_kernel
                                    : vstock::sampling_partial_topk_kernel;
                        fn<<<grid1, 256, 0, s>>>(logits, cfg, rows, rows, ws);
                    };
                    auto step2 = [&](int j) {
                        auto fn = vstock::sampling_group_finalize_sample_kernel;
                        fn<<<grid2, 512, 0, s>>>(ids, cfg, positions, 0, rows, parts, groups, ws);
                    };
                    int loops = bench ? 6 : 1;
                    Graph g[3];
                    vector<Key> stock;
                    vector<int> picks;
                    for (int j = 0; j < (tile ? 2 : 3); j++) {
                        g[j].init(
                            [&] {
                                if (tile)
                                    step1(j);
                                else
                                    step2(j);
                            },
                            loops);
                        CK(cudaMemsetAsync(backing, 0xac, words * sizeof(Key), s));
                        CK(cudaMemsetAsync(ids, 255, t * 4, s));
                        CK(cudaMemsetAsync(counts, 0xed, t * 4, s));
                        if (!tile) step1(0);
                        g[j].run();
                        if (tile) {
                            step2(0);
                            CK(cudaStreamSynchronize(s));
                        }
                        auto keys = get(backing, words);
                        auto got  = get(ids, t);
                        if (!j) {
                            stock = keys;
                            picks = got;
                        }
                        if (keys != stock || picks != got) fprintf(stderr, "mismatch impl %d\n", j);
                        CHECK(keys == stock && got == picks);
                        CHECK(get(counts, t) == vector<int>(t));
                        for (int i = 0; i < 64; i++) {
                            CHECK(keys[i] == 0xacacacacacacacacull);
                            CHECK(keys[words - i - 1] == keys[i]);
                        }
                        if (j) continue;
                        for (int c = 0; c < t; c++) {
                            auto* begin = keys.data() + 64 + c * stride * 64;
                            for (int q = 0; q < parts; q++)
                                for (int k = 0; k < cap; k++)
                                    CHECK(begin[cap == 1 ? q : q * 64 + k] ==
                                          expected.tiles[(c * parts + q) * 64 + k]);
                            if (cap > 1)
                                for (int q = 0; q < groups; q++)
                                    for (int k = 0; k < cap; k++)
                                        CHECK(begin[(parts + q) * 64 + k] ==
                                              expected.groups[(c * groups + q) * 64 + k]);
                            bool ok = false;
                            for (int k = 0; k < cap; k++)
                                ok |= int(~expected.finalists[64 * c + k]) == got[c];
                            CHECK(ok);
                        }
                    }
                    if (!bench) continue;
                    size_t audited = t * (cap * (parts + (cap > 1 ? groups : 0)) + 1);
                    if (tile) timing("shorttile", g[0], g[1], loops, audited, [] {});
                }
            }
    }
    release(x, cfg, bias, ids, positions, counts, backing);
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
    printf("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_"
           "second,after_second,flip,cold\n");
    tests(true);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
