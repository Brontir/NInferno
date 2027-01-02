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
    if (x == 0) x = 0;
    std::memcpy(&u, &x, 4);
    return (Key(u >> 31 ? ~u : u ^ 0x80000000u) << 32) | unsigned(~id);
}

void run_mask(bool spec) {
    constexpr int R = 262144, T = 16;
    auto x         = alloc<uint16_t>(T * R);
    auto masks     = alloc<unsigned>(T * R / 32);
    auto counts    = alloc<int>(R);
    auto ready     = alloc<unsigned>(2);
    auto bias      = alloc<float>(R);
    auto drafts    = alloc<int>(T);
    auto extent    = alloc<int>(1);
    auto cfg       = alloc<SamplingConfig>(T);
    const int room = T * 528 * 64 + 128;
    auto w         = alloc<Key>(room);
    auto done      = alloc<int>(T + 1);
    up(ready, vector<unsigned>{17, 0});
    for (int rows : {257, 513, 1539, 16385, 131072, 151936, 248077, 262144}) {
        int parts = (rows + 511) / 512, groups = (parts + 31) / 32;
        int pitch = ((rows + 127) / 128) * 4;
        for (int t : {1, 4, 8, 16}) {
            if (spec ? t == 1 : t == 16) continue;
            if (rows < 131072 && t != 4) continue;
            up(drafts, vector<int>(T, 9));
            up(extent, vector<int>{t - 1});
            vector<uint16_t> logits(t * rows);
            for (auto& v : logits) v = pack(float(int(rng() % 2049) - 1024) / 512.f);
            vector<float> bb(rows);
            for (auto& v : bb) v = float(int(rng() % 17) - 8) / 32.f;
            up(x, logits);
            up(bias, bb);
            for (int mode : {1, 3, 6, 7, 8, 9, 10, 11}) {
                bool biased = mode == 1 || mode == 7 || mode == 8 || mode == 9 || mode == 11;
                vector<int> history(rows);
                if (mode == 8 || mode == 9 || mode == 10) {
                    std::fill(bb.begin(), bb.end(), 0.f);
                    for (int k = 0; k < (mode == 8 ? 1 : 64); k++) {
                        const int idx = (k * 34331 + rows - 1) % rows;
                        if (mode == 10)
                            history[idx] = 1 + k % 4;
                        else
                            bb[idx] = k == 7 ? -100.f : float(k + 1) / 173.f;
                    }
                }
                if (mode == 11)
                    for (auto& v : bb) v = float(int(rng() % 97) - 48) / 197.f;
                up(bias, bb);
                up(counts, history);
                logits[16] = 0x7fc1;
                logits[17] = 0xffc1;
                logits[18] = 0x8000;
                logits[19] = 0;
                if (mode == 6) logits[16] = logits[17] = 0;
                up(x, logits);
                bool masked = mode < 6;
                vector<unsigned> bits(pitch * t);
                for (int col = 0; col < t; col++) {
                    auto set = [&](int v) { bits[col * pitch + (v >> 5)] |= 1u << (v & 31); };
                    if (mode == 0 || mode == 1)
                        for (int j = 0; j < 64; j++) set(rng() % rows);
                    if (mode == 2)
                        for (int j = 0; j < std::min(rows, 1024); j++) set((col * 32 + j) % rows);
                    if (mode == 3)
                        for (int j = 0; j < rows; j++)
                            if (rng() & 1) set(j);
                    if (mode == 4)
                        for (int j = 0; j < rows; j++) set(j);
                    if (mode == 5)
                        set(0);
                    else
                        set(rows - 1);
                    if (col == 1)
                        for (int j = rows; j < pitch * 32; j++) set(j);
                }
                up(masks, bits);
                vector<Key> truth(t * parts * 64), tmp(512);
                for (int col = 0; col < t; col++)
                    for (int p = 0; p < parts; p++) {
                        for (int j = 0; j < 512; j++) {
                            int v = 512 * p + j;
                            if (v >= rows) {
                                tmp[j] = 0;
                                continue;
                            }
                            bool active =
                                !masked || (bits[col * pitch + (v >> 5)] & (1u << (v & 31)));
                            float score =
                                active ? unpack(logits[col * rows + v]) + (biased ? bb[v] : 0)
                                       : -INFINITY;
                            if (active && biased && bb[v] <= -100.f) score = -1.e20f;
                            if (mode == 10) {
                                int count = history[v] + (spec && v == 9 ? col : 0);
                                if (count) score -= .1875f;
                                score -= .125f * float(count);
                            }
                            tmp[j] = refkey(std::isnan(score) ? -INFINITY : score, v);
                        }
                        std::partial_sort(tmp.begin(), tmp.begin() + 64, tmp.end(),
                                          std::greater<Key>());
                        std::copy_n(tmp.begin(), 64, truth.data() + (col * parts + p) * 64);
                    }
                for (int cap : {1, 5, 8, 9, 16, 20, 32, 33, 64}) {
                    if ((cap == 8 || cap == 9 || cap == 32 || cap == 33) && rows != 248077)
                        continue;
                    int loops = rows >= 131072 ? 4 : 1;
                    cell(rows, spec ? 1 : 0, t, mode, cap);
                    vector<SamplingConfig> cf(t);
                    for (int k = 0; k < t; k++) {
                        auto& c       = cf[k];
                        c.temperature = .75f;
                        c.seed        = seed + k;
                        c.top_k       = cap;
                        if (biased) c.logit_bias = bias;
                        if (mode == 10) {
                            c.token_counts      = counts;
                            c.presence_penalty  = .1875f;
                            c.frequency_penalty = .125f;
                        }
                        if (masked) {
                            c.token_mask         = masks + (spec ? 0 : pitch * k);
                            c.token_mask_words   = pitch;
                            c.token_mask_release = ready;
                            c.token_mask_epoch   = 17;
                            c.token_mask_fault   = ready + 1;
                        }
                    }
                    up(cfg, cf);
                    SamplingWorkspace ws{};
                    ws.partial_keys               = w + 64;
                    ws.group_done                 = done;
                    ws.speculative_finalize_count = done + t;
                    ws.partial_stride             = parts + groups;
                    int count                     = t * ws.partial_stride * 64 + 128;
                    int audits                    = t * cap * parts;
                    Graph g[2];
                    vector<Key> stock;
                    for (int j = 0; j < 2; j++) {
                        g[j].init(
                            [&] {
#define CALL(N)                                                                                    \
    do {                                                                                           \
        if (spec)                                                                                  \
            N::speculative_sampling_partial_topk_kernel<<<dim3(parts, t), 256, 0, s>>>(            \
                (BF*)x, drafts, extent, cfg, rows, rows, t, t - 1, ws, 0, {});                     \
        else                                                                                       \
            N::sampling_partial_topk_kernel<<<dim3(parts, t), 256, 0, s>>>((BF*)x, cfg, rows,      \
                                                                           rows, ws);              \
    } while (0)
                                if (!j)
                                    CALL(vstock);
                                else if (j == 1)
                                    CALL(vprooflate);
#undef CALL
                            },
                            loops);
                        CK(cudaMemsetAsync(w, 0xac, count * 8, s));
                        CK(cudaMemsetAsync(done, 0xff, (t + 1) * 4, s));
                        g[j].run();
                        auto got = get(w, count);
                        CHECK(get(done, t + int(spec)) == vector<int>(t + int(spec)));
                        CHECK(get(ready, 2) == vector<unsigned>({17, 0}));
                        if (!j) stock = got;
                        CHECK(stock == got);
                        for (int a = 0; a < 64; a++)
                            CHECK(got[a] == 0xacacacacacacacacull && got[count - 1 - a] == got[a]);
                        if (j) continue;
                        for (int c = 0; c < t; c++)
                            for (int p = 0; p < parts; p++)
                                for (int a = 0; a < cap; a++) {
                                    const int off = 64 + c * ws.partial_stride * 64 +
                                                    (cap == 1 && !spec ? p : p * 64 + a);
                                    CHECK(got[off] == truth[(c * parts + p) * 64 + a]);
                                }
                    }
                    if (rows < 131072) continue;
                    timing("prooflate", g[0], g[1], loops, audits, [] {});
                }
            }
        }
    }
    release(x, counts, masks, ready, bias, drafts, extent, cfg, w, done);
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
    run_mask(group == "mask-spec");
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
