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

Key refkey(float x, int id) {
    unsigned u;
    std::memcpy(&u, &x, 4);
    return (Key(u ^ 0x80000000u) << 32) | unsigned(~id);
}

template <bool Sparse>
void cases() {
    const int B = 8, K = 15, C = B * (K + 1);
    auto ids = alloc<int>(C * 16), drafts = alloc<int>(C), extent = alloc<int>(B),
         side    = alloc<int>(C);
    auto lengths = alloc<int>(B), anchors = alloc<int>(B), tokens = alloc<int>(C),
         licensed = alloc<int>(B), accept = alloc<int>(B);
    auto columns = alloc<int>(B), metadata = alloc<int>(3 * B);
    auto cfg = alloc<SamplingConfig>(B);
    auto q = alloc<float>(C * 16), bias = alloc<float>(262144);
    CK(cudaMemset(bias, 0, 262144 * 4));
    const size_t room = 4096;
    auto scratch      = alloc<Key>(C * 528 * 64 + B * room);
    for (int rows : {131072, 248320, 262144}) {
        int parts = rows / 512, groups = (parts + 31) / 32;
        for (int k : {1, 4, 7, 10, 15})
            for (int b : {1, 4, 8}) {
                if (k < 4 && b == 8) continue;
                if (rows != 248320 && b == 4) continue;
                const int cols = k + 1, num = b * cols;
                size_t partial = cols * (parts + groups) * 64;
                size_t stride  = partial + room;
                vector<Key> storage(stride * b, 0xa5a5a5a5a5a5a5a5ull);
                auto* base = reinterpret_cast<int*>(scratch + partial);
                SamplingWorkspace ws{};
                ws.partial_keys               = scratch;
                ws.partial_stride             = parts + groups;
                ws.dist_idx                   = base;
                ws.dist_prob                  = (float*)base + 1024;
                ws.dist_support               = base + 2048;
                ws.group_done                 = base + 2080;
                ws.speculative_finalize_count = base + 2112;
                auto first                    = [&](int row, int col) {
                    return int((unsigned(row * 13 + col * 7) + seed) % parts) * 512;
                };
                for (int row = 0; row < b; row++) {
                    auto* x   = storage.data() + stride * row;
                    int* tail = (int*)(x + partial);
                    for (int col = 0; col < cols; col++) {
                        tail[2080 + col] = 0;
                        tail[2112]       = 0;
                        for (int p = 0; p < parts; p++)
                            for (int j = 0; j < 64; j++) {
                                float score =
                                    (512 * p == first(row, col) ? 20.0f : 10.0f) - .125f * j;
                                x[(col * (parts + groups) + p) * 64 + j] =
                                    refkey(score, 512 * p + j);
                            }
                    }
                }
                for (int cap : {1, 5, 20, 32, 33, 64})
                    for (int mode = 0; mode < 7; mode++) {
                        if (Sparse && (cap > 32 || mode == 6)) continue;
                        if (!Sparse && (mode == 1 || mode == 2)) continue;
                        if ((mode == 5 || mode == 6) && cap != 1) continue;
                        if (mode == 6 && k < 4) continue;
                        if (cap == 33 && rows != 248320) continue;
                        bool bench = mode == 0 || (rows == 248320 && k == 7 && mode <= 3);
                        if (!bench && (rows != 248320 || b != 4 || k != 7)) continue;
                        cell(rows, b, k, mode, cap);
                        vector<SamplingConfig> cf(b);
                        vector<int> ex(b, k), d(b * k), ix(b * k * 16), place(num), valid(b, cols);
                        vector<float> prob(b * k * 16, 1.f / 16);
                        for (int row = 0; row < b; row++) {
                            auto& conf       = cf[row];
                            conf.top_k       = cap;
                            conf.temperature = mode == 5 ? 0.f : .8f;
                            conf.seed        = seed + row * 13;
                            if (mode == 3) {
                                conf.top_p = .8f;
                                conf.min_p = .15f;
                                ex[row]    = row % (k + 1);
                            }
                            if (mode == 4) ex[row] = 0;
                            if (mode == 5) conf.logit_bias = bias;
                            if (mode == 6) ex[row] = k - 1;
                            for (int col = 0; col < cols; col++) place[row * cols + col] = col;
                            for (int step = 0; step < k; step++) {
                                int at = row * k + step;
                                for (int j = 0; j < 16; j++) ix[at * 16 + j] = first(row, step) + j;
                                d[at] =
                                    ix[at * 16 +
                                       (mode == 2 || mode == 5 ? 0 : (step * 3 + row + seed) % 16)];
                                if (mode == 1 || mode == 6)
                                    d[at] = ix[at * 16] = first(row, step) + 127;
                            }
                            if (mode == 6) {
                                d[row * k + k - 1]    = first(row, 0);
                                place[row * cols + k] = 1;
                            }
                        }
                        up(scratch, storage);
                        up(cfg, cf);
                        up(extent, ex);
                        up(drafts, d);
                        up(ids, ix);
                        up(q, prob);
                        up(side, place);
                        up(columns, valid);
                        CK(cudaDeviceSynchronize());
                        Graph g[2];
                        vector<int> before;
                        bool busy  = groups * num >= 256;
                        auto reset = [&]() { CK(cudaMemsetAsync(lengths, 0, b * 4, s)); };
                        for (int j = 0; j < 2; j++) {
                            g[j].init([&] {
#define LAUNCH(N, SP)                                                                              \
    do {                                                                                           \
        N::SpeculativeSides ss{};                                                                  \
        if (mode == 6) {                                                                           \
            ss.valid_columns = columns;                                                            \
            ss.places        = side;                                                               \
            ss.last_columns  = metadata;                                                           \
            ss.moved_from    = metadata + b;                                                       \
            ss.moved_to      = metadata + 2 * b;                                                   \
        }                                                                                          \
        auto fn   = busy ? N::speculative_sampling_group_finalize_kernel<SP, true>                 \
                         : N::speculative_sampling_group_finalize_kernel<SP, false>;               \
        auto grid = busy ? dim3(groups, b, cols) : dim3(groups, cols, b);                          \
        fn<<<grid, busy ? 512 : 1024, 0, s>>>(tokens, drafts, ids, q, extent, lengths, anchors,    \
                                              tokens, licensed, accept, cfg, rows, cols, parts,    \
                                              groups, ws, stride * 8, ss);                         \
    } while (0)
                                if (j == 0)
                                    LAUNCH(vstock, true);
                                else
                                    LAUNCH(vwarpaccept, true);
#undef LAUNCH
                            });
                            reset();
                            CK(cudaMemsetAsync(tokens, 0xff, num * 4, s));
                            CK(cudaMemsetAsync(metadata, 0xcc, 3 * b * 4, s));
                            CK(cudaMemsetAsync(accept, 0xff, b * 4, s));
                            CK(cudaMemsetAsync(licensed, 0xff, b * 4, s));
                            CK(cudaMemsetAsync(anchors, 0xff, b * 4, s));
                            for (int row = 0; row < b; row++) {
                                CK(cudaMemsetAsync(base + 2 * stride * row, 0xaf, 2080 * 4, s));
                            }
                            g[j].run();
                            auto got = get(tokens, num), count = get(licensed, b),
                                 last = get(anchors, b), n = get(accept, b), len = get(lengths, b),
                                 meta         = get(metadata, 3 * b);
                            vector<int> state = got;
                            for (auto& values : {count, last, n, len, meta})
                                state.insert(state.end(), values.begin(), values.end());
                            for (int row = 0; row < b; row++) {
                                auto y = get(base + 2 * stride * row, 2113);
                                CHECK(y[2112] == 0);
                                for (int c = 0; c < cols; c++) CHECK(y[2080 + c] == 0);
                                state.insert(state.end(), y.begin(), y.end());
                                CHECK(n[row] >= 0 && n[row] <= k && len[row] == count[row] &&
                                      count[row] == n[row] + 1);
                                if (mode == 1) CHECK(n[row] == 0);
                                if (mode == 2 || mode == 5) CHECK(n[row] == k);
                                if (mode == 6) {
                                    CHECK(n[row] == 1 && meta[row] == k && meta[row + b] == k &&
                                          meta[row + 2 * b] == 1);
                                }
                                for (int c = 0; c < n[row]; c++)
                                    CHECK(got[row * cols + c] ==
                                          (mode == 6 ? first(row, 0) : d[row * k + c]));
                                for (int c = n[row] + 1; c < cols; c++)
                                    CHECK(got[row * cols + c] == 0);
                                int head = first(row, mode == 6 ? k : n[row]);
                                CHECK(last[row] == got[row * cols + n[row]] && last[row] >= head &&
                                      last[row] < head + cap);
                                for (int c = 0; c <= ex[row]; c++) {
                                    if (Sparse) {
                                        int support = mode == 5 ? 1 : y[2048 + c];
                                        CHECK(support >= 1 && support <= cap);
                                        for (int a = 0; a < support; a++)
                                            CHECK(y[c * 64 + a] == first(row, c) + a);
                                    } else {
                                        int picked = mode == 5 ? y[c * 64] : y[2048 + c];
                                        CHECK(picked >= first(row, c) &&
                                              picked < first(row, c) + cap);
                                    }
                                }
                            }
                            if (!j) before = state;
                            CHECK(state == before);
                        }
                        if (!bench) continue;
                        rng.discard(trials);
                        timing("warpaccept", g[0], g[1], 1, num, reset);
                    }
            }
    }
    release(ids, drafts, extent, side, lengths, anchors, tokens, licensed, accept, columns,
            metadata, cfg, q, bias, scratch);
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
    cases<true>();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
