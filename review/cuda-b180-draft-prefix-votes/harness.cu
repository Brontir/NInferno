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

#include <algorithm>
using Key = unsigned long long;

Key rank_key(float f, unsigned id) {
    unsigned u;
    if (f == 0) f = 0;
    std::memcpy(&u, &f, 4);
    return (Key(u >> 31 ? ~u : u ^ 0x80000000u) << 32) | unsigned(~id);
}

void run_cases() {
    const int B = 4, K = 15, R = 262144, C = B * (K + 1);
    auto x = alloc<uint16_t>(C * R);
    auto w = alloc<Key>(C * 528 * 64 + B * 4096);
    auto d = alloc<int>(B * K), ex = alloc<int>(B), state = alloc<int>(C + 4 * B);
    auto counts = alloc<int>(B * R), prior = alloc<int>(B * R);
    auto bias = alloc<float>(R);
    auto cfg  = alloc<SamplingConfig>(B);
    vector<uint16_t> logits(C * R);
    vector<float> z(R);
    vector<int> history(B * R);
    std::mt19937 host(seed);
    for (auto& u : logits) u = pack(float(int(host() % 257) - 128) / 16.f);
    for (auto& a : z) a = float(int(host() % 17) - 8) / 32.f;
    for (auto& a : history) a = host() % 97 < 3 ? 1 + host() % 5 : 0;
    up(x, logits);
    up(bias, z);
    up(prior, history);
    for (int rows : {131072, 248077, 262144})
        for (int k : {1, 4, 7, 10, 15})
            for (int b : {1, 4}) {
                if (rows != 248077 && (k == 1 || k == 4 || k == 10)) continue;
                const int cols = k + 1, num = b * cols, parts = (rows + 511) / 512,
                          groups = (parts + 31) / 32;
                bool busy        = groups * num >= 256;
                size_t partial = cols * (parts + groups) * 64, stride = partial + 4096;
                SamplingWorkspace ws{};
                ws.partial_stride             = parts + groups;
                ws.partial_keys               = w;
                auto* base                    = (int*)(w + partial);
                ws.dist_idx                   = base;
                ws.dist_prob                  = (float*)base + 1024;
                ws.dist_support               = base + 2048;
                ws.group_done                 = base + 2080;
                ws.speculative_finalize_count = base + 2112;
                for (int cap : {1, 2, 5, 8, 9, 20, 64})
                    for (int m = 0; m < 6; m++) {
                        if (m == 4 && cap != 1) continue;
                        if (m == 5 && (rows != 248077 || k != 15)) continue;
                        if (m != 0 && m != 1 && cap != 1 && (rows != 248077 || k != 7)) continue;
                        if ((cap == 64 || cap == 9 || cap == 2) && rows != 248077) continue;
                        cell(rows, b, k, m, cap);
                        vector<SamplingConfig> c(b);
                        vector<int> ext(b, k), drafts(b * k);
                        bool use_counts = m == 0 || m == 2 || m == 4 || m == 5;
                        for (int a = 0; a < b; a++) {
                            auto& conf       = c[a];
                            conf.top_k       = cap;
                            conf.temperature = m == 4 ? 0.f : .75f;
                            conf.seed        = seed + a;
                            if (m == 5) ext[a] = a % (k + 1);
                            if (m == 1) conf.logit_bias = bias;
                            if (use_counts) {
                                conf.presence_penalty  = .5f;
                                conf.frequency_penalty = .125f;
                                conf.token_counts      = counts + a * rows;
                            }
                            for (int j = 0; j < k; j++)
                                drafts[a * k + j] =
                                    m == 2 ? 511
                                           : unsigned(seed + 131 * unsigned(a) + 87119u * j) % rows;
                        }
                        up(d, drafts);
                        up(cfg, c);
                        up(ex, ext);
                        CK(cudaDeviceSynchronize());
                        Graph g[2], h[2];
                        vector<Key> before;
                        vector<int> saved;
                        size_t checked = 0;
                        auto reset     = [&] {
                            CK(cudaMemsetAsync(state, 0, (num + 4 * b) * 4, s));
                            if (use_counts)
                                CK(cudaMemcpyAsync(counts, prior, b * rows * 4,
                                                       cudaMemcpyDeviceToDevice, s));
                        };
                        for (int j = 0; j < 2; j++) {
                            auto partial_launch = [&] {
#define PART(N)                                                                                    \
    N::speculative_sampling_partial_topk_kernel<<<dim3(parts, cols, b), 256, 0, s>>>(              \
        (BF*)x, d, ex, cfg, rows, rows, cols, k, ws, stride * 8, {})
                                if (j == 0)
                                    PART(vstock);
                                else
                                    PART(vpref);
#undef PART
                            };
                            auto whole = [&] {
                                partial_launch();
                                auto grid = busy ? dim3(groups, b, cols) : dim3(groups, cols, b);
#define FINAL(N)                                                                                   \
    do {                                                                                           \
        auto fn = busy ? N::speculative_sampling_group_finalize_kernel<false, true>                \
                       : N::speculative_sampling_group_finalize_kernel<false, false>;              \
        fn<<<grid, busy ? 512 : 1024, 0, s>>>(state, d, nullptr, nullptr, ex, state + num,         \
                                              state + num + b, state, state + num + 2 * b,         \
                                              state + num + 3 * b, cfg, rows, cols, parts, groups, \
                                              ws, stride * 8, {});                                 \
    } while (0)
                                if (j == 0)
                                    FINAL(vstock);
                                else
                                    FINAL(vpref);
#undef FINAL
                            };
                            g[j].init(partial_launch, 3);
                            h[j].init(whole);
                            CK(cudaMemsetAsync(w, 0xaf, stride * b * 8, s));
                            reset();
                            h[j].run();
                            auto got    = get(w, stride * b);
                            auto actual = get(state, num + 4 * b);
                            if (use_counts) {
                                auto h2       = get(counts, b * rows);
                                auto expected = history;
                                for (int a = 0; a < b; a++)
                                    for (int l = 0; l < actual[num + a]; l++) {
                                        int token = actual[cols * a + l];
                                        CHECK(token >= 0 && token < rows);
                                        expected[a * rows + token]++;
                                    }
                                CHECK(std::equal(h2.begin(), h2.end(), expected.begin()));
                            }
                            for (int a = 0; a < b; a++) {
                                const int accepted = actual[num + 3 * b + a];
                                CHECK(accepted >= 0 && accepted <= ext[a]);
                                CHECK(actual[num + a] == accepted + 1 &&
                                      actual[num + 2 * b + a] == accepted + 1);
                                CHECK(actual[num + b + a] == actual[a * cols + accepted]);
                                for (int t = 0; t < accepted; t++)
                                    CHECK(actual[a * cols + t] == drafts[a * k + t]);
                                auto* word = (int*)(got.data() + a * stride + partial);
                                CHECK(word[2112] == 0);
                                actual.insert(actual.end(), word, word + 2113);
                                for (int t = 0; t < cols; t++) {
                                    if (t <= ext[a]) CHECK(word[2080 + t] == 0);
                                    for (int p = 0; p < parts; p++) {
                                        size_t i      = a * stride + t * (parts + groups) * 64;
                                        size_t offset = i + (p * 64);
                                        if (j == 0) checked += cap;
                                        if (j != 0) {
                                            CHECK(std::equal(got.begin() + offset,
                                                             got.begin() + offset + cap,
                                                             before.begin() + i + p * 64));
                                            continue;
                                        }
                                        if (t > ext[a]) {
                                            CHECK(got[offset] == 0xafafafafafafafafull);
                                            continue;
                                        }
                                        bool sample = p == 0 || p == parts - 1;
                                        for (int l = 0; l < t; l++)
                                            sample |= p == drafts[a * k + l] / 512;
                                        if (!sample) continue;
                                        vector<Key> truth;
                                        for (int v = 512 * p; v < std::min(rows, 512 * p + 512);
                                             v++) {
                                            float f = unpack(logits[(a * cols + t) * rows + v]);
                                            if (use_counts) {
                                                int cnt = history[a * rows + v];
                                                for (int l = 0; l < t; l++)
                                                    cnt += drafts[a * k + l] == v;
                                                if (cnt) f -= .5f;
                                                f -= .125f * cnt;
                                            }
                                            if (m == 1) f += z[v];
                                            truth.push_back(rank_key(f, v));
                                        }
                                        truth.resize(std::max(size_t(cap), truth.size()));
                                        std::partial_sort(truth.begin(), truth.begin() + cap,
                                                          truth.end(), std::greater<Key>());
                                        CHECK(std::equal(truth.begin(), truth.begin() + cap,
                                                         got.begin() + offset));
                                    }
                                }
                            }
                            if (!j) {
                                saved  = actual;
                                before = std::move(got);
                            } else
                                CHECK(saved == actual);
                        }
                        if (m == 5) continue;
                        timing("pref", g[0], g[1], 3, checked, reset);
                        rng.discard(2 * trials);
                    }
            }
    release(x, w, d, ex, state, counts, prior, bias, cfg);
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
    run_cases();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
