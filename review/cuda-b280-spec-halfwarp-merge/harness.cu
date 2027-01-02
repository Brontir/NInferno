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

Key rank_key(float f, unsigned id) {
    unsigned u;
    if (f == 0) f = 0;
    std::memcpy(&u, &f, 4);
    return (Key(u >> 31 ? ~u : u ^ 0x80000000u) << 32) | unsigned(~id);
}

int audits = 0;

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
                for (int cap :
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 32, 33, 64})
                    for (int m = 0; m < 6; m++) {
                        if (m == 4 && cap != 1) continue;
                        if (m == 5 && (rows != 248077 || k != 15)) continue;
                        if (m != 0 && m != 1 && cap != 1 && (rows != 248077 || k != 7)) continue;
                        if (rows != 248077 && cap != 1 && cap != 8 && cap != 20 && cap != 64)
                            continue;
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
                        CK(cudaStreamSynchronize(s));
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
                                    PART(vcorrected);
                                else
                                    PART(vmerged);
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
                                    FINAL(vcorrected);
                                else
                                    FINAL(vmerged);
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
                        ++audits;
                    }
            }
    release(x, w, d, ex, state, counts, prior, bias, cfg);
}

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
    CK(cudaMemsetAsync(bias, 0, 262144 * 4, s));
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
                for (int cap : {1, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 32, 33, 64})
                    for (int mode = 0; mode < 8; mode++) {
                        if (Sparse && mode == 6) continue;
                        if (!Sparse && (mode == 1 || mode == 2 || mode == 7)) continue;
                        if (mode == 7 && cap <= 32) continue;
                        if ((mode == 5 || mode == 6) && cap != 1) continue;
                        if (mode == 6 && k < 4) continue;
                        if (cap == 33 && rows != 248320) continue;
                        bool bench =
                            mode == 0 || mode == 7 || (rows == 248320 && k == 7 && mode <= 3);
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
                                if (mode == 7) {
                                    d[at] = ix[at * 16 + 15] = first(row, step) + cap - 1;
                                    prob[at * 16 + 15]       = 1.f / 16777216;
                                    prob[at * 16]            = .125f - prob[at * 16 + 15];
                                }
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
                        CK(cudaStreamSynchronize(s));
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
                                if constexpr (Sparse) {
                                    if (j == 0)
                                        LAUNCH(vcorrected, true);
                                    else
                                        LAUNCH(vmerged, true);
                                } else {
                                    if (j == 0)
                                        LAUNCH(vcorrected, false);
                                    else
                                        LAUNCH(vmerged, false);
                                }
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
                                if (mode == 2 || mode == 5 || mode == 7) CHECK(n[row] == k);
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
                        ++audits;
                    }
            }
    }
    release(ids, drafts, extent, side, lengths, anchors, tokens, licensed, accept, columns,
            metadata, cfg, q, bias, scratch);
}

Key mix(Key x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

float draw(int n, int purpose) {
    auto key = mix(Key(seed) ^ (Key(n) * 0xD1B54A32D192ED03ull));
    return float(mix(key ^ (Key(purpose) << 21)) >> 40) / 16777216.0f;
}

void test() {
    constexpr int N = 256, rows = 131072, parts = rows / 512, groups = parts / 32;
    auto x = alloc<BF>(2 * rows);
    CK(cudaMemsetAsync(x, 0, 4 * rows, s));
    auto d = alloc<int>(1), ids = alloc<int>(16), extent = alloc<int>(1), out = alloc<int>(8),
         saved   = alloc<int>(N * 8);
    auto q       = alloc<float>(16);
    auto cfg     = alloc<SamplingConfig>(1);
    auto keys    = alloc<Key>(2 * (parts + groups) * 64);
    auto ids_out = alloc<int>(2 * 64 + 32);
    auto probs   = alloc<float>(2 * 64);
    SamplingWorkspace ws{};
    ws.partial_keys               = keys;
    ws.partial_stride             = parts + groups;
    ws.dist_idx                   = ids_out;
    ws.dist_prob                  = probs;
    ws.dist_support               = ids_out + 128;
    ws.group_done                 = ids_out + 132;
    ws.speculative_finalize_count = ids_out + 136;
    for (int n : {1, 5, 16, 20, 31, 32, 33, 40, 48, 63, 64})
        for (int mode = 0; mode < 3; mode++) {
            if (mode == 2 && n < 16) continue;
            cell(rows, 1, 1, mode, n);
            vector<int> candidates(16);
            std::iota(candidates.begin(), candidates.end(), 100);
            if (mode == 2)
                for (int j = 1; j < 16; j++) candidates[j] = j - 1;
            up(d, vector<int>{100});
            up(ids, candidates);
            up(extent, vector<int>{mode ? 1 : 0});
            up(q, vector<float>(16, 1.f / 16));
            SamplingConfig cf{};
            cf.temperature = 1;
            cf.top_k       = n;
            cf.seed        = seed;
            up(cfg, vector<SamplingConfig>{cf});
            CK(cudaStreamSynchronize(s));
            vcorrected::speculative_sampling_partial_topk_kernel<<<dim3(parts, 2), 256, 0, s>>>(
                x, d, extent, cfg, rows, rows, 2, 1, ws, 0, {});
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(s));
            Graph g[2];
            auto reset    = [&] { CK(cudaMemsetAsync(out, 0, 32, s)); };
            int old_wrong = 0, new_wrong = 0, wide = 0;
            for (int j = 0; j < 2; j++) {
                auto one = [&] {
#define FIN(V)                                                                                     \
    V::speculative_sampling_group_finalize_kernel<true, false>                                     \
        <<<dim3(groups, 2), 1024, 0, s>>>(out, d, ids, q, extent, out, out + 1, out + 2, out + 4,  \
                                          out + 5, cfg, rows, 2, parts, groups, ws, 0, {})
                    if (j)
                        FIN(vmerged);
                    else
                        FIN(vcorrected);
#undef FIN
                };
                reset();
                Graph audit;
                audit.init([&] {
                    for (int z = 0; z < N; z++) {
                        one();
                        CK(cudaMemcpyAsync(saved + 8 * z, out, 32, cudaMemcpyDeviceToDevice, s));
                    }
                });
                audit.run();
                auto state = get(saved, N * 8);
                for (int z = 0; z < N; z++) {
                    int* p = state.data() + z * 8;
                    CHECK(p[0] == z + 1 && p[1] == p[2] && p[3] == 0 && p[4] == 1 && p[5] == 0);
                    int start = mode == 2 ? 15 : 0;
                    int want  = start + int(draw(z + 1, mode ? kSamplePurposeSpeculativeCorrection
                                                             : kSamplePurposeSpeculativeBonus) *
                                           (n - start));
                    if (j) {
                        new_wrong += p[1] != want;
                        wide += p[1] >= 32;
                    } else
                        old_wrong += p[1] != want;
                }
                g[j].init(one, 8);
            }
            fprintf(stderr, "case=%s old_errors=%d new_errors=%d upper_ids=%d draws=%d\n",
                    label.c_str(), old_wrong, new_wrong, wide, N);
            CHECK(new_wrong == 0);
            CHECK(old_wrong == 0);
            if (n > 32) CHECK(wide > 0);
            audits += N;
        }
    release(x, d, ids, extent, out, saved, q, cfg, keys, ids_out, probs);
}

unsigned long long groupkey(float x, int id) {
    unsigned u;
    std::memcpy(&u, &x, 4);
    return (static_cast<unsigned long long>(u >> 31 ? ~u : u ^ 0x80000000u) << 32) | unsigned(~id);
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
                                        Key key = groupkey(score, 512 * p + j);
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
                    for (int cap : {1, 5, 8, 9, 10, 12, 15, 16, 17, 20, 32, 33, 64}) {
                        if ((cap == 33 || cap == 5 || cap == 17 || cap == 15) && k != 7) continue;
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
                                    FIN(vcorrected);
                                else if (j == 1)
                                    FIN(vmerged);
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
                        timing("fold16", g[0], g[1], 4, checked, reset);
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
    if (group == "group")
        groups();
    else {
        cases<true>();
        cases<false>();
        test();
        run_cases();
        fprintf(stderr, "combined checks=%d\n", audits);
        CHECK(audits > 8867);
    }
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
