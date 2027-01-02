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

void conditionals() {
    const int B = 8, C = 16, N = 262144;
    auto x      = alloc<BF>(B * N * C);
    auto bias   = alloc<float>(N);
    auto cf     = alloc<SamplingConfig>(B);
    auto counts = alloc<int>(N * B);
    auto d      = alloc<int>(C * B);
    auto tv     = alloc<int>(C * B);
    auto ext    = alloc<int>(B);
    auto valid  = alloc<int>(B);
    auto places = alloc<int>(C * B);
    auto result = alloc<int>((C + 7) * B + 2);
    auto memory = alloc<Key>(B * (C * 528 * 64 + 8192));
    CK(cudaMemsetAsync(bias, 0, N * 4, s));
    for (int v : {131072, 151936, 248077, 262144})
        for (int b : {1, 2, 4, 6, 8})
            for (int c : {4, 8, 12, 16}) {
                int k = c - 1, n = b * c, parts = (v + 511) / 512, groups = (parts + 31) / 32;
                if ((b == 1 || c == 4) && v != 131072 && v != 248077) continue;
                auto l = result + 1 + n;
                auto h = l + b, ct = h + b, ac = ct + b, lc = ac + b, mf = lc + b, mt = mf + b;
                int stride = c * (parts + groups) * 64 + 8192;
                SamplingWorkspace ws{};
                ws.partial_keys   = memory;
                ws.partial_stride = parts + groups;
                auto base         = reinterpret_cast<int*>(memory + c * (parts + groups) * 64);
                ws.group_done     = base;
                ws.speculative_finalize_count = base + 64;
                ws.dist_idx                   = base + 128;
                ws.dist_prob                  = (float*)base + 2048;
                ws.dist_support               = base + 4096;
                bool busy = n * groups >= 256, eligible = parts * n >= 8192;
                init<<<512, 256, 0, s>>>(x, n * v, seed);
                for (int side = 0; side < 2; side++) {
                    if (side && c == 4) continue;
                    SpeculativeSides aux =
                        side ? SpeculativeSides{valid, places, lc, mf, mt} : SpeculativeSides{};
                    cudaGraphNode_t partial_node = nullptr, group_node = nullptr;
                    auto run = [&] {
                        speculative_sampling_partial_topk_kernel<<<dim3(parts, c, b), 256, 0, s>>>(
                            x, d, ext, cf, v, v, c, k, ws, stride * 8, aux);
                        cudaStreamCaptureStatus status;
                        cudaGraph_t graph           = nullptr;
                        const cudaGraphNode_t* last = nullptr;
                        size_t dep                  = 0;
                        CK(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &last, &dep));
                        CHECK(dep == 1);
                        partial_node = last[0];
                        auto fn = busy ? speculative_sampling_group_finalize_kernel<false, true>
                                       : speculative_sampling_group_finalize_kernel<false, false>;
                        fn<<<busy ? dim3(groups, b, c) : dim3(groups, c, b), busy ? 512 : 1024, 0,
                             s>>>(tv, d, nullptr, nullptr, ext, l, h, result + 1, ct, ac, cf, v, c,
                                  parts, groups, ws, stride * 8, aux);
                        CK(cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &last, &dep));
                        CHECK(dep == 1);
                        group_node = last[0];
                    };
                    Graph g[2];
                    g[0].init(run);
                    g[1].init(run);
                    bool enabled = true;
                    auto set     = [&](bool want) {
                        if (enabled != want) {
                            CK(cudaGraphNodeSetEnabled(g[1].exe, partial_node, want));
                            cudaKernelNodeParams params{};
                            CK(cudaGraphKernelNodeGetParams(group_node, &params));
                            if (!want) params.gridDim = busy ? dim3(1, b, 1) : dim3(1, 1, b);
                            CK(cudaGraphExecKernelNodeSetParams(g[1].exe, group_node, &params));
                            enabled = want;
                        }
                    };
                    for (int mode : {0, 3, 1, 4, 2, 5, 0}) {
                        static int last = 1;
                        if (mode == 0) {
                            last ^= 1;
                            if (last) continue;
                        }
                        if (!eligible && mode > 3) continue;
                        cell(v, b, c, mode, side);
                        vector<SamplingConfig> cfg(b);
                        vector<int> drafts(b * k), target(n), extent(b), place(n), stop(b),
                            answers(b), last_column(b);
                        for (int i = 0; i < b; i++) {
                            auto& a       = cfg[i];
                            a.temperature = mode == 4 || mode == 3 && i == 0 ? .875f : 0.f;
                            a.top_k       = mode == 3 ? 4 : 20;
                            a.seed        = seed + i;
                            if (mode == 5) a.logit_bias = bias;
                            a.token_counts = mode == 2 ? counts + i * v : nullptr;
                            int e          = side ? k - 2 : mode == 1 ? i % c : k;
                            extent[i]      = e;
                            stop[i]        = side ? c : e + 1;
                            int accepted   = mode == 1 ? e : (i * 17 + 2) % (e + 1);
                            if (side && mode != 1) accepted %= e;
                            for (int j = 0; j < c; j++) {
                                int token         = (seed + 23 * i + 5 * j) % 73 + 8;
                                target[i * c + j] = token;
                                place[i * c + j]  = 10 + j;
                                if (j < k) drafts[i * k + j] = token + int(j == accepted);
                            }
                            int chosen = accepted;
                            if (side && accepted < e && mode != 1) {
                                drafts[i * k + e]    = target[i * c + accepted];
                                place[i * c + e + 1] = 10 + accepted + 1;
                                chosen               = e + 1;
                            }
                            answers[i]     = accepted + int(chosen != accepted);
                            last_column[i] = chosen;
                        }
                        up(d, drafts);
                        up(tv, target);
                        up(ext, extent);
                        up(valid, stop);
                        up(places, place);
                        up(cf, cfg);
                        auto reset = [&] {
                            CK(cudaMemsetAsync(result, 0, (n + 7 * b + 2) * 4, s));
                            if (mode == 2) CK(cudaMemsetAsync(counts, 0, v * b * 4, s));
                        };
                        bool skip = eligible;
                        for (auto& c : cfg)
                            skip &= c.temperature <= 0 && c.presence_penalty == 0 &&
                                    c.frequency_penalty == 0 && c.repetition_penalty == 1 &&
                                    c.logit_bias == nullptr && c.token_mask == nullptr;
                        set(!skip);
                        vector<int> gold;
                        for (int j = 0; j < 2; j++) {
                            reset();
                            CK(cudaMemsetAsync(memory, 0xaa, stride * b * 8, s));
                            g[j].run();
                            auto got = get(result, n + 7 * b + 2);
                            if (!j) gold = got;
                            CHECK(got == gold && got.front() == 0 && got.back() == 0);
                            CHECK(get(tv, n) == target);
                            if (mode <= 2)
                                for (int i = 0; i < b; i++) {
                                    int take = answers[i], end = last_column[i];
                                    auto at = got.data() + n + 1;
                                    CHECK(at[i] == take + 1 && at[2 * b + i] == take + 1 &&
                                          at[3 * b + i] == take &&
                                          at[b + i] == target[i * c + end]);
                                    if (side) {
                                        CHECK(at[4 * b + i] == end);
                                        CHECK(at[5 * b + i] == (end != take ? end : -1) &&
                                              at[6 * b + i] == (end != take ? take : -1));
                                    }
                                    vector<int> hist(v);
                                    for (int p = 0; p < c; p++) {
                                        int expected = p < take    ? target[i * c + p]
                                                       : p == take ? target[i * c + end]
                                                                   : 0;
                                        CHECK(got[1 + i * c + p] == expected);
                                        if (p <= take) hist[expected]++;
                                    }
                                    if (mode == 2) CHECK(hist == get(counts + i * v, v));
                                }
                        }
                        timing("trim", g[0], g[1], 1, n, reset);
                        if (eligible && (mode == 0 || mode == 4)) {
                            for (int x = 0; x < trials; x++) {
                                int flip = rng() & 1;
                                float samples[2][2]{};
                                for (int j = 0; j < 4; j++) {
                                    int arm = flip ^ (j == 1 || j == 2);
                                    reset();
                                    // Change the bit after the start event in the candidate arm.
                                    // Altering it without a launch costs no device work.
                                    if (arm) set(skip);
                                    CK(cudaStreamSynchronize(s));
                                    CK(cudaEventRecord(e0, s));
                                    if (arm) set(!skip);
                                    CK(cudaGraphLaunch(g[arm].exe, s));
                                    CK(cudaEventRecord(e1, s));
                                    CK(cudaEventSynchronize(e1));
                                    CK(cudaEventElapsedTime(&samples[arm][j >> 1], e0, e1));
                                    samples[arm][j >> 1] *= 1000.f;
                                    CHECK(samples[arm][j >> 1] > 0);
                                }
                                printf(
                                    "trimchange,%s,%u,%d,%.7f,%.7f,%d,%.7f,%.7f,%.7f,%.7f,%d,0\n",
                                    label.c_str(), seed, x, .5f * (samples[0][0] + samples[0][1]),
                                    .5f * (samples[1][0] + samples[1][1]), n, samples[0][0],
                                    samples[1][0], samples[0][1], samples[1][1], flip);
                            }
                        }
                        if (mode == 3) {
                            set(true);
                            cudaGraphExecUpdateResultInfo info{};
                            CK(cudaGraphExecUpdate(g[1].exe, g[0].g, &info));
                            CHECK(info.result == cudaGraphExecUpdateSuccess);
                            reset();
                            g[1].run();
                            CHECK(get(result, n + 7 * b + 2) == gold);
                            CK(cudaGraphExecUpdate(g[1].exe, g[1].g, &info));
                            CHECK(info.result == cudaGraphExecUpdateSuccess);
                        }
                    }
                }
            }
    release(x, bias, cf, counts, d, tv, ext, valid, places, result, memory);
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
    conditionals();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
