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
#include <cmath>
#include <limits>

struct Unit {
    int rows, pitch, batch, mode;
    vector<uint16_t> x;
    vector<int> picked;
    vector<double> total;
    vector<vector<int>> best;
};

float rawv(uint16_t s) {
    float val = unpack(s);
    if (std::isnan(val)) return -INFINITY;
    return std::min(val, std::numeric_limits<float>::max());
}

bool close_logp(float v, double x) {
    if (std::isnan(x)) return std::isnan(v);
    if (std::isinf(x)) return (double)v == x;
    return std::abs((double)v - x) <= 0.00015 + 0.000003 * std::abs(x);
}

Unit make_data(int r, int t, int mode, bool target) {
    int pitch = (r + 7) & ~7;
    Unit u{r, pitch, t, mode};
    u.x.assign(pitch * t, 0x7f7f);
    u.picked.resize(t);
    u.total.resize(t);
    u.best.resize(t);
    std::mt19937 gen(seed ^ (r * 17u + t * 73u + mode));
    std::normal_distribution<float> gaussian(0, 3.75f);
    for (int i = 0; i < t; i++) {
        auto* p = u.x.data() + pitch * i;
        for (int j = 0; j < r; j++) {
            uint16_t bits = pack(gaussian(gen));
            switch (mode) {
            case 1:
                bits = (gen() % 2) ? 0x8000 : 0;
                break;
            case 2:
                bits = pack(float(j) / r * 45.f - 22.f);
                break;
            case 3:
                if (target)
                    bits = pack(gaussian(gen) / 512);
                else if ((j % 1024) == 7)
                    bits = pack(32.f);
                break;
            case 4:
                if (j % 47321 == 5) bits = pack(59.f);
                break;
            case 5:
                if (j % 100 == 3)
                    bits = 0x7fc0;
                else if (j % 129 == 3)
                    bits = 0xff80;
                else if (i == 1 && j % 1009 == 15)
                    bits = 0x7f80;
                break;
            case 6:
                bits = (gen() % 2) ? 0xff80 : 0x7fc0;
                break;
            }
            p[j] = bits;
        }
        u.picked[i] = (!target && mode == 5 && i == 2) ? -1 : int(gen() % r);
        std::pair<float, int> order[21];
        int kept = 0;
        for (int j = 0; j < r; j++) {
            auto item     = std::make_pair(rawv(p[j]), -j);
            const int cap = target ? 1 : 20;
            if (kept >= cap && item <= order[cap - 1]) continue;
            int slot = kept;
            while (slot > 0 && item > order[slot - 1]) {
                order[slot] = order[slot - 1];
                --slot;
            }
            order[slot] = item;
            kept        = std::min(cap, kept + 1);
        }
        for (int j = 0; j < kept; j++) u.best[i].push_back(-order[j].second);
        double max = order[0].first, sum = 0;
        if (max != -INFINITY)
            for (int j = 0; j < r; j++) sum += std::exp(double(rawv(p[j])) - max);
        u.total[i] = max + std::log(sum);
    }
    return u;
}

unsigned long long mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int draw(unsigned long long key, int position, int k, const vector<int>& ids, const uint16_t* raw) {
    if (!k) return ids[0];
    unsigned long long pre =
        mix(key ^ (static_cast<unsigned long long>(position) * 0xD1B54A32D192ED03ULL));
    int best    = -1;
    double prev = INFINITY;
    for (int i = 0; i < k; i++) {
        int v = ids[i];
        unsigned long long r =
            mix(pre ^ (static_cast<unsigned long long>(v) * 0x2545F4914F6CDD1DULL));
        double noise = -std::log1p(-((double(r >> 32) + .5) / 4294967296.0));
        double q     = noise * std::exp(double(unpack(raw[ids[0]])) - unpack(raw[v]));
        if (q < prev) {
            best = v;
            prev = q;
        }
    }
    return best;
}

void joint() {
    constexpr int N = 262144, T = 8;
    using K    = unsigned long long;
    auto w     = alloc<K>(528 * 64 * T);
    auto done  = alloc<int>(T);
    auto x     = alloc<uint16_t>(N * T);
    auto tok   = alloc<int>(T + 2);
    auto dest  = alloc<TokenLogprobs>(T + 2);
    auto cfg   = alloc<SamplingConfig>(T * 2);
    auto pos   = alloc<int>(T);
    auto cnt   = alloc<int>(N * T);
    auto msk   = alloc<unsigned>(N / 32 * T);
    auto ready = alloc<unsigned>(2);
    up(ready, vector<unsigned>{17, 0});
    for (int r : {32767, 65536, 131072, 151936, 202048, 248077, 248320, 262144})
        for (int t : {1, 2, 3, 4, 5, 6, 7, 8}) {
            int parts = (r + 511) / 512, groups = (parts + 31) / 32;
            int pitch = ((r + 127) / 128) * 4;
            if (t % 2 && r != 248077 && r != 131072) continue;
            for (int mode = 0; mode < 7; ++mode) {
                int data_mode = mode == 6 ? 1 : 0;
                Unit u        = make_data(r, t, data_mode, false);
                up(x, u.x);
                vector<int> positions(t), expect(t), wants(t);
                vector<SamplingConfig> cf(t);
                vector<unsigned> mask(t * pitch);
                bool penal = mode == 5;
                for (int i = 0; i < t; i++) {
                    positions[i]      = 37 + i * 173;
                    int k             = mode == 0 || mode == 1 || penal ? 0
                                        : mode == 2                     ? 20
                                        : mode == 3                     ? 64
                                        : mode == 6                     ? 4
                                        : i % 3 == 0                    ? 0
                                        : i % 3 == 1                    ? 1
                                                                        : 20;
                    SamplingConfig& c = cf[i];
                    c.temperature     = k ? 1.f : 0.f;
                    c.seed            = seed + 47 * i;
                    c.top_k           = k ? k : 20;
                    c.logprobs = wants[i] = mode == 0 || mode == 2 ? -1
                                            : mode == 1            ? 0
                                            : mode == 3            ? 5
                                            : mode == 6            ? 20
                                                                   : (i % 4 == 0   ? -1
                                                                      : i % 4 == 1 ? 1
                                                                                   : 10);
                    vector<int> ids(r);
                    std::iota(ids.begin(), ids.end(), 0);
                    auto* p = u.x.data() + i * u.pitch;
                    if (penal) {
                        for (int j = 0; j < r; j++)
                            if ((j + i) % 7) mask[i * pitch + (j >> 5)] |= 1u << (j & 31);
                        c.token_counts       = cnt + i * r;
                        c.token_mask         = msk + i * pitch;
                        c.token_mask_words   = pitch;
                        c.token_mask_release = ready;
                        c.token_mask_epoch   = 17;
                        c.token_mask_fault   = ready + 1;
                    }
                    std::partial_sort(
                        ids.begin(), ids.begin() + std::max(k, 1), ids.end(), [&](int a, int b) {
                            auto val = [&](int j) {
                                return penal && (j + i) % 7 == 0 ? -INFINITY : unpack(p[j]);
                            };
                            return val(a) == val(b) ? a < b : val(a) > val(b);
                        });
                    expect[i] = draw(c.seed, positions[i], k, ids, p);
                }
                up(pos, positions);
                up(msk, mask);
                for (int layout : {0, 1, 2, 3}) {
                    if (layout > 0 && (t < 4 || r != 131072 && r != 248077)) continue;
                    int loops = mode == 0 || mode == 2 ? 6 : 3;
                    cell(r, layout, t, mode, 0);
                    auto slot = [&](int i) {
                        return layout == 1 ? i + i / 2 : layout == 3 ? t - 1 - i : i;
                    };
                    vector<SamplingConfig> packed(2 * t);
                    for (int i = 0; i < t; i++) packed[slot(i)] = cf[i];
                    up(cfg, packed);
                    auto reset = [&] {
                        CK(cudaMemsetAsync(tok, 0x55, (t + 2) * 4, s));
                        CK(cudaMemsetAsync(dest, 0x55, (t + 2) * sizeof(TokenLogprobs), s));
                        if (penal) CK(cudaMemsetAsync(cnt, 0, r * t * 4, s));
                    };
                    Graph g[2];
                    vector<TokenLogprobs> first;
                    for (int a = 0; a < 2; a++) {
                        g[a].init(
                            [&] {
                                for (int start = 0; start < t;) {
                                    int n = 1;
                                    if (a && layout != 2)
                                        while (start + n < t && slot(start + n) == slot(start) + n)
                                            ++n;
                                    SamplingWorkspace ws{};
                                    ws.partial_keys   = w;
                                    ws.group_done     = done;
                                    ws.partial_stride = parts + groups;
                                    auto y            = (BF*)(x + start * u.pitch);
                                    auto c            = cfg + slot(start);
                                    sampling_partial_topk_kernel<<<dim3(parts, n), 256, 0, s>>>(
                                        y, c, r, u.pitch, ws);
                                    sampling_group_finalize_sample_kernel<<<
                                        dim3(groups, n), kSampleMergeThreads, 0, s>>>(
                                        tok + start + 1, c, pos + start, kSamplePurposePrefill, r,
                                        parts, groups, ws);
                                    token_logprobs_kernel<<<n, 1024, 0, s>>>(
                                        y, u.pitch, r, tok + start + 1, c, 0, dest + start + 1);
                                    start += n;
                                }
                            },
                            loops);
                        reset();
                        g[a].run();
                        auto picked = get(tok, t + 2);
                        CHECK(picked[0] == 0x55555555 && picked[t + 1] == 0x55555555);
                        auto got = get(dest, t + 2);
                        for (int i = 0; i < t; i++) {
                            CHECK(picked[i + 1] == expect[i]);
                            int want   = wants[i];
                            auto& item = got[i + 1];
                            if (want < 0) {
                                CHECK(item.count == 0x55555555);
                                continue;
                            }
                            auto lp = [&](int v) {
                                return double(unpack(u.x[i * u.pitch + v])) - u.total[i];
                            };
                            CHECK(item.count == want && close_logp(item.sampled, lp(expect[i])));
                            for (int j = 0; j < want; ++j) {
                                CHECK(item.ids[j] == u.best[i][j]);
                                CHECK(close_logp(item.values[j], lp(item.ids[j])));
                            }
                        }
                        if (penal) {
                            auto h = get(cnt, t * r);
                            for (int i = 0; i < t; i++)
                                for (int j = 0; j < r; j++)
                                    CHECK(h[i * r + j] == (j == expect[i] ? loops : 0));
                            CHECK(get(ready, 2) == vector<unsigned>({17, 0}));
                        }
                        CHECK(got[0].count == 0x55555555 && got[t + 1].count == 0x55555555);
                        if (!a)
                            first = got;
                        else
                            CHECK(bytes(got, first));
                    }
                    timing("joint", g[0], g[1], loops, t, reset);
                }
            }
        }
    release(w, done, x, tok, dest, cfg, pos, cnt, msk, ready);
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
    joint();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
