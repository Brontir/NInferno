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

void tops() {
    constexpr int N = 262144, T = 1024;
    auto x = alloc<uint16_t>(N * T);
    auto y = alloc<int>(64 * T + 2);
    auto z = alloc<float>(64 * T + 2);
    auto d = alloc<float>(64 * T + 2);
    for (int r : {17, 255, 256, 257, 32768, 131072, 151936, 202048, 248077, 248320, 262144}) {
        int pitch = (r + 63) & ~63;
        for (int mode = 0; mode < 5; mode++) {
            constexpr int copy = 8;
            vector<uint16_t> data(copy * pitch, 0x7f7f);
            vector<int> truth(copy * 64, -1);
            vector<double> lp(copy * 64, -INFINITY);
            for (int col = 0; col < copy; col++) {
                std::mt19937 host(seed + 7 * col + 17 * r + 11 * mode);
                std::normal_distribution<float> normal(0, 3.8f);
                uint16_t* p = data.data() + col * pitch;
                for (int i = 0; i < r; i++) {
                    float val = normal(host);
                    if (mode == 1) val = 4.f;
                    if (mode == 2) val = i % 256 == col ? 25.f + float(i) / r : val;
                    if (mode == 3 && i < col + 1) val = 72.f;
                    if (mode == 4 && i % 4093 == col) val = 12.f + float(i % 111) * .125f;
                    p[i] = pack(val);
                }
                vector<int> order(r);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(
                    order.begin(), order.begin() + std::min(r, 64), order.end(), [&](int a, int b) {
                        return unpack(p[a]) == unpack(p[b]) ? a < b : unpack(p[a]) > unpack(p[b]);
                    });
                float m    = unpack(p[order[0]]);
                double sum = 0;
                for (int i = 0; i < r; i++) sum += std::exp(double(unpack(p[i])) - m);
                double lse = m + std::log(sum);
                for (int j = 0; j < std::min(r, 64); j++)
                    if (unpack(p[order[j]]) >= m - 30.f) {
                        truth[col * 64 + j] = order[j];
                        lp[col * 64 + j]    = unpack(p[order[j]]) - lse;
                    }
            }
            up(x, data);
            int maxcols = r < 65536 ? 16 : 1024;
            for (int n = copy; n < maxcols; n *= 2)
                CK(cudaMemcpyAsync(x + pitch * n, x, pitch * n * 2, cudaMemcpyDeviceToDevice, s));
            for (int c : {1, 16, 128, 1024})
                for (int k : {1, 8, 32, 64}) {
                    if (c > maxcols || k > r) continue;
                    if (c == 1024 && k != 32 && (r != 248077 || mode != 0)) continue;
                    if (c == 1024 && mode != 0 && r != 248077 && r != 131072) continue;
                    if (c == 128 && k != 32 && r != 131072) continue;
                    if (c == 1 && r != 131072 && r != 248077) continue;
                    int slots = c * k;
                    int loops = 1;
                    cell(r, pitch, c, mode, k);
                    Graph g[2];
                    vector<int> old;
                    vector<float> prior;
                    for (int a = 0; a < 2; a++) {
                        auto fn =
                            a ? (r >= 65536 && c >= 128 ? vslab::logprob_topk_kernel<256, true>
                                                        : vslab::logprob_topk_kernel<256, false>)
                              : vstock::logprob_topk_kernel<256>;
                        g[a].init([&] { fn<<<c, 256, 0, s>>>((BF*)x, r, pitch, k, y + 1, z + 1); });
                        CK(cudaMemsetAsync(y, 0x55, (slots + 2) * 4, s));
                        CK(cudaMemsetAsync(z, 0x66, (slots + 2) * 4, s));
                        g[a].run();
                        auto got = get(y, slots + 2);
                        auto out = get(z, slots + 2);
                        CHECK(got[0] == 0x55555555 && got.back() == got.front());
                        CHECK(get((int*)z, 1)[0] == 0x66666666 &&
                              get((int*)z + slots + 1, 1)[0] == 0x66666666);
                        if (!a) {
                            prior = out;
                            old   = got;
                        }
                        for (int i = 0; i < slots; i++) {
                            int t = ((i / k) % copy) * 64 + i % k;
                            if (a || mode != 1 || r <= 1024)
                                CHECK(got[i + 1] == truth[t]);
                            else
                                CHECK(got[i + 1] >= 0 && got[i + 1] < r);
                            if (mode != 1 || r <= 1024) CHECK(old[i + 1] == got[i + 1]);
                            CHECK(close_logp(out[i + 1], lp[t]));
                        }
                        CHECK(bytes(prior, out));
                    }
                    timing("slab", g[0], g[1], loops, 2 * slots, [] {});
                    if (mode == 0 || mode == 1) {
                        Graph g2[2];
                        for (int a = 0; a < 2; a++) {
                            auto fn = a ? vslab::gather_logprobs_kernel<256>
                                        : vstock::gather_logprobs_kernel<256>;
                            g2[a].init(
                                [&] { fn<<<c, 256, 0, s>>>((BF*)x, r, pitch, k, y + 1, d + 1); });
                            g2[a].run();
                            auto got = get(d + 1, slots);
                            CHECK(std::memcmp(got.data(), prior.data() + 1, slots * 4) == 0);
                        }
                        timing("given", g2[0], g2[1], loops, slots, [] {});
                    }
                }
        }
    }
    release(x, y, z, d);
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
    tops();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
