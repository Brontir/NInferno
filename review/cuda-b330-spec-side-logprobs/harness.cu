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

void runrows() {
    constexpr int maxn = 262144 * 128;
    auto x             = alloc<uint16_t>(maxn);
    auto tok           = alloc<int>(128);
    auto dest          = alloc<TokenLogprobs>(130);
    for (int rows : {257, 131072, 151936, 248077, 262144}) {
        const int count = rows == 257 ? 32 : 128;
        Unit u          = make_data(rows, count, rows == 257 ? 5 : 0, false);
        up(x, u.x);
        up(tok, u.picked);
        for (int n : {1, 2, 4, 8})
            for (int width : {4, 8, 16})
                for (int kind = 0; kind <= 4; ++kind) {
                    if (n * width > count || (kind == 4 && n < 2)) continue;
                    for (int top : {0, 1, 5, 20}) {
                        if (kind == 4 && top != 5) continue;
                        int size = n * width;
                        TokenLogprobWindow window{};
                        window.count = n;
                        int audits   = 0;
                        for (int row = 0; row < n; row++) {
                            int len   = kind == 0 ? width : 2 + (row * 31) % std::max(1, width - 2);
                            bool side = kind == 2 || (kind == 3 && row % 2 == 0);
                            int ask   = kind == 4 ? (row % 4 == 0   ? 0
                                                     : row % 4 == 1 ? 20
                                                     : row % 4 == 2 ? -1
                                                                    : 5)
                                                  : top;
                            window.requests[row] = {len, side ? width - 1 : len - 1, ask};
                            if (ask >= 0) audits += len * (ask + 1);
                        }
                        cell(rows, n, width, kind, top);
                        int loops   = 2;
                        bool direct = true;
                        for (int i = 0; i < n; ++i) {
                            auto q = window.requests[i];
                            direct &= q.alternatives == window.requests[0].alternatives &&
                                      q.last_column + 1 == q.produced;
                        }
                        Graph g[2];
                        g[0].init(
                            [&] {
                                const auto emit = [&](int row, int pos, int col, int extent) {
                                    int a = row * width;
                                    vstock::token_logprobs_kernel<<<extent, 1024, 0, s>>>(
                                        (BF*)x + (a + col) * u.pitch, u.pitch, rows, tok + a + pos,
                                        nullptr, window.requests[row].alternatives,
                                        dest + 1 + a + pos);
                                };
                                for (int i = 0; i < n;) {
                                    int j  = i + 1;
                                    auto q = window.requests[i];
                                    while (j < n &&
                                           q.alternatives == window.requests[j].alternatives)
                                        j++;
                                    if (q.alternatives >= 0) emit(i, 0, 0, (j - i) * width);
                                    i = j;
                                }
                                for (int i = 0; i < n; i++) {
                                    auto q = window.requests[i];
                                    if (q.alternatives >= 0 && q.last_column + 1 != q.produced)
                                        emit(i, q.produced - 1, q.last_column, 1);
                                }
                            },
                            loops);
                        g[1].init(
                            [&] {
                                if (direct)
                                    vlogside::token_logprobs_kernel<<<size, 1024, 0, s>>>(
                                        (BF*)x, u.pitch, rows, tok, nullptr,
                                        window.requests[0].alternatives, dest + 1);
                                else
                                    vlogside::token_logprobs_kernel<<<dim3(width, n), 1024, 0, s>>>(
                                        (BF*)x, u.pitch, rows, tok, nullptr, window, dest + 1);
                            },
                            loops);
                        vector<TokenLogprobs> stock;
                        for (int arm = 0; arm < 2; arm++) {
                            CK(cudaMemsetAsync(dest, 0xaa, (size + 2) * sizeof(TokenLogprobs), s));
                            g[arm].run();
                            auto got = get(dest, size + 2);
                            if (!arm) stock = got;
                            TokenLogprobs empty;
                            std::memset(&empty, 0xaa, sizeof(empty));
                            for (int j = -1; j <= size; j++) {
                                auto& v          = got[j + 1];
                                const auto blank = [&] {
                                    CHECK(!std::memcmp(&v, &empty, sizeof(v)));
                                };
                                if (j < 0 || j == size) {
                                    blank();
                                    continue;
                                }
                                auto q = window.requests[j / width];
                                if (q.alternatives < 0) {
                                    blank();
                                    continue;
                                }
                                if (j % width >= q.produced) {
                                    if (arm && !direct) blank();
                                    continue;
                                }
                                CHECK(!std::memcmp(&v, &stock[j + 1], sizeof(v)));
                                int c      = j % width == q.produced - 1
                                                 ? j / width * width + q.last_column
                                                 : j;
                                auto score = [&](int id) -> double {
                                    return id < 0
                                               ? -INFINITY
                                               : double(rawv(u.x[u.pitch * c + id])) - u.total[c];
                                };
                                CHECK(v.count == q.alternatives);
                                CHECK(close_logp(v.sampled, score(u.picked[j])));
                                for (int p = 0; p < v.count; p++) {
                                    CHECK(v.ids[p] == u.best[c][p]);
                                    CHECK(close_logp(v.values[p], score(v.ids[p])));
                                }
                            }
                        }
                        if (rows >= 131072) timing("logside", g[0], g[1], loops, audits, [] {});
                    }
                }
    }
    release(x, tok, dest);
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
    runrows();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
