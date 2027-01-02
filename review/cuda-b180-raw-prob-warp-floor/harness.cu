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

void test_raw(bool fast) {
    auto x    = alloc<uint16_t>(1048576 * 16);
    auto tok  = alloc<int>(16);
    auto dest = alloc<TokenLogprobs>(16);
    auto cfg  = alloc<SamplingConfig>(16);
    for (int r : {1, 7, 20, 127, 128, 129, 1023, 1024, 1025, 4095, 4096, 4097, 8209, 131072, 151936,
                  248077, 262144, 1048576})
        for (int t : {1, 4, 16})
            for (int mode = 0; mode < 7; mode++) {
                bool bench = (r >= 131072 && r <= 262144 && mode <= 4);
                if (!bench && t != 4) continue;
                if (mode > 0 && t > 4) continue;
                if (r == 1048576 && mode > 1 && mode != 3) continue;
                Unit u = make_data(r, t, mode, false);
                up(x, u.x);
                up(tok, u.picked);
                CK(cudaDeviceSynchronize());
                for (int k : {-1, 0, 1, 2, 5, 20, 27}) {
                    if (bench && (k < 0 || k == 2 || k > 20)) continue;
                    int top = std::min(20, std::min(k, r));
                    cell(r, u.pitch, t, mode, k);
                    vector<SamplingConfig> cf(t);
                    for (auto& c : cf) c.logprobs = k;
                    up(cfg, cf);
                    CK(cudaDeviceSynchronize());
                    int loops = bench ? 4 : 1;
                    Graph g[4];
                    vector<TokenLogprobs> ref;
                    for (int a = 0; a < 2; a++) {
                        auto fn =
                            a == 0 ? vstock::token_logprobs_kernel : vribbon::token_logprobs_kernel;
                        g[a].init(
                            [&] {
                                fn<<<t, 1024, 0, s>>>((BF*)x, u.pitch, r, tok,
                                                      t == 1 ? nullptr : cfg, k, dest);
                            },
                            loops);
                        CK(cudaMemsetAsync(dest, 0xaa, t * sizeof(TokenLogprobs), s));
                        g[a].run();
                        auto got = get(dest, t);
                        if (!a) ref = got;
                        if (!bytes(ref, got)) fprintf(stderr, "mismatch impl %d\n", a);
                        CHECK(bytes(ref, got));
                        for (int j = 0; j < t; j++) {
                            if (k < 0) {
                                CHECK(unsigned(got[j].count) == 0xaaaaaaaau);
                                continue;
                            }
                            CHECK(got[j].count == top);
                            const auto score = [&](int id) -> double {
                                return id < 0 ? -INFINITY
                                              : double(rawv(u.x[u.pitch * j + id])) - u.total[j];
                            };
                            CHECK(close_logp(got[j].sampled, score(u.picked[j])));
                            for (int z = 0; z < top; z++) {
                                CHECK(got[j].ids[z] == u.best[j][z]);
                                CHECK(close_logp(got[j].values[z], score(u.best[j][z])));
                            }
                        }
                    }
                    if (!bench) continue;
                    timing(fast ? "brief" : "ribbon", g[0], g[1], loops, t * (top + 1), [] {});
                    rng.discard(trials);
                }
            }
    release(x, tok, dest, cfg);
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
    test_raw(group == "brief");
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
