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

#include <set>
#include <algorithm>
#include <cmath>
using namespace ninferno;
using namespace ninferno::ops::detail;
using U  = std::uint8_t;
using WC = WeightCodec;

void testg(std::string tag) {
    constexpr int samples = 256, maxd = 6144, maxrows = 262144, maxt = 2048;
    auto codes          = alloc<U>(size_t(maxrows) * maxd / 256 * 192);
    auto high           = alloc<U>(size_t(maxrows) * maxd / 64 * 8);
    auto scales         = alloc<uint16_t>(size_t(maxrows) * maxd / 32);
    auto out            = alloc<uint16_t>(maxt * maxd + 64);
    auto ids            = alloc<int>(maxt);
    const WC variants[] = {WC::GgmlQ4K, WC::GgmlQ5K, WC::GgmlQ6K};
    for (int f = 0; f < 3; f++) {
        if ((tag.find("qsix") == 0) != (f == 2)) continue;
        const int group = 256;
        int nc = f == 0 ? 144 : f == 1 ? 176 : 192, nh = f == 2 ? 16 : 0, ns = 1;
        for (int d : {2048, 2816, 3072, 4096, 5120, 5376, 6144}) {
            const int blocks = d / group;
            const int n      = samples * blocks;
            const int rows   = d == 2816 ? 262144 : 248320;
            vector<U> c(n * nc), h(n * nh);
            vector<uint16_t> sc(n), tab(samples * d);
            for (auto& v : c) v = U(rng());
            for (auto& v : h) v = U(rng() % (f >= 4 ? 16 : 256));
            for (int b = 0; b < n; b++) {
                U *p = c.data() + b * nc, *aux = nh ? h.data() + b * nh : nullptr;
                uint16_t scale = uint16_t(0x2800 + rng() % 5120);
                float mul      = std::ldexp(float(1024 + (scale & 1023)), (scale >> 10) - 25);
                if (b % 11 == 0) {
                    mul = -mul;
                    scale |= 0x8000;
                }
                sc[b]       = scale;
                uint16_t mi = uint16_t(0x2800 + rng() % 5120);
                float minv  = std::ldexp(float(1024 + (mi & 1023)), (mi >> 10) - 25);
                if (f < 2) {
                    p[0] = scale & 255;
                    p[1] = scale >> 8;
                    p[2] = mi & 255;
                    p[3] = mi >> 8;
                }
                for (int k = 0; k < group; k++) {
                    int q = 0;
                    if (f == 2) {
                        const int l = k % 32, section = k % 128 / 32, half = k / 128;
                        q = ((p[half * 64 + l + 32 * (section % 2)] >> (4 * (section / 2))) & 15) +
                            16 * ((p[128 + half * 32 + l] >> (2 * section)) & 3) - 32;
                        tab[b * group + k] = pack((mul * int(int8_t(aux[k / 16]))) * float(q));
                        continue;
                    } else {
                        const int sb = k / 32;
                        int scale = sb < 4 ? p[4 + sb] & 63 : (p[8 + sb] & 15) + 16 * (p[sb] >> 6);
                        int minimum =
                            sb < 4 ? p[8 + sb] & 63 : (p[8 + sb] >> 4) + 16 * (p[4 + sb] >> 6);
                        q = (p[(f ? 48 : 16) + 32 * (sb / 2) + k % 32] >> (4 * (sb % 2))) & 15;
                        if (f) q += 16 * ((p[16 + k % 32] >> sb) & 1);
                        tab[b * group + k] = pack(std::fma(mul * scale, float(q), -minv * minimum));
                        continue;
                    }
                    tab[b * group + k] = pack(q * mul);
                }
            }
            auto token = [&](int i) { return i < samples / 2 ? i : rows - samples + i; };
            for (int b : {0, samples / 2}) {
                CK(cudaMemcpyAsync(codes + size_t(token(b)) * blocks * nc,
                                   c.data() + b * blocks * nc, size_t(n / 2) * nc,
                                   cudaMemcpyHostToDevice, s));
                if (nh)
                    CK(cudaMemcpyAsync(high + size_t(token(b)) * blocks * nh,
                                       h.data() + b * blocks * nh, size_t(n / 2) * nh,
                                       cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(scales + size_t(token(b)) * blocks * ns,
                                   sc.data() + b * blocks * ns, size_t(n / 2) * ns * 2,
                                   cudaMemcpyHostToDevice, s));
            }
            CK(cudaStreamSynchronize(s));
            generic::GemmArgs a{};
            a.k              = d;
            a.groups_per_row = blocks;
            a.codes          = codes;
            a.high           = nh ? high : nullptr;
            a.scales         = (U*)scales;
            int threshold    = (1023 + d / 1024) / (d / 1024);
            std::set<int> counts{1,   32,   64,   128,  256,           384,       512,
                                 768, 1024, 1536, 2048, threshold - 1, threshold, threshold + 1};
            for (int t : counts)
                for (int mode = 0; mode < 3; mode++) {
                    if (mode == 2 && t != threshold && t != 512) continue;
                    int off  = mode == 2 ? 18 : 16;
                    int size = t * d;
                    cell(d, f, t, mode, off);
                    vector<int> v(t);
                    vector<uint16_t> expected(size);
                    for (int j = 0; j < t; j++) {
                        int r = j == 0      ? samples - 1
                                : j == 1    ? 0
                                : mode == 1 ? 31
                                            : int(rng() % samples);
                        v[j]  = token(r);
                        std::copy_n(tab.data() + r * d, d, expected.data() + j * d);
                    }
                    up(ids, v);
                    int loops = t < 32 ? 32 : t < 256 ? 8 : 4;
                    Graph g[2];
                    for (int z = 0; z < 2; z++) {
                        g[z].init(
                            [&] {
#define G(P)                                                                                       \
    CHECK(P::launch_packed(ids, a, variants[f], (BF*)(out + off), t, s,                            \
                           std::make_index_sequence<kFormatFacts.size()>{}))
                                if (!z)
                                    G(vstock);
                                else if (tag == "qpair")
                                    G(vqpair);
#undef G
                            },
                            loops);
                        CK(cudaMemsetAsync(out, 0xcc, (size + 64) * 2, s));
                        g[z].run();
                        auto got = get(out, size + 64);
                        for (int i = 0; i < off; i++) CHECK(got[i] == 0xcccc);
                        for (int i = off + size; i < size + 64; i++) CHECK(got[i] == 0xcccc);
                        if (!std::equal(expected.begin(), expected.end(), got.begin() + off)) {
                            for (int k = 0; k < size; k++)
                                if (got[off + k] != expected[k]) {
                                    fprintf(stderr, "mismatch at %d got=%x expected=%x\n", k,
                                            got[off + k], expected[k]);
                                    break;
                                }
                            CHECK(false);
                        }
                        CHECK(get(ids, t) == v);
                    }
                    timing(tag.c_str(), g[0], g[1], loops, size, [] {});
                }
        }
    }
    release(codes, high, scales, out, ids);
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
    testg(group);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
