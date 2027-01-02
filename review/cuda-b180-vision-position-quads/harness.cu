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

using Pair = __nv_bfloat162;

template <int P, int T>
void viscall(BF* table, int* ix, float* w, BF* bias, BF* x, int d, int n) {
    using V    = Bf16PairPack<P>;
    int groups = d / (2 * P);
    vvis::vision_pos_embed_add_bias_kernel<P>
        <<<dim3((groups + T - 1) / T, std::min(n, 65535)), T, 0, s>>>(
            (const V*)table, ix, w, (const V*)bias, (V*)x, groups, n);
}

void vision() {
    constexpr int maxd = 1536, maxn = 8192, side = 48;
    auto xf    = alloc<BF>(maxd * maxn + 8);
    auto raw   = alloc<uint16_t>(maxd * maxn);
    auto table = alloc<BF>(maxd * side * side), bias = alloc<BF>(maxd);
    auto ix = alloc<int>(4 * maxn);
    auto w  = alloc<float>(4 * maxn);
    vector<uint16_t> ht(maxd * side * side), hb(maxd), hx(maxd * maxn);
    std::mt19937 host(seed);
    for (auto* a : {&ht, &hb, &hx})
        for (auto& x : *a) x = pack(float(int(host() % 4095) - 2047) / 1024.f);
    up((uint16_t*)table, ht);
    up((uint16_t*)bias, hb);
    up(raw, hx);
    auto one = [&](int d, int h, int width, int mode, int shift, bool bench) {
        int n = h * width;
        cell(d, h, width, mode, shift);
        auto x = xf + shift;
        vector<int> index(n * 4);
        vector<float> weight(n * 4);
        for (int p = 0; p < n; p++) {
            int block = p / 4;
            int gy = block / (width / 2) * 2 + (p >> 1 & 1), gx = block % (width / 2) * 2 + (p & 1);
            float y = gy * float(side - 1) / (h - 1), z = gx * float(side - 1) / (width - 1);
            for (int j = 0; j < 4; j++) {
                int y1   = std::min(side - 1, int(y) + (j >> 1)),
                    x1   = std::min(side - 1, int(z) + (j & 1));
                float fy = y - int(y), fx = z - int(z);
                index[4 * p + j]  = mode == 1   ? host() % (side * side)
                                    : mode == 2 ? 7
                                                : y1 * side + x1;
                weight[4 * p + j] = (j >> 1 ? fy : 1.f - fy) * (j & 1 ? fx : 1.f - fx);
            }
        }
        up(ix, index);
        up(w, weight);
        CK(cudaDeviceSynchronize());
        Graph g[2];
        vector<uint16_t> before;
        auto reset  = [&] { CK(cudaMemcpyAsync(x, raw, n * d * 2, cudaMemcpyDeviceToDevice, s)); };
        bool active = d >= 512 && n >= 256 && d % 8 == 0 && shift == 0;
        for (int j = 0; j < 2; j++) {
            g[j].init([&] {
                if (j == 0)
                    vstock::vision_pos_embed_add_bias_kernel<<<
                        dim3((d / 2 + 127) / 128, std::min(n, 65535)), 128, 0, s>>>(
                        (Pair*)table, ix, w, (Pair*)bias, (Pair*)x, d / 2, n);
                else if (!active)
                    viscall<1, 128>(table, ix, w, bias, x, d, n);
                else
                    viscall<2, 128>(table, ix, w, bias, x, d, n);
            });
            reset();
            g[j].run();
            auto got = get((uint16_t*)x, d * n);
            if (j == 0) {
                before = got;
                for (int i = 0; i < d * n; i++) {
                    double expected = unpack(pack(unpack(hx[i]) + unpack(hb[i % d])));
                    for (int c = 0; c < 4; c++) {
                        int at = i / d * 4 + c;
                        expected += double(unpack(ht[index[at] * d + i % d])) * weight[at];
                    }
                    CHECK(std::abs(unpack(got[i]) - expected) <=
                          1.e-5 + .00395 * std::abs(expected));
                }
            } else
                CHECK(before == got);
        }
        if (bench) {
            rng.discard(trials);
            timing("vis21", g[0], g[1], 1, d * n, reset);
            rng.discard(2 * trials);
        }
    };
    for (int d : {128, 1024, 1152, 1534})
        for (int shift : {0, 2, 4}) one(d, 16, 24, 2, shift, false);
    for (int d : {1024, 1152, 1280, 1536})
        for (int h : {8, 16, 24, 32, 48, 64})
            for (int mode : {0, 1}) {
                one(d, h, h, mode, 0, true);
                if (h == 24 || h == 64) one(d, h, h * 2, mode, 0, true);
            }
    release(xf, raw, table, bias, ix, w);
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
    vision();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
