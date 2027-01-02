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
using namespace ninferno;
using byte_t = std::uint8_t;

float fp8(int x) {
    int exp = (x >> 3) & 15, frac = x & 7;
    return std::ldexp(float(exp ? frac + 8 : frac), std::max(1, exp) - 10) * (x & 128 ? -1.f : 1.f);
}

void embed(std::string tag) {
    const bool join = tag.find("spread") == 0;
    const int slots = 512, maxRows = 262144, maxD = 6144, count = 3072;
    auto ids    = alloc<int>(count);
    auto codes  = alloc<byte_t>(size_t(maxRows) * maxD * (join ? 2 : 1));
    auto high   = alloc<byte_t>(size_t(maxRows) * maxD / 4);
    auto scales = alloc<uint16_t>(size_t(maxRows) * maxD / 32);
    auto carry  = alloc<uint16_t>(8 * maxD);
    auto output = alloc<uint16_t>(count * maxD + 64);
    vector<uint16_t> hidden(8 * maxD);
    for (auto& c : hidden) c = uint16_t(rng());
    up(carry, hidden);
    for (int fmt = 0; fmt < 4; ++fmt) {
        const bool dense = fmt == 0, q6 = fmt == 1, q8 = fmt == 2, fp = fmt == 3;
        const bool compact = tag == "compact";
        if (!q8 && (!compact || !q6)) continue;
        for (int d : {512, 768, 1024, 1152, 1280, 1536, 1792, 1920, 2048, 2560, 2816, 3072, 3584,
                      4096, 5120, 5376, 6144}) {
            if (compact ? d > 2048 : d < 2048) continue;
            if (fp && d != 5120) continue;
            if (tag == "octet" && d != 2048) continue;
            if (tag.find("text") == 0 && d != 5120) continue;
            int rows = d == 2816 || d == 5376 ? 262144 : 248320;
            int nc   = dense ? d * 2 : q6 ? d / 2 : d;
            int ns   = fp ? 1 : d / (q6 ? 64 : 32);
            vector<byte_t> lo(slots * nc), hi(slots * d / 4);
            vector<uint16_t> sc(slots * ns), table(slots * d);
            for (auto& x : lo) {
                x = byte_t(rng());
                if (fp && (x & 127) == 127) x -= 1;
            }
            for (auto& x : hi) x = byte_t(rng());
            for (auto& x : sc)
                x = fp ? pack(float(1 + rng() % 127) / 64.f) : uint16_t(0x2c00u + (rng() % 3072));
            for (int i = 0; i < slots * d; i++) {
                int row = i / d;
                if (dense) {
                    table[i] = pack(float(int(rng() % 2048) - 1024) / 512);
                    std::memcpy(&lo[2 * i], &table[i], 2);
                    continue;
                }
                const auto sb = sc[i / (d / ns)];
                const float scale =
                    fp ? unpack(sb) : std::ldexp(float(1024 + (sb & 1023)), (sb >> 10) - 25);
                float v;
                if (fp)
                    v = fp8(lo[i]);
                else if (q8)
                    v = lo[i] < 128 ? lo[i] : int(lo[i]) - 256;
                else {
                    int q = (lo[i / 2] >> ((i & 1) * 4)) & 15;
                    q |= ((hi[i / 4] >> ((i & 3) * 2)) & 3) << 4;
                    v = q < 32 ? q : q - 64;
                }
                table[i] = pack(v * scale);
            }
            auto token = [&](int i) { return i < slots / 2 ? i : rows - slots + i; };
            for (int b : {0, slots / 2}) {
                CK(cudaMemcpyAsync(codes + size_t(token(b)) * nc, lo.data() + b * nc,
                                   size_t(slots / 2) * nc, cudaMemcpyHostToDevice, s));
                if (q6)
                    CK(cudaMemcpyAsync(high + size_t(token(b)) * d / 4, hi.data() + b * d / 4,
                                       size_t(slots / 2) * d / 4, cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(scales + size_t(token(b)) * ns, sc.data() + b * ns,
                                   size_t(slots / 2) * ns * 2, cudaMemcpyHostToDevice, s));
            }
            CK(cudaStreamSynchronize(s));
            Weight w{};
            w.n = rows;
            w.k = w.padded_shape[1] = d;
            w.qtype                 = dense ? QType::BF16
                                      : q6  ? QType::Q6_G64_FP16
                                      : q8  ? QType::Q8_G32_FP16
                                            : QType::FP8_E4M3FN_ROW_BF16;
            w.qdata                 = codes;
            w.qhigh                 = q6 ? high : nullptr;
            w.scales                = scales;
            int threshold = compact ? (511 + d / 512) / (d / 512) : (1023 + d / 1024) / (d / 1024);
            int bound     = (2047 + d / 1024) / (d / 1024);
            vector<int> counts{
                1,         8,   64,  128, threshold - 1, threshold, threshold + 1, bound - 1, bound,
                bound + 1, 256, 384, 512, 768,           1024,      1536,          2048,      3072};
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
            for (int t : counts) {
                if (join && (t > 8 || t == 6 || t == 7)) continue;
                int n = d * t * (join ? 2 : 1);
                for (int m = 0; m < (join ? 2 : 3); ++m) {
                    if (m == 2 && t != 1 && t != threshold && t != 512) continue;
                    int off    = 16 + (m == 2 ? (fp || d == 2048 ? 2 : 1) : 0);
                    float gain = join && m == 1 ? std::sqrt(float(d)) : 1.f;
                    cell(d, fmt, t, m, gain == 1.f ? 0 : 1);
                    vector<int> v(t);
                    vector<uint16_t> expected(n);
                    for (int j = 0; j < t; j++) {
                        int i = j == 0   ? slots - 1
                                : j == 1 ? 0
                                : m == 1 ? slots - 1
                                         : int(rng() % slots);
                        v[j]  = token(i);
                        if (!join)
                            std::copy_n(&table[i * d], d, expected.data() + j * d);
                        else
                            for (int k = 0; k < d; k++) {
                                expected[2 * j * d + k]     = pack(unpack(table[i * d + k]) * gain);
                                expected[2 * j * d + d + k] = hidden[j * d + k];
                            }
                    }
                    up(ids, v);
                    Tensor input{}, out{}, h{};
                    input.data  = ids;
                    input.ne[0] = t;
                    input.dtype = DType::I32;
                    h.data      = carry;
                    h.ne[0]     = d;
                    h.ne[1]     = t;
                    out.data    = output + off;
                    out.ne[0]   = join ? 2 * d : d;
                    out.ne[1]   = t;
                    Graph g[2];
                    int loops = t <= 32 ? 64 : t <= 256 ? 12 : 4;
                    for (int j = 0; j < 2; j++) {
                        g[j].init(
                            [&] {
#define GATHER(P)                                                                                  \
    do {                                                                                           \
        if (join)                                                                                  \
            P::embed_with_hidden_launch(input, w, h, gain, out, s);                                \
        else if (q6)                                                                               \
            P::embed_gather_q6_launch(input, w, out, s);                                           \
        else if (q8)                                                                               \
            P::embed_gather_q8_launch(input, w, out, s);                                           \
        else                                                                                       \
            P::embed_gather_fp8_launch(input, w, out, s);                                          \
    } while (0)
                                if (!j)
                                    GATHER(vstock);
                                else if (tag == "signedlarger")
                                    GATHER(vsignedlarger);
                                else
                                    CHECK(false);
#undef GATHER
                            },
                            loops);
                        CK(cudaMemsetAsync(output, 0xac, (n + 64) * 2, s));
                        g[j].run();
                        auto y = get(output, n + 64);
                        for (int a = 0; a < off; a++) CHECK(y[a] == 0xacac);
                        for (int a = off + n; a < n + 64; a++) CHECK(y[a] == 0xacac);
                        if (!std::equal(expected.begin(), expected.end(), y.begin() + off)) {
                            for (int a = 0; a < n; a++)
                                if (y[off + a] != expected[a]) {
                                    fprintf(stderr, "first=%d arm=%d got=%x expected=%x\n", a, j,
                                            y[off + a], expected[a]);
                                    break;
                                }
                            CHECK(false);
                        }
                        CHECK(get(ids, t) == v);
                        if (join) CHECK(get(carry, hidden.size()) == hidden);
                    }
                    timing(tag.c_str(), g[0], g[1], loops, n, [] {});
                }
            }
        }
    }
    release(ids, codes, high, scales, carry, output);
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
    embed(group);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
