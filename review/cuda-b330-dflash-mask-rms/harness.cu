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
    const bool join = true;
    const int slots = 512, maxRows = 262144, maxD = 8192, count = 128;
    auto ids    = alloc<int>(count);
    auto codes  = alloc<byte_t>(size_t(maxRows) * maxD * (join ? 2 : 1));
    auto high   = alloc<byte_t>(size_t(maxRows) * maxD / 4);
    auto scales = alloc<uint16_t>(size_t(maxRows) * maxD / 32);
    auto carry  = alloc<uint16_t>(128 * maxD);
    auto output = alloc<uint16_t>(2 * count * maxD + 64);
    vector<uint16_t> hidden(128 * maxD);
    for (auto& c : hidden) c = pack(float(int(rng() % 2048) - 1024) / 512.f);
    up(carry, hidden);
    for (int fmt = 0; fmt < 4; ++fmt) {
        const bool dense = fmt == 0, q6 = fmt == 1, q8 = fmt == 2, fp = fmt == 3;
        if (!join && fmt != (tag == "six" ? 1 : tag == "fpwide" ? 3 : 2)) continue;
        for (int d : {2048, 2304, 2560, 2816, 3072, 3584, 4096, 5120, 5376, 6144, 8192}) {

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
            auto *wa = alloc<uint16_t>(d), *wb = alloc<uint16_t>(d);
            vector<uint16_t> aa(d), bb(d);
            for (auto& v : aa) v = pack(float(int(rng() % 2048) - 1024) / 1024.f);
            for (auto& v : bb) v = pack(float(int(rng() % 2048) - 1024) / 1024.f);
            up(wa, aa);
            up(wb, bb);
            auto lens = alloc<int>(8), valid = alloc<int>(8), outids = alloc<int>(128),
                 pos = alloc<int>(128);
            for (int width : {2, 4, 8, 12, 16})
                for (int b : {1, 2, 4, 8})
                    for (int mode = 0; mode < 2; mode++) {
                        cell(d, fmt, width, mode, b);
                        int t = width * b, n = d * t;
                        float eps = mode ? 1.e-5f : 1.e-6f;
                        vector<int> v(b), len(b), active(b);
                        for (int r = 0; r < b; r++) {
                            v[r]      = token(r);
                            len[r]    = 31 + r * 19;
                            active[r] = 1 + int(rng() % width);
                        }
                        int mask = token(slots - 1);
                        up(ids, v);
                        up(lens, len);
                        Tensor A{}, L{}, V{}, I{}, P{}, Y{}, G{}, N{};
                        A.data  = ids;
                        L.data  = lens;
                        V.data  = valid;
                        I.data  = outids;
                        I.ne[0] = width;
                        I.ne[1] = b;
                        P       = I;
                        P.data  = pos;
                        Y.data  = output + 16;
                        Y.ne[0] = d;
                        Y.ne[1] = t;
                        N       = Y;
                        N.data  = output + 16 + n;
                        G.data  = wa;
                        Graph graphs[2];
                        int loops = 12;
                        vector<uint16_t> gold;
                        for (int j = 0; j < 2; j++) {
                            graphs[j].init(
                                [&] {
                                    switch (fp || (!dense && d > 4096) ? 0 : j) {
                                    case 0:
                                        if (dense)
                                            vstock::masked_embedding_dense_launch(A, L, V, mask, w,
                                                                                  I, P, Y, mode, s);
                                        else
                                            vstock::masked_embedding_quant_launch(A, L, V, mask, w,
                                                                                  I, P, Y, mode, s);
                                        vstock::launch_rmsnorm<RmsEpilogue::Plain>(
                                            Y, G, nullptr, N, d, t, eps, true, 1, 0, 0, s);
                                        break;
                                    case 1:
                                        vmshort::masked_rms_launch(A, L, V, mask, w, I, P, Y, G, N,
                                                                   eps, mode, s);
                                        break;
                                    }
                                },
                                loops);
                            up(valid, mode ? vector<int>(b, -1) : active);
                            CK(cudaMemsetAsync(output, 0xab, (n * 2 + 32) * 2, s));
                            CK(cudaMemsetAsync(outids, 0xff, 512, s));
                            CK(cudaMemsetAsync(pos, 0xff, 512, s));
                            graphs[j].run();
                            auto y      = get(output, n * 2 + 32);
                            auto gotids = get(outids, 128), gotpos = get(pos, 128),
                                 gotv = get(valid, b);
                            for (int r = 0; r < b; r++)
                                CHECK(gotv[r] == (mode ? width : active[r]));
                            for (int i = 0; i < 128; i++) {
                                int r = i / width, jj = i % width;
                                CHECK(gotids[i] == (i >= t ? -1 : jj ? mask : v[r]));
                                CHECK(gotpos[i] ==
                                      (i >= t
                                           ? -1
                                           : len[r] + (mode ? jj : std::min(jj, active[r] - 1))));
                            }
                            if (!j) {
                                gold = y;
                                for (int a = 0; a < 16; a++)
                                    CHECK(y[a] == 0xabab && y[16 + 2 * n + a] == 0xabab);
                                for (int r = -1; r < b; r++) {
                                    auto src   = table.data() + d * (r < 0 ? slots - 1 : r);
                                    double sum = 0;
                                    for (int k = 0; k < d; k++) {
                                        double a = unpack(src[k]);
                                        sum += a * a;
                                    }
                                    double den = sqrt(sum / d + double(eps));
                                    for (int k = 0; k < d; k++) {
                                        int ix = 16 + (r < 0 ? 1 : r * width) * d + k;
                                        CHECK(y[ix] == src[k]);
                                        double want = unpack(src[k]) * double(unpack(aa[k])) / den;
                                        CHECK(std::abs(unpack(y[ix + n]) - want) <=
                                              .004 * std::abs(want) + 1e-20);
                                    }
                                }
                                for (int i = 0; i < t; i++)
                                    if (i % width)
                                        for (int k = 0; k < d; k++)
                                            CHECK(y[16 + i * d + k] == y[16 + d + k] &&
                                                  y[16 + n + i * d + k] == y[16 + n + d + k]);
                            } else if (y != gold) {
                                for (int i = 0; i < int(y.size()); i++)
                                    if (y[i] != gold[i]) {
                                        fprintf(stderr, "arm=%d i=%d was=%04x new=%04x\n", j, i,
                                                gold[i], y[i]);
                                        break;
                                    }
                                CHECK(y == gold);
                            }
                        }
                        timing("mshort", graphs[0], graphs[1], loops, gold.size(), [] {});
                    }
            release(wa, wb, lens, valid, outids, pos);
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
    ninferno::facts.features.pdl = dev.major >= 9;
    embed(group);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
