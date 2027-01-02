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
using namespace ninferno::ops::detail;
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

void test_forced(BF* w, BF* x) {
    fprintf(stderr, "forced audit\n");
    constexpr int R = 262144, H = 4096, T = 32;
    size_t n  = size_t(R) * H;
    auto best = alloc<int>(R / 16 * T), tmp = alloc<int>(4 + T * 2), slots = alloc<int>(R),
         ids  = alloc<int>(T);
    auto dst  = alloc<uint16_t>(R * T);
    auto cfg  = alloc<SamplingConfig>(T);
    auto mask = alloc<unsigned>(T * R / 32);
    CK(cudaMemset(mask, 0xff, T * R / 8));
    HeadBoundPlanes p{alloc<uint8_t>(n / 2), alloc<uint8_t>(n / 4), alloc<uint8_t>(n / 32),
                      alloc<float>(R)};
    vector<int> id(T);
    std::iota(id.begin(), id.end(), 111);
    up(ids, id);
    CK(cudaDeviceSynchronize());
    for (auto [r, h] : vector<std::pair<int, int>>{
             {248320, 2048}, {262144, 3840}, {262144, 2816}, {196608, 4096}, {4088, 1088}}) {
        p.groups = h / 64;
        vstock::head_bound_kernel<<<r / 8, 256, 0, s>>>(w, r, h, p);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(s));
        for (int t : {1, 4, 8, 16, 24, 32})
            for (int mode = 0; mode < 9; mode++) {
                bool bench = r > 4096 && (mode <= 2 || (mode == 4 && t == 8));
                if (!bench && (r > 4096 || (t != 4 && t != 24))) continue;
                cell(r, h, t, mode);
                PrunedHeadCall a{};
                a.rows    = r;
                a.k       = h;
                a.columns = t;
                a.turns   = head_bound_turns(r);
                a.best    = best;
                a.hidden  = x;
                a.kept    = slots;
                a.logits  = dst;
                a.head.k = a.copy.k = h;
                a.head.rows = a.copy.rows = r;
                a.head.codes              = (uint8_t*)w;
                a.errors                  = p.errors;
                a.copy.codes              = p.codes;
                a.copy.high               = p.high;
                a.copy.scales             = p.scales;
                a.copy.groups_per_row     = h / 64;
                a.reading.configs         = cfg;
                a.reading.ids             = ids;
                a.reading.lane_columns    = 1;
                a.reading.token_domain    = mode == 6 ? r / 3 : r - 7;
                a.rest                    = tmp;
                a.pause                   = tmp + 1;
                a.credit                  = reinterpret_cast<float*>(tmp + 2);
                a.count                   = tmp + 3;
                a.bars                    = reinterpret_cast<float*>(tmp + 4);
                a.norms                   = a.bars + t;
                a.leaves                  = .475f;
                vector<SamplingConfig> cf(t);
                for (int i = 0; i < t; i++) {
                    auto& c       = cf[i];
                    c.top_k       = t >= 8 ? 64 : 20;
                    c.temperature = .8F;
                    if (mode == 1 || mode == 4 || mode == 6 || (mode == 5 && i > 0)) c.logprobs = 5;
                    if (mode == 2 && i == 0) {
                        c.token_mask       = mask;
                        c.token_mask_words = R / 32;
                    }
                    if (mode == 3) c.frequency_penalty = -.5f;
                    if (mode == 7) c.repetition_penalty = .75f;
                    if (mode == 8) c.presence_penalty = -1.f;
                }
                up(cfg, cf);
                CK(cudaDeviceSynchronize());
                Graph g[2];
                vector<int> state;
                vector<uint16_t> ref;
                for (int j = 0; j < 2; j++) {
                    g[j].init([&] {
                        CK(cudaMemsetAsync(tmp, 0, 16, s));
                        if (mode == 4) CK(cudaMemsetAsync(tmp, 1, 1, s));
                        using Copy = generic::GroupwiseG64Decoder<6>;
                        using Head = generic::Bf16Decoder;
#define FOUR(V)                                                                                    \
    do {                                                                                           \
        if (t <= 8)                                                                                \
            V::head_rows_kernel<Copy, 8, 1><<<(r + 15) / 16, 256, 0, s>>>(a, 1);                   \
        else if (t <= 16)                                                                          \
            V::head_rows_kernel<Copy, 8, 2><<<(r + 15) / 16, 256, 0, s>>>(a, 1);                   \
        else if (r % 16 == 0)                                                                      \
            V::head_rows_kernel<Copy, 4, 4, true><<<r / 16, 128, 0, s>>>(a, 1);                    \
        else                                                                                       \
            V::head_rows_kernel<Copy, 4, 4><<<(r + 15) / 16, 128, 0, s>>>(a, 1);                   \
        V::head_bar_kernel<4><<<t, 256, 0, s>>>(a);                                                \
        V::head_mark_kernel<<<(r + 511) / 512, 128, 0, s>>>(a);                                    \
        if (t <= 8)                                                                                \
            V::head_rows_kernel<Head, 8, 1><<<sm * 8, 256, 0, s>>>(a, 1);                          \
        else if (t <= 16)                                                                          \
            V::head_rows_kernel<Head, 8, 2><<<sm * 8, 256, 0, s>>>(a, 1);                          \
        else                                                                                       \
            V::head_rows_kernel<Head, 8, 4><<<sm * 8, 256, 0, s>>>(a, 1);                          \
    } while (0)
                        if (j)
                            FOUR(vforced);
                        else
                            FOUR(vstock);
#undef FOUR
                    });
                    CK(cudaMemsetAsync(dst, j ? 0x55 : 0xaa, 2 * r * t, s));
                    g[j].run();
                    auto result = get(dst, r * t);
                    auto st     = get(tmp, 4);
                    if (!j) {
                        ref   = result;
                        state = st;
                    }
                    CHECK(state == st);
                    CHECK(ref == result);
                }
                if (mode == 1 || mode == 2 || mode == 3 || mode == 7 || mode == 8)
                    CHECK(state[3] == r - 7);
                if (mode == 4) CHECK(state[3] == -1);
                size_t audited = 0;
                for (int i = 0; i < 64; i++) {
                    int row = rng() % r, column = rng() % t;
                    if ((mode == 0 || mode == 6) && ref[column * r + row] == 0xff7f) continue;
                    int sum = 0;
                    for (int z = 0; z < h; z++)
                        sum += integer_at(row * h + z, seed) * integer_at(column * h + z, seed + 7);
                    CHECK(pack(float(sum) / 4096) == ref[column * r + row]);
                    audited++;
                }
                if (bench) timing("forced", g[0], g[1], 1, audited, [] {});
            }
    }
    release(best, tmp, slots, ids, dst, cfg, mask, p.codes, p.high, p.scales, p.errors);
    fflush(stdout);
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
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    cudaDeviceProp dev{};
    CK(cudaGetDeviceProperties(&dev, 0));
    fprintf(stderr, "device=%s sm=%d%d sms=%d seed=%u trials=%d\n", dev.name, dev.major, dev.minor,
            sm, seed, trials);
    printf("candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_"
           "second,after_second,flip,cold\n");
    flush           = alloc<unsigned>(32 << 20);
    constexpr int n = 262144 * 4096;
    auto w = alloc<BF>(n), x = alloc<BF>(32 * 4096);
    init<<<2048, 256, 0, s>>>(w, n, seed);
    init<<<512, 256, 0, s>>>(x, 32 * 4096, seed + 7);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    test_forced(w, x);
    release(w, x);
    release(flush);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
