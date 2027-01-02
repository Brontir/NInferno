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

using Key = unsigned long long;

Key mix(Key x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

float draw(int n, int purpose) {
    auto key = mix(Key(seed) ^ (Key(n) * 0xD1B54A32D192ED03ull));
    return float(mix(key ^ (Key(purpose) << 21)) >> 40) / 16777216.0f;
}

void test() {
    constexpr int N = 256, rows = 131072, parts = rows / 512, groups = parts / 32;
    auto x = alloc<BF>(2 * rows);
    CK(cudaMemset(x, 0, 4 * rows));
    auto d = alloc<int>(1), ids = alloc<int>(16), extent = alloc<int>(1), out = alloc<int>(8),
         saved   = alloc<int>(N * 8);
    auto q       = alloc<float>(16);
    auto cfg     = alloc<SamplingConfig>(1);
    auto keys    = alloc<Key>(2 * (parts + groups) * 64);
    auto ids_out = alloc<int>(2 * 64 + 32);
    auto probs   = alloc<float>(2 * 64);
    SamplingWorkspace ws{};
    ws.partial_keys               = keys;
    ws.partial_stride             = parts + groups;
    ws.dist_idx                   = ids_out;
    ws.dist_prob                  = probs;
    ws.dist_support               = ids_out + 128;
    ws.group_done                 = ids_out + 132;
    ws.speculative_finalize_count = ids_out + 136;
    for (int n : {1, 5, 16, 20, 31, 32, 33, 40, 48, 63, 64})
        for (int mode = 0; mode < 3; mode++) {
            if (mode == 2 && n < 16) continue;
            cell(rows, 1, 1, mode, n);
            vector<int> candidates(16);
            std::iota(candidates.begin(), candidates.end(), 100);
            if (mode == 2)
                for (int j = 1; j < 16; j++) candidates[j] = j - 1;
            up(d, vector<int>{100});
            up(ids, candidates);
            up(extent, vector<int>{mode ? 1 : 0});
            up(q, vector<float>(16, 1.f / 16));
            SamplingConfig cf{};
            cf.temperature = 1;
            cf.top_k       = n;
            cf.seed        = seed;
            up(cfg, vector<SamplingConfig>{cf});
            CK(cudaDeviceSynchronize());
            vstock::speculative_sampling_partial_topk_kernel<<<dim3(parts, 2), 256, 0, s>>>(
                x, d, extent, cfg, rows, rows, 2, 1, ws, 0, {});
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(s));
            Graph g[2];
            auto reset    = [&] { CK(cudaMemsetAsync(out, 0, 32, s)); };
            int old_wrong = 0, new_wrong = 0, wide = 0;
            for (int j = 0; j < 2; j++) {
                auto one = [&] {
#define FIN(V)                                                                                     \
    V::speculative_sampling_group_finalize_kernel<true, false>                                     \
        <<<dim3(groups, 2), 1024, 0, s>>>(out, d, ids, q, extent, out, out + 1, out + 2, out + 4,  \
                                          out + 5, cfg, rows, 2, parts, groups, ws, 0, {})
                    if (j)
                        FIN(vfullcdf);
                    else
                        FIN(vstock);
#undef FIN
                };
                reset();
                Graph audit;
                audit.init([&] {
                    for (int z = 0; z < N; z++) {
                        one();
                        CK(cudaMemcpyAsync(saved + 8 * z, out, 32, cudaMemcpyDeviceToDevice, s));
                    }
                });
                audit.run();
                auto state = get(saved, N * 8);
                for (int z = 0; z < N; z++) {
                    int* p = state.data() + z * 8;
                    CHECK(p[0] == z + 1 && p[1] == p[2] && p[3] == 0 && p[4] == 1 && p[5] == 0);
                    int start = mode == 2 ? 15 : 0;
                    int want  = start + int(draw(z + 1, mode ? kSamplePurposeSpeculativeCorrection
                                                             : kSamplePurposeSpeculativeBonus) *
                                           (n - start));
                    if (j) {
                        new_wrong += p[1] != want;
                        wide += p[1] >= 32;
                    } else
                        old_wrong += p[1] != want;
                }
                g[j].init(one, 8);
            }
            fprintf(stderr, "case=%s old_errors=%d new_errors=%d upper_ids=%d draws=%d\n",
                    label.c_str(), old_wrong, new_wrong, wide, N);
            CHECK(new_wrong == 0);
            if (n <= 32)
                CHECK(old_wrong == 0);
            else
                CHECK(old_wrong > 0 && wide > 0);
            timing("fullcdf", g[0], g[1], 8, N, reset);
        }
    release(x, d, ids, extent, out, saved, q, cfg, keys, ids_out, probs);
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
    test();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
