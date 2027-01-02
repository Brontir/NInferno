#include <cuda_bf16.h>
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
#include <cstring>
using namespace ninferno;
using namespace ninferno::ops::detail;
using Key = std::uint64_t;

struct Entry {
    float x;
    int id;

    bool operator<(const Entry& b) const { return x == b.x ? id < b.id : x > b.x; }

    Key key() const {
        unsigned u;
        std::memcpy(&u, &x, 4);
        return Key(u >> 31 ? ~u : u ^ 0x80000000u) << 32 | unsigned(~id);
    }
};

void heads(std::string tag) {
    constexpr bool proj = 0;
    const int size      = 4096 * 16 * 128 + 8192;
    auto src            = alloc<Key>(size);
    auto mid            = alloc<Key>(size / 16);
    auto last           = alloc<Key>(size / 256);
    auto gotids = alloc<int>(2048 + 32), map = alloc<int>(262144);
    auto gotscores = alloc<float>(2048 + 32);
    auto logits    = alloc<std::uint16_t>(size_t(262144) * 128 + 128);
    vector<int> remap(262144);
    for (int i = 0; i < 262144; i++) remap[i] = 262143 - i;
    up(map, remap);
    auto one = [&](int rows, int cols, int tile, int mode, int valid) {
        cell(rows, cols, tile, mode, valid);
        bool raw      = tile == 16;
        bool remapped = tile == 1024 && mode == 1;
        int off       = mode == 3 ? 1 : 0;
        int groups    = (rows + tile - 1) / tile;
        int count     = groups * cols * 16;
        int patterns  = std::min(4, cols);
        CHECK(count + 128 <= size);
        vector<Key> keys(count + 128, 0xacacacacacacacacull);
        vector<int> ids(cols * 16 + 32, -1);
        vector<float> scores(cols * 16 + 32);
        vector<std::uint16_t> low;
        if (proj) low.resize(rows * cols + off);
        vector<Entry> tmp(tile);
        for (int c = 0; c < cols; c++) {
            int at = c * groups * 16 + 64;
            if (c >= patterns) {
                std::copy_n(keys.data() + at - patterns * groups * 16, groups * 16,
                            keys.data() + at);
                std::copy_n(ids.data() + (c - patterns) * 16 + 16, 16, ids.data() + c * 16 + 16);
                std::copy_n(scores.data() + (c - patterns) * 16 + 16, 16,
                            scores.data() + c * 16 + 16);
                if (proj)
                    std::copy_n(low.data() + off + (c - patterns) * rows, rows,
                                low.data() + off + c * rows);
                continue;
            }
            vector<Entry> candidates;
            for (int g = 0; g < groups; g++) {
                int n  = std::clamp(valid - tile * g, 0, tile);
                int nt = proj ? tile : std::min(n, 16);
                for (int q = 0; q < nt; q++) {
                    int r  = g * tile + q;
                    int id = raw ? rows - 1 - r : r;
                    float value =
                        (mode == 2 ? 1.f : float(int(rng() % 1048577) - 524288) / 65536.f);
                    if (r == valid - 1) value = 8.125f;
                    if (r % 211 == 0) value = -0.f;
                    if (r % 257 == 0) value = NAN;
                    if (r % 199 == 9) value = -INFINITY;
                    if (c == 3 && mode == 2) value = NAN;
                    if (tile == 1024) {
                        std::uint16_t bits = std::isnan(value) ? 0x7fc1 : pack(value);
                        if (proj && r < rows) low[off + c * rows + r] = bits;
                        value = unpack(bits);
                    }
                    if (std::isnan(value)) value = -INFINITY;
                    if (value == 0) value = 0;
                    if (q < n) tmp[q] = {value, id};
                }
                int keep = std::min(16, n);
                if (!raw)
                    std::partial_sort(tmp.begin(), tmp.begin() + keep,
                                      tmp.begin() + std::min(n, nt));
                for (int q = 0; q < 16; q++) {
                    keys[at + g * 16 + q] = q < keep ? tmp[q].key() : 0;
                    if (q < keep) candidates.push_back(tmp[q]);
                }
            }
            std::partial_sort(candidates.begin(), candidates.begin() + 16, candidates.end());
            for (int j = 0; j < 16; j++) {
                const auto item         = candidates[j];
                ids[c * 16 + 16 + j]    = remapped ? remap[item.id] : item.id;
                scores[c * 16 + 16 + j] = item.x;
            }
        }
        if (proj)
            up(logits, low);
        else
            up(src, keys);
        LinearTopKWorkspace w{};
        w.partial_keys.data   = src + 64;
        w.group_keys.data     = mid + 16;
        w.secondary_keys.data = last + 16;
        w.producer_groups     = groups;
        w.columns             = cols;
        w.rows_per_producer   = tile;
        Tensor x{}, out_id{}, out_score{}, id_map{};
        x.ne[0]        = rows;
        x.data         = logits + off;
        id_map.data    = map;
        id_map.ne[0]   = rows;
        out_id.data    = gotids + 16;
        out_score.data = gotscores + 16;
        int loops      = cols <= 16 ? 8 : 3;
        Graph g[2];
        for (int j = 0; j < 2; j++) {
            g[j].init(
                [&] {
#if 0
#    define RUN(N) N::linear_topk_projected_launch(x, valid, w, s)
#else
#    define RUN(N)                                                                                 \
        N::linear_topk_merge_launch(w, out_id, out_score, s, remapped ? &id_map : nullptr)
#endif
                    if (!j)
                        RUN(vstock);
                    else if (tag == "closed512")
                        RUN(vclosed512);
                    else
                        CHECK(false);
#undef RUN
                },
                loops);
            if (proj) CK(cudaMemsetAsync(src, 0xac, keys.size() * 8, s));
            CK(cudaMemsetAsync(gotids, 0xff, ids.size() * 4, s));
            CK(cudaMemsetAsync(gotscores, 0, scores.size() * 4, s));
            CK(cudaMemsetAsync(mid, 0xab, size / 16 * 8, s));
            CK(cudaMemsetAsync(last, 0xab, size / 256 * 8, s));
            g[j].run();
            CHECK(get(src, keys.size()) == keys);
            if (!proj) {
                CHECK(get(gotids, ids.size()) == ids);
                auto got = get(gotscores, scores.size());
                CHECK(!std::memcmp(got.data(), scores.data(), scores.size() * 4));
                for (auto p : {mid, last}) {
                    int n = p == mid ? (groups + 31) / 32 : (groups + 1023) / 1024;
                    for (int k : {0, 16 + n * cols * 16})
                        CHECK(get(p + k, 16) == vector<Key>(16, 0xababababababababull));
                }
            }
        }
        timing(tag.c_str(), g[0], g[1], loops, proj ? count : cols * 16, [] {});
    };
    for (int rows : {1024, 32768, 64512, 131072, 151936, 248320, 262144}) {
        for (int t : {1, 8, 16, 32, 64, 128}) {
            if (rows < 131072 && t != 8) continue;
            for (int m : {0, 1, 2})
                one(rows, t, 1024, m, rows == 248320 ? 248077 : rows == 151936 ? 151900 : rows);
        }
        if (proj && rows >= 131072) one(rows, 8, 1024, 3, rows - 7);
    }
    if (!proj) {
        for (int t : {1, 8, 16, 24, 32, 48, 64, 128})
            for (int m : {0, 2}) {
                one(131072, t, t <= 16 ? 16 : 64, m, 131072);
                one(248320, t, t <= 32 ? 128 : 64, m, 248077);
                if (t == 32) one(248320, t, 64, m, 248077);
            }
    } else
        one(131073, 8, 1024, 3, 131071);
    release(src, mid, last, gotids, gotscores, map, logits);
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
    heads(group);
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
