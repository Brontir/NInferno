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

#undef near
#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>
#include <string>

namespace plan {
constexpr float kCopyOdds = .112f;

float copy_miss_chance(float miss, std::uint32_t behind) {
    return std::clamp(miss / (float(behind) + 1.79f), 1e-4f, .98f);
}
} // namespace plan

constexpr struct {
    float sharpness, cover;
} kLaw{.7f, .93f};

struct Row {
    std::vector<std::int32_t> choices; // [k][ranks]
    std::vector<float> shares;
    std::vector<std::int32_t> drafts; // [k]
    std::int32_t anchor = 0, base = 0, rope = 0, extent = 0, room = 0, whole = 0;
    std::vector<std::int32_t> copy; // of a law with `match` equal tokens behind it
    int match  = 0;
    float miss = 0.0F;
};

struct Expected {
    std::vector<std::int32_t> ids, drafts, positions, places, ropes;
    std::int32_t valid = 0, extent = 0, columns = 0, copied = 0;
    int sides = 0;
    bool near = false; // two chances too close for FP32 to order as FP64 does
};

struct Choice {
    double chance;
    int place, rank, token; // rank -1: the chain's own; `ranks`: the other chain's at the fork
};

// The tree along one chain: every choice of a place, its chain's own first.
std::vector<Choice> tree_of(const Row& r, int ranks, int extent, bool copies, int fork) {
    std::vector<Choice> all;
    const int copied = static_cast<int>(r.copy.size());
    const bool forks = fork < std::min(extent, copied);
    const int places = copies ? copied : forks ? extent : std::max(extent, copied);
    double held      = 1.0;
    for (int i = 0; i < places; ++i) {
        const double miss =
            i < copied
                ? double(plan::copy_miss_chance(r.miss, static_cast<std::uint32_t>(r.match + i)))
                : 1.0;
        if (i >= extent || (copies && i > fork)) {
            held *= 1.0 - miss;
            all.push_back({held, i, -1, r.copy[i]});
            continue;
        }
        std::vector<double> weight;
        double sum = 0.0;
        int own    = 0;
        for (int j = ranks - 1; j >= 0; --j) {
            if (r.choices[static_cast<std::size_t>(i) * ranks + j] == r.drafts[i]) { own = j; }
        }
        for (int j = 0; j < ranks; ++j) {
            const double p = r.shares[static_cast<std::size_t>(i) * ranks + j];
            weight.push_back(p > 0.0 ? std::pow(p, double(kLaw.sharpness)) : 0.0);
            sum += weight.back();
        }
        const auto chance = [&](int j) {
            return sum > 0.0 ? double(kLaw.cover) * weight[j] / sum : 0.0;
        };
        const double draft = chance(own);
        const bool here    = forks && i == fork;
        double chain = draft, rest = 1.0, copys = 0.0;
        if (i < fork) {
            chain = 1.0 - (1.0 - draft) * miss;
            rest  = miss;
        } else if (here) {
            const double odds  = double(plan::kCopyOdds) * (1.0 - miss) / miss;
            const double whole = 1.0 + odds + draft / (1.0 - draft);
            copys              = odds / whole;
            rest               = 1.0 / (whole * (1.0 - draft));
            chain              = copies ? copys : draft * rest;
        }
        const double drafted = held * draft * rest; // as its equals among the other choices
        all.push_back({here && !copies ? drafted : held * chain, i, -1,
                       here && copies ? r.copy[i] : r.drafts[i]});
        for (int j = 0; j < ranks; ++j) {
            const int token = r.choices[static_cast<std::size_t>(i) * ranks + j];
            if (j == own || (here && token == r.copy[i])) { continue; }
            const double c = held * chance(j) * rest;
            all.push_back({here ? c : std::min(c, held * chain), i, j, token});
        }
        if (here) {
            all.push_back(
                {copies ? drafted : held * copys, i, ranks, copies ? r.drafts[i] : r.copy[i]});
        }
        held *= chain;
    }
    std::erase_if(all, [&](const Choice& c) { return r.whole != 0 || !(c.chance > 0.0); });
    std::stable_sort(all.begin(), all.end(), [](const Choice& a, const Choice& b) {
        if (a.chance != b.chance) { return a.chance > b.chance; }
        return a.place != b.place ? a.place < b.place : a.rank < b.rank;
    });
    return all;
}

Expected oracle(const Row& r, int ranks, int k, int cols) {
    const int extent = std::clamp(r.extent, 0, k), columns = std::clamp(r.room, 0, cols - 1);
    const int both = std::min(extent, static_cast<int>(r.copy.size()));
    int fork       = 0;
    while (fork < both && r.copy[fork] == r.drafts[fork]) { ++fork; }

    struct Tree {
        std::vector<Choice> chain, sides;
        double tokens = 0.0;
    };

    Expected out;
    const auto cut = [&](bool copies) {
        const std::vector<Choice> all = tree_of(r, ranks, extent, copies, fork);
        for (std::size_t i = 1; i < all.size(); ++i) {
            const double ratio = all[i].chance / all[i - 1].chance;
            out.near           = out.near || (ratio != 1.0 && ratio > 1.0 - 3e-5) ||
                       (ratio == 1.0 && all[i].place != all[i - 1].place);
        }
        Tree tree;
        for (std::size_t i = 0; i < all.size() && static_cast<int>(i) < columns; ++i) {
            (all[i].rank < 0 ? tree.chain : tree.sides).push_back(all[i]);
            tree.tokens += all[i].chance;
        }
        return tree;
    };
    Tree best   = cut(false);
    int drafted = extent; // the drafter's own places along the chain
    if (fork < both) {
        const Tree copying = cut(true);
        const double ratio = copying.tokens / best.tokens;
        const bool even    = std::abs(ratio - 1.0) < 1e-12; // the same places in both
        out.near           = out.near || (!even && std::abs(ratio - 1.0) < 3e-5);
        if (even ? copying.chain.size() > best.chain.size() : ratio > 1.0) {
            best    = copying;
            drafted = fork;
        }
    }
    std::vector<int> chain;
    for (const Choice& c : best.chain) { chain.push_back(c.token); }
    if (chain.empty()) {
        chain.assign(r.drafts.begin(), r.drafts.begin() + std::min(extent, columns));
        best.sides.clear();
    }
    const int held = static_cast<int>(chain.size());
    const int last = held + static_cast<int>(best.sides.size());
    for (int j = 0; j < cols; ++j) {
        const int column = std::min(j, last);
        const int place  = column <= held ? column : best.sides[column - held - 1].place + 1;
        const int token  = j == 0 || j > last ? r.anchor
                           : j <= held        ? chain[j - 1]
                                              : best.sides[j - held - 1].token;
        out.ids.push_back(token);
        if (j > 0) { out.drafts.push_back(token); }
        out.positions.push_back(r.base + column);
        out.places.push_back(r.base + place);
        out.ropes.push_back(r.rope + place);
    }
    out.valid = last + 1, out.extent = held, out.columns = held + 1;
    out.copied = std::max(0, held - drafted);
    out.sides  = static_cast<int>(best.sides.size());
    return out;
}

// A copy for a row: its first tokens the drafter's, then one of the choices its drafter weighed or
// another token, then tokens of its own; or shorter than the chain; or past its end.
void add_copy(std::mt19937& rng, Row& r, int ranks, int cols) {
    const auto below = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    const int length = 1 + below(cols - 1), agrees = below(static_cast<int>(r.drafts.size()) + 2);
    for (int i = 0; i < length; ++i) {
        const bool drafted = i < static_cast<int>(r.drafts.size());
        r.copy.push_back(drafted && i < agrees ? r.drafts[i]
                         : drafted && i == agrees && below(2) == 0
                             ? r.choices[static_cast<std::size_t>(i) * ranks + below(ranks)]
                             : 300001 + 2 * below(50000));
    }
    r.match = 1 + below(below(2) == 0 ? 6 : 32);
    r.miss  = std::pow(10.0F, std::uniform_real_distribution<float>(-2.5F, 0.6F)(rng));
}

Row make_row(std::mt19937& rng, int ranks, int k, int cols, int kind) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    const auto below = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    Row r;
    r.anchor = below(200000), r.base = 1000 + below(100000), r.rope = r.base + below(500) - 250;
    r.extent = kind == 1 ? below(k + 1) : k;
    r.room   = kind == 2 ? below(cols + 2) : cols - 1;
    r.whole  = kind == 3 ? 1 : 0;
    for (int i = 0; i < k; ++i) {
        std::vector<float> share;
        // A confident step now and then, else a flat one.
        const float power = unit(rng) < 0.5F ? 12.0F : 1.5F;
        float sum         = 0.0F;
        for (int j = 0; j < ranks; ++j) {
            share.push_back(std::pow(unit(rng), power) + 1e-7F);
            sum += share.back();
        }
        for (float& p : share) { p /= sum; }
        std::sort(share.begin(), share.end(), std::greater<>());
        if (kind == 5 && ranks > 2) { share[1] = share[0]; }            // an exact tie
        if (kind == 6 && ranks > 2) { share[ranks - 1] = 0.0F; }        // an impossible token
        if (kind == 7) { std::fill(share.begin(), share.end(), 0.0F); } // no chance at all
        if (kind == 8 && i == k / 2) {
            std::fill(share.begin(), share.end(), std::numeric_limits<float>::quiet_NaN());
        }
        const int first = below(100000) * 2;
        for (int j = 0; j < ranks; ++j) {
            r.choices.push_back(first + (j * 7) % (2 * ranks) + j * 2 * ranks);
            r.shares.push_back(share[j]);
        }
        // Kind 4: a draft that is not its place's likeliest choice.
        r.drafts.push_back(
            r.choices[static_cast<std::size_t>(i) * ranks + (kind == 4 ? below(ranks) : 0)]);
    }
    return r;
}

void trees() {
    int checked = 0, total = 0;
    auto data  = alloc<int>(8192);
    auto fdata = alloc<float>(4096);
    auto out   = alloc<int>(2048);
    auto one   = [&](int k, int ranks, int cols, int batch, int mode, bool timed) {
        cell(k, ranks, cols, mode, batch);
        vector<int> src(8192), dest(2048, -1);
        vector<float> probs(4096);
        int *choices = data, *anchors = data + 2048, *drafts = data + 2064, *base = data + 2192,
            *extents = data + 2200, *room = data + 2208, *whole = data + 2216,
            *copies = data + 2224, *counts = data + 2500;
        int *ids = out + 16, *verify = out + 272, *pos = out + 528, *place = out + 784,
            *rope = out + 1040, *valid = out + 1296, *chain = out + 1304, *columns = out + 1312,
            *copied  = out + 1320;
        auto write   = [&](int* p, int i, int value) { src[p - data + i] = value; };
        auto counter = [&](int* p, int i, int value) { dest[p - out + i] = value; };
        vector<int> initial(dest);
        auto append = [&](int* p, int i, const vector<int>& x) {
            std::copy(x.begin(), x.end(), dest.data() + (p - out) + i * x.size());
        };
        int audits = 0;
        for (int b = 0; b < batch; b++) {
            Row r;
            Expected want;
            for (int attempt = 0;; attempt++) {
                r = make_row(rng, ranks, k, cols,
                             mode == 4    ? 3
                               : mode == 5  ? 2
                               : mode == 6  ? 5
                               : mode == 7  ? 7
                               : mode == 8  ? 8
                               : mode == 9  ? 4
                               : mode == 10 ? 1
                                            : 0);
                if (mode == 1 || mode == 2 || mode == 3 || mode == 10) {
                    r.match  = 1 + int(rng() % 5);
                    r.miss   = float(100 + rng() % 1800) / 1000.f;
                    int fork = mode == 1 ? 0 : mode == 2 ? k / 2 : k;
                    r.copy.resize(cols - 1);
                    for (int i = 0; i < cols - 1; i++)
                        r.copy[i] = i < fork ? r.drafts[i] : int(450000 + i);
                }
                want = oracle(r, ranks, k, cols);
                if (!want.near || attempt >= 100) break;
            }
            for (int j = 0; j < k * ranks; j++) {
                write(choices, b * k * ranks + j, r.choices[j]);
                probs[b * k * ranks + j] = r.shares[j];
            }
            for (int j = 0; j < k; j++) write(drafts, b * k + j, r.drafts[j]);
            for (int j = 0; j < int(r.copy.size()); j++) {
                write(copies, b * (cols - 1) + j, r.copy[j]);
                probs[2048 + b * (cols - 1) + j] = plan::copy_miss_chance(r.miss, r.match + j);
            }
            write(counts, b, int(r.copy.size()));
            write(anchors, b, r.anchor);
            write(base, b, r.base);
            write(extents, b, r.extent);
            write(room, b, r.room);
            write(whole, b, r.whole);
            initial[rope - out + b * cols] = r.rope;
            if (!want.near) {
                append(ids, b, want.ids);
                append(verify, b, want.drafts);
                append(pos, b, want.positions);
                append(place, b, want.places);
                append(rope, b, want.ropes);
                counter(valid, b, want.valid);
                counter(chain, b, want.extent);
                counter(columns, b, want.columns);
                counter(copied, b, want.copied);
            } else {
                // Do not impose a choice for an FP64 tie decided by FP32 rounding.
                // The full output remains checked against stock in this row.
                for (int* p : {ids, pos, place, rope})
                    std::fill_n(dest.data() + (p - out) + b * cols, cols, INT_MIN);
                std::fill_n(dest.data() + (verify - out) + b * (cols - 1), cols - 1, INT_MIN);
                for (int* p : {valid, chain, columns, copied}) counter(p, b, INT_MIN);
            }
            total++;
            if (!want.near) checked++;
            if (!want.near) audits += 5 * cols + 3;
        }
        up(data, src);
        up(fdata, probs);
        vector<int> ref;
        Graph g[2];
        int loops = 12;
        for (int j = 0; j < 2; j++) {
            g[j].init(
                [&] {
#define RUN(N)                                                                                     \
    N::speculative_draft_columns_kernel<<<batch, k * 32, 0, s>>>(N::SpeculativeDraftColumnsArgs{   \
        choices,                                                                                   \
        fdata,                                                                                     \
        anchors,                                                                                   \
        drafts,                                                                                    \
        base,                                                                                      \
        extents,                                                                                   \
        room,                                                                                      \
        whole,                                                                                     \
        (mode == 1 || mode == 2 || mode == 3 || mode == 10) ? copies : nullptr,                    \
        fdata + 2048,                                                                              \
        counts,                                                                                    \
        ids,                                                                                       \
        verify,                                                                                    \
        pos,                                                                                       \
        place,                                                                                     \
        rope,                                                                                      \
        valid,                                                                                     \
        chain,                                                                                     \
        columns,                                                                                   \
        copied,                                                                                    \
        kLaw.sharpness,                                                                            \
        kLaw.cover,                                                                                \
        plan::kCopyOdds,                                                                           \
        ranks,                                                                                     \
        k,                                                                                         \
        cols})
                    if (!j)
                        RUN(vstock);
                    else if (j == 1)
                        RUN(vmatchstep);
#undef RUN
                },
                loops);
            up(out, initial);
            g[j].run();
            auto got = get(out, 2048);
            if (!j) ref = got;
            CHECK(got == ref);
            CHECK(get(data, 8192) == src);
            if (got != dest) {
                for (int i = 0; i < 2048; i++)
                    if (dest[i] != INT_MIN && got[i] != dest[i]) {
                        fprintf(stderr, "cell %d %d %d %d %d first mismatch at %d got=%d want=%d\n",
                                k, ranks, cols, mode, batch, i, got[i], dest[i]);
                        CHECK(false);
                    }
            }
        }

        if (timed) {
            rng.discard(2 * trials);
            timing("matchstep", g[0], g[1], loops, audits, [] {});
        }
    };
    for (int k : {1, 3, 7, 10, 15})
        for (int r : {2, 4, 8, 16})
            for (int width : {2, 4, 8, 12, 16, 24, 32})
                for (int b : {1, 4, 8}) {
                    if ((r == 2 || k == 1 || width == 2) && b != 4) continue;
                    if (k != 1 && width > 2 && width <= k / 2) continue;
                    for (int m : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}) {
                        if (m > 3 && !(width == 16 && b == 4)) continue;
                        one(k, r, width, b, m, true);
                    }
                }
    fprintf(stderr, "FP64 unambiguous rows %d/%d\n", checked, total);
    release(data, fdata, out);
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
    trees();
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "%s audits passed\n", group.c_str());
}
