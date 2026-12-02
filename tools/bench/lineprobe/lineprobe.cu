// lineprobe: the DRAM rate of a decode GEMM's weight stream as its load layout, its warps on K and
// its CTAs a SM grow
// (#1291 step 3). A CTA owns a row set (16 rows); its WK warps each stream their K slice of every
// row. Layouts, each compiled as its own kernel (the issue order of the F loads is part of what is
// measured):
//   kslice<seg>  2..32 lanes x 16 B on a row = seg bytes of a row a warp load (32 / 64 / 128 /
//   512); frag32/16    the register MMA's A fragment: a quad's four lanes on a row with 8- / 4-byte
//   lanes (32 / 16 B of a
//                row a load, eight rows a load), as the NVFP4, Q8 and 32-value U4Zp / MXFP4
//                decoders load;
//   q4kquad32    the Q4_K quad decoder at its own geometry (144-B blocks, a 6912-B row): a step's
//   16-B head and two
//                8-B nibble pieces 32 B apart (generic_gemm.cuh GgmlQ45KQuadDecoder::load_any);
//   run512       each warp its own contiguous run (the reference);
//   roll32       frag32 issued as a rolling window (generation i + 1 before i is consumed);
//   ileave32     frag32 lanes, the CTA's WK warps on interleaved 32-B pieces of each row, as the
//                register MMA's K warps take adjacent K steps (the visit: WK x 32 B of a row).
// F: the loads a lane issues before it consumes any. Rows lie in a 3 GiB buffer, every load misses
// L2. Modes: the full grid (all SMs; tools/bench/lineprobe/runs, the visit curve of
// dram_latency_facts.json), KS_IL=1 (frag32 against ileave32), KS_ROLL=1 (frag32 against roll32),
// KS_RW=1 with KS_ROWS=16/32/64 (rows a CTA), KS_ONE=1 (only SM 0 streams first), KS_NSM=1 (the
// same per-SM load on 1, 2, 4 ... all SMs: where the rate falls while the bus is already saturated,
// the die's table of open partial lines is full; on AD104 at ~12-15k lines, on AD102 at ~24-32k,
// none on TU102 / GV100). Output: `row <layout> WK CPS F streaming-SMs GBps us`.
//   nvcc -O3 -std=c++17 -arch=sm_XX -o lineprobe lineprobe.cu ; ./lineprobe
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e != cudaSuccess) {                                                                    \
            printf("cuda %s line %d\n", cudaGetErrorString(e), __LINE__);                          \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ uint4 ldcs(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ldcs4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v.x) : "l"(p));
    v.y = v.z = v.w = 0;
    return v;
}

__device__ __forceinline__ uint4 ldcs8(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    v.z = v.w = 0;
    return v;
}

template <int F, int layout>
__global__ void kslice_kernel(const unsigned char* buf, size_t set_bytes, int rows, int row_bytes,
                              int wk, int seg, int nsets, int only_sm0, int* slots, unsigned zero,
                              unsigned* sink, int sm_limit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int slot;
    if (sm_limit > 0) { // V3: only SMs with smid < sm_limit stream; the CTAs that do are counted
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (static_cast<int>(smid) >= sm_limit) return;
        if (threadIdx.x == 0) slot = atomicAdd(slots, 1);
        __syncthreads();
    } else if (only_sm0) { // the one-SM rate: CTAs placed on SM 0 work, every other exits at once
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid != 0) return;
        if (threadIdx.x == 0) slot = atomicAdd(slots, 1);
        __syncthreads();
        if (slot >= 16) return; // the span holds 16 CTAs' sets (2 x the most a SM takes, 6)
    } else {
        slot = blockIdx.x;
    }
    unsigned acc = 0;
    for (int s = 0; s < nsets; ++s) {
        const unsigned char* set =
            buf + (static_cast<size_t>(only_sm0 ? slot : blockIdx.x) * nsets + s) * set_bytes;
        const int slice   = row_bytes / wk; // a warp's bytes of one row
        const int lpr     = seg / 16;       // lanes on one row in a warp load (seg bytes of it)
        const int rpl     = 32 / lpr;       // rows a warp load spans
        const int chunks  = slice / seg;    // a row's seg-byte chunks in the warp's slice
        const int per_row = slice / 512;    // run layout: warp loads a row
        // layout 2 (frag8): the register MMA's A fragment, 8-byte lanes: a quad's four lanes on a
        // row (32 B of it), eight rows a warp load (256 B), as the NVFP4 decoders load (#1199).
        // layout 3 (frag16): the same with 4-byte lanes (16 B of a row), as the 32-value U4Zp /
        // MXFP4 decoders load.
        constexpr int LB  = layout == 3 ? 4 : 8; // a lane's bytes a load (frag layouts)
        const int chunks8 = slice / (4 * LB);
        // layout 4 (q4kquad, #1291 V2): the Q4_K quad decoder at its own geometry (load_any): 144-B
        // blocks, a row of row_bytes; a step (128 K values, half a block) a quad lane loads the
        // block's 16-B head and two 8-B nibble pieces 32 B apart (+16 + 64 h + 8 qd, +48 + 64 h + 8
        // qd); 8 rows a warp load.
        const int sblocks = row_bytes / 144 / wk; // the warp's blocks of a row
        const int qsteps  = 2 * sblocks;          // its steps of a row
        const int total   = layout == 0   ? chunks * (rows / rpl)
                            : layout == 4 ? qsteps * (rows / 8)
                            : layout >= 2 ? chunks8 * (rows / 8)
                                          : per_row * rows;
        for (int i0 = 0; i0 < total; i0 += F) {
            uint4 v[F];
            uint4 w0[layout == 4 ? F : 1], w1[layout == 4 ? F : 1];
#pragma unroll
            for (int f = 0; f < F; ++f) {
                const int i = i0 + f < total ? i0 + f : total - 1;
                size_t off;
                if constexpr (layout ==
                              0) { // kslice: rpl rows x seg bytes of this warp's slice a load
                    const int g = i / chunks, j = i % chunks;
                    const int r = g * rpl + lane / lpr;
                    off = static_cast<size_t>(r) * row_bytes + static_cast<size_t>(warp) * slice +
                          static_cast<size_t>(j) * seg + (lane % lpr) * 16;
                } else if constexpr (layout == 4) {
                    const int g = i / qsteps, st = i % qsteps;
                    const int r = g * 8 + lane / 4, h = st & 1, qd = lane & 3;
                    const size_t b = static_cast<size_t>(r) * row_bytes +
                                     static_cast<size_t>(warp * sblocks + st / 2) * 144 +
                                     (acc & zero);
                    v[f]  = ldcs(reinterpret_cast<const uint4*>(set + b));
                    w0[f] = ldcs8(set + b + 16 + 64 * h + 8 * qd);
                    w1[f] = ldcs8(set + b + 48 + 64 * h + 8 * qd);
                    continue;
                } else if constexpr (layout == 6) {
                    const int g = i / chunks8, j = i % chunks8;
                    const int r = g * 8 + lane / 4;
                    off         = static_cast<size_t>(r) * row_bytes +
                          (static_cast<size_t>(j) * wk + warp) * 32 + (lane % 4) * 8;
                } else if constexpr (layout >= 2) {
                    const int g = i / chunks8, j = i % chunks8;
                    const int r = g * 8 + lane / 4;
                    off = static_cast<size_t>(r) * row_bytes + static_cast<size_t>(warp) * slice +
                          static_cast<size_t>(j) * (4 * LB) + (lane % 4) * LB;
                } else { // run: the warp's own contiguous bytes
                    off = static_cast<size_t>(warp) * slice * rows + static_cast<size_t>(i) * 512 +
                          lane * 16;
                }
                off += (acc & zero);
                if constexpr (layout == 3)
                    v[f] = ldcs4(set + off);
                else if constexpr (layout == 2 || layout == 6)
                    v[f] = ldcs8(set + off);
                else
                    v[f] = ldcs(reinterpret_cast<const uint4*>(set + off));
            }
#pragma unroll
            for (int f = 0; f < F; ++f) {
                acc ^= v[f].x ^ v[f].y ^ v[f].z ^ v[f].w;
                if constexpr (layout == 4) acc ^= w0[f].x ^ w0[f].y ^ w1[f].x ^ w1[f].y;
            }
        }
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

// roll (#1291, Fable r3): the frag32 layout issued as a rolling window, as the decoders' unrolled
// loops do: generation i + 1 (F loads) is issued before generation i is consumed, so each line
// always has a request in flight (2F loads a lane at the peak). Same parameters as kslice_kernel.
template <int F, int layout>
__global__ void roll_kernel(const unsigned char* buf, size_t set_bytes, int rows, int row_bytes,
                            int wk, int seg, int nsets, int only_sm0, int* slots, unsigned zero,
                            unsigned* sink, int sm_limit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int slot;
    if (sm_limit > 0) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (static_cast<int>(smid) >= sm_limit) return;
        if (threadIdx.x == 0) slot = atomicAdd(slots, 1);
        __syncthreads();
    }
    unsigned acc = 0;
    for (int s = 0; s < nsets; ++s) {
        const unsigned char* set = buf + (static_cast<size_t>(blockIdx.x) * nsets + s) * set_bytes;
        const int slice = row_bytes / wk, chunks8 = slice / 32, total = chunks8 * (rows / 8);
        const auto at = [&](int i, unsigned a) {
            i           = i < total ? i : total - 1;
            const int g = i / chunks8, j = i % chunks8, r = g * 8 + lane / 4;
            return set + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(warp) * slice +
                   static_cast<size_t>(j) * 32 + (lane % 4) * 8 + (a & zero);
        };
        uint4 v[F], w[F];
#pragma unroll
        for (int f = 0; f < F; ++f) v[f] = ldcs8(at(f, acc));
        for (int i0 = F; i0 < total + F; i0 += F) {
            const unsigned held = acc; // the next generation's addresses wait on the one before
            if (i0 < total) {
#pragma unroll
                for (int f = 0; f < F; ++f) w[f] = ldcs8(at(i0 + f, held));
            }
#pragma unroll
            for (int f = 0; f < F; ++f) acc ^= v[f].x ^ v[f].y;
#pragma unroll
            for (int f = 0; f < F; ++f) v[f] = w[f];
        }
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

static unsigned char* g_buf;
static unsigned* g_sink;
static int* g_slots;
static int g_sms;
static const size_t kBufBytes = static_cast<size_t>(3) << 30; // 3 GiB

#define KS_PICK(L)                                                                                 \
    (F == 1   ? kslice_kernel<1, L>                                                                \
     : F == 2 ? kslice_kernel<2, L>                                                                \
     : F == 4 ? kslice_kernel<4, L>                                                                \
              : kslice_kernel<8, L>)

// One configuration: best of 5 timed launches (each on row sets the last did not touch). one: only
// SM 0's CTAs stream (nsets 48); sm_limit > 0: only SMs below it stream (V3). Prints `row <name> WK
// CPS F streaming-SMs GBps us`.
static void run(int layout, int seg, int wk, int cps, int F, int one, int sm_limit) {
    const int rows = getenv("KS_ROWS") ? atoi(getenv("KS_ROWS")) : 16,
              row_bytes =
                  layout == 4 ? 6912 : 16384; // q4kquad: K 12288 of Q4_K (48 blocks of 144 B)
    if (layout == 4 && (row_bytes / 144) % wk != 0) return;
    const size_t set_bytes = static_cast<size_t>(rows) * row_bytes;
    const int nsets        = one ? 48 : (sm_limit > 0 ? 4 : 1);
    const int ctas         = g_sms * cps;
    const size_t span      = static_cast<size_t>(one ? 16 : ctas) * nsets * set_bytes;
    if (6 * span > kBufBytes) return;
    auto k = layout == 0   ? KS_PICK(0)
             : layout == 1 ? KS_PICK(1)
             : layout == 2 ? KS_PICK(2)
             : layout == 3 ? KS_PICK(3)
             : layout == 4 ? KS_PICK(4)
             : layout == 6 ? KS_PICK(6)
                           : (F == 1   ? roll_kernel<1, 2>
                              : F == 2 ? roll_kernel<2, 2>
                              : F == 4 ? roll_kernel<4, 2>
                                       : roll_kernel<8, 2>);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaMemset(g_slots, 0, 4));
    k<<<ctas, wk * 32>>>(g_buf, set_bytes, rows, row_bytes, wk, seg, nsets, one, g_slots, 0u,
                         g_sink, sm_limit); // warm
    CK(cudaGetLastError());
    float best = 1e30f;
    int got    = one ? 0 : ctas;
    for (int rep = 0; rep < 5; ++rep) {
        const size_t shift = static_cast<size_t>(rep + 1) * span;
        CK(cudaMemset(g_slots, 0, 4));
        CK(cudaEventRecord(a));
        k<<<ctas, wk * 32>>>(g_buf + (shift & ~static_cast<size_t>(4095)), set_bytes, rows,
                             row_bytes, wk, seg, nsets, one, g_slots, 0u, g_sink, sm_limit);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (ms < best) best = ms;
    }
    if (one || sm_limit > 0)
        CK(cudaMemcpy(&got, g_slots, 4, cudaMemcpyDeviceToHost)); // CTAs that streamed
    if (one && got > 16) got = 16;
    const double gbps = static_cast<double>(got) * nsets * set_bytes / (best * 1e-3) / 1e9;
    const int nsm     = one ? 1 : (sm_limit > 0 ? sm_limit : g_sms);
    const char* name  = layout == 1   ? "run"
                        : layout == 5 ? "roll"
                        : layout == 6 ? "ileave"
                        : layout == 4 ? "q4kquad"
                        : layout >= 2 ? "frag"
                                      : "kslice";
    const int label   = layout == 3 ? 16 : layout >= 4 ? 32 : seg;
    printf("row %s%d %d %d %d %d %.1f %.1f\n", name, label, wk, cps, F, nsm, gbps, best * 1e3);
    printf("got %d\n", got);
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
}

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    CK(cudaMalloc(&g_slots, 4));
    CK(cudaMalloc(&g_buf, kBufBytes));
    CK(cudaMemset(g_buf, 1, kBufBytes));
    CK(cudaMalloc(&g_sink, 4));
    printf("device %s sms %d l2 %d\n", p.name, g_sms, p.l2CacheSize);
    if (getenv("KS_RW")) {
        // Fable r3b: rows a CTA (KS_ROWS) at fixed WK / CPS. PRED (rows open): frag32 F4 wk4 cps3
        // falls from ~460 to 180-230 GB/s between 32 and 64 rows; wk4 == wk8 at equal rows. PRED
        // (bytes a row a visit, mine): no change with rows at equal WK x F (until the line table).
        for (int layout : {2, 6})
            for (int wk : {4, 8})
                for (int cps : {1, 3})
                    for (int F : {1, 2, 4}) run(layout, 32, wk, cps, F, 0, 0);
        printf("KSDONE\n");
        return 0;
    }
    if (getenv("KS_IL")) {
        // H-cta (#1291): the bytes of a line the CTA's K warps ask together decide the line's
        // service, not one warp's. PRED AD104 (H-cta): ileave wk4 F1 >= 380 GB/s (frag32 wk4 F1
        // ~120), wk2 F1 ~240, wk1 = frag32; refuted if ileave wk4 F1 <= 160.
        for (int layout : {2, 6})
            for (int wk : {1, 2, 4, 8, 16})
                for (int cps : {1, 2, 3, 4, 6, 8})
                    for (int F : {1, 2}) {
                        if (wk * cps > 64) continue;
                        run(layout, 32, wk, cps, F, 0, 0);
                    }
        printf("KSDONE\n");
        return 0;
    }
    if (getenv("KS_ROLL")) {
        // Fable r3: frag32 batch (layout 2) against roll (5) on the whole die, then the SM-count
        // sweep of three roll configs. PRED AD104: wk4 cps3 roll F1 >= 400 GB/s (batch F2 239);
        // wk8 cps5 roll 170-200; the roll sweep breaks at the batch's 12-15k lines.
        for (int layout : {2, 5})
            for (int wk : {2, 4, 8, 16})
                for (int cps : {1, 2, 3, 4, 5, 6})
                    for (int F : {1, 2, 4}) {
                        if (wk * cps > 64) continue;
                        run(layout, 32, wk, cps, F, 0, 0);
                    }
        const int cfg[][3] = {{8, 5, 1}, {4, 3, 1}, {16, 2, 1}, {8, 5, 2}};
        for (const auto& c : cfg)
            for (int n : {4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 170, 9999}) {
                const int lim = n > g_sms ? g_sms : n;
                run(5, 32, c[0], c[1], c[2], 0, lim);
                if (lim == g_sms) break;
            }
        printf("KSDONE\n");
        return 0;
    }
    if (getenv("KS_NSM")) {
        // V3 (#1291): the same per-SM load at a growing number of streaming SMs. A shared table
        // breaks where n x lines reach the die's count; saturation where n x the one-SM rate meets
        // the bus.
        const int cfg[][3] = {{2, 8, 5}, {2, 16, 2}, {2, 8, 3}, {4, 16, 2}, {4, 8, 4}, {0, 8, 4}};
        for (const auto& c : cfg)
            for (int n : {1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 170, 9999}) {
                const int lim = n > g_sms ? g_sms : n;
                run(c[0], 32, c[1], c[2], 4, 0, lim);
                if (lim == g_sms) break;
            }
        printf("KSDONE\n");
        return 0;
    }
    for (int one = getenv("KS_ONE") ? 1 : 0; one >= 0; --one)
        for (int layout = 0; layout < 5; ++layout)
            for (int seg : {32, 64, 128, 512}) {
                if ((layout == 1 && seg != 512) || (layout >= 2 && seg != 32)) continue;
                for (int wk : {2, 4, 8, 16, 32})
                    for (int cps : {1, 2, 3, 4, 5, 6})
                        for (int F : {1, 2, 4, 8}) {
                            if (wk * cps > 64) continue;
                            run(layout, seg, wk, cps, F, one, 0);
                        }
            }
    printf("KSDONE\n");
    return 0;
}
