// latload.cu : DRAM latency a dependent load sees while other SMs stream (#1236). One CTA (one
// thread) chases a random cycle through a 1 GiB buffer (each hop a new 128-byte line, far past L2);
// the other CTAs read a second 1 GiB buffer in 16-byte loads at a chosen share of the grid. Prints,
// per load level: stream GB/s, DRAM share of the card's peak bus (from the board's memory clock and
// width), and the chase's ns a hop.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

__device__ volatile int g_stop;

__global__ void fill(float4* buf,
                     size_t n4) { // incompressible content: a hash of the index in every word
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4;
         i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
        float4 v;
        h ^= h >> 13;
        h *= 0x5bd1e995u;
        v.x = __uint_as_float((h & 0x007fffffu) | 0x3f800000u);
        h ^= h >> 15;
        h *= 0x5bd1e995u;
        v.y = __uint_as_float((h & 0x007fffffu) | 0x3f800000u);
        h ^= h >> 13;
        h *= 0x5bd1e995u;
        v.z = __uint_as_float((h & 0x007fffffu) | 0x3f800000u);
        h ^= h >> 15;
        h *= 0x5bd1e995u;
        v.w    = __uint_as_float((h & 0x007fffffu) | 0x3f800000u);
        buf[i] = v;
    }
}

__global__ void kern(const uint32_t* __restrict__ chain, const float4* __restrict__ buf, size_t n4,
                     int hops, unsigned long long* out_ns, float* sink, int streamers,
                     uint32_t start) {
    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) return;
        uint32_t p = start; // each run continues the cycle: no line is visited twice (no L2 hit)
        for (int i = 0; i < 256; ++i) p = chain[p]; // settle
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        if (hops > 0) {
            for (int i = 0; i < hops; ++i) p = chain[p];
        } else { // stream-only check: hold the grid -hops microseconds
            unsigned long long t;
            do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            while (t - t0 < 1000ull * -hops);
        }
        unsigned long long t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        out_ns[0] = t1 - t0;
        out_ns[1] = p;
        g_stop    = 1;
        return;
    }
    if (static_cast<int>(blockIdx.x) > streamers) return;
    float acc = 0.f;
    // each streaming CTA sweeps its own contiguous chunk of the buffer, coalesced, round and round
    const size_t chunk       = (n4 / streamers) & ~static_cast<size_t>(255);
    const size_t base        = static_cast<size_t>(blockIdx.x - 1) * chunk;
    size_t j                 = threadIdx.x;
    unsigned long long bytes = 0;
    while (!g_stop) {
#pragma unroll 8
        for (int r = 0; r < 64; ++r) {
            const float4 v = buf[base + j];
            acc += v.x + v.y + v.z + v.w;
            j += blockDim.x;
            if (j >= chunk) j -= chunk;
        }
        bytes += 64 * 16;
    }
    if (acc == 1234.5f) sink[0] = acc;
    atomicAdd(&out_ns[2], bytes);
}

int main(int argc, char** argv) {
    const int hops = argc > 1 ? atoi(argv[1]) : 20000;
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    int mem_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0);
    const double peak  = 2.0 * mem_khz * 1e3 * (bus_bits / 8) / 1e9; // GB/s (DDR)
    const size_t lines = (1ull << 30) / 128; // chase: one 32-bit word a 128-byte line
    std::vector<uint32_t> perm(lines);
    for (size_t i = 0; i < lines; ++i) perm[i] = static_cast<uint32_t>(i);
    std::mt19937_64 rng(7);
    std::shuffle(perm.begin() + 1, perm.end(), rng);
    std::vector<uint32_t> host(lines * 32, 0);
    for (size_t i = 0; i < lines; ++i) host[perm[i] * 32] = perm[(i + 1) % lines] * 32;
    uint32_t* chain;
    float4* buf;
    unsigned long long* out;
    float* sink;
    cudaMalloc(&chain, lines * 128);
    cudaMemcpy(chain, host.data(), lines * 128, cudaMemcpyHostToDevice);
    const size_t n4 = (1ull << 30) / 16;
    cudaMalloc(&buf, n4 * 16);
    fill<<<4096, 256>>>(buf, n4);
    cudaDeviceSynchronize();
    cudaMalloc(&out, 3 * sizeof(unsigned long long));
    cudaMalloc(&sink, 4);
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 256, 0);
    const int full = pr.multiProcessorCount * per_sm - per_sm; // leave the chaser's SM its own
    printf("gpu %s sms %d peak_bus_gbs %.0f full_streamers %d hops %d\n", pr.name,
           pr.multiProcessorCount, peak, full, hops);
    const int counts[] = {0,  2,  4,  8,  12, 16,
                          24, 32, 48, 64, -1}; // streaming CTAs; -1: the full grid
    uint32_t start     = 0;
    for (int cnt : counts) {
        for (int rep = 0; rep < 2; ++rep) {
            const int s = cnt < 0 ? full : cnt;
            int zero    = 0;
            cudaMemcpyToSymbol(g_stop, &zero, sizeof(int));
            cudaMemset(out, 0, 3 * sizeof(unsigned long long));
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a);
            kern<<<1 + std::max(s, 0), 256>>>(chain, buf, n4, hops, out, sink, std::max(s, 1),
                                              start);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            unsigned long long h[3];
            cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
            start = static_cast<uint32_t>(h[1]);
            const double gbs =
                s > 0 ? h[2] / (ms * 1e6) : 0.0; // h[2]: the bytes every streaming thread read
            printf("streamers %d stream_gbs %.0f dram_share %.2f chase_ns_hop %.1f%s\n", s, gbs,
                   gbs / peak, static_cast<double>(h[0]) / std::abs(hops),
                   cudaGetLastError() == cudaSuccess ? "" : " ERR");
        }
    }
    return 0;
}
