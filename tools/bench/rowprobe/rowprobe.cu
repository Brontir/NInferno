// rowprobe.cu: the DRAM read rate of the whole die with R row streams open on every SM (#1280,
// #1219). Rows of PITCH bytes lie back to back (a row-major weight). A CTA owns RC consecutive rows
// and reads them in lockstep: each step one piece of P bytes of every row, 16 B a lane (P / 16
// lanes a row, 512 / P rows a warp instruction), so the CTA has W = RC * P / 512 warps; a warp
// keeps U = 4 steps in flight. C CTAs run on each SM (a persistent grid of SMs x C CTAs walking row
// blocks), so R = C * RC rows are open on an SM. 1 GiB is read a run, the best of three after a
// warm-up. Prints a line per point: pitch p rc c rows_sm warps_sm us GB/s. Its outputs are in runs/
// (rowprobe_<arch>.txt the architecture's reference card, rowprobe_<arch>_<card>.txt another card
// of it), first line the card and its idle clocks (nvidia-smi), last line RPDONE. The die's read
// ceiling, the most GB/s of any point over the card's nominal bus (bus_bits x gbps / 8), is a fact
// the route analyzer reads (route_analyzer.cpp kDramCeiling, held equal to the runs by
// tools/bench/rowprobe/ceilings.py --check). Build and run: nvcc -O3 -arch=native rowprobe.cu -o
// rowprobe && ./rowprobe
#include <cstdio>
#include <cuda_runtime.h>

template <int U>
__global__ void probe(const uint4* __restrict__ base, long long pitch16, int rc, int p16,
                      int blocks, unsigned* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lanes_row   = p16;            // lanes a row: P / 16
    const int rows_warp   = 32 / lanes_row; // rows a warp instruction covers
    const int row_in_cta  = warp * rows_warp + lane / lanes_row;
    const int col16       = lane % lanes_row;
    const long long steps = pitch16 / p16;
    unsigned acc          = 0;
    for (int b = blockIdx.x; b < blocks; b += gridDim.x) {
        const uint4* row = base + ((long long)b * rc + row_in_cta) * pitch16 + col16;
#pragma unroll 1
        for (long long s = 0; s < steps; s += U) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const long long ss = s + u < steps ? s + u : s;
                v[u]               = __ldg(row + ss * p16);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const int sms      = prop.multiProcessorCount;
    const size_t bytes = size_t(1) << 30; // 1 GiB of rows, read once a run
    char* base;
    unsigned* out;
    cudaMalloc(&base, bytes + (1 << 20));
    cudaMalloc(&out, 4);
    cudaMemset(base, 1, bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    printf("# %s sms %d\n# pitch p rc c rows_sm warps_sm us GBps\n", prop.name, sms);
    const int pitches[] = {2304, 6912, 9216};
    const int ps[]      = {32, 64, 128, 256};
    const int rcs[]     = {16, 32, 64};
    const int cs[]      = {1, 2, 4, 8, 16};
    for (int pitch : pitches)
        for (int p : ps)
            for (int rc : rcs)
                for (int c : cs) {
                    const int w = rc * p / 512;
                    if (w < 1 || w > 32 || w * c > 64) continue;
                    if (pitch % p != 0) continue;
                    const long long rows = (long long)(bytes / pitch) / rc * rc;
                    const int blocks     = int(rows / rc);
                    float best           = 1e30f;
                    for (int rep = 0; rep < 4; ++rep) {
                        cudaEventRecord(e0);
                        probe<4><<<sms * c, w * 32>>>(reinterpret_cast<const uint4*>(base),
                                                      pitch / 16, rc, p / 16, blocks, out);
                        cudaEventRecord(e1);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        if (rep > 0 && ms < best) best = ms;
                    }
                    if (cudaGetLastError() != cudaSuccess) {
                        printf("err pitch %d p %d rc %d c %d\n", pitch, p, rc, c);
                        continue;
                    }
                    const double gbps = (double)blocks * rc * pitch / (best * 1e-3) / 1e9;
                    printf("%d %d %d %d %d %d %.1f %.1f\n", pitch, p, rc, c, rc * c, w * c,
                           best * 1e3, gbps);
                    fflush(stdout);
                }
    return 0;
}
