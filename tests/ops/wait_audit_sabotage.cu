// Sabotage fixture for tools/wait_sass_audit.py (ctest ninferno_wait_sass_audit_sabotage_test): two
// kernels that take the sums another CTA leaves, as the int8 ring tile does. One looks at them
// once, the code ptxas makes of a loop over a weak load (ld.global.cg), written out here so the
// SASS carries it whatever the compiler does. The other loops until they are there. The audit must
// flag the first and nothing else.
#include <cuda_runtime.h>

namespace ninferno::test::wait_audit {
namespace {

__device__ __forceinline__ float4 look(const float4* p) {
    float4 v;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ bool missing(float v) { return __float_as_uint(v) == 0xffffffffU; }

} // namespace

__global__ void wait_audit_one_look(const float4* parts, float4* out) {
    out[blockIdx.x] = look(parts + blockIdx.x);
}

__global__ void wait_audit_loop(const float4* parts, float4* out) {
    float4 v;
    do {
        v = look(parts + blockIdx.x);
    } while (missing(v.x) || missing(v.y) || missing(v.z) || missing(v.w));
    out[blockIdx.x] = v;
}

} // namespace ninferno::test::wait_audit
