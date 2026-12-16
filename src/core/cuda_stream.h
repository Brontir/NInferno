#pragma once

// cudaStream_t (and cudaEvent_t) for headers that only name a stream in a declaration. Under
// NINFERNO_HOST_ONLY (the host part of the selector, built with no CUDA runtime, #620 step 11) the
// handle type is spelled as the runtime spells it; otherwise this is cuda_runtime.h.

#ifdef NINFERNO_HOST_ONLY
struct CUstream_st;
using cudaStream_t = CUstream_st*;
struct CUevent_st;
using cudaEvent_t = CUevent_st*;
struct dim3; // launch-shape parameters in declarations (complete only in CUDA builds)
#else
#    include <cuda_runtime.h>
#endif
