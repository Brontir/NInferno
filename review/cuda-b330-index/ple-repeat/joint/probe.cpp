
#include "core/device_class.h"
#include "core/weight_walk.h"
#include <cuda_runtime.h>
#include <cstdlib>
namespace ninferno {
const DeviceClass& current_device_class() {
 static DeviceClass c{};
 if(cudaDeviceGetAttribute(&c.sms,cudaDevAttrMultiProcessorCount,0)!=cudaSuccess)std::abort();
 return c;
}
int kernel_resident_ctas_per_sm(const void* fn,int threads,std::size_t dynamic) {
 int count=0;if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,fn,threads,dynamic)!=cudaSuccess)std::abort();
 return count;
}
const DeviceClass* substituted_device_class() noexcept{return nullptr;}
std::size_t class_l2_bytes(const DeviceClass&) noexcept{
 int bytes=0;
 if(cudaDeviceGetAttribute(&bytes,cudaDevAttrL2CacheSize,0)!=cudaSuccess)std::abort();
 return bytes;
}
int WeightWalk::sms_held(cudaStream_t,int most) noexcept{return std::getenv("SMALL")?most:0;}
}
