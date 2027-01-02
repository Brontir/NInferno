#include "core/device.h"
namespace ninferno {
const DeviceClass* substituted_device_class() noexcept { return nullptr; }
const DeviceClass& current_device_class() {
    static DeviceClass current=[](){
        DeviceClass d{};
        CUDA_CHECK(cudaDeviceGetAttribute(&d.sms,cudaDevAttrMultiProcessorCount,0));
        return d;
    }();
    return current;
}
void cuda_check(cudaError_t e, const char* expr, const char* file, int line){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(expr)+" "+cudaGetErrorString(e));
}
}
