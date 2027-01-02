#include "core/device_class.h"
#include <cuda_bf16.h>
namespace ninferno::ops::detail::probe {
using U=unsigned char;
bool reset_group(U* const* list,int layers,size_t bytes,size_t pitch,int value,cudaStream_t stream){
    const auto first=std::uintptr_t(list[0]);
    if(layers<2||pitch<bytes||pitch>2147483647)return false;
    for(int p=1;p<2*layers;p++)if(std::uintptr_t(list[p])!=first+p*pitch)return false;
    if(pitch==bytes)CUDA_CHECK(cudaMemsetAsync(list[0],value,bytes*2*layers,stream));
    else CUDA_CHECK(cudaMemset2DAsync(list[0],pitch,value,bytes,2*layers,stream));
    return true;
}
}
