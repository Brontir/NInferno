#include <limits>
#include "core/device_class.h"
#include <cuda_bf16.h>
namespace ninferno::models::qwen3_5 {
struct Transfers{unsigned char* slots[16];};
struct Shape{std::size_t offset,pitch,width,height;};

bool transfer_layers(unsigned char* device, const unsigned char* host, std::size_t device_stride,
                     std::size_t layer_bytes, const Shape& box, std::size_t layers, bool upload,
                     cudaStream_t stream) {
    const auto pitch = box.pitch;
    if (layer_bytes % pitch || device_stride % pitch ||
        pitch > std::numeric_limits<std::int32_t>::max())
        return false;
    auto d = make_cudaPitchedPtr(device + box.offset, pitch, pitch, device_stride / pitch);
    auto h = make_cudaPitchedPtr(const_cast<unsigned char*>(host) + box.offset, pitch, pitch,
                                 layer_bytes / pitch);
    const cudaMemcpy3DParms params{.srcPtr = upload ? h : d,
                                   .dstPtr = upload ? d : h,
                                   .extent = make_cudaExtent(box.width, box.height, layers),
                                   .kind =
                                       upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost};
    CUDA_CHECK(cudaMemcpy3DAsync(&params, stream));
    return true;
}
}
