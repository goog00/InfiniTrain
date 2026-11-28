#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

__global__ void StridedCopyKernel(uint8_t *dst, const uint8_t *src,
                                  StridedIndex dst_index, StridedIndex src_index,
                                  size_t count, size_t element_size) {
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += step) {
    auto *out = dst + dst_index.Offset(index) * element_size;
    const auto *in = src + src_index.Offset(index) * element_size;
    for (size_t byte = 0; byte < element_size; ++byte) {
      out[byte] = in[byte];
    }
  }
}

void StridedCopy(Tensor &dst, const Tensor &src) {
  const size_t count = dst.NumElements();
  if (count == 0) {
    return;
  }
  auto device = dst.GetDevice();
  auto *stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  const auto cuda_stream = static_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
  constexpr unsigned threads = 256;
  const auto blocks = std::min((count - 1) / threads + 1, size_t{65535});
  StridedCopyKernel<<<blocks, threads, 0, cuda_stream>>>(
      static_cast<uint8_t *>(dst.DataPtr()),
      static_cast<const uint8_t *>(src.DataPtr()), MakeStridedIndex(dst),
      MakeStridedIndex(src), count, kDataTypeToSize.at(dst.Dtype()));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCUDA, StridedCopy, StridedCopy)

}  // namespace infini_train::kernels::cuda
