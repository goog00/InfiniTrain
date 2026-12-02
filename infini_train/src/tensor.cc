#include "infini_train/include/tensor.h"

#include <ctype.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"

#ifdef USE_CUDA
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#endif

namespace infini_train {
namespace {

size_t CheckedAdd(size_t lhs, size_t rhs) {
  CHECK_LE(rhs, std::numeric_limits<size_t>::max() - lhs) << "Tensor size overflow";
  return lhs + rhs;
}

size_t CheckedMultiply(size_t lhs, size_t rhs) {
  CHECK(lhs == 0 || rhs <= std::numeric_limits<size_t>::max() / lhs)
      << "Tensor size overflow";
  return lhs * rhs;
}

size_t ElementCount(const std::vector<int64_t> &dims) {
  bool empty = false;
  for (auto dim : dims) {
    CHECK_GE(dim, 0);
    empty |= dim == 0;
  }
  if (empty) {
    return 0;
  }
  size_t count = 1;
  for (auto dim : dims) {
    count = CheckedMultiply(count, dim);
  }
  CHECK_LE(count, std::numeric_limits<int64_t>::max());
  return count;
}

std::vector<int64_t> DenseStrides(const std::vector<int64_t> &dims) {
  std::vector<int64_t> strides(dims.size());
  size_t stride = 1;
  for (size_t axis = dims.size(); axis-- > 0;) {
    CHECK_LE(stride, std::numeric_limits<int64_t>::max());
    strides[axis] = stride;
    stride = CheckedMultiply(stride, std::max<int64_t>(dims[axis], 1));
  }
  return strides;
}

#if defined(USE_CUDA) && CUDART_VERSION >= 12080
bool TryEnqueueCudaUpload(void *dst, const void *src, size_t bytes,
                          cudaStream_t stream) {
  cudaMemcpyAttributes attributes{};
  // The caller may modify or destroy the host storage as soon as To returns.
  attributes.srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;
  size_t attributes_index = 0;
#if CUDART_VERSION >= 13000
  const void *destination = dst;
  const auto upload_status = cudaMemcpyBatchAsync(
      &destination, &src, &bytes, 1, &attributes, &attributes_index, 1, stream);
#else
  void *source = const_cast<void *>(src);
  size_t failed_index = 0;
  const auto upload_status =
      cudaMemcpyBatchAsync(&dst, &source, &bytes, 1, &attributes,
                           &attributes_index, 1, &failed_index, stream);
#endif
  if (upload_status == cudaErrorNotSupported ||
      upload_status == cudaErrorCallRequiresNewerDriver) {
    // Clear this handled error before submitting work on the fallback path.
    const auto last_status = cudaGetLastError();
    if (last_status != upload_status) {
      CUDA_CHECK(last_status);
    }
    return false;
  }
  CUDA_CHECK(upload_status);
  return true;
}
#endif

}  // namespace

#ifdef USE_CUDA
namespace {
struct CudaSubmission {
  cudaStream_t stream;
  uint64_t sequence = 0;
};

struct TrackedCudaAccess {
  size_t begin;
  size_t end;
  bool write;
  std::shared_ptr<CudaSubmission> submission;
};
}  // namespace
#endif

struct TensorBuffer::StreamUses {
#ifdef USE_CUDA
  explicit StreamUses(core::Stream *stream)
      : allocation_stream(
            static_cast<core::cuda::CudaStream *>(stream)->cuda_stream()) {}

  // The CUDA runtime owns the stream handles for the process lifetime.
  cudaStream_t allocation_stream;
  std::mutex mutex;
  std::unordered_map<cudaStream_t, cudaEvent_t> last_use;
  std::vector<TrackedCudaAccess> accesses;
#endif
};

struct core::TensorAccessGuard::State {
#ifdef USE_CUDA
  struct Request {
    std::shared_ptr<TensorBuffer> buffer;
    core::Stream *stream;
    TrackedCudaAccess access;
  };

  static thread_local State *active;
  State *parent = nullptr;
  bool started = false;
  std::vector<Request> requests;
  std::vector<std::shared_ptr<CudaSubmission>> submissions;
#endif
};

#ifdef USE_CUDA
thread_local core::TensorAccessGuard::State
    *core::TensorAccessGuard::State::active = nullptr;
#endif

core::TensorAccessGuard::TensorAccessGuard(std::string_view operation)
    : operation_(operation) {}

core::TensorAccessGuard::~TensorAccessGuard() { Finish(); }

void core::TensorAccessGuard::Add(const Tensor &tensor, TensorAccessMode mode,
                                  Stream *stream) {
#ifdef USE_CUDA
  if (!tensor.buffer_ || !tensor.buffer_->stream_uses_ ||
      tensor.NumElements() == 0) {
    return;
  }
  if (!state_) {
    state_ = std::make_unique<State>();
  }
  CHECK(!state_->started);
  if (!stream) {
    const auto device = tensor.GetDevice();
    stream = GetDeviceGuardImpl(device.type())->GetStream(device);
  }
  const auto handle = static_cast<cuda::CudaStream *>(stream)->cuda_stream();
  auto &submissions = state_->submissions;
  auto match = std::find_if(
      submissions.begin(), submissions.end(),
      [handle](const auto &item) { return item->stream == handle; });
  if (match == submissions.end()) {
    submissions.push_back(
        std::make_shared<CudaSubmission>(CudaSubmission{handle}));
    match = std::prev(submissions.end());
  }
  state_->requests.push_back(
      {tensor.buffer_,
       stream,
       {tensor.offset_, tensor.offset_ + tensor.StorageSpanBytes(),
        mode != TensorAccessMode::kRead, *match}});
#else
  (void)tensor;
  (void)mode;
  (void)stream;
#endif
}

void core::TensorAccessGuard::Begin() {
#ifdef USE_CUDA
  if (!state_) {
    return;
  }
  CHECK(!state_->started);
  std::lock_guard lock(cuda::CudaSubmissionMutex());
  const auto conflicts = [](const TrackedCudaAccess &left,
                            const TrackedCudaAccess &right) {
    return left.submission->stream != right.submission->stream &&
           (left.write || right.write) && left.begin < right.end &&
           right.begin < left.end;
  };
  const auto reject = [&](const State::Request &request,
                          const TrackedCudaAccess &prior) {
    const auto &access = request.access;
    std::ostringstream message;
    message << operation_ << ": conflicting CUDA access to shared Storage "
            << request.buffer.get() << ": stream " << access.submission->stream
            << (access.write ? " writes [" : " reads [") << access.begin << ", "
            << access.end << "), overlaps stream " << prior.submission->stream
            << (prior.write ? " write [" : " read [") << prior.begin << ", "
            << prior.end
            << "); establish a stream dependency before submitting";
    throw std::runtime_error(message.str());
  };
  for (const auto &request : state_->requests) {
    const auto &access = request.access;
    auto &previous = request.buffer->stream_uses_->accesses;
    std::erase_if(previous, [](const auto &prior) {
      return cuda::IsCudaAccessComplete(prior.submission->stream,
                                        prior.submission->sequence);
    });
    for (const auto &prior : previous) {
      if (!conflicts(prior, access)) {
        continue;
      }
      core::DeviceGuard guard(request.buffer->GetDevice());
      if (!cuda::IsCudaAccessOrdered(prior.submission->stream,
                                     prior.submission->sequence,
                                     access.submission->stream)) {
        reject(request, prior);
      }
    }
    if (state_->submissions.size() > 1) {
      for (const auto &other : state_->requests) {
        if (&other == &request) {
          break;
        }
        if (other.buffer == request.buffer && conflicts(other.access, access)) {
          reject(request, other.access);
        }
      }
    }
  }
  try {
    for (const auto &request : state_->requests) {
      request.buffer->stream_uses_->accesses.push_back(request.access);
    }
  } catch (...) {
    for (const auto &request : state_->requests) {
      std::erase_if(request.buffer->stream_uses_->accesses,
                    [&](const auto &prior) {
                      return prior.submission == request.access.submission;
                    });
    }
    throw;
  }
  state_->parent = State::active;
  State::active = state_.get();
  state_->started = true;
#endif
}

void core::TensorAccessGuard::Finish() {
#ifdef USE_CUDA
  if (!state_ || !state_->started) {
    return;
  }
  CHECK_EQ(State::active, state_.get());
  for (const auto &request : state_->requests) {
    request.buffer->RecordStream(request.stream);
  }
  {
    std::lock_guard lock(cuda::CudaSubmissionMutex());
    for (const auto &submission : state_->submissions) {
      submission->sequence = cuda::PublishCudaSubmission(submission->stream);
    }
    for (const auto &request : state_->requests) {
      const auto &access = request.access;
      std::erase_if(
          request.buffer->stream_uses_->accesses, [&](const auto &prior) {
            return prior.submission->stream == access.submission->stream &&
                   prior.submission->sequence != 0 &&
                   prior.submission->sequence < access.submission->sequence &&
                   access.begin <= prior.begin && prior.end <= access.end &&
                   (access.write || !prior.write);
          });
    }
  }
  State::active = state_->parent;
  state_.reset();
#endif
}

void core::TensorAccessGuard::RecordAllocation(TensorBuffer &buffer) {
#ifdef USE_CUDA
  const auto stream = buffer.stream_uses_->allocation_stream;
  std::shared_ptr<CudaSubmission> submission;
  // An enclosing kernel can write its freshly allocated output after a
  // nested helper returns. Keep that first access pending until it submits.
  for (auto *scope = State::active; scope; scope = scope->parent) {
    for (const auto &candidate : scope->submissions) {
      if (candidate->stream == stream) {
        submission = candidate;
        break;
      }
    }
  }
  if (!submission) {
    std::lock_guard lock(cuda::CudaSubmissionMutex());
    submission = std::make_shared<CudaSubmission>(
        CudaSubmission{stream, cuda::PublishCudaSubmission(stream)});
  }
  buffer.stream_uses_->accesses.push_back(
      {0, buffer.Size(), true, std::move(submission)});
#else
  (void)buffer;
#endif
}

struct TensorBuffer::ParameterVersion {
  size_t begin;
  size_t end;
  std::atomic<uint64_t> counter{0};
};

struct TensorBuffer::ParameterVersions {
  std::mutex mutex;
  std::map<std::pair<size_t, size_t>, std::weak_ptr<ParameterVersion>> ranges;
};

PrintOptions &PrintOptions::Get() {
  static PrintOptions instance;
  return instance;
}

TensorBuffer::TensorBuffer(Device device, size_t size)
    : device_(device), size_(size),
      version_(std::make_shared<std::atomic<uint64_t>>(0)) {
  if (size == 0) {
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
#ifdef USE_CUDA
  if (device.type() == Device::DeviceType::kCUDA) {
    stream_uses_ = std::make_unique<StreamUses>(stream);
  }
#endif
  impl->MallocAsync(&data_, size, stream);
#ifdef USE_CUDA
  if (stream_uses_) {
    try {
      core::TensorAccessGuard::RecordAllocation(*this);
    } catch (...) {
      impl->FreeAsync(data_, stream);
      throw;
    }
  }
#endif
}

TensorBuffer::~TensorBuffer() {
  if (!data_) {
    return;
  }
  core::DeviceGuard guard(device_);
#ifdef USE_CUDA
  if (stream_uses_) {
    const auto stream = stream_uses_->allocation_stream;
    for (const auto &entry : stream_uses_->last_use) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, entry.second, 0));
      CUDA_CHECK(cudaEventDestroy(entry.second));
    }
    CUDA_CHECK(cudaFreeAsync(data_, stream));
    return;
  }
#endif
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->FreeAsync(data_, impl->GetStream(device_));
}

void *TensorBuffer::DataPtr() { return data_; }

const void *TensorBuffer::DataPtr() const { return data_; }

Device TensorBuffer::GetDevice() const { return device_; }

size_t TensorBuffer::Size() const { return size_; }

const std::shared_ptr<std::atomic<uint64_t>> &TensorBuffer::Version() const {
  return version_;
}

std::shared_ptr<TensorBuffer::ParameterVersion>
TensorBuffer::RegisterParameterVersion(size_t offset, size_t bytes) {
  const auto end = CheckedAdd(offset, bytes);
  CHECK_LE(end, Size());
  auto *ranges = parameter_versions_ptr_.load(std::memory_order_acquire);
  if (!ranges) {
    // Parameter bindings are installed when DDP builds the flat buffer.
    static std::mutex initialization_mutex;
    std::lock_guard lock(initialization_mutex);
    if (!parameter_versions_) {
      parameter_versions_ = std::make_unique<ParameterVersions>();
      parameter_versions_ptr_.store(parameter_versions_.get(),
                                    std::memory_order_release);
    }
    ranges = parameter_versions_.get();
  }
  std::lock_guard lock(ranges->mutex);
  const auto key = std::make_pair(offset, end);
  auto next = ranges->ranges.lower_bound(key);
  if (next == ranges->ranges.end() || next->first != key) {
    CHECK(next == ranges->ranges.end() || end <= next->first.first);
    CHECK(next == ranges->ranges.begin() || std::prev(next)->first.second <= offset);
  }
  auto &entry = ranges->ranges[key];
  auto version = entry.lock();
  if (!version) {
    version = std::make_shared<ParameterVersion>(offset, end);
    entry = version;
  }
  return version;
}

void TensorBuffer::MarkModified(size_t offset, size_t bytes) {
  if (bytes == 0) {
    return;
  }
  version_->fetch_add(1, std::memory_order_relaxed);
  if (auto *ranges = parameter_versions_ptr_.load(std::memory_order_acquire)) {
    std::lock_guard lock(ranges->mutex);
    const size_t end = offset + bytes;
    auto it = ranges->ranges.lower_bound({offset, 0});
    if (it != ranges->ranges.begin()) {
      --it;
    }
    for (; it != ranges->ranges.end() && it->first.first < end; ++it) {
      if (it->first.second > offset) {
        if (auto version = it->second.lock()) {
          version->counter.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }
}

void TensorBuffer::RecordStream(core::Stream *stream) {
#ifdef USE_CUDA
  if (stream_uses_ && stream) {
    const auto cuda_stream =
        static_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
    if (cuda_stream == stream_uses_->allocation_stream) {
      return;
    }
    core::DeviceGuard guard(device_);
    std::lock_guard lock(stream_uses_->mutex);
    auto &event = stream_uses_->last_use[cuda_stream];
    cudaError_t record_status = cudaSuccess;
    if (!event) {
      record_status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    }
    if (record_status == cudaSuccess) {
      record_status = cudaEventRecord(event, cuda_stream);
    }
    if (record_status != cudaSuccess) {
      // A launch can already be in flight when event recording fails.
      const auto completion = cudaStreamSynchronize(cuda_stream);
      CUDA_CHECK(completion);
      CUDA_CHECK(record_status);
    }
  }
#else
  (void)stream;
#endif
}

// Tensor implementation
Tensor::Tensor(const std::vector<int64_t> &dims, DataType dtype, Device device,
               bool requires_grad)
    : dims_(dims), num_elements_(ElementCount(dims)), dtype_(dtype),
      requires_grad_(requires_grad) {
  strides_ = DenseStrides(dims);
  buffer_ = std::make_shared<TensorBuffer>(device, SizeInBytes());
}

Tensor::Tensor(const Tensor &tensor, size_t offset,
               const std::vector<int64_t> &dims)
    : Tensor(tensor, offset, dims,
             offset == 0 && dims == tensor.dims_ ? tensor.strides_
                                                 : DenseStrides(dims)) {
  CHECK(tensor.IsContiguous() || (offset == 0 && dims == tensor.dims_))
      << "A contiguous storage segment requires a contiguous source";
}

Tensor::Tensor(const Tensor &tensor, size_t offset_bytes,
               const std::vector<int64_t> &dims,
               const std::vector<int64_t> &strides)
    : buffer_(tensor.buffer_),
      offset_(CheckedAdd(tensor.offset_, offset_bytes)),
      dims_(dims),
      strides_(strides),
      parameter_version_(tensor.parameter_version_),
      num_elements_(ElementCount(dims)),
      dtype_(tensor.dtype_),
      is_view_(true),
      is_expert_parallel_(tensor.is_expert_parallel_) {
  CHECK_EQ(dims_.size(), strides_.size());
  for (auto stride : strides_) {
    CHECK_GE(stride, 0);
  }
  if (NumElements() == 0) {
    offset_ = std::min(offset_, buffer_->Size());
  }
  CHECK_EQ(offset_ % kDataTypeToSize.at(dtype_), 0);
  const auto end = CheckedAdd(offset_, StorageSpanBytes());
  CHECK_LE(end, buffer_->Size());
  if (parameter_version_ &&
      (offset_ < parameter_version_->begin || end > parameter_version_->end)) {
    // The storage version also observes writes to neighboring parameters.
    parameter_version_.reset();
  }
  (void)SizeInBytes();
  sequence_parallel_ = tensor.sequence_parallel_;
}

Tensor::Tensor(const float *data, const std::vector<int64_t> &dims,
               DataType dtype, Device device)
    : Tensor(dims, dtype, device) {
  // TODO(dcj): support more datatype
  CHECK(dtype == DataType::kFLOAT32);

  if (SizeInBytes() == 0) {
    return;
  }
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);
  core::TensorAccessGuard access("Tensor initialization");
  access.Add(*this, core::TensorAccessMode::kWrite, stream);
  access.Begin();
#if defined(USE_CUDA) && CUDART_VERSION >= 12080
  if (device.type() == Device::DeviceType::kCUDA &&
      TryEnqueueCudaUpload(
          buffer_->DataPtr(), data, buffer_->Size(),
          static_cast<core::cuda::CudaStream *>(stream)->cuda_stream())) {
    return;
  }
#endif
  impl->MemcpyAsync(buffer_->DataPtr(), data, buffer_->Size(),
                    device.type() == Device::DeviceType::kCPU
                        ? core::MemcpyKind::kD2D
                        : core::MemcpyKind::kH2D,
                    stream);
  if (device.type() == Device::DeviceType::kCUDA) {
    access.Finish();
    impl->SynchronizeStream(stream);
  }
}

void Tensor::SetData(const Tensor &tensor, size_t offset, bool preserve_data,
                     bool track_parameter_version) {
  CHECK(tensor.GetDevice() == GetDevice());
  CHECK(tensor.Dtype() == Dtype());
  CHECK(IsContiguous() && tensor.IsContiguous());
  auto new_tensor = Tensor(tensor, offset, Dims(), DenseStrides(Dims()));

  if (preserve_data) {
    new_tensor.CopyFrom(*this);
  }

  if (!SharesStorage(new_tensor) || offset_ != new_tensor.offset_) {
    MarkModified();
  }
  buffer_ = new_tensor.buffer_;
  offset_ = new_tensor.offset_;
  strides_ = std::move(new_tensor.strides_);
  parameter_version_ = track_parameter_version && NumElements() != 0
      ? buffer_->RegisterParameterVersion(offset_, SizeInBytes())
      : new_tensor.parameter_version_;
}

Device Tensor::GetDevice() const { return buffer_->GetDevice(); }

void *Tensor::DataPtr() {
  return const_cast<void *>(static_cast<const Tensor &>(*this).DataPtr());
}

const void *Tensor::DataPtr() const {
  const auto *base = static_cast<const uint8_t *>(buffer_->DataPtr());
  return offset_ == 0 ? base : base + offset_;
}

size_t Tensor::SizeInBytes() const {
  return CheckedMultiply(kDataTypeToSize.at(dtype_), num_elements_);
}

const std::vector<int64_t> &Tensor::Dims() const { return dims_; }

const std::vector<int64_t> &Tensor::Strides() const { return strides_; }

size_t Tensor::StorageOffset() const {
  return offset_ / kDataTypeToSize.at(dtype_);
}

size_t Tensor::StorageSpanBytes() const {
  if (NumElements() == 0) {
    return 0;
  }
  size_t span = 1;
  for (size_t axis = 0; axis < dims_.size(); ++axis) {
    span = CheckedAdd(span, CheckedMultiply(dims_[axis] - 1, strides_[axis]));
  }
  return CheckedMultiply(span, kDataTypeToSize.at(dtype_));
}

size_t Tensor::LogicalOffset(size_t index) const {
  size_t offset = 0;
  for (size_t axis = dims_.size(); axis-- > 0;) {
    const auto dim = static_cast<size_t>(dims_[axis]);
    offset += (index % dim) * strides_[axis];
    index /= dim;
  }
  return offset;
}

const TensorBuffer *Tensor::StorageIdentity() const { return buffer_.get(); }

bool Tensor::SharesStorage(const Tensor &other) const {
  return StorageIdentity() == other.StorageIdentity();
}

bool Tensor::MayOverlap(const Tensor &other) const {
  return SharesStorage(other) && NumElements() != 0 &&
         other.NumElements() != 0 &&
         offset_ < other.offset_ + other.StorageSpanBytes() &&
         other.offset_ < offset_ + StorageSpanBytes();
}

bool Tensor::IsNonOverlapping() const {
  if (IsContiguous()) {
    return true;
  }
  std::vector<std::pair<int64_t, int64_t>> axes;
  for (size_t axis = 0; axis < dims_.size(); ++axis) {
    if (dims_[axis] > 1) {
      axes.emplace_back(strides_[axis], dims_[axis]);
    }
  }
  std::sort(axes.begin(), axes.end());
  size_t span = 1;
  for (const auto &[stride, dim] : axes) {
    if (static_cast<size_t>(stride) < span) {
      return false;
    }
    span += (dim - 1) * static_cast<size_t>(stride);
  }
  return true;
}

std::shared_ptr<std::atomic<uint64_t>> Tensor::Version() const {
  if (parameter_version_) {
    return {parameter_version_, &parameter_version_->counter};
  }
  return buffer_->Version();
}

void Tensor::MarkModified() {
  buffer_->MarkModified(offset_, IsContiguous() ? SizeInBytes() : StorageSpanBytes());
}

void Tensor::RecordStream(core::Stream *stream) const {
  buffer_->RecordStream(stream);
}

size_t Tensor::NumElements() const { return num_elements_; }

DataType Tensor::Dtype() const { return dtype_; }

void Tensor::set_sequence_parallel(bool enabled) {
  sequence_parallel_ = enabled;
}

bool Tensor::sequence_parallel() const { return sequence_parallel_; }

std::shared_ptr<Tensor> Tensor::Detach() const {
  return std::make_shared<Tensor>(*this, 0, dims_);
}

void Tensor::Fill(Scalar value) {
  if (NumElements() == 0) {
    return;
  }
  CHECK(!is_view_ || is_leaf() || !requires_grad() ||
        !autograd::GradMode::IsEnabled())
      << "In-place Fill requires no-grad for a differentiable view";
  auto device = GetDevice();
  core::DeviceGuard guard(device);
  const auto &kernel = Dispatcher::Instance().GetKernel({device.type(), "Fill"});
  if (!IsContiguous()) {
    auto dims = dims_;
    for (size_t axis = 0; axis < dims.size(); ++axis) {
      if (strides_[axis] == 0) {
        dims[axis] = 1;
      }
    }
    auto target = std::make_shared<Tensor>(*this, 0, dims, strides_);
    CHECK(target->IsNonOverlapping()) << "Fill destination has possible overlap";
    if (!ForceContiguousInputs() &&
        (device.type() == Device::DeviceType::kCPU ||
         (device.type() == Device::DeviceType::kCUDA && dims.size() <= 8))) {
      RecordStrideFeedback("Fill", 0, *this, StridePath::kDirect,
                           "kernel writes the strided destination");
      kernel.Call<void>(target, value);
      return;
    }
    RecordStrideFeedback("Fill", 0, *target, StridePath::kMaterialized,
                         "fill temporary is copied into the destination");
    auto values = std::make_shared<Tensor>(dims, Dtype(), device);
    values->Fill(value);
    target->CopyFrom(*values);
    return;
  }
  kernel.Call<void>(shared_from_this(), value);
}

Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenMatrix() {
  CHECK(IsContiguous());
  const int64_t bs = std::accumulate(dims_.rbegin() + 1, dims_.rend(), 1,
                                     std::multiplies<int64_t>());
  return Eigen::Map<
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), bs, *dims_.rbegin());
}

Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>
Tensor::EigenVector() {
  CHECK(IsContiguous());
  CHECK_EQ(dims_.size(), 1);
  return Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic, Eigen::RowMajor>>(
      reinterpret_cast<float *>(DataPtr()), 1, dims_[0]);
}

Tensor Tensor::To(Device device) {
  const auto buffer_device = buffer_->GetDevice();
  if (device == buffer_device) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto new_tensor = Tensor(dims_, dtype_, device);
  bool uploaded = false;
#if defined(USE_CUDA) && CUDART_VERSION >= 12080
  if (buffer_device.type() == Device::DeviceType::kCPU &&
      device.type() == Device::DeviceType::kCUDA && NumElements() != 0 &&
      IsContiguous()) {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *stream =
        static_cast<core::cuda::CudaStream *>(impl->GetStream(device));
    core::TensorAccessGuard access("To");
    access.Add(new_tensor, core::TensorAccessMode::kWrite, stream);
    access.Begin();
    uploaded = TryEnqueueCudaUpload(new_tensor.DataPtr(), DataPtr(),
                                    SizeInBytes(), stream->cuda_stream());
    if (uploaded) {
      new_tensor.MarkModified();
    }
  }
#endif
  if (!uploaded) {
    new_tensor.CopyFrom(*this);
  }

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(device));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;

  return new_tensor;
}

Tensor Tensor::To(DataType dtype) {
  if (dtype == dtype_) {
    auto new_tensor = Tensor(*this, 0, dims_);
    new_tensor.requires_grad_ = requires_grad_;
    new_tensor.sequence_parallel_ = sequence_parallel_;
    new_tensor.is_expert_parallel_ = is_expert_parallel_;
    if (grad_) {
      new_tensor.grad_ =
          std::make_unique<Tensor>(*grad_.get(), 0, grad_->dims_);
    }
    return new_tensor;
  }

  auto device = GetDevice();
  core::DeviceGuard guard(device);

  auto kernel = Dispatcher::Instance().GetKernel({device.type(), "Cast"});
  auto new_tensor =
      *kernel.Call<std::shared_ptr<Tensor>>(shared_from_this(), dtype);

  if (grad_) {
    new_tensor.grad_ = std::make_unique<Tensor>(grad_->To(dtype));
  }

  new_tensor.requires_grad_ = requires_grad_;
  new_tensor.sequence_parallel_ = sequence_parallel_;
  new_tensor.is_expert_parallel_ = is_expert_parallel_;
  return new_tensor;
}

void Tensor::CopyFrom(const Tensor &src) {
  CHECK(Dtype() == src.Dtype())
      << "Tensor::CopyFrom dtype mismatch: dst=" << static_cast<int>(Dtype())
      << " src=" << static_cast<int>(src.Dtype());
  CHECK_EQ(NumElements(), src.NumElements())
      << "Tensor::CopyFrom element count mismatch";
  CHECK(Dims() == src.Dims()) << "Tensor::CopyFrom shape mismatch";

  if (NumElements() == 0 ||
      (SharesStorage(src) && offset_ == src.offset_ && strides_ == src.strides_)) {
    return;
  }
  CHECK(IsNonOverlapping())
      << "CopyFrom destination has possible internal overlap";
  CHECK(!is_view_ || is_leaf() || !requires_grad() ||
        !autograd::GradMode::IsEnabled())
      << "In-place CopyFrom requires no-grad for a differentiable view";
  core::TensorAccessGuard access("CopyFrom");
  access.Add(src, core::TensorAccessMode::kRead);
  access.Add(*this, core::TensorAccessMode::kWrite);
  access.Begin();
  if (MayOverlap(src)) {
    RecordStrideFeedback("CopyFrom", 0, src, StridePath::kMaterialized,
                         "source may overlap the destination");
    CopyFrom(*src.ContiguousCopy());
    return;
  }
  const Device dst_dev = GetDevice();
  const Device src_dev = src.GetDevice();
  const bool dst_cpu = dst_dev.type() == Device::DeviceType::kCPU;
  const bool src_cpu = src_dev.type() == Device::DeviceType::kCPU;

  if (dst_dev != src_dev) {
    if (!src.IsContiguous()) {
      CopyFrom(*src.ContiguousCopy());
      return;
    }
    if (!IsContiguous()) {
      Tensor packed(dims_, dtype_, dst_dev);
      packed.CopyFrom(src);
      CopyFrom(packed);
      return;
    }
    if (!dst_cpu && !src_cpu) {
      Tensor staging(dims_, dtype_, Device());
      staging.CopyFrom(src);
      CopyFrom(staging);
      return;
    }
  }

  const Device execution_device = dst_cpu ? src_dev : dst_dev;
  core::DeviceGuard guard(execution_device);
  auto *impl = core::GetDeviceGuardImpl(execution_device.type());
  auto *stream = impl->GetStream(execution_device);
  if (IsContiguous() && src.IsContiguous()) {
    auto kind = core::MemcpyKind::kD2D;
    if (dst_dev != src_dev) {
      kind = dst_cpu ? core::MemcpyKind::kD2H : core::MemcpyKind::kH2D;
    }
    impl->MemcpyAsync(DataPtr(), src.DataPtr(), SizeInBytes(), kind, stream);
  } else if (const auto key = Dispatcher::KeyT{dst_dev.type(), "StridedCopy"};
             dims_.size() <= 16 && Dispatcher::Instance().HasKernel(key)) {
    Dispatcher::Instance().GetKernel(key).Call<void, Tensor &, const Tensor &>(
        *this, src);
  } else {
    const auto element_size = kDataTypeToSize.at(dtype_);
    auto *dst_data = static_cast<uint8_t *>(DataPtr());
    const auto *src_data = static_cast<const uint8_t *>(src.DataPtr());
    for (size_t index = 0; index < NumElements(); ++index) {
      auto *dst_element = dst_data + LogicalOffset(index) * element_size;
      const auto *src_element = src_data + src.LogicalOffset(index) * element_size;
      if (dst_cpu) {
        std::memcpy(dst_element, src_element, element_size);
      } else {
        impl->MemcpyAsync(dst_element, src_element, element_size,
                          core::MemcpyKind::kD2D, stream);
      }
    }
  }
  MarkModified();
  access.Finish();
  if (dst_dev != src_dev) {
    impl->SynchronizeStream(stream);
  }
}

void Tensor::CopyFrom(const std::shared_ptr<Tensor> &src) { CopyFrom(*src); }

// operator overloading
std::shared_ptr<Tensor> Tensor::Equals(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Equals>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Equals(float scalar) {
  return std::make_shared<autograd::EqualsScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Lt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Lt(float scalar) {
  return std::make_shared<autograd::LtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Gt>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Gt(float scalar) {
  return std::make_shared<autograd::GtScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Le(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Le>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Le(float scalar) {
  return std::make_shared<autograd::LeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Ge>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Ge(float scalar) {
  return std::make_shared<autograd::GeScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::And(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::And>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Or(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Or>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Add>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Add(float scalar) {
  return std::make_shared<autograd::AddScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sub(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Sub>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Mul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Mul(float scalar) {
  return std::make_shared<autograd::MulScalar>(scalar)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Div(const std::shared_ptr<Tensor> &other) {
  CHECK_EQ(static_cast<int>(GetDevice().type()),
           static_cast<int>(other->GetDevice().type()));
  return std::make_shared<autograd::Div>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Neg() {
  return std::make_shared<autograd::Neg>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reciprocal() {
  return std::make_shared<autograd::Reciprocal>()->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sin() {
  return std::make_shared<autograd::Sin>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Cos() {
  return std::make_shared<autograd::Cos>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Tanh() {
  return std::make_shared<autograd::Tanh>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Pow(float exponent) {
  return std::make_shared<autograd::Pow>(exponent)->Apply(
      {shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Rsqrt() {
  return std::make_shared<autograd::Rsqrt>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Exp() {
  return std::make_shared<autograd::Exp>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Log() {
  return std::make_shared<autograd::Log>()->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Mean(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Mean>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Sum(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Sum>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Min(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Min>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Max(int64_t dim, bool keep_dim) {
  return std::make_shared<autograd::Max>(dim, keep_dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Gather(int dim,
                                       const std::shared_ptr<Tensor> &index) {
  CHECK(GetDevice() == index->GetDevice())
      << "index must be on the same device as input.";
  return std::make_shared<autograd::Gather>(dim)->Apply(
      {shared_from_this(), index})[0];
}

std::shared_ptr<Tensor> Tensor::RepeatInterleave(int64_t repeat, int64_t dim) {
  if (dim < 0) {
    dim += dims_.size();
  }
  return std::make_shared<autograd::RepeatInterleave>(repeat, dim)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Flatten(int64_t start, int64_t end) {
  if (dims_.empty()) {
    CHECK(start == 0 || start == -1);
    CHECK(end == 0 || end == -1);
    return View({1});
  }
  const auto ndim = static_cast<int64_t>(dims_.size());
  auto start_dim = start >= 0 ? start : start + ndim;
  auto end_dim = end >= 0 ? end : end + ndim;
  CHECK(start_dim >= 0 && end_dim >= start_dim && end_dim < ndim);

  std::vector<int64_t> new_shape;
  new_shape.insert(new_shape.end(), dims_.begin(), dims_.begin() + start_dim);
  new_shape.push_back(ElementCount(
      std::vector<int64_t>(dims_.begin() + start_dim, dims_.begin() + end_dim + 1)));
  new_shape.insert(new_shape.end(), dims_.begin() + end_dim + 1, dims_.end());

  return Reshape(new_shape);
}

std::shared_ptr<Tensor> Tensor::MaskedFill(const std::shared_ptr<Tensor> &mask,
                                           float value) {
  return std::make_shared<autograd::Mask>(mask, value)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Matmul(const std::shared_ptr<Tensor> &other) {
  return std::make_shared<autograd::Matmul>()->Apply(
      {shared_from_this(), other})[0];
}

std::shared_ptr<Tensor> Tensor::Outer(const std::shared_ptr<Tensor> &other) {
  // TODO(zbl): Use Reshape + MatMul
  return std::make_shared<autograd::Outer>()->Apply(
      {shared_from_this(), other})[0];
}

// distribution
std::shared_ptr<Tensor> Tensor::Uniform(float from, float to,
                                        std::optional<std::mt19937> generator) {
  return nn::init::Uniform(shared_from_this(), from, to, generator);
}

// autograd related
std::shared_ptr<Tensor> Tensor::RequiresGrad() {
  requires_grad_ = true;
  return shared_from_this();
}

std::shared_ptr<Tensor> Tensor::grad() const { return grad_; };
void Tensor::set_grad(const std::shared_ptr<Tensor> &grad) {
  if (grad) {
    CHECK(grad->GetDevice() == GetDevice());
    CHECK(grad->Dtype() == Dtype());
    CHECK(grad->Dims() == Dims());
    CHECK(grad->IsContiguous()) << "Gradient buffer must be contiguous";
    grad_ = grad;
  } else {
    grad_.reset();
  }
}

bool Tensor::requires_grad() const { return requires_grad_; }
void Tensor::set_requires_grad(bool requires_grad) {
  requires_grad_ = requires_grad;
}

bool Tensor::is_expert_parallel() const { return is_expert_parallel_; }
void Tensor::set_is_expert_parallel(bool is_expert_parallel) {
  is_expert_parallel_ = is_expert_parallel;
}

bool Tensor::is_leaf() const { return is_leaf_; }
void Tensor::set_is_leaf(bool is_leaf) { is_leaf_ = is_leaf; }

std::shared_ptr<autograd::Function> Tensor::grad_fn() const { return grad_fn_; }
void Tensor::set_grad_fn(std::shared_ptr<autograd::Function> grad_fn) {
  grad_fn_ = grad_fn;
}

int Tensor::output_idx() const { return output_idx_; }
void Tensor::set_output_idx(int output_idx) { output_idx_ = output_idx; }

void Tensor::ZeroGrad(bool set_to_none) {
  if (grad_) {
    if (set_to_none) {
      grad_.reset();
    } else {
      grad_->Fill(0.0);
    }
  }
}

void Tensor::MarkGradOverwriteOnNextAccum() { grad_overwrite_once_ = true; }

bool Tensor::ConsumeGradOverwriteFlag() {
  bool flag = grad_overwrite_once_;
  grad_overwrite_once_ = false;
  return flag;
}

void Tensor::Backward(std::shared_ptr<Tensor> gradient, bool retain_graph,
                      bool create_graph) const {
  CHECK(!retain_graph && !create_graph) << "Not implemented yet!";
  if (grad_fn_) {
    if (!gradient) {
      CHECK_EQ(dims_.size(), 0);
      gradient =
          std::make_shared<Tensor>(std::vector<int64_t>{}, dtype_, GetDevice());
      gradient->Fill(1.0);
    } else {
      CHECK_EQ(static_cast<int>(GetDevice().type()),
               static_cast<int>(gradient->GetDevice().type()));
      CHECK_EQ(static_cast<int>(dtype_), static_cast<int>(gradient->Dtype()));
      CHECK_EQ(dims_.size(), gradient->Dims().size());
      for (int idx = 0; idx < dims_.size(); ++idx) {
        CHECK_EQ(dims_[idx], gradient->Dims()[idx]);
      }
    }
    grad_fn_->BackwardPartial(gradient, output_idx_);
  }
}

std::shared_ptr<autograd::AccumulateGrad> Tensor::grad_accumulator() {
  CHECK_EQ(grad_fn_, nullptr)
      << "grad_accumulator() should only be called on leaf tensors";

  if (!requires_grad_) {
    return nullptr;
  }

  // TODO(dcj): should lock in multi-thread environment

  if (grad_accumulator_ == nullptr) {
    grad_accumulator_ =
        std::make_shared<autograd::AccumulateGrad>(shared_from_this());
  }

  return grad_accumulator_;
}

void Tensor::ResetAccumulator() {
  if (grad_accumulator_) {
    grad_accumulator_.reset();
  }
}

void Tensor::RegisterPreAccumulateGradHook(
    std::shared_ptr<autograd::PreAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "pre accumulate grad hooks cannot be registered on non-leaf tensors";

  pre_accumulate_grad_hook_ = hook;
}

autograd::PreAccumulateGradHook *Tensor::pre_accumulate_grad_hook() const {
  return pre_accumulate_grad_hook_.get();
}

void Tensor::RegisterPostAccumulateGradHook(
    std::shared_ptr<autograd::PostAccumulateGradHook> hook) {
  CHECK(requires_grad_)
      << "cannot register a hook on a tensor that doesn't require gradient";

  CHECK_EQ(grad_fn_, nullptr)
      << "post accumulate grad hooks cannot be registered on non-leaf tensors";

  post_accumulate_grad_hook_ = hook;
}

autograd::PostAccumulateGradHook *Tensor::post_accumulate_grad_hook() const {
  return post_accumulate_grad_hook_.get();
}

std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
  os << "Tensor(data_ptr=" << static_cast<const void *>(tensor.DataPtr())
     << ", dims=[";
  for (const auto &dim : tensor.Dims()) {
    os << dim << ", ";
  }
  os << "], dtype=" << kDataTypeToDesc.at(tensor.Dtype())
     << ", requires_grad=" << tensor.requires_grad() << ")";
  return os;
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Equals(b);
}

std::shared_ptr<Tensor> operator==(const std::shared_ptr<Tensor> &t,
                                   float scalar) {
  return t->Equals(scalar);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Lt(b);
}

std::shared_ptr<Tensor> operator<(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Gt(b);
}

std::shared_ptr<Tensor> operator>(const std::shared_ptr<Tensor> &a,
                                  float scalar) {
  return a->Gt(scalar);
}

std::shared_ptr<Tensor> operator>(float scalar,
                                  const std::shared_ptr<Tensor> &a) {
  return a->Lt(scalar);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Le(b);
}

std::shared_ptr<Tensor> operator<=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator<=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return a->Ge(b);
}

std::shared_ptr<Tensor> operator>=(const std::shared_ptr<Tensor> &a,
                                   float scalar) {
  return a->Ge(scalar);
}

std::shared_ptr<Tensor> operator>=(float scalar,
                                   const std::shared_ptr<Tensor> &a) {
  return a->Le(scalar);
}

std::shared_ptr<Tensor> operator&(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->And(b);
}

std::shared_ptr<Tensor> operator|(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->Or(b);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Add(t2);
}

std::shared_ptr<Tensor> operator+(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Sub(t2);
}

std::shared_ptr<Tensor> operator-(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Neg()->Add(scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Add(-scalar);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &t) {
  return t->Neg();
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Mul(t2);
}

std::shared_ptr<Tensor> operator*(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t1,
                                  const std::shared_ptr<Tensor> &t2) {
  return t1->Div(t2);
}

std::shared_ptr<Tensor> operator/(float scalar,
                                  const std::shared_ptr<Tensor> &t) {
  return t->Reciprocal()->Mul(scalar);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &t,
                                  float scalar) {
  return t->Mul(1.0f / scalar);
}

void Tensor::SaveAsNpy(const std::string &path) const {
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();
  const size_t num_bytes = num_elements * sizeof(float);

  // Prepare host buffer
  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  // Write .npy file
  std::ofstream file(path, std::ios::binary);
  CHECK(file.is_open()) << "Failed to open file for writing: " << path;

  // Write magic string
  file.write("\x93NUMPY", 6);

  // Write version
  uint8_t major = 1;
  uint8_t minor = 0;
  file.put(major);
  file.put(minor);

  // Construct header
  std::ostringstream header_ss;
  header_ss << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < dims_.size(); ++i) {
    header_ss << dims_[i];
    if (i != dims_.size() - 1) {
      header_ss << ", ";
    }
  }
  if (dims_.size() == 1) {
    header_ss << ",";
  }
  header_ss << ") }";

  std::string header = header_ss.str();

  // Pad header to 16-byte alignment
  size_t header_len = header.size() + 1;  // +1 for newline
  size_t padding = 16 - ((10 + header_len) % 16);
  header.append(padding, ' ');
  header += '\n';

  uint16_t header_size = static_cast<uint16_t>(header.size());
  file.write(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
  file.write(header.c_str(), header.size());

  // Write data
  file.write(reinterpret_cast<const char *>(cpu_tensor.DataPtr()), num_bytes);

  file.close();
}

void Tensor::SetPrintOptions(std::optional<int64_t> precision,
                             std::optional<int64_t> threshold,
                             std::optional<int64_t> edge_items,
                             std::optional<int64_t> linewidth,
                             std::optional<std::string> profile,
                             std::optional<bool> sci_mode) {
  PrintOptions &opts = PrintOptions::Get();
  if (profile) {
    // ref: https://github.com/pytorch/pytorch/blob/main/torch/_tensor_str.py
    std::string &profile_name = *profile;
    std::transform(profile_name.begin(), profile_name.end(),
                   profile_name.begin(), ::tolower);
    if (profile_name == "default") {
      opts.precision = 4;
      opts.threshold = 1000;
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "short") {
      opts.precision = 4;
      opts.threshold = 100;
      opts.edge_items = 2;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else if (profile_name == "full") {
      opts.precision = 4;
      opts.threshold = std::numeric_limits<int64_t>::max();
      opts.edge_items = 3;
      opts.linewidth = 80;
      opts.sci_mode = std::nullopt;
    } else {
      LOG(WARNING) << "Undefined profile name: " << profile_name;
    }
  }

  if (precision) {
    opts.precision = *precision;
  }
  if (threshold) {
    opts.threshold = *threshold;
  }
  if (edge_items) {
    opts.edge_items = *edge_items;
  }
  if (linewidth) {
    opts.linewidth = *linewidth;
  }
  if (sci_mode) {
    opts.sci_mode = *sci_mode;
  }
}

void Tensor::Print(std::ostream &os) const {
  /*
      Print tensor in torch.tensor/np.array style.
  */
  // TODO(zbl): support other dtypes
  CHECK(dtype_ == DataType::kFLOAT32);

  const size_t num_elements = NumElements();

  auto impl = core::GetDeviceGuardImpl(GetDevice().type());

  impl->SynchronizeDevice(GetDevice());

  Tensor cpu_tensor(dims_, dtype_, Device());
  cpu_tensor.CopyFrom(*this);

  impl->SynchronizeDevice(GetDevice());

  const float *buffer = static_cast<float *>(cpu_tensor.DataPtr());

  const PrintOptions &opts = PrintOptions::Get();
  const int64_t precision = opts.precision;
  const int64_t threshold = opts.threshold;
  const int64_t edge_items = opts.edge_items;
  const int64_t linewidth = opts.linewidth;
  const int64_t base_indent = 8;  // length of "tensor(["

  bool use_sci = opts.sci_mode.value_or(false);
  if (!opts.sci_mode.has_value()) {
    for (int idx = 0; idx < NumElements(); ++idx) {
      const auto v = buffer[idx];
      float abs_v = std::fabs(v);
      if ((abs_v > 0.0f && abs_v < 1e-4f) || abs_v >= 1e+4f) {
        use_sci = true;
        break;
      }
    }
  }

  auto format_float = [&](float val) -> std::string {
    std::ostringstream ss;
    if (use_sci) {
      ss << std::scientific << std::setprecision(precision);
    } else {
      ss << std::fixed << std::setprecision(precision);
    }
    ss << val;
    return ss.str();
  };

  std::vector<std::string> str_vals(num_elements);
  size_t max_width = 0;
  for (size_t i = 0; i < num_elements; ++i) {
    str_vals[i] = format_float(buffer[i]);
    max_width = std::max(max_width, str_vals[i].length());
  }

  const int ndim = dims_.size();

  if (ndim == 0) {
    os << "Tensor(";
    if (num_elements == 0) {
      os << "[], ";
    } else {
      os << str_vals[0] << ", ";
    }
    os << "dtype=float32, shape=())\n";
    return;
  }

  std::function<void(int, size_t, int)> print_rec;
  print_rec = [&](int dim, size_t offset, int indent) {
    os << "[";
    size_t step = 1;
    for (int d = dim + 1; d < ndim; ++d) {
      step *= dims_[d];
    }
    int n = dims_[dim];

    if (dim == ndim - 1) {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      } else {
        int line_len = base_indent + indent + 1;
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
        os << ", ...";
        line_len += 5;  // length of ", ..."
        if (linewidth > 0 && line_len + max_width > linewidth) {
          os << "\n" << std::string(base_indent + indent + 1, ' ');
          line_len = base_indent + indent + 1;
        } else {
          os << ", ";
          line_len += 2;
        }
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            os << ", ";
            line_len += 2;
          }
          std::string item = str_vals[offset + i];
          if (linewidth > 0 && line_len + max_width > linewidth) {
            os << "\n" << std::string(base_indent + indent + 1, ' ');
            line_len = base_indent + indent + 1;
          }
          os << std::setw(max_width) << item;
          line_len += max_width;
        }
      }
    } else {
      if (n <= 2 * edge_items || num_elements <= threshold) {
        for (int i = 0; i < n; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      } else {
        for (int i = 0; i < edge_items; ++i) {
          if (i > 0) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
        os << ",\n"
           << std::string(base_indent + indent, ' ') << "...\n"
           << std::string(base_indent + indent, ' ');
        for (int i = n - edge_items; i < n; ++i) {
          if (i > n - edge_items) {
            if (dim < ndim - 2) {
              os << ",\n\n" << std::string(base_indent + indent, ' ');
            } else {
              os << ",\n" << std::string(base_indent + indent, ' ');
            }
          }
          print_rec(dim + 1, offset + i * step, indent + 1);
        }
      }
    }
    os << "]";
  };

  os << "Tensor(";
  if (num_elements == 0) {
    os << "[], ";
  } else {
    print_rec(0, 0, 0);
    os << ", \n";
  }

  os << std::string(base_indent - 1, ' ') << "dtype=float32, shape=(";
  for (size_t i = 0; i < dims_.size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    os << dims_[i];
  }
  if (dims_.size() == 1) {
    os << ",";
  }
  os << "))\n";
}
}  // namespace infini_train
