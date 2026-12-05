#include "infini_train/include/dispatcher.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string_view>

#include "infini_train/include/tensor.h"

#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {
namespace {

struct FeedbackLog {
  std::mutex mutex;
  std::vector<StrideFeedback> entries;
};

FeedbackLog &Feedback() {
  static FeedbackLog log;
  return log;
}

bool FeedbackEnabled() {
  static const bool enabled = [] {
    const auto *value = std::getenv("INFINITRAIN_STRIDE_FEEDBACK");
    return value && std::string_view(value) != "0";
  }();
  return enabled;
}

std::string LayoutString(const std::vector<int64_t> &values) {
  std::ostringstream text;
  text << '[';
  for (size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      text << ',';
    }
    text << values[index];
  }
  text << ']';
  return text.str();
}

core::TensorAccessMode DefaultOperandAccess(std::string_view name,
                                            size_t index) {
  using core::TensorAccessMode;
  if (name == "Fill" && index == 0) {
    return TensorAccessMode::kWrite;
  }
  if ((name == "AccumulateGrad" && index == 2) ||
      (name == "AdamAccumulateGrad" && index >= 1 && index <= 3)) {
    return TensorAccessMode::kReadWrite;
  }
  return TensorAccessMode::kRead;
}

bool HasStridedGemm(std::string_view name, Device::DeviceType device,
                    size_t operand) {
  return device == Device::DeviceType::kCUDA &&
      (name.starts_with("Matmul") || name == "LinearBackwardInput" ||
       name == "LinearBackwardWeight" || (name == "LinearForward" && operand < 2));
}

bool HasStridedInput(std::string_view name, const Tensor &tensor, size_t operand) {
  constexpr std::array<std::string_view, 30> elementwise{
      "NegForward", "ReciprocalForward", "SinForward", "CosForward",
      "TanhForward", "PowForward", "RsqrtForward", "ExpForward", "LogForward",
      "SigmoidForward", "EqualsForward", "EqualsScalarForward", "LtForward",
      "LtScalarForward", "LeForward", "LeScalarForward", "GtForward",
      "GtScalarForward", "GeForward", "GeScalarForward", "OrForward",
      "AndForward", "AddForward", "AddScalarForward", "SubForward",
      "MulForward", "MulScalarForward", "DivForward", "Cast", "Fill"};
  const auto device = tensor.GetDevice().type();
  const bool pointwise =
      std::find(elementwise.begin(), elementwise.end(), name) != elementwise.end();
  if (device == Device::DeviceType::kCPU) {
    return pointwise || name == "LayerNormForward" || name == "LayerNormBackward";
  }
  if (device == Device::DeviceType::kCUDA) {
    return tensor.Dims().size() <= 8 &&
           (pointwise ||
            (operand == 0 &&
             (name == "LayerNormForward" || name == "RepeatInterleaveForward" ||
              name == "RepeatInterleaveBackward")) ||
            (operand == 2 && name == "StackBackward") ||
            ((operand == 0 || operand == 5) && name == "LayerNormBackward"));
  }
  return false;
}

}  // namespace

std::vector<StrideFeedback> GetStrideFeedback() {
  auto &log = Feedback();
  std::lock_guard lock(log.mutex);
  return log.entries;
}

bool ForceContiguousInputs() {
  static const bool force = [] {
    const auto *mode = std::getenv("INFINITRAIN_STRIDE_MODE");
    return mode && std::string_view(mode) == "force_contiguous";
  }();
  return force;
}

void RecordStrideFeedback(const std::string &kernel, size_t operand,
                          const Tensor &tensor, StridePath path,
                          const char *reason) {
  if (!FeedbackEnabled()) {
    return;
  }
  auto &log = Feedback();
  std::lock_guard lock(log.mutex);
  const auto device = tensor.GetDevice().type();
  auto entry = std::find_if(log.entries.begin(), log.entries.end(),
                            [&](const StrideFeedback &item) {
    return item.kernel == kernel && item.operand == operand &&
        item.device == device && item.path == path && item.reason == reason;
  });
  if (entry == log.entries.end()) {
    StrideFeedback item{kernel, reason, device, operand, path};
    item.dtype = kDataTypeToDesc.at(tensor.Dtype());
    item.sizes = tensor.Dims();
    item.strides = tensor.Strides();
    item.storage_offset = tensor.StorageOffset();
    log.entries.push_back(std::move(item));
    entry = std::prev(log.entries.end());
  }
  ++entry->count;
  if (path == StridePath::kMaterialized) {
    entry->materialized_bytes += tensor.SizeInBytes();
  }
  if ((entry->count & (entry->count - 1)) == 0) {
    LOG(INFO) << "Stride " << kernel << " operand=" << operand
              << " device=" << static_cast<int>(device)
              << " sample_dtype=" << entry->dtype
              << " sample_sizes=" << LayoutString(entry->sizes)
              << " sample_strides=" << LayoutString(entry->strides)
              << " sample_storage_offset=" << entry->storage_offset
              << " path=" << static_cast<int>(path)
              << " reason=" << reason << " count=" << entry->count
              << " materialized_bytes=" << entry->materialized_bytes;
  }
}

core::TensorAccessMode KernelFunction::OperandAccess(size_t index) const {
  return index < accesses_.size() ? accesses_[index]
                                  : DefaultOperandAccess(name_, index);
}

KernelFunction::TensorPtr KernelFunction::PrepareTensor(
    const TensorPtr &tensor, size_t index, bool returns_value) const {
  if (!tensor || name_ == "Broadcast") {
    return tensor;
  }
  if (tensor->IsContiguous()) {
    if (FeedbackEnabled()) {
      RecordStrideFeedback(name_, index, *tensor, StridePath::kContiguous,
                           "contiguous operand");
    }
    return tensor;
  }
  const bool force = ForceContiguousInputs();
  if (OperandAccess(index) != core::TensorAccessMode::kRead) {
    if (name_ == "Fill" && HasStridedInput(name_, *tensor, index)) {
      return tensor;
    }
    RecordStrideFeedback(name_, index, *tensor, StridePath::kRejected,
                         "destination cannot be replaced by a temporary");
    LOG(FATAL) << name_ << " requires a supported destination layout";
  }
  const bool reads_tensor = returns_value ||
      (index == 0 && (name_ == "AccumulateGrad" || name_ == "AdamAccumulateGrad"));
  if (!reads_tensor) {
    return tensor;
  }
  if (!force && HasStridedGemm(name_, device_, index)) {
    // GEMM decides from both the matrix and batch strides.
    return tensor;
  }
  if (!force && device_ == Device::DeviceType::kCUDA &&
      name_ == "MulBackward" && index == 1 &&
      HasStridedInput("Cast", *tensor, 0)) {
    // CUDA MulBackward can combine layout conversion with type promotion.
    return tensor;
  }
  if (!force && HasStridedInput(name_, *tensor, index)) {
    RecordStrideFeedback(name_, index, *tensor, StridePath::kDirect,
                         "kernel accepts strides");
    return tensor;
  }
  RecordStrideFeedback(name_, index, *tensor, StridePath::kMaterialized,
                       force ? "forced contiguous" : "kernel requires contiguous input");
  return tensor->ContiguousCopy();
}

KernelFunction::TensorList KernelFunction::PrepareTensors(
    const TensorList &tensors, size_t index, bool returns_value) const {
  TensorList result;
  result.reserve(tensors.size());
  for (const auto &tensor : tensors) {
    result.push_back(PrepareTensor(tensor, index, returns_value));
  }
  return result;
}

void KernelFunction::FinishTensor(const TensorPtr &tensor, size_t index) const {
  if (!tensor || tensor->NumElements() == 0) {
    return;
  }
  if (OperandAccess(index) != core::TensorAccessMode::kRead) {
    tensor->MarkModified();
  }
}

void KernelFunction::FinishTensors(const TensorList &tensors, size_t index) const {
  for (const auto &tensor : tensors) {
    FinishTensor(tensor, index);
  }
}

void KernelFunction::TrackTensor(core::TensorAccessGuard &access,
                                 const TensorPtr &tensor, size_t index) const {
  // These wrappers submit work through the copy or kernel entry points below
  // them. NoOp kernels only create aliases or pass gradients through.
  if (!tensor || name_.starts_with("NoOp") || name_ == "Broadcast" ||
      name_ == "Gather" || name_ == "Scatter" ||
      name_ == "ReduceAddCoalesced") {
    return;
  }
  access.Add(*tensor, OperandAccess(index));
}

void KernelFunction::TrackTensors(core::TensorAccessGuard &access,
                                  const TensorList &tensors,
                                  size_t index) const {
  for (const auto &tensor : tensors) {
    TrackTensor(access, tensor, index);
  }
}

Dispatcher &Dispatcher::Instance() {
  static Dispatcher instance;
  return instance;
}

bool Dispatcher::HasKernel(const KeyT &key) const {
  return key_to_kernel_map_.contains(key);
}

const KernelFunction &Dispatcher::GetKernel(KeyT key) const {
  CHECK(key_to_kernel_map_.contains(key))
      << "Kernel not found: " << key.second
      << " on device: " << static_cast<int>(key.first);
#ifdef PROFILE_MODE
  SetProfileContext(key.second, key.first);
#endif
  return key_to_kernel_map_.at(key);
}

}  // namespace infini_train
