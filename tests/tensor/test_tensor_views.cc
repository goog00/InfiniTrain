#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class TensorViewTest : public test::InfiniTrainTest {};

std::vector<float> ReadValues(const Tensor &src) {
  Tensor host(src.Dims(), src.Dtype(), Device());
  host.CopyFrom(src);
  const auto *data = static_cast<const float *>(host.DataPtr());
  return {data, data + host.NumElements()};
}

TEST_P(TensorViewTest, SlicedLayoutSurvivesTheBaseAndSupportsCopies) {
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7,
                          8, 9, 10, 11, 12, 13, 14, 15};
  auto base = std::make_shared<Tensor>(
      values, std::vector<int64_t>{4, 4}, DataType::kFLOAT32, GetDevice());
  auto adjacent = base->Slice(1, 1, 3);
  EXPECT_TRUE(adjacent->SharesStorage(*base));
  EXPECT_EQ(adjacent->StorageOffset(), 1);
  EXPECT_EQ(adjacent->Strides(), (std::vector<int64_t>{4, 1}));
  EXPECT_EQ(adjacent->SizeInBytes(), 8 * sizeof(float));
  EXPECT_EQ(adjacent->StorageSpanBytes(), 14 * sizeof(float));
  EXPECT_FALSE(adjacent->IsContiguous());

  auto step = base->Slice(1, 0, 4, 2);
  auto flat_step = step->View({8});
  EXPECT_TRUE(flat_step->SharesStorage(*base));
  EXPECT_EQ(flat_step->Strides(), (std::vector<int64_t>{2}));
  auto flat_copy = adjacent->Reshape({8});
  EXPECT_FALSE(flat_copy->SharesStorage(*base));
  EXPECT_TRUE(flat_copy->IsContiguous());

  base.reset();
  EXPECT_EQ(ReadValues(*flat_step), (std::vector<float>{0, 2, 4, 6, 8, 10, 12, 14}));
  adjacent->Fill(-1);
  EXPECT_EQ(ReadValues(*flat_copy), (std::vector<float>{1, 2, 5, 6, 9, 10, 13, 14}));
  EXPECT_EQ(ReadValues(*flat_step), (std::vector<float>{0, -1, 4, -1, 8, -1, 12, -1}));
}

TEST_P(TensorViewTest, DeviceTransferSnapshotsContiguousHostView) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  auto uploaded = [&] {
    const float values[] = {0, 1, 2, 3, 4, 5};
    auto host = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                         DataType::kFLOAT32);
    auto view = host->Narrow(0, 1, 2);
    EXPECT_TRUE(view->IsContiguous());
    EXPECT_EQ(view->StorageOffset(), 2);

    auto device_copy = view->To(GetDevice());
    host->Fill(-1);
    return device_copy;
  }();

  auto readback = uploaded.To(Device());
  const auto *values = static_cast<const float *>(readback.DataPtr());
  EXPECT_EQ(std::vector<float>(values, values + readback.NumElements()),
            (std::vector<float>{2, 3, 4, 5}));
}

TEST_P(TensorViewTest, ExpandedGradientAndOptimizerUpdateReachTheBase) {
  auto parameter = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 1}, DataType::kFLOAT32, GetDevice(), true);
  parameter->Fill(4);
  auto view = parameter->Expand({2, 3});
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 0}));
  EXPECT_FALSE(view->IsNonOverlapping());
  EXPECT_TRUE(view->SharesStorage(*parameter));

  auto output = view->Mul(2);
  auto grad = std::make_shared<Tensor>(output->Dims(), output->Dtype(), GetDevice());
  grad->Fill(1);
  output->Backward(grad);
  ASSERT_NE(parameter->grad(), nullptr);
  EXPECT_EQ(ReadValues(*parameter->grad()), (std::vector<float>{6, 6}));

  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{parameter}, 0.5f);
  optimizer.Step();
  EXPECT_EQ(ReadValues(*view), (std::vector<float>{1, 1, 1, 1, 1, 1}));
}

TEST_P(TensorViewTest, FirstGradientAccumulatesFromAnIndependentTemporary) {
  const std::vector<int64_t> shape{2, 2};
  const float initial[] = {1, 2, 3, 4};
  const float next[] = {10, 20, 30, 40};
  auto parameter =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);

  parameter->grad_accumulator()->Backward({std::make_shared<Tensor>(
      initial, shape, DataType::kFLOAT32, GetDevice())});
  test::ExpectTensorFloatEqual(parameter->grad(), {1, 2, 3, 4});
  parameter->grad_accumulator()->Backward(
      {std::make_shared<Tensor>(next, shape, DataType::kFLOAT32, GetDevice())});
  test::ExpectTensorFloatEqual(parameter->grad(), {11, 22, 33, 44});
}

TEST_P(TensorViewTest, FirstGradientKeepsContiguousSourceViewUnchanged) {
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Narrow(0, 1, 2);
  ASSERT_TRUE(view->IsContiguous());
  ASSERT_TRUE(view->SharesStorage(*base));
  ASSERT_EQ(view->StorageOffset(), 2);
  auto parameter = std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32,
                                            GetDevice(), true);

  parameter->grad_accumulator()->Backward({view});
  test::ExpectTensorFloatEqual(parameter->grad(), {3, 4, 5, 6});
  auto next =
      std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32, GetDevice());
  next->Fill(10);
  parameter->grad_accumulator()->Backward({next});
  test::ExpectTensorFloatEqual(parameter->grad(), {13, 14, 15, 16});
  test::ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6});
}

TEST_P(TensorViewTest, FirstGradientAcceptsNoncontiguousInput) {
  const float values[] = {1, 2, 3, 4, 5, 6};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  auto parameter = std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32,
                                            GetDevice(), true);

  parameter->grad_accumulator()->Backward({view});
  ASSERT_NE(parameter->grad(), nullptr);
  EXPECT_TRUE(parameter->grad()->IsContiguous());
  test::ExpectTensorFloatEqual(parameter->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(TensorViewTest, FirstGradientIsolatesParametersWithOverlappingInputs) {
  const std::vector<int64_t> shape{3};
  const float values[] = {1, 2, 3, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto left = base->Narrow(0, 0, 3);
  auto right = base->Narrow(0, 1, 3);
  ASSERT_TRUE(left->IsContiguous());
  ASSERT_TRUE(right->IsContiguous());
  ASSERT_TRUE(left->MayOverlap(*right));
  auto first =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);
  auto second =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice(), true);

  first->grad_accumulator()->Backward({left});
  second->grad_accumulator()->Backward({right});
  test::ExpectTensorFloatEqual(first->grad(), {1, 2, 3});
  test::ExpectTensorFloatEqual(second->grad(), {2, 3, 4});

  auto next = std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
  next->Fill(10);
  first->grad_accumulator()->Backward({next});
  test::ExpectTensorFloatEqual(first->grad(), {11, 12, 13});
  test::ExpectTensorFloatEqual(second->grad(), {2, 3, 4});
}

class MaterializeGradient : public autograd::Function {
 public:
  MaterializeGradient(core::Stream *other_stream,
                      std::shared_ptr<Tensor> *alias)
      : other_stream_(other_stream), alias_(alias) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs.front()->ContiguousCopy()};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    auto gradient = grad_outputs.front()->ContiguousCopy();
    if (other_stream_) {
      gradient->RecordStream(other_stream_);
    }
    if (alias_) {
      *alias_ = gradient->Detach();
    }
    storage_address_ = reinterpret_cast<uintptr_t>(gradient->StorageIdentity());
    return {std::move(gradient)};
  }

  uintptr_t storage_address() const { return storage_address_; }

 private:
  core::Stream *other_stream_;
  std::shared_ptr<Tensor> *alias_;
  uintptr_t storage_address_ = 0;
};

TEST_P(TensorViewTest, FirstGradientEngineTransfersEligibleCudaStorage) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA-only first gradient reuse";
  }
  auto *impl = core::GetDeviceGuardImpl(device.type());
  const std::unique_ptr<core::Stream> other_stream(impl->CreateStream(device));
  const auto *value = std::getenv("INFINITRAIN_REUSE_FIRST_GRAD");
  const bool reuse_enabled = value && std::string_view(value) == "1";

  auto check_storage = [&](core::Stream *stream, bool register_hook,
                           std::shared_ptr<Tensor> *alias, bool expect_reuse) {
    const std::vector<int64_t> shape{2, 2};
    const float values[] = {1, 2, 3, 4};
    auto parameter =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device, true);
    parameter->Fill(0);
    auto producer = std::make_shared<MaterializeGradient>(stream, alias);
    auto output = producer->Apply({parameter}).front();
    if (register_hook) {
      producer->RegisterBackwardPostHook(
          [](auto *, const auto &, const auto &) {});
    }
    output->Backward(
        std::make_shared<Tensor>(values, shape, DataType::kFLOAT32, device));
    ASSERT_NE(parameter->grad(), nullptr);
    EXPECT_NE(producer->storage_address(), 0u);
    const auto stored =
        reinterpret_cast<uintptr_t>(parameter->grad()->StorageIdentity());
    EXPECT_EQ(stored == producer->storage_address(), expect_reuse);
    test::ExpectTensorFloatEqual(parameter->grad(), {1, 2, 3, 4});
  };

  check_storage(nullptr, false, nullptr, reuse_enabled);
  check_storage(nullptr, true, nullptr, false);
  check_storage(other_stream.get(), false, nullptr, false);
  std::shared_ptr<Tensor> alias;
  check_storage(nullptr, false, &alias, false);
}

TEST_P(TensorViewTest, PrecisionCheckReadsExpandedCpuValues) {
  ONLY_CPU();
  const auto run_id = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = std::filesystem::temp_directory_path() /
                   ("test_view_precision_" + std::to_string(run_id));
  utils::PrecisionCheckConfig config;
  config.level = utils::PrecisionCheckLevel::kFunction;
  config.output_path = dir.string();
  auto &env = utils::PrecisionCheckEnv::Instance();
  const auto previous_config = env.GetConfig();
  env.Init(config);
  const auto log_path =
      std::filesystem::path(env.GetOutputPath()) / "precision_check_rank_0.log";
  // The checker keeps its log open for the lifetime of the calling thread.
  std::thread([] {
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kBFLOAT16);
    base->Fill(3.0f);
    base->Expand({8});
  }).join();
  env.Init(previous_config);

  std::ifstream log(log_path);
  const std::string output{std::istreambuf_iterator<char>(log),
                           std::istreambuf_iterator<char>()};
  log.close();
  std::filesystem::remove_all(dir);
  EXPECT_NE(output.find("shape=(8) min=3 max=3 mean=3 [3, 3, 3, 3, 3, 3, ...]"),
            std::string::npos);
}

TEST_P(TensorViewTest, InitializersOnlyWriteTheSelectedElements) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 4}, DataType::kFLOAT32, GetDevice(), true);
  base->Fill(-1);
  auto slice = base->Narrow(1, 1, 2);
  ASSERT_FALSE(slice->IsContiguous());
  const auto version = base->Version()->load();

  slice->Uniform(2.0f, 2.0f);
  EXPECT_EQ(base->Version()->load(), version + 1);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 2, 2, -1, -1, 2, 2, -1}));
  nn::init::Zeros(slice);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 0, 0, -1, -1, 0, 0, -1}));
  nn::init::Ones(slice);
  EXPECT_EQ(ReadValues(*base),
            (std::vector<float>{-1, 1, 1, -1, -1, 1, 1, -1}));
  nn::init::Normal(slice, 3.0f, 1e-6f);
  test::ExpectTensorNear(base, {-1, 3, 3, -1, -1, 3, 3, -1}, 1e-4f);
}

TEST(TensorViewOptimizerDeathTest, RejectsOverlappingParameters) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 4}, DataType::kFLOAT32);
  auto left = base->Narrow(1, 0, 2)->Detach();
  auto right = base->Narrow(1, 1, 2)->Detach();
  ASSERT_TRUE(left->IsNonOverlapping());
  ASSERT_TRUE(right->IsNonOverlapping());
  auto grad = std::make_shared<Tensor>(left->Dims(), left->Dtype());
  grad->Fill(1.0f);
  left->set_grad(grad);
  right->set_grad(grad);
  const std::vector<std::shared_ptr<Tensor>> params{left, right};

  EXPECT_DEATH(optimizers::SGD(params, 0.5f).Step(),
               "Optimizer parameters may overlap");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer parameters may overlap");
}

TEST(TensorViewOptimizerDeathTest, RejectsPartiallyAliasedGradient) {
  const float values[] = {1, 2, 3, 4};
  auto base = std::make_shared<Tensor>(
      values, std::vector<int64_t>{4}, DataType::kFLOAT32);
  auto parameter = base->Narrow(0, 1, 3)->Detach();
  parameter->set_grad(base->Narrow(0, 0, 3));
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  EXPECT_DEATH(optimizers::SGD(params, 1.0f).Step(),
               "Optimizer gradient may overlap a parameter write");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer gradient may overlap a parameter write");
}

TEST(TensorViewOptimizerDeathTest, RejectsGradientAliasingAnotherParameter) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{6},
                                       DataType::kFLOAT32);
  auto first = base->Narrow(0, 0, 3)->Detach();
  auto second = base->Narrow(0, 3, 3)->Detach();
  auto grad = std::make_shared<Tensor>(first->Dims(), first->Dtype());
  first->set_grad(grad);
  second->set_grad(first->Detach());
  const std::vector<std::shared_ptr<Tensor>> params{first, second};

  EXPECT_DEATH(optimizers::SGD(params, 1.0f).Step(),
               "Optimizer gradient may overlap a parameter write");
  EXPECT_DEATH(optimizers::Adam(params).Step(),
               "Optimizer gradient may overlap a parameter write");
}

TEST(TensorViewDeathTest, RejectsNoncontiguousGradientBufferAtAssignment) {
  auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                            DataType::kFLOAT32);
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32)
                  ->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());
  EXPECT_DEATH(parameter->set_grad(grad), "Gradient buffer must be contiguous");
}

TEST_P(TensorViewTest, OptimizerAcceptsDisjointParametersInSharedStorage) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 4}, DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto first = base->Narrow(0, 0, 1)->Detach();
  auto second = base->Narrow(0, 1, 1)->Detach();
  auto grad = std::make_shared<Tensor>(first->Dims(), first->Dtype(),
                                       GetDevice());
  grad->Fill(2.0f);
  first->set_grad(grad);
  second->set_grad(grad);

  optimizers::SGD optimizer(
      std::vector<std::shared_ptr<Tensor>>{first, second}, 0.5f);
  optimizer.Step();
  test::ExpectTensorFloatEqual(base, 3.0f);
}

TEST_P(TensorViewTest, OptimizerAcceptsExactAliasAndDisjointGradient) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{6}, DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto parameter = base->Narrow(0, 0, 3)->Detach();
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  parameter->set_grad(parameter->Detach());
  optimizers::SGD(params, 0.5f).Step();
  test::ExpectTensorFloatEqual(base, {2, 2, 2, 4, 4, 4});

  parameter->set_grad(base->Narrow(0, 3, 3));
  optimizers::SGD(params, 0.5f).Step();
  test::ExpectTensorFloatEqual(base, {0, 0, 0, 4, 4, 4});
}

TEST_P(TensorViewTest, OptimizersWriteBackNoncontiguousParameters) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 4}, DataType::kFLOAT32, GetDevice());
  base->Fill(4.0f);
  auto parameter = base->Narrow(1, 1, 2)->Detach();
  auto grad = std::make_shared<Tensor>(parameter->Dims(), parameter->Dtype(),
                                       GetDevice());
  grad->Fill(2.0f);
  parameter->set_grad(grad);
  const std::vector<std::shared_ptr<Tensor>> params{parameter};

  optimizers::SGD(params, 0.5f).Step();
  test::ExpectTensorFloatEqual(base, {4, 3, 3, 4, 4, 3, 3, 4});
  optimizers::Adam(params, 0.5f).Step();
  test::ExpectTensorNear(base, {4, 2.5f, 2.5f, 4, 4, 2.5f, 2.5f, 4}, 1e-6f);
}

TEST_P(TensorViewTest, BackwardUsesOnlyReachableSplitOutputsAndInputEdges) {
  auto base = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 4}, DataType::kFLOAT32, GetDevice(), true);
  base->Fill(1);
  auto chunks = base->Split(std::vector<int64_t>{1, 2, 1}, 1);
  auto unused = chunks[0]->Mul(3);
  EXPECT_NE(unused, nullptr);
  auto used = chunks[1]->Add(chunks[1]);
  auto grad = std::make_shared<Tensor>(used->Dims(), used->Dtype(), GetDevice());
  grad->Fill(1);
  used->Backward(grad);
  ASSERT_NE(base->grad(), nullptr);
  EXPECT_EQ(ReadValues(*base->grad()), (std::vector<float>{0, 2, 2, 0, 0, 2, 2, 0}));
}

TEST_P(TensorViewTest, MatmulConsumesTransposedAndPaddedLayouts) {
  const float values[] = {1, 2, 9, 3, 4, 9, 5, 6, 9};
  auto base = std::make_shared<Tensor>(
      values, std::vector<int64_t>{3, 3}, DataType::kFLOAT32, GetDevice());
  auto padded = base->Narrow(1, 0, 2);
  auto transposed = padded->Transpose(0, 1);
  auto result = transposed->Matmul(padded);
  EXPECT_TRUE(transposed->SharesStorage(*padded));
  EXPECT_EQ(ReadValues(*result), (std::vector<float>{35, 44, 44, 56}));
}

TEST_P(TensorViewTest, StackBackwardReadsNoncontiguousGradient) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  const std::vector<int64_t> input_dims{2, 3};
  auto left = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                       GetDevice(), true);
  auto right = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                        GetDevice(), true);
  left->Fill(1.0f);
  right->Fill(2.0f);
  auto stacked = nn::function::Stack({left, right}, -1);

  const float values[] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                          12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto upstream = base->Slice(-1, 1, 4, 2)->Transpose(0, 1);
  ASSERT_FALSE(upstream->IsContiguous());
  ASSERT_EQ(upstream->StorageOffset(), 1);
  stacked->Backward(upstream);

  test::ExpectTensorFloatEqual(left->grad(), {1, 9, 17, 5, 13, 21});
  test::ExpectTensorFloatEqual(right->grad(), {3, 11, 19, 7, 15, 23});

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "StackBackward" && entry.operand == 2 &&
                 entry.path == expected_path;
        }));
  }
}

TEST_P(TensorViewTest, RepeatInterleaveForwardReadsNoncontiguousView) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-only test";
  }
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Slice(0, 1, 4, 2)->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_EQ(view->StorageOffset(), 2);
  test::ExpectTensorFloatEqual(view->RepeatInterleave(2, 0),
                               {2, 6, 2, 6, 3, 7, 3, 7});
  test::ExpectTensorFloatEqual(view->RepeatInterleave(2, 1),
                               {2, 2, 6, 6, 3, 3, 7, 7});
}

TEST_P(TensorViewTest, RepeatInterleaveBackwardReadsNoncontiguousGradient) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  std::vector<float> values(32);
  std::iota(values.begin(), values.end(), 0.0f);
  auto base = std::make_shared<Tensor>(values.data(),
                                       std::vector<int64_t>{1, 1, 8, 2, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto upstream = base->Slice(2, 1, 8, 2)->Transpose(3, 4);
  ASSERT_FALSE(upstream->IsContiguous());
  ASSERT_EQ(upstream->StorageOffset(), 4);
  ASSERT_EQ(upstream->Strides()[2], 8);

  auto check_gradient = [&](const std::shared_ptr<Tensor> &gradient,
                            const std::vector<float> &expected) {
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2, 2},
                                 DataType::kFLOAT32, GetDevice(), true);
    input->Fill(1.0f);
    input->RepeatInterleave(2, 2)->Backward(gradient);
    test::ExpectTensorFloatEqual(input->grad(), expected);
  };
  const std::vector<float> expected{16, 20, 18, 22, 48, 52, 50, 54};
  check_gradient(upstream, expected);
  check_gradient(upstream->ContiguousCopy(), expected);
  auto expanded = upstream->Narrow(2, 0, 1)->Expand(upstream->Dims());
  ASSERT_EQ(expanded->Strides()[2], 0);
  check_gradient(expanded, {8, 12, 10, 14, 8, 12, 10, 14});

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "RepeatInterleaveBackward" &&
                 entry.operand == 0 && entry.path == expected_path;
        }));
  }
}

TEST_P(TensorViewTest, MulBackwardPromotesStridedLeftInput) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "CUDA-only test";
  }

  const float values[] = {90, 1, 91, 2, 92, 3, 93, 4};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto bf16_base = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto left = bf16_base->Slice(1, 1, 4, 2);
  ASSERT_FALSE(left->IsContiguous());
  ASSERT_EQ(left->StorageOffset(), 1);

  const float scales[] = {2, 3};
  auto right = std::make_shared<Tensor>(scales, std::vector<int64_t>{1, 2},
                                        DataType::kFLOAT32, GetDevice());
  const float weights[] = {1, 2, 3, 4};
  auto upstream = std::make_shared<Tensor>(weights, std::vector<int64_t>{2, 2},
                                           DataType::kFLOAT32, GetDevice());

  using Gradients = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  auto check_gradients = [&](const std::shared_ptr<Tensor> &input) {
    auto [grad_left, grad_right] = Dispatcher::Instance().Call<Gradients>(
        {GetDevice().type(), "MulBackward"}, upstream, input, right);
    test::ExpectTensorFloatEqual(grad_left, {2, 6, 6, 12});
    test::ExpectTensorFloatEqual(grad_right, {10, 20});
  };
  check_gradients(left);

  const auto feedback = GetStrideFeedback();
  if (!feedback.empty()) {
    const auto expected_path = ForceContiguousInputs()
                                   ? StridePath::kMaterialized
                                   : StridePath::kDirect;
    EXPECT_TRUE(std::ranges::any_of(
        feedback, [expected_path](const StrideFeedback &entry) {
          return entry.device == Device::DeviceType::kCUDA &&
                 entry.kernel == "MulBackward" && entry.operand == 1 &&
                 entry.path == expected_path;
        }));
  }

  check_gradients(left->ContiguousCopy());
  check_gradients(base->Slice(1, 1, 4, 2));
}

TEST_P(TensorViewTest, WritesToFlatBufferUpdateOnlyAffectedParameterVersions) {
  auto bucket = std::make_shared<Tensor>(
      std::vector<int64_t>{6}, DataType::kFLOAT32, GetDevice());
  auto left = std::make_shared<Tensor>(
      std::vector<int64_t>{3}, DataType::kFLOAT32, GetDevice());
  auto right = std::make_shared<Tensor>(
      std::vector<int64_t>{3}, DataType::kFLOAT32, GetDevice());
  left->SetData(*bucket, 0, false, true);
  right->SetData(*bucket, 3 * sizeof(float), false, true);
  auto alias = left->Detach();
  auto crossing = std::make_shared<Tensor>(
      *left, sizeof(float), std::vector<int64_t>{3});
  auto strided_crossing = std::make_shared<Tensor>(
      *left, 0, std::vector<int64_t>{2}, std::vector<int64_t>{3});
  EXPECT_EQ(crossing->Version(), bucket->Version());
  EXPECT_EQ(strided_crossing->Version(), bucket->Version());
  const auto left_version = left->Version()->load();
  const auto right_version = right->Version()->load();
  alias->Fill(2);
  EXPECT_EQ(left->Version()->load(), left_version + 1);
  EXPECT_EQ(right->Version()->load(), right_version);
  bucket->Fill(3);
  EXPECT_EQ(left->Version()->load(), left_version + 2);
  EXPECT_EQ(right->Version()->load(), right_version + 1);
}

TEST(TensorViewDeathTest, BackwardDetectsWriteToNeighborReadByCrossRangeView) {
  auto bucket = std::make_shared<Tensor>(std::vector<int64_t>{6},
                                         DataType::kFLOAT32);
  bucket->Fill(2.0f);
  auto left = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                       DataType::kFLOAT32);
  auto right = std::make_shared<Tensor>(left->Dims(), left->Dtype());
  left->SetData(*bucket, 0, false, true);
  right->SetData(*bucket, 3 * sizeof(float), false, true);
  auto crossing = std::make_shared<Tensor>(
      *left, sizeof(float), std::vector<int64_t>{3});
  crossing->RequiresGrad();
  auto output = crossing->Pow(2.0f);
  auto grad = std::make_shared<Tensor>(output->Dims(), output->Dtype());
  grad->Fill(1.0f);
  right->Fill(3.0f);

  EXPECT_DEATH(output->Backward(grad), "saved for backward was modified");
}

TEST_P(TensorViewTest, QkvSliceCanEnterRmsNormWithoutFlatteningTokens) {
  const float values[] = {1, 2, 3, 4, 90, 91, 5, 6, 7, 8, 92, 93};
  auto packed = std::make_shared<Tensor>(
      values, std::vector<int64_t>{1, 2, 6}, DataType::kFLOAT32, GetDevice());
  auto query = packed->Narrow(2, 0, 4)->View({1, 2, 2, 2});
  ASSERT_FALSE(query->IsContiguous());
  nn::RMSNorm norm(2, 1e-5f, GetDevice());
  const auto direct = ReadValues(*norm({query})[0]);
  auto flat = query->ContiguousCopy()->View({4, 2});
  const auto dense = ReadValues(*norm({flat})[0]);
  ASSERT_EQ(direct.size(), dense.size());
  for (size_t index = 0; index < direct.size(); ++index) {
    EXPECT_NEAR(direct[index], dense[index], 1e-6f);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);

}  // namespace
}  // namespace infini_train
