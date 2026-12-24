// Contract tests for the element-wise ReLU activation layer:
//
//     nn::layer::ReLU relu;
//     nn::Tensor y = relu.Forward(x);
//     y(i, j) = max(x(i, j), 0)
//
// ReLU is shape-preserving, stateless, and must not modify its input.

#include <gtest/gtest.h>

#include "nn/layer/layer.hpp"
#include "nn/layer/relu.hpp"
#include "nn/tensor.hpp"

#include <cstddef>
#include <initializer_list>
#include <type_traits>

namespace {

nn::Tensor make_tensor(std::size_t rows, std::size_t cols,
                       const std::initializer_list<float> &values) {
  nn::Tensor t(rows, cols);
  std::size_t i = 0;
  for (float v : values) {
    t(i / cols, i % cols) = v;
    ++i;
  }
  return t;
}

} // namespace

// ============================================================================
// Type / interface contract
// ============================================================================

static_assert(std::is_base_of_v<nn::layer::Layer, nn::layer::ReLU>,
              "ReLU must derive from Layer");
static_assert(!std::is_abstract_v<nn::layer::ReLU>,
              "ReLU must implement Forward and be concrete");

// ============================================================================
// Element-wise behavior
// ============================================================================

TEST(ReLULayer, PositiveValuesUnchanged) {
  nn::Tensor x = make_tensor(1, 4, {1.0f, 2.5f, 100.0f, 0.25f});
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{4});
  EXPECT_FLOAT_EQ(out(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 2.5f);
  EXPECT_FLOAT_EQ(out(0, 2), 100.0f);
  EXPECT_FLOAT_EQ(out(0, 3), 0.25f);
}

TEST(ReLULayer, NegativeValuesBecomeZero) {
  nn::Tensor x = make_tensor(1, 4, {-1.0f, -0.5f, -100.0f, -0.001f});
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{4});
  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_FLOAT_EQ(out(0, j), 0.0f);
  }
}

TEST(ReLULayer, MixedSignsOnNonSquareShape) {
  // 2 x 3, hand checkable, includes zero and both signs.
  // [-2  0  3]
  // [ 4 -5  0.5]
  nn::Tensor x = make_tensor(2, 3, {-2.0f, 0.0f, 3.0f, 4.0f, -5.0f, 0.5f});
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{2});
  ASSERT_EQ(out.cols(), std::size_t{3});
  EXPECT_FLOAT_EQ(out(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 2), 3.0f);
  EXPECT_FLOAT_EQ(out(1, 0), 4.0f);
  EXPECT_FLOAT_EQ(out(1, 1), 0.0f);
  EXPECT_FLOAT_EQ(out(1, 2), 0.5f);
}

TEST(ReLULayer, ZeroStaysZero) {
  nn::Tensor x(1, 3, 0.0f);
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{3});
  for (std::size_t j = 0; j < out.cols(); ++j)
    EXPECT_FLOAT_EQ(out(0, j), 0.0f);
}

TEST(ReLULayer, WorksWithMinimalOneByOneTensor) {
  nn::Tensor positive(1, 1, 2.0f);
  nn::Tensor negative(1, 1, -2.0f);
  nn::Tensor zero(1, 1, 0.0f);
  nn::layer::ReLU relu;

  const nn::Tensor out_pos = relu.Forward(positive);
  const nn::Tensor out_neg = relu.Forward(negative);
  const nn::Tensor out_zero = relu.Forward(zero);

  ASSERT_EQ(out_pos.rows(), std::size_t{1});
  ASSERT_EQ(out_pos.cols(), std::size_t{1});
  EXPECT_FLOAT_EQ(out_pos(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(out_neg(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out_zero(0, 0), 0.0f);
}

TEST(ReLULayer, EmptyTensorProducesEmptyTensor) {
  nn::Tensor x;
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  EXPECT_EQ(out.rows(), std::size_t{0});
  EXPECT_EQ(out.cols(), std::size_t{0});
}

// ============================================================================
// Value semantics / state
// ============================================================================

TEST(ReLULayer, DoesNotModifyInput) {
  nn::Tensor x = make_tensor(2, 2, {-1.5f, 2.5f, 0.0f, -3.0f});
  const nn::Tensor before = x;
  nn::layer::ReLU relu;

  const nn::Tensor out = relu.Forward(x);

  EXPECT_EQ(x, before);
  EXPECT_FLOAT_EQ(out(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 2.5f);
  EXPECT_FLOAT_EQ(out(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(1, 1), 0.0f);
}

TEST(ReLULayer, RepeatedCallsAreDeterministicAndStateless) {
  nn::Tensor x = make_tensor(1, 3, {-4.0f, 0.5f, 9.0f});
  nn::layer::ReLU relu;

  const nn::Tensor first = relu.Forward(x);
  const nn::Tensor second = relu.Forward(x);

  EXPECT_EQ(first, second);
  EXPECT_FLOAT_EQ(first(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(first(0, 1), 0.5f);
  EXPECT_FLOAT_EQ(first(0, 2), 9.0f);
}

TEST(ReLULayer, ReturnedTensorIsIndependentOfInput) {
  nn::Tensor x = make_tensor(1, 2, {-1.0f, 2.0f});
  nn::layer::ReLU relu;

  nn::Tensor out = relu.Forward(x);
  x(0, 1) = 99.0f;
  out(0, 0) = 7.0f;

  nn::Tensor fresh_input = make_tensor(1, 2, {-1.0f, 2.0f});
  const nn::Tensor fresh = relu.Forward(fresh_input);
  EXPECT_FLOAT_EQ(fresh(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(fresh(0, 1), 2.0f);
}

// ============================================================================
// Polymorphism
// ============================================================================

TEST(ReLULayer, DispatchesThroughBaseReference) {
  nn::Tensor x = make_tensor(1, 3, {-1.0f, 0.0f, 3.0f});
  nn::layer::ReLU relu;
  nn::layer::Layer &base = relu;

  const nn::Tensor out = base.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{3});
  EXPECT_FLOAT_EQ(out(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 2), 3.0f);
}
