// Contract tests for the element-wise Sigmoid activation layer:
//
//     nn::layer::Sigmoid sigmoid;
//     nn::Tensor y = sigmoid.Forward(x);
//     y(i, j) = 1 / (1 + exp(-x(i, j)))
//
// Sigmoid is shape-preserving, stateless, and must not modify its input.

#include <gtest/gtest.h>

#include "nn/layer/layer.hpp"
#include "nn/layer/sigmoid.hpp"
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

static_assert(std::is_base_of_v<nn::layer::Layer, nn::layer::Sigmoid>,
              "Sigmoid must derive from Layer");
static_assert(!std::is_abstract_v<nn::layer::Sigmoid>,
              "Sigmoid must implement Forward and be concrete");

// ============================================================================
// Element-wise behavior
// ============================================================================

TEST(SigmoidLayer, ZeroMapsToHalf) {
  nn::Tensor x(1, 3, 0.0f);
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{3});
  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_FLOAT_EQ(out(0, j), 0.5f);
  }
}

TEST(SigmoidLayer, KnownHandComputedValues) {
  // [-2, -1, 0] / [1, 2, 3]
  nn::Tensor x =
      make_tensor(2, 3, {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f});
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{2});
  ASSERT_EQ(out.cols(), std::size_t{3});
  EXPECT_NEAR(out(0, 0), 0.1192029f, 1e-6f);
  EXPECT_NEAR(out(0, 1), 0.2689414f, 1e-6f);
  EXPECT_NEAR(out(0, 2), 0.5000000f, 1e-6f);
  EXPECT_NEAR(out(1, 0), 0.7310586f, 1e-6f);
  EXPECT_NEAR(out(1, 1), 0.8807971f, 1e-6f);
  EXPECT_NEAR(out(1, 2), 0.9525741f, 1e-6f);
}

TEST(SigmoidLayer, SymmetrySatisfiesOneMinusProperty) {
  // sigmoid(-x) = 1 - sigmoid(x)
  nn::Tensor pos = make_tensor(1, 4, {0.25f, 1.0f, 2.5f, 6.0f});
  nn::Tensor neg = make_tensor(1, 4, {-0.25f, -1.0f, -2.5f, -6.0f});
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out_pos = sigmoid.Forward(pos);
  const nn::Tensor out_neg = sigmoid.Forward(neg);

  for (std::size_t j = 0; j < 4; ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_NEAR(out_neg(0, j), 1.0f - out_pos(0, j), 1e-6f);
  }
}

TEST(SigmoidLayer, SaturatesAtExtremes) {
  nn::Tensor x = make_tensor(1, 4, {-10.0f, -1.0f, 1.0f, 10.0f});
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  EXPECT_NEAR(out(0, 0), 0.0f, 1e-4f); // sigmoid(-10) ~= 4.54e-5
  EXPECT_NEAR(out(0, 3), 1.0f, 1e-4f); // sigmoid(10)  ~= 0.99995
  EXPECT_GT(out(0, 2), out(0, 1));
  EXPECT_GT(out(0, 1), out(0, 0));
  EXPECT_LT(out(0, 2), out(0, 3));
}

TEST(SigmoidLayer, OutputsStayInZeroOneRangeAndIncreaseMonotonically) {
  nn::Tensor x =
      make_tensor(1, 7, {-5.0f, -2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 5.0f});
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_GE(out(0, j), 0.0f);
    EXPECT_LE(out(0, j), 1.0f);
    if (j > 0)
      EXPECT_LT(out(0, j - 1), out(0, j));
  }
}

TEST(SigmoidLayer, WorksWithMinimalOneByOneTensor) {
  nn::Tensor x(1, 1, 2.0f);
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{1});
  EXPECT_NEAR(out(0, 0), 0.8807971f, 1e-6f);
}

TEST(SigmoidLayer, EmptyTensorProducesEmptyTensor) {
  nn::Tensor x;
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor out = sigmoid.Forward(x);

  EXPECT_EQ(out.rows(), std::size_t{0});
  EXPECT_EQ(out.cols(), std::size_t{0});
}

// ============================================================================
// Value semantics / state
// ============================================================================

TEST(SigmoidLayer, DoesNotModifyInput) {
  nn::Tensor x = make_tensor(2, 2, {-1.0f, 0.0f, 1.0f, 2.0f});
  const nn::Tensor before = x;
  nn::layer::Sigmoid sigmoid;

  (void)sigmoid.Forward(x);

  EXPECT_EQ(x, before);
}

TEST(SigmoidLayer, RepeatedCallsAreDeterministicAndStateless) {
  nn::Tensor x = make_tensor(1, 3, {-3.0f, 0.25f, 4.0f});
  nn::layer::Sigmoid sigmoid;

  const nn::Tensor first = sigmoid.Forward(x);
  const nn::Tensor second = sigmoid.Forward(x);

  EXPECT_EQ(first, second);
}

TEST(SigmoidLayer, ReturnedTensorIsIndependentOfInput) {
  nn::Tensor x = make_tensor(1, 2, {-1.0f, 1.0f});
  nn::layer::Sigmoid sigmoid;

  nn::Tensor out = sigmoid.Forward(x);
  x(0, 0) = 99.0f;
  out(0, 1) = -7.0f;

  nn::Tensor fresh_input = make_tensor(1, 2, {-1.0f, 1.0f});
  const nn::Tensor fresh = sigmoid.Forward(fresh_input);
  EXPECT_NEAR(fresh(0, 0), 0.2689414f, 1e-6f);
  EXPECT_NEAR(fresh(0, 1), 0.7310586f, 1e-6f);
}

// ============================================================================
// Polymorphism
// ============================================================================

TEST(SigmoidLayer, DispatchesThroughBaseReference) {
  nn::Tensor x = make_tensor(1, 3, {-1.0f, 0.0f, 1.0f});
  nn::layer::Sigmoid sigmoid;
  nn::layer::Layer &base = sigmoid;

  const nn::Tensor out = base.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{3});
  EXPECT_NEAR(out(0, 0), 0.2689414f, 1e-6f);
  EXPECT_NEAR(out(0, 1), 0.5f, 1e-6f);
  EXPECT_NEAR(out(0, 2), 0.7310586f, 1e-6f);
}
