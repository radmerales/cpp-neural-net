// Contract tests for the dense layer:
//
//     nn::Layer layer(in_dim, out_dim);
//     layer.set_weights(w);   // w must be (in_dim x out_dim)
//     layer.set_bias(b);      // b must be (1 x out_dim)
//     nn::Tensor y = layer.Forward(x); // x must be (1 x in_dim); y is (1 x out_dim)
//
// Conventions encoded here (all inferred from include/nn/layer.hpp and the
// in-progress src/nn/layer.cpp):
//   - Inputs are ROW vectors (1 x in_dim), consistent with the header comment
//     "y = x * W + b" and weights shaped (in_dim x out_dim).
//   - A fresh layer starts with zero weights and zero bias (the constructor
//     fills both with 0.0f).
//   - Shape mistakes throw std::invalid_argument, matching the Tensor ops.
//   - Setters copy; mutating the caller's Tensor afterwards must not change
//     the layer. Forward must not modify the input.
//
// These tests are expected to FAIL until src/nn/layer.cpp is completed: the
// header declares Forward/set_weights/set_bias and the .cpp does not define
// them yet.

#include <gtest/gtest.h>

#include "nn/layer.hpp"
#include "nn/tensor.hpp"

#include <cstddef>
#include <stdexcept>

namespace {

// Deterministic tensor with every value distinct: value at (i, j) is
// start + (i * cols + j). A swapped row/column read is immediately visible.
nn::Tensor ramp(std::size_t r, std::size_t c, float start) {
  nn::Tensor t(r, c);
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j)
      t(i, j) = start + static_cast<float>(i * c + j);
  return t;
}

// Reference forward pass, written only in logical (i, j) terms. Independent
// of however Layer::Forward is implemented, so it catches stride/order bugs.
nn::Tensor forward_reference(const nn::Tensor &x, const nn::Tensor &w,
                             const nn::Tensor &b) {
  nn::Tensor out(x.rows(), w.cols());
  for (std::size_t i = 0; i < x.rows(); ++i) {
    for (std::size_t j = 0; j < w.cols(); ++j) {
      float sum = 0.0f;
      for (std::size_t k = 0; k < x.cols(); ++k)
        sum += x(i, k) * w(k, j);
      out(i, j) = sum + b(0, j);
    }
  }
  return out;
}

} // namespace

// ============================================================================
// Construction / initial state
// ============================================================================

TEST(Layer, FreshLayerIsZeroWeightedAndZeroBiased) {
  // The in-progress constructor fills weights and bias with 0.0f, so before
  // any setters are called the forward pass must be the zero row vector.
  nn::Layer layer(3, 2);
  nn::Tensor input = ramp(1, 3, 1.0f);

  const nn::Tensor out = layer.Forward(input);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_FLOAT_EQ(out(0, j), 0.0f);
  }
}

TEST(Layer, ShapeComesFromConstructorDimensions) {
  // in_dim and out_dim differ from each other and from 1, so swapping them
  // (or hardcoding a size) shows up as a wrong output shape.
  nn::Layer layer(3, 5);
  nn::Tensor input(1, 3, 1.0f);

  const nn::Tensor out = layer.Forward(input);

  EXPECT_EQ(out.rows(), std::size_t{1});
  EXPECT_EQ(out.cols(), std::size_t{5});
}

TEST(Layer, WorksWithMinimalOneByOneDimensions) {
  nn::Layer layer(1, 1);
  nn::Tensor w(1, 1, 2.0f);
  nn::Tensor b(1, 1, 3.0f);
  nn::Tensor x(1, 1, 4.0f);

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{1});
  EXPECT_FLOAT_EQ(out(0, 0), 11.0f); // 4*2 + 3
}

// ============================================================================
// set_weights / set_bias
// ============================================================================

TEST(LayerSetters, WeightsAreUsedByForward) {
  nn::Layer layer(2, 2);
  // W = [1 2]
  //     [3 4], b = 0
  nn::Tensor w(2, 2);
  w(0, 0) = 1.0f;
  w(0, 1) = 2.0f;
  w(1, 0) = 3.0f;
  w(1, 1) = 4.0f;
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2);
  x(0, 0) = 5.0f;
  x(0, 1) = 6.0f;

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor out = layer.Forward(x);

  // [5 6] * [1 2; 3 4] = [23 34]
  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 23.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 34.0f);
}

TEST(LayerSetters, BiasIsUsedByForward) {
  nn::Layer layer(2, 2);
  nn::Tensor w(2, 2, 0.0f);
  nn::Tensor b(1, 2);
  b(0, 0) = -1.5f;
  b(0, 1) = 7.25f;
  nn::Tensor x(1, 2, 100.0f);

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -1.5f);
  EXPECT_FLOAT_EQ(out(0, 1), 7.25f);
}

TEST(LayerSetters, LaterSetWeightsReplacesEarlierWeights) {
  nn::Layer layer(2, 2);
  nn::Tensor first(2, 2, 1.0f);
  nn::Tensor second(2, 2, 3.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 2.0f);

  layer.set_weights(first);
  layer.set_bias(b);
  layer.set_weights(second);

  const nn::Tensor out = layer.Forward(x);

  // 2 * (2*3) = 12, not 2 * (2*1) = 4.
  EXPECT_FLOAT_EQ(out(0, 0), 12.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 12.0f);
}

TEST(LayerSetters, LaterSetBiasReplacesEarlierBias) {
  nn::Layer layer(1, 2);
  nn::Tensor w(1, 2, 1.0f);
  nn::Tensor first_b(1, 2, 5.0f);
  nn::Tensor second_b(1, 2, -2.0f);
  nn::Tensor x(1, 1, 1.0f);

  layer.set_weights(w);
  layer.set_bias(first_b);
  layer.set_bias(second_b);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -1.0f); // 1*1 + (-2)
  EXPECT_FLOAT_EQ(out(0, 1), -1.0f);
}

TEST(LayerSetters, SetWeightsCopiesInsteadOfAliasingCaller) {
  nn::Layer layer(2, 2);
  nn::Tensor w(2, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 1.0f);

  layer.set_weights(w);
  layer.set_bias(b);
  w.fill(99.0f); // mutate the caller's tensor after handing it to the layer

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 2.0f);
}

TEST(LayerSetters, SetBiasCopiesInsteadOfAliasingCaller) {
  nn::Layer layer(2, 2);
  nn::Tensor w(2, 2, 0.0f);
  nn::Tensor b(1, 2, 1.0f);
  nn::Tensor x(1, 2, 1.0f);

  layer.set_weights(w);
  layer.set_bias(b);
  b.fill(50.0f); // mutate caller's bias afterwards

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 1.0f);
}

TEST(LayerSetters, SetWeightsRejectsWrongShape) {
  nn::Layer layer(3, 2);
  nn::Tensor good_w(3, 2, 1.0f);
  nn::Tensor good_b(1, 2, 0.0f);
  nn::Tensor x(1, 3, 1.0f);
  layer.set_weights(good_w);
  layer.set_bias(good_b);

  nn::Tensor too_few_rows(2, 2, 9.0f);
  nn::Tensor too_many_cols(3, 3, 9.0f);
  nn::Tensor transposed(2, 3, 9.0f); // same element count, wrong shape
  nn::Tensor empty;

  EXPECT_THROW(layer.set_weights(too_few_rows), std::invalid_argument);
  EXPECT_THROW(layer.set_weights(too_many_cols), std::invalid_argument);
  EXPECT_THROW(layer.set_weights(transposed), std::invalid_argument);
  EXPECT_THROW(layer.set_weights(empty), std::invalid_argument);

  // A rejected setter must leave the previous weights in place.
  const nn::Tensor out = layer.Forward(x);
  EXPECT_FLOAT_EQ(out(0, 0), 3.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 3.0f);
}

TEST(LayerSetters, SetBiasRejectsWrongShape) {
  nn::Layer layer(3, 2);
  nn::Tensor good_w(3, 2, 0.0f);
  nn::Tensor good_b(1, 2, 4.0f);
  nn::Tensor x(1, 3, 1.0f);
  layer.set_weights(good_w);
  layer.set_bias(good_b);

  nn::Tensor too_many_cols(1, 3, 9.0f);
  nn::Tensor column_vector(2, 1, 9.0f); // right values, wrong orientation
  nn::Tensor multi_row(2, 2, 9.0f);
  nn::Tensor empty;

  EXPECT_THROW(layer.set_bias(too_many_cols), std::invalid_argument);
  EXPECT_THROW(layer.set_bias(column_vector), std::invalid_argument);
  EXPECT_THROW(layer.set_bias(multi_row), std::invalid_argument);
  EXPECT_THROW(layer.set_bias(empty), std::invalid_argument);

  // A rejected setter must leave the previous bias in place.
  const nn::Tensor out = layer.Forward(x);
  EXPECT_FLOAT_EQ(out(0, 0), 4.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 4.0f);
}

// ============================================================================
// Forward: computations
// ============================================================================

TEST(LayerForward, HandComputedExample) {
  // x = [1 2 3]
  // W = [1 2]
  //     [3 4]
  //     [5 6]
  // b = [10 20]
  // y = x*W + b = [32 48]
  nn::Layer layer(3, 2);
  nn::Tensor w(3, 2);
  w(0, 0) = 1.0f;
  w(0, 1) = 2.0f;
  w(1, 0) = 3.0f;
  w(1, 1) = 4.0f;
  w(2, 0) = 5.0f;
  w(2, 1) = 6.0f;
  nn::Tensor b(1, 2);
  b(0, 0) = 10.0f;
  b(0, 1) = 20.0f;
  nn::Tensor x(1, 3);
  x(0, 0) = 1.0f;
  x(0, 1) = 2.0f;
  x(0, 2) = 3.0f;

  layer.set_weights(w);
  layer.set_bias(b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 32.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 48.0f);
}

TEST(LayerForward, MatchesReferenceOnNonSquareShapesWithNegatives) {
  // in, out both non-square and different from each other. Negative values
  // and values with .5 fractions make sign/direction bugs visible.
  const std::size_t in_dim = 4, out_dim = 3;
  nn::Layer layer(in_dim, out_dim);

  nn::Tensor w = ramp(in_dim, out_dim, -3.5f);
  nn::Tensor b = ramp(1, out_dim, 0.25f);
  nn::Tensor x = ramp(1, in_dim, -2.0f);

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor expected = forward_reference(x, w, b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), expected.rows());
  ASSERT_EQ(out.cols(), expected.cols());
  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_FLOAT_EQ(out(0, j), expected(0, j));
  }
}

TEST(LayerForward, ZeroInputReturnsBias) {
  nn::Layer layer(3, 2);
  nn::Tensor w = ramp(3, 2, 5.0f);
  nn::Tensor b(1, 2);
  b(0, 0) = -7.0f;
  b(0, 1) = 11.0f;
  nn::Tensor x(1, 3, 0.0f);

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -7.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 11.0f);
}

TEST(LayerForward, DoesNotModifyInputOrLayerState) {
  nn::Layer layer(3, 2);
  nn::Tensor w = ramp(3, 2, 1.0f);
  nn::Tensor b = ramp(1, 2, 10.0f);
  nn::Tensor x = ramp(1, 3, -1.0f);
  const nn::Tensor x_before = x;

  layer.set_weights(w);
  layer.set_bias(b);

  const nn::Tensor first = layer.Forward(x);
  const nn::Tensor second = layer.Forward(x);

  EXPECT_EQ(x, x_before); // Forward must not consume/mutate its input
  EXPECT_EQ(first, second); // repeated calls are deterministic
}

TEST(LayerForward, ReturnedTensorIsIndependentOfInputAndLayer) {
  nn::Layer layer(2, 2);
  nn::Tensor w(2, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 3.0f);
  layer.set_weights(w);
  layer.set_bias(b);

  nn::Tensor out = layer.Forward(x);
  x(0, 0) = -999.0f; // mutating the input after the call
  out(0, 0) = -777.0f; // mutating the result

  nn::Tensor x2(1, 2, 3.0f);
  const nn::Tensor fresh = layer.Forward(x2);
  EXPECT_FLOAT_EQ(fresh(0, 0), 6.0f);
  EXPECT_FLOAT_EQ(fresh(0, 1), 6.0f);
}

// ============================================================================
// Forward: input shape validation
// ============================================================================

TEST(LayerForward, RejectsWrongInputShape) {
  nn::Layer layer(3, 2);
  nn::Tensor w(3, 2, 0.0f);
  nn::Tensor b(1, 2, 0.0f);
  layer.set_weights(w);
  layer.set_bias(b);

  nn::Tensor too_few_cols(1, 2, 1.0f);
  nn::Tensor too_many_cols(1, 4, 1.0f);
  nn::Tensor column_vector(3, 1, 1.0f); // right count, transposed orientation
  nn::Tensor multi_row(2, 3, 1.0f);     // batch input not supported yet
  nn::Tensor empty;

  EXPECT_THROW(layer.Forward(too_few_cols), std::invalid_argument);
  EXPECT_THROW(layer.Forward(too_many_cols), std::invalid_argument);
  EXPECT_THROW(layer.Forward(column_vector), std::invalid_argument);
  EXPECT_THROW(layer.Forward(multi_row), std::invalid_argument);
  EXPECT_THROW(layer.Forward(empty), std::invalid_argument);
}
