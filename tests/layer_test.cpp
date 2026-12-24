// Contract tests for the dense (linear) layer:
//
//     nn::layer::Linear layer(w, b);   // w is (in_dim x out_dim), b is (1 x out_dim)
//     layer.set_weights(w);            // w must be (in_dim x out_dim)
//     layer.set_bias(b);               // b must be (1 x out_dim)
//     nn::Tensor y = layer.Forward(x); // x must be (1 x in_dim); y is (1 x out_dim)
//
// Conventions encoded here (inferred from include/nn/layer/layer.hpp and
// include/nn/layer/linear.hpp):
//   - Inputs are ROW vectors (1 x in_dim), consistent with the layer comment
//     "y = x * W + b" and weights shaped (in_dim x out_dim).
//   - Shape mistakes throw std::invalid_argument, matching the Tensor ops.
//   - Constructors and setters copy; mutating the caller's Tensor afterwards
//     must not change the layer. Forward must not modify the input.

#include <gtest/gtest.h>

#include "nn/layer/linear.hpp"
#include "nn/tensor.hpp"

#include <cstddef>
#include <stdexcept>
#include <type_traits>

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
// of however Linear::Forward is implemented, so it catches stride/order bugs.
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

TEST(LinearLayer, ConstructorWeightsAndBiasAreUsedByForward) {
  nn::Tensor w(2, 2);
  w(0, 0) = 1.0f;
  w(0, 1) = 2.0f;
  w(1, 0) = 3.0f;
  w(1, 1) = 4.0f;
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2);
  x(0, 0) = 5.0f;
  x(0, 1) = 6.0f;

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(x);

  // [5 6] * [1 2; 3 4] = [23 34]
  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 23.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 34.0f);
}

TEST(LinearLayer, ZeroWeightsReturnBias) {
  nn::Tensor w(3, 2, 0.0f);
  nn::Tensor b(1, 2);
  b(0, 0) = -1.5f;
  b(0, 1) = 7.25f;
  nn::Tensor x(1, 3, 100.0f);

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), -1.5f);
  EXPECT_FLOAT_EQ(out(0, 1), 7.25f);
}

TEST(LinearForward, ZeroInputReturnsBias) {
  nn::Tensor w = ramp(3, 2, 5.0f);
  nn::Tensor b(1, 2);
  b(0, 0) = -7.0f;
  b(0, 1) = 11.0f;
  nn::Tensor x(1, 3, 0.0f);

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -7.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 11.0f);
}

TEST(LinearLayer, ShapeComesFromConstructorDimensions) {
  // in_dim and out_dim differ from each other and from 1, so swapping them
  // (or hardcoding a size) shows up as a wrong output shape.
  nn::Tensor w = ramp(3, 5, 0.0f);
  nn::Tensor b = ramp(1, 5, 0.0f);
  nn::Tensor input(1, 3, 1.0f);

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(input);

  EXPECT_EQ(out.rows(), std::size_t{1});
  EXPECT_EQ(out.cols(), std::size_t{5});
}

TEST(LinearLayer, WorksWithMinimalOneByOneDimensions) {
  nn::Tensor w(1, 1, 2.0f);
  nn::Tensor b(1, 1, 3.0f);
  nn::Tensor x(1, 1, 4.0f);

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{1});
  EXPECT_FLOAT_EQ(out(0, 0), 11.0f); // 4*2 + 3
}

TEST(LinearLayer, ConstructorCopiesInsteadOfAliasingCaller) {
  nn::Tensor w(2, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 1.0f);

  nn::layer::Linear layer(w, b);
  w.fill(99.0f); // mutate caller's tensors after handing them to the layer
  b.fill(50.0f);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 2.0f);
}

// ============================================================================
// Construction: shape validation
// ============================================================================

TEST(LinearConstructorValidation, AcceptsMatchingShapes) {
  nn::Tensor w(3, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);

  EXPECT_NO_THROW({
    nn::layer::Linear layer(w, b);
    nn::Tensor x(1, 3, 1.0f);
    const nn::Tensor out = layer.Forward(x);
    EXPECT_EQ(out.rows(), std::size_t{1});
    EXPECT_EQ(out.cols(), std::size_t{2});
  });
}

TEST(LinearConstructorValidation, RejectsNonRowBias) {
  nn::Tensor w(3, 2, 0.0f);

  nn::Tensor column_bias(2, 1, 0.0f);
  SCOPED_TRACE("bias shaped (2 x 1): column vector, not a row vector");
  EXPECT_THROW(nn::layer::Linear(w, column_bias), std::invalid_argument);

  nn::Tensor multi_row_bias(2, 2, 0.0f);
  SCOPED_TRACE("bias shaped (2 x 2): multiple rows not supported");
  EXPECT_THROW(nn::layer::Linear(w, multi_row_bias), std::invalid_argument);
}

TEST(LinearConstructorValidation, RejectsBiasColumnMismatch) {
  nn::Tensor w(3, 2, 0.0f);

  nn::Tensor too_narrow_bias(1, 1, 0.0f);
  SCOPED_TRACE("bias cols (1) != weights cols (2)");
  EXPECT_THROW(nn::layer::Linear(w, too_narrow_bias), std::invalid_argument);

  nn::Tensor too_wide_bias(1, 3, 0.0f);
  SCOPED_TRACE("bias cols (3) != weights cols (2)");
  EXPECT_THROW(nn::layer::Linear(w, too_wide_bias), std::invalid_argument);
}

TEST(LinearConstructorValidation, RejectsEmptyDimensions) {
  nn::Tensor empty_w;
  nn::Tensor zero_col_bias(1, 0, 0.0f);
  SCOPED_TRACE("empty weights (0 x 0) and zero-width bias (1 x 0)");
  EXPECT_THROW(nn::layer::Linear(empty_w, zero_col_bias),
               std::invalid_argument);

  nn::Tensor zero_out_w(3, 0, 0.0f);
  SCOPED_TRACE("zero output dimension: weights (3 x 0), bias (1 x 0)");
  EXPECT_THROW(nn::layer::Linear(zero_out_w, zero_col_bias),
               std::invalid_argument);

  nn::Tensor zero_in_w(0, 2, 0.0f);
  nn::Tensor valid_bias(1, 2, 0.0f);
  SCOPED_TRACE("zero input dimension: weights (0 x 2), bias (1 x 2)");
  EXPECT_THROW(nn::layer::Linear(zero_in_w, valid_bias),
               std::invalid_argument);
}

// ============================================================================
// set_weights / set_bias
// ============================================================================

TEST(LinearSetters, SetWeightsAreUsedByForward) {
  nn::Tensor init_w(2, 2, 0.0f);
  nn::Tensor init_b(1, 2, 0.0f);
  nn::layer::Linear layer(init_w, init_b);

  // W = [1 2]
  //     [3 4], b = 0
  nn::Tensor w(2, 2);
  w(0, 0) = 1.0f;
  w(0, 1) = 2.0f;
  w(1, 0) = 3.0f;
  w(1, 1) = 4.0f;
  nn::Tensor x(1, 2);
  x(0, 0) = 5.0f;
  x(0, 1) = 6.0f;

  layer.set_weights(w);

  const nn::Tensor out = layer.Forward(x);

  // [5 6] * [1 2; 3 4] = [23 34]
  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 23.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 34.0f);
}

TEST(LinearSetters, SetBiasIsUsedByForward) {
  nn::Tensor init_w(2, 2, 0.0f);
  nn::Tensor init_b(1, 2, 0.0f);
  nn::layer::Linear layer(init_w, init_b);

  nn::Tensor b(1, 2);
  b(0, 0) = -1.5f;
  b(0, 1) = 7.25f;
  nn::Tensor x(1, 2, 100.0f);

  layer.set_bias(b);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -1.5f);
  EXPECT_FLOAT_EQ(out(0, 1), 7.25f);
}

TEST(LinearSetters, LaterSetWeightsReplacesEarlierWeights) {
  nn::Tensor first(2, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor w(2, 2, 0.0f);
  nn::Tensor x(1, 2, 2.0f);

  nn::layer::Linear layer(w, b);
  layer.set_weights(first);

  nn::Tensor second(2, 2, 3.0f);
  layer.set_weights(second);

  const nn::Tensor out = layer.Forward(x);

  // 2 * (2*3) = 12, not 2 * (2*1) = 4.
  EXPECT_FLOAT_EQ(out(0, 0), 12.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 12.0f);
}

TEST(LinearSetters, LaterSetBiasReplacesEarlierBias) {
  nn::Tensor w(1, 2, 1.0f);
  nn::Tensor first_b(1, 2, 5.0f);
  nn::Tensor second_b(1, 2, -2.0f);
  nn::Tensor x(1, 1, 1.0f);

  nn::layer::Linear layer(w, first_b);
  layer.set_bias(second_b);

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), -1.0f); // 1*1 + (-2)
  EXPECT_FLOAT_EQ(out(0, 1), -1.0f);
}

TEST(LinearSetters, SetWeightsCopiesInsteadOfAliasingCaller) {
  nn::Tensor init_w(2, 2, 0.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 1.0f);
  nn::layer::Linear layer(init_w, b);

  nn::Tensor w(2, 2, 1.0f);
  layer.set_weights(w);
  w.fill(99.0f); // mutate the caller's tensor after handing it to the layer

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 2.0f);
}

TEST(LinearSetters, SetBiasCopiesInsteadOfAliasingCaller) {
  nn::Tensor w(2, 2, 0.0f);
  nn::Tensor init_b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 1.0f);
  nn::layer::Linear layer(w, init_b);

  nn::Tensor b(1, 2, 1.0f);
  layer.set_bias(b);
  b.fill(50.0f); // mutate caller's bias afterwards

  const nn::Tensor out = layer.Forward(x);

  EXPECT_FLOAT_EQ(out(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 1.0f);
}

TEST(LinearSetters, SetWeightsRejectsWrongShape) {
  nn::Tensor init_w(3, 2, 0.0f);
  nn::Tensor init_b(1, 2, 0.0f);
  nn::layer::Linear layer(init_w, init_b);

  nn::Tensor good_w(3, 2, 1.0f);
  nn::Tensor x(1, 3, 1.0f);
  layer.set_weights(good_w);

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

TEST(LinearSetters, SetBiasRejectsWrongShape) {
  nn::Tensor init_w(3, 2, 0.0f);
  nn::Tensor init_b(1, 2, 0.0f);
  nn::layer::Linear layer(init_w, init_b);

  nn::Tensor good_b(1, 2, 4.0f);
  nn::Tensor x(1, 3, 1.0f);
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

TEST(LinearForward, HandComputedExample) {
  // x = [1 2 3]
  // W = [1 2]
  //     [3 4]
  //     [5 6]
  // b = [10 20]
  // y = x*W + b = [32 48]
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

  nn::layer::Linear layer(w, b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 32.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 48.0f);
}

TEST(LinearForward, MatchesReferenceOnNonSquareShapesWithNegatives) {
  // in, out both non-square and different from each other. Negative values
  // and values with .5 fractions make sign/direction bugs visible.
  const std::size_t in_dim = 4, out_dim = 3;

  nn::Tensor w = ramp(in_dim, out_dim, -3.5f);
  nn::Tensor b = ramp(1, out_dim, 0.25f);
  nn::Tensor x = ramp(1, in_dim, -2.0f);

  nn::layer::Linear layer(w, b);

  const nn::Tensor expected = forward_reference(x, w, b);
  const nn::Tensor out = layer.Forward(x);

  ASSERT_EQ(out.rows(), expected.rows());
  ASSERT_EQ(out.cols(), expected.cols());
  for (std::size_t j = 0; j < out.cols(); ++j) {
    SCOPED_TRACE(testing::Message() << "column " << j);
    EXPECT_FLOAT_EQ(out(0, j), expected(0, j));
  }
}

TEST(LinearForward, DoesNotModifyInputOrLayerState) {
  nn::Tensor w = ramp(3, 2, 1.0f);
  nn::Tensor b = ramp(1, 2, 10.0f);
  nn::Tensor x = ramp(1, 3, -1.0f);
  const nn::Tensor x_before = x;
  const nn::Tensor w_before = w;
  const nn::Tensor b_before = b;

  nn::layer::Linear layer(w, b);

  const nn::Tensor first = layer.Forward(x);
  const nn::Tensor second = layer.Forward(x);

  EXPECT_EQ(x, x_before); // Forward must not consume/mutate its input
  EXPECT_EQ(w, w_before); // Forward must not mutate weights
  EXPECT_EQ(b, b_before); // Forward must not mutate bias
  EXPECT_EQ(first, second); // repeated calls are deterministic
}

TEST(LinearForward, ReturnedTensorIsIndependentOfInputAndLayer) {
  nn::Tensor w(2, 2, 1.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::Tensor x(1, 2, 3.0f);
  nn::layer::Linear layer(w, b);

  nn::Tensor out = layer.Forward(x);
  x(0, 0) = -999.0f; // mutating the input after the call
  out(0, 0) = -777.0f; // mutating the result

  nn::Tensor x2(1, 2, 3.0f);
  const nn::Tensor fresh = layer.Forward(x2);
  EXPECT_FLOAT_EQ(fresh(0, 0), 6.0f);
  EXPECT_FLOAT_EQ(fresh(0, 1), 6.0f);
}

// ============================================================================
// Polymorphism / base class contract
// ============================================================================

static_assert(std::is_abstract_v<nn::layer::Layer>,
              "Layer must be abstract because Forward is pure virtual");
static_assert(!std::is_abstract_v<nn::layer::Linear>,
              "Linear must be concrete and implement Forward");
static_assert(std::is_base_of_v<nn::layer::Layer, nn::layer::Linear>,
              "Linear must derive from Layer");
static_assert(std::has_virtual_destructor_v<nn::layer::Layer>,
              "Layer needs a virtual destructor for safe polymorphic delete");

TEST(LinearPolymorphism, DispatchesThroughBaseReference) {
  // W = [1 2]
  //     [3 4], b = [10 20]
  // x = [5 6]  =>  y = [33 54]
  nn::Tensor w(2, 2);
  w(0, 0) = 1.0f;
  w(0, 1) = 2.0f;
  w(1, 0) = 3.0f;
  w(1, 1) = 4.0f;
  nn::Tensor b(1, 2);
  b(0, 0) = 10.0f;
  b(0, 1) = 20.0f;
  nn::Tensor x(1, 2);
  x(0, 0) = 5.0f;
  x(0, 1) = 6.0f;

  nn::layer::Linear linear(w, b);
  nn::layer::Layer &base_ref = linear;
  const nn::Tensor out = base_ref.Forward(x);

  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 33.0f); // 5*1 + 6*3 + 10
  EXPECT_FLOAT_EQ(out(0, 1), 54.0f); // 5*2 + 6*4 + 20
}

TEST(LinearPolymorphism, DispatchesThroughBasePointer) {
  nn::Tensor w(3, 2);
  for (std::size_t i = 0; i < w.rows(); ++i)
    for (std::size_t j = 0; j < w.cols(); ++j)
      w(i, j) = static_cast<float>(i * w.cols() + j + 1);
  nn::Tensor b(1, 2);
  b(0, 0) = 10.0f;
  b(0, 1) = 20.0f;
  nn::Tensor x(1, 3);
  x(0, 0) = 1.0f;
  x(0, 1) = 2.0f;
  x(0, 2) = 3.0f;

  nn::layer::Linear linear(w, b);
  nn::layer::Layer *base_ptr = &linear;
  const nn::Tensor out = base_ptr->Forward(x);

  // x*W + b = [1 2 3] * [1 2; 3 4; 5 6] + [10 20] = [32 48]
  ASSERT_EQ(out.rows(), std::size_t{1});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 32.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 48.0f);
}

// ============================================================================
// Forward: input shape validation
// ============================================================================

TEST(LinearForward, RejectsWrongInputShape) {
  nn::Tensor w(3, 2, 0.0f);
  nn::Tensor b(1, 2, 0.0f);
  nn::layer::Linear layer(w, b);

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
