#include <gtest/gtest.h>

#include "nn/tensor.hpp"

#include <cstddef>
#include <stdexcept>

namespace {

// Every element = start + (i * cols + j). Deterministic, all values distinct,
// so a transposed or mis-strided read is immediately visible.
nn::Tensor ramp(std::size_t r, std::size_t c, float start) {
  nn::Tensor t(r, c);
  for (std::size_t i = 0; i < r; ++i)
    for (std::size_t j = 0; j < c; ++j)
      t(i, j) = start + static_cast<float>(i * c + j);
  return t;
}

// Expected result of a unary element-wise op, computed from the operand
// as it was before the operation under test ran.
template <class F> nn::Tensor expected_like(const nn::Tensor &a, F f) {
  nn::Tensor out(a.rows(), a.cols());
  for (std::size_t i = 0; i < a.rows(); ++i)
    for (std::size_t j = 0; j < a.cols(); ++j)
      out(i, j) = f(a(i, j));
  return out;
}

// n×n identity. multiplying by it must return the other operand unchanged,
// which makes it a direct probe for stride/index mistakes.
nn::Tensor identity(std::size_t n) {
  nn::Tensor t(n, n);
  for (std::size_t i = 0; i < n; ++i)
    t(i, i) = 1.0f;
  return t;
}

// reference matmul written purely in logical (i, j) terms via operator().
// the implementation under test is the only place that touches flat offsets,
// so a stride bug there cannot hide inside this reference.
nn::Tensor matmul_reference(const nn::Tensor &a, const nn::Tensor &b) {
  nn::Tensor out(a.rows(), b.cols());
  for (std::size_t r = 0; r < a.rows(); ++r)
    for (std::size_t c = 0; c < b.cols(); ++c) {
      nn::Scalar sum = 0.0f;
      for (std::size_t k = 0; k < a.cols(); ++k)
        sum += a(r, k) * b(k, c);
      out(r, c) = sum;
    }
  return out;
}

} // namespace

// ============================================================================
// Construction and element access
// ============================================================================

TEST(Tensor, DefaultCtorIsEmpty) {
  nn::Tensor t;
  EXPECT_EQ(t.rows(), std::size_t{0});
  EXPECT_EQ(t.cols(), std::size_t{0});
  EXPECT_EQ(t.size(), std::size_t{0});
}

TEST(Tensor, ShapeAndZeroFill) {
  nn::Tensor t(3, 4);
  EXPECT_EQ(t.rows(), std::size_t{3});
  EXPECT_EQ(t.cols(), std::size_t{4});
  EXPECT_EQ(t.size(), std::size_t{12});

  for (std::size_t i = 0; i < t.rows(); ++i)
    for (std::size_t j = 0; j < t.cols(); ++j)
      EXPECT_FLOAT_EQ(t(i, j), 0.0f);
}

TEST(Tensor, ValueCtorFillsEveryElement) {
  nn::Tensor t(2, 3, 7.5f);
  EXPECT_EQ(t.size(), std::size_t{6});

  for (std::size_t i = 0; i < t.rows(); ++i)
    for (std::size_t j = 0; j < t.cols(); ++j)
      EXPECT_FLOAT_EQ(t(i, j), 7.5f);
}

TEST(Tensor, WriteReadRoundTrip) {
  nn::Tensor t(2, 3);
  t(0, 0) = 1.0f;
  t(1, 2) = 7.5f;
  EXPECT_FLOAT_EQ(t(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(t(1, 2), 7.5f);
}

TEST(Tensor, RowMajorLayout) {
  nn::Tensor t(3, 4);
  for (std::size_t i = 0; i < t.rows(); ++i)
    for (std::size_t j = 0; j < t.cols(); ++j)
      t(i, j) = static_cast<nn::Scalar>(i * t.cols() + j);

  EXPECT_FLOAT_EQ(t(0, 1), 1.0f);
  EXPECT_FLOAT_EQ(t(1, 0), 4.0f); // proves i*cols + j, not j*rows + i
  EXPECT_FLOAT_EQ(t(2, 3), 11.0f);

  EXPECT_FLOAT_EQ(t.data()[4], 4.0f);
  EXPECT_FLOAT_EQ(t.data()[11], 11.0f);
}

TEST(Tensor, OverwriteWithFill) {
  nn::Tensor t(4, 4, 1.0f);
  t.fill(10.0f);

  for (std::size_t i = 0; i < t.rows(); ++i)
    for (std::size_t j = 0; j < t.cols(); ++j)
      EXPECT_FLOAT_EQ(t(i, j), 10.0f);
}

TEST(Tensor, FillDoesNotResize) {
  nn::Tensor t(2, 2);
  t.fill(2.5f);
  EXPECT_EQ(t.size(), std::size_t{4});
}

TEST(Tensor, CopyIsIndependent) {
  nn::Tensor a(2, 2, 1.0f);
  nn::Tensor b = a;
  b(0, 0) = 9.0f;

  EXPECT_FLOAT_EQ(a(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(b(0, 0), 9.0f);
}

TEST(Tensor, ConstAccess) {
  const nn::Tensor t(2, 2, 3.0f);

  EXPECT_FLOAT_EQ(t(1, 1), 3.0f);

  const nn::Scalar *p = t.data();
  EXPECT_FLOAT_EQ(p[0], 3.0f);
  EXPECT_FLOAT_EQ(p[3], 3.0f);
}

// ============================================================================
// map: element-wise transformation
// ============================================================================

TEST(TensorMap, AppliesLambdaToEveryElementAndPreservesShape) {
  const nn::Tensor input = ramp(2, 3, -2.0f);
  const nn::Tensor expected =
      expected_like(input, [](float v) { return 2.0f * v + 1.0f; });

  const nn::Tensor out = input.map([](float v) { return 2.0f * v + 1.0f; });

  EXPECT_EQ(out.rows(), input.rows());
  EXPECT_EQ(out.cols(), input.cols());
  EXPECT_EQ(out, expected);
}

TEST(TensorMap, HandComputedValues) {
  nn::Tensor input(2, 2);
  input(0, 0) = -1.5f;
  input(0, 1) = 0.0f;
  input(1, 0) = 2.5f;
  input(1, 1) = 4.0f;

  const nn::Tensor out =
      input.map([](float v) { return v < 0.0f ? 0.0f : v; });

  ASSERT_EQ(out.rows(), std::size_t{2});
  ASSERT_EQ(out.cols(), std::size_t{2});
  EXPECT_FLOAT_EQ(out(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(out(1, 0), 2.5f);
  EXPECT_FLOAT_EQ(out(1, 1), 4.0f);
}

TEST(TensorMap, DoesNotModifyInput) {
  nn::Tensor input = ramp(2, 3, 1.0f);
  const nn::Tensor before = input;

  (void)input.map([](float v) { return -v; });

  EXPECT_EQ(input, before);
}

TEST(TensorMap, CapturingLambdaUsesCapturedState) {
  const nn::Tensor input = ramp(1, 4, -2.0f); // -2 -1 0 1
  const float slope = 0.1f;

  const nn::Tensor out = input.map([slope](float v) {
    return v > 0.0f ? v : slope * v;
  });

  // Expected leaky ReLU values computed element by element.
  EXPECT_FLOAT_EQ(out(0, 0), -0.2f);
  EXPECT_FLOAT_EQ(out(0, 1), -0.1f);
  EXPECT_FLOAT_EQ(out(0, 2), 0.0f);
  EXPECT_FLOAT_EQ(out(0, 3), 1.0f);
}

TEST(TensorMap, EmptyTensorProducesEmptyTensor) {
  const nn::Tensor input;
  const nn::Tensor out = input.map([](float v) { return v + 1.0f; });

  EXPECT_EQ(out.rows(), std::size_t{0});
  EXPECT_EQ(out.cols(), std::size_t{0});
  EXPECT_EQ(out.size(), std::size_t{0});
}

TEST(TensorMap, OutputIsIndependentOfInput) {
  nn::Tensor input = ramp(1, 2, 3.0f); // 3 4
  nn::Tensor out = input.map([](float v) { return v * 2.0f; });

  input(0, 0) = -99.0f;
  out(0, 1) = -77.0f;

  EXPECT_FLOAT_EQ(input(0, 1), 4.0f);
  EXPECT_FLOAT_EQ(input(0, 0), -99.0f);
  EXPECT_FLOAT_EQ(out(0, 0), 6.0f);
  EXPECT_FLOAT_EQ(out(0, 1), -77.0f);
}

TEST(TensorMap, RepeatedCallsAreDeterministic) {
  const nn::Tensor input = ramp(2, 2, -3.0f);
  auto square = [](float v) { return v * v; };

  const nn::Tensor first = input.map(square);
  const nn::Tensor second = input.map(square);

  EXPECT_EQ(first, second);
}

// ============================================================================
// operator+=
// ============================================================================

TEST(TensorAdd, AccumulatesElementWise) {
  nn::Tensor a = ramp(2, 3, 0.0f);
  nn::Tensor b = ramp(2, 3, 10.0f);

  nn::Tensor expected(2, 3);
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      expected(i, j) = a(i, j) + b(i, j);

  a += b;
  EXPECT_EQ(a, expected);
}

TEST(TensorAdd, ReturnsReferenceToSelf) {
  nn::Tensor a(1, 1, 1.0f), b(1, 1, 2.0f);
  EXPECT_EQ(&(a += b), &a);
}

TEST(TensorAdd, Chains) {
  nn::Tensor a(1, 1, 1.0f), b(1, 1, 2.0f), c(1, 1, 3.0f);
  a += b += c; // b -> 5, then a -> 6
  EXPECT_FLOAT_EQ(b(0, 0), 5.0f);
  EXPECT_FLOAT_EQ(a(0, 0), 6.0f);
}

TEST(TensorAdd, DoesNotModifyRightHandSide) {
  nn::Tensor a = ramp(2, 2, 0.0f);
  nn::Tensor b = ramp(2, 2, 5.0f);
  const nn::Tensor b_before = b;

  a += b;
  EXPECT_EQ(b, b_before);
}

TEST(TensorAdd, SelfAliasingDoubles) {
  nn::Tensor a = ramp(2, 2, 1.0f); // 1 2 / 3 4
  const nn::Tensor expected =
      expected_like(a, [](float v) { return 2.0f * v; });

  a += a;
  EXPECT_EQ(a, expected);
}

TEST(TensorAdd, ShapeMismatchThrows) {
  nn::Tensor a(2, 3), b(3, 2);
  EXPECT_THROW(a += b, std::invalid_argument);

  nn::Tensor c(2, 3), d(2, 4);
  EXPECT_THROW(c += d, std::invalid_argument);
}

// ============================================================================
// operator*=
// ============================================================================

TEST(TensorScale, MultipliesEveryElement) {
  nn::Tensor a = ramp(2, 3, 0.0f);
  const nn::Tensor expected =
      expected_like(a, [](float v) { return 2.5f * v; });

  a *= 2.5f;
  EXPECT_EQ(a, expected);
}

TEST(TensorScale, ReturnsReferenceToSelf) {
  nn::Tensor a(1, 1, 2.0f);
  EXPECT_EQ(&(a *= 3.0f), &a);
}

TEST(TensorScale, Chains) {
  nn::Tensor a(1, 1, 2.0f);
  (a *= 3.0f) *= 2.0f;
  EXPECT_FLOAT_EQ(a(0, 0), 12.0f);
}

TEST(TensorScale, ByZeroGivesAllZeros) {
  nn::Tensor a = ramp(3, 3, 7.0f);
  a *= 0.0f;
  EXPECT_EQ(a, nn::Tensor(3, 3, 0.0f));
}

// ============================================================================
// Free operators: operator+ and operator* (scalar, both orders)
// ============================================================================

TEST(TensorFreeOps, PlusProducesNewTensor) {
  const nn::Tensor a = ramp(2, 2, 0.0f);
  const nn::Tensor b = ramp(2, 2, 100.0f);

  nn::Tensor expected(2, 2);
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 2; ++j)
      expected(i, j) = a(i, j) + b(i, j);

  EXPECT_EQ(a + b, expected);
}

TEST(TensorFreeOps, PlusLeavesOperandsUnchanged) {
  const nn::Tensor a = ramp(2, 2, 0.0f);
  const nn::Tensor b = ramp(2, 2, 100.0f);
  const nn::Tensor a_before = a, b_before = b;

  (void)(a + b);
  EXPECT_EQ(a, a_before);
  EXPECT_EQ(b, b_before);
}

TEST(TensorFreeOps, PlusChainsWithoutAliasing) {
  nn::Tensor a(1, 1, 1.0f), b(1, 1, 2.0f), c(1, 1, 4.0f);
  nn::Tensor d = a + b + c;
  EXPECT_FLOAT_EQ(d(0, 0), 7.0f);
  EXPECT_FLOAT_EQ(a(0, 0), 1.0f);
}

TEST(TensorFreeOps, ScalarMultiplyBothOrders) {
  nn::Tensor t = ramp(2, 2, 1.0f); // 1 2 / 3 4
  EXPECT_EQ(t * 3.0f, 3.0f * t);
  EXPECT_FLOAT_EQ((t * 3.0f)(1, 1), 12.0f);
  EXPECT_FLOAT_EQ((3.0f * t)(1, 1), 12.0f);
}

// ============================================================================
// operator==
// ============================================================================

TEST(TensorEquality, SameContentsAndShapeAreEqual) {
  EXPECT_EQ(ramp(2, 3, 0.0f), ramp(2, 3, 0.0f));
}

TEST(TensorEquality, DifferentValuesAreNotEqual) {
  nn::Tensor b = ramp(2, 3, 0.0f);
  b(1, 1) += 99.0f;
  EXPECT_NE(ramp(2, 3, 0.0f), b);
}

TEST(TensorEquality, DifferentShapesAreNotEqual) {
  nn::Tensor a(2, 3, 1.0f);
  nn::Tensor b(3, 2, 1.0f);
  EXPECT_EQ(a.size(), b.size()); // both 6 elements
  EXPECT_NE(a, b);               // ...but different shapes
}

// ============================================================================
// Property-style: every element against a hand-written reference
// ============================================================================

TEST(TensorOps, MatchesElementwiseReference) {
  const std::size_t R = 5, C = 7;
  const nn::Tensor a = ramp(R, C, 0.0f);
  const nn::Tensor b = ramp(R, C, 1000.0f);

  const nn::Tensor sum = a + b;
  const nn::Tensor scaled = 0.5f * sum;

  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) {
      const float s = a(i, j) + b(i, j);
      EXPECT_FLOAT_EQ(sum(i, j), s);
      EXPECT_FLOAT_EQ(scaled(i, j), 0.5f * s);
    }
}

TEST(TensorOps, TensorMatricMultiplication) {
  nn::Tensor a = ramp(2, 3, 0.0f);
  const nn::Tensor b = ramp(3, 2, 1000.0f);

  const nn::Tensor result = a * b;

  EXPECT_EQ(result.rows(), std::size_t{2});
  EXPECT_EQ(result.cols(), std::size_t{2});

  nn::Tensor expected(2, 2);
  expected(0, 0) = 3010.0f;
  expected(0, 1) = 3013.0f;
  expected(1, 0) = 12028.0f;
  expected(1, 1) = 12040.0f;

  EXPECT_EQ(result, expected);
}

// ============================================================================
// Matrix multiply — operator*(const Tensor&, const Tensor&)
// ============================================================================

TEST(TensorMatmul, ResultShapeIsRowsByCols) {
  // m×k · k×p -> m×p. Getting this wrong (e.g. reusing lhs.cols() as the
  // output stride) is the classic matmul bug, and it shows up as a shape
  // mismatch long before it shows up as a wrong number.
  const nn::Tensor a = ramp(2, 3, 0.0f);
  const nn::Tensor b = ramp(3, 4, 0.0f);

  const nn::Tensor c = a * b;

  EXPECT_EQ(c.rows(), std::size_t{2});
  EXPECT_EQ(c.cols(), std::size_t{4});
  EXPECT_EQ(c.size(), std::size_t{8});
}

TEST(TensorMatmul, HandComputedTwoByTwo) {
  // [1 2] . [5 6] = [19 22]
  // [3 4]   [7 8]   [43 50]
  // Small enough to verify on paper, and asymmetric: a transposed or
  // mis-strided read cannot coincidentally produce the right numbers.
  nn::Tensor a(2, 2);
  a(0, 0) = 1.0f;
  a(0, 1) = 2.0f;
  a(1, 0) = 3.0f;
  a(1, 1) = 4.0f;

  nn::Tensor b(2, 2);
  b(0, 0) = 5.0f;
  b(0, 1) = 6.0f;
  b(1, 0) = 7.0f;
  b(1, 1) = 8.0f;

  nn::Tensor expected(2, 2);
  expected(0, 0) = 19.0f;
  expected(0, 1) = 22.0f;
  expected(1, 0) = 43.0f;
  expected(1, 1) = 50.0f;

  EXPECT_EQ(a * b, expected);
}

TEST(TensorMatmul, LeftAndRightIdentity) {
  // A·I == A and I·A == A. Both orders matter: the two products use
  // different strides for the identity operand.
  const nn::Tensor a = ramp(4, 3, 1.0f);

  EXPECT_EQ(a * identity(3), a); // 4×3 · 3×3
  EXPECT_EQ(identity(4) * a, a); // 4×4 · 4×3
}

TEST(TensorMatmul, MatrixTimesColumnVector) {
  // The shape every layer will use: weights(m,k) · x(k,1) -> m×1
  const nn::Tensor w = ramp(3, 4, 0.0f);
  const nn::Tensor x = ramp(4, 1, 10.0f);

  const nn::Tensor y = w * x;

  ASSERT_EQ(y.rows(), std::size_t{3});
  ASSERT_EQ(y.cols(), std::size_t{1});

  for (std::size_t r = 0; r < y.rows(); ++r) {
    float dot = 0.0f;
    for (std::size_t k = 0; k < w.cols(); ++k)
      dot += w(r, k) * x(k, 0);
    SCOPED_TRACE(testing::Message() << "row " << r);
    EXPECT_FLOAT_EQ(y(r, 0), dot);
  }
}

TEST(TensorMatmul, RowVectorTimesMatrix) {
  const nn::Tensor x = ramp(1, 4, 0.0f);
  const nn::Tensor w = ramp(4, 3, 10.0f);

  const nn::Tensor y = x * w;

  ASSERT_EQ(y.rows(), std::size_t{1});
  ASSERT_EQ(y.cols(), std::size_t{3});

  for (std::size_t c = 0; c < y.cols(); ++c) {
    float dot = 0.0f;
    for (std::size_t k = 0; k < x.cols(); ++k)
      dot += x(0, k) * w(k, c);
    SCOPED_TRACE(testing::Message() << "col " << c);
    EXPECT_FLOAT_EQ(y(0, c), dot);
  }
}

TEST(TensorMatmul, MatchesReferenceOnNonSquareShapes) {
  // Different m, k and p, so every stride in the implementation is distinct.
  // ramp() keeps every value an exact integer, so float sums are exact here.
  const nn::Tensor a = ramp(4, 5, 0.0f);
  const nn::Tensor b = ramp(5, 3, 1000.0f);

  const nn::Tensor expected = matmul_reference(a, b);
  const nn::Tensor result = a * b;

  ASSERT_EQ(result.rows(), expected.rows());
  ASSERT_EQ(result.cols(), expected.cols());

  for (std::size_t r = 0; r < result.rows(); ++r)
    for (std::size_t c = 0; c < result.cols(); ++c) {
      SCOPED_TRACE(testing::Message() << "at (" << r << ", " << c << ")");
      EXPECT_FLOAT_EQ(result(r, c), expected(r, c));
    }
}

TEST(TensorMatmul, ShapeMismatchThrows) {
  const nn::Tensor a = ramp(2, 3, 0.0f);          // 2×3
  const nn::Tensor same_shape = ramp(2, 3, 0.0f); // 3 != 2
  const nn::Tensor wrong_rows = ramp(4, 2, 0.0f); // 3 != 4

  EXPECT_THROW((a * same_shape), std::invalid_argument);
  EXPECT_THROW((a * wrong_rows), std::invalid_argument);
}

TEST(TensorMatmul, ZeroInnerDimensionGivesZeroMatrix) {
  // k == 0: the sum over k is empty, so the result is the additive identity.
  // This pins the convention down; if you decide instead that k == 0 is an
  // error, flip this test to EXPECT_THROW.
  const nn::Tensor a(3, 0);
  const nn::Tensor b(0, 4);

  const nn::Tensor c = a * b;

  EXPECT_EQ(c.rows(), std::size_t{3});
  EXPECT_EQ(c.cols(), std::size_t{4});
  EXPECT_EQ(c, nn::Tensor(3, 4, 0.0f));
}

TEST(TensorMatmul, DoesNotDisturbOperands) {
  nn::Tensor a = ramp(2, 3, 0.0f);
  nn::Tensor b = ramp(3, 2, 100.0f);
  const nn::Tensor a_before = a, b_before = b;

  (void)(a * b);

  EXPECT_EQ(a, a_before);
  EXPECT_EQ(b, b_before);
}

TEST(TensorMatmul, ResultSharesNoStorageWithOperands) {
  nn::Tensor a = ramp(2, 2, 1.0f);
  const nn::Tensor identity_2 = identity(2);

  nn::Tensor c = a * identity_2;
  const nn::Scalar untouched = a(0, 0);

  c(0, 0) = -99.0f;

  EXPECT_FLOAT_EQ(a(0, 0), untouched); // writing to c must not reach a
  EXPECT_FLOAT_EQ(c(0, 0), -99.0f);    // ...and the write did land
}

TEST(TensorMatmul, ScalarOverloadStillMeansScaling) {
  // Three operator* overloads now exist. Adding (Tensor, Tensor) must not
  // capture the scalar cases, or every `t * 2.0f` silently becomes matmul.
  const nn::Tensor t = ramp(2, 2, 1.0f);

  EXPECT_FLOAT_EQ((t * 2.0f)(1, 0), 2.0f * t(1, 0));
  EXPECT_FLOAT_EQ((2.0f * t)(1, 0), 2.0f * t(1, 0));
  EXPECT_FLOAT_EQ((t * 2)(1, 0), 2.0f * t(1, 0)); // int literal
}
