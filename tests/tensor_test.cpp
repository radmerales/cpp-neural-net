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
template <class F>
nn::Tensor expected_like(const nn::Tensor& a, F f) {
    nn::Tensor out(a.rows(), a.cols());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < a.cols(); ++j)
            out(i, j) = f(a(i, j));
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
    EXPECT_FLOAT_EQ(t(1, 0), 4.0f);   // proves i*cols + j, not j*rows + i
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

    const nn::Scalar* p = t.data();
    EXPECT_FLOAT_EQ(p[0], 3.0f);
    EXPECT_FLOAT_EQ(p[3], 3.0f);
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
    a += b += c;                        // b -> 5, then a -> 6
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
    nn::Tensor a = ramp(2, 2, 1.0f);     // 1 2 / 3 4
    const nn::Tensor expected = expected_like(a, [](float v) { return 2.0f * v; });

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
    const nn::Tensor expected = expected_like(a, [](float v) { return 2.5f * v; });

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
    nn::Tensor t = ramp(2, 2, 1.0f);    // 1 2 / 3 4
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
    EXPECT_EQ(a.size(), b.size());      // both 6 elements
    EXPECT_NE(a, b);                    // ...but different shapes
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
    expected(0, 0) =  3010.0f;   expected(0, 1) =  3013.0f;
    expected(1, 0) = 12028.0f;   expected(1, 1) = 12040.0f;

    EXPECT_EQ(result, expected);
}