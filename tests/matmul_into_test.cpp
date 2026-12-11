// Contract tests for the write-into-destination matmul:
//
//     void nn::matmul(const Tensor& a, const Tensor& b, Tensor& out);
//
// The point of this entry point is that it allocates nothing: `out` is
// caller-owned and written into directly. That is why there is no resize
// path and no return value -- returning a Tensor would allocate, which is
// exactly what this function exists to avoid.
//
// Helpers are intentionally duplicated from tensor_test.cpp (anonymous
// namespace, so no ODR clash) rather than factored into a shared header.
// Once a third test file needs them, extract tests/test_helpers.hpp.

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

nn::Tensor identity(std::size_t n) {
    nn::Tensor t(n, n);
    for (std::size_t i = 0; i < n; ++i)
        t(i, i) = 1.0f;
    return t;
}

// Reference written purely in logical (i, j) terms via operator(), so a
// stride bug in the implementation under test cannot hide in here too.
nn::Tensor matmul_reference(const nn::Tensor& a, const nn::Tensor& b) {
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

constexpr float kGarbage = -12345.0f;

// Pre-filled with junk. An implementation that accumulates (`out(r,c) += ...`)
// instead of assigning will carry this junk into the result and fail loudly,
// which is the single most likely bug in a write-into-destination loop.
nn::Tensor garbage(std::size_t r, std::size_t c) {
    return nn::Tensor(r, c, kGarbage);
}

} // namespace

// ============================================================================
// The happy path: correct numbers land in a correctly-shaped `out`
// ============================================================================

TEST(MatmulInto, HandComputedTwoByTwo) {
    // [1 2] . [5 6] = [19 22]
    // [3 4]   [7 8]   [43 50]
    nn::Tensor a(2, 2), b(2, 2), out(2, 2);
    a(0, 0) = 1.0f;  a(0, 1) = 2.0f;
    a(1, 0) = 3.0f;  a(1, 1) = 4.0f;
    b(0, 0) = 5.0f;  b(0, 1) = 6.0f;
    b(1, 0) = 7.0f;  b(1, 1) = 8.0f;

    nn::Tensor expected(2, 2);
    expected(0, 0) = 19.0f;  expected(0, 1) = 22.0f;
    expected(1, 0) = 43.0f;  expected(1, 1) = 50.0f;

    nn::matmul(a, b, out);
    EXPECT_EQ(out, expected);
}

TEST(MatmulInto, MatchesReferenceOnNonSquareShapes) {
    // m, k and p all differ, so every stride in the implementation is distinct.
    const nn::Tensor a = ramp(4, 5, 0.0f);
    const nn::Tensor b = ramp(5, 3, 1000.0f);
    nn::Tensor out = garbage(4, 3);

    nn::matmul(a, b, out);

    EXPECT_EQ(out, matmul_reference(a, b));
}

TEST(MatmulInto, MatchesOperatorStar) {
    // Two entry points, one definition of correct. If these ever disagree,
    // one of them has a private idea of the layout.
    const nn::Tensor a = ramp(3, 7, 0.0f);
    const nn::Tensor b = ramp(7, 2, 100.0f);
    nn::Tensor out(3, 2);

    nn::matmul(a, b, out);

    EXPECT_EQ(out, a * b);
}

TEST(MatmulInto, LeftAndRightIdentity) {
    const nn::Tensor a = ramp(4, 3, 1.0f);

    nn::Tensor left(4, 3);
    nn::matmul(a, identity(3), left);
    EXPECT_EQ(left, a);

    nn::Tensor right(4, 3);
    nn::matmul(identity(4), a, right);
    EXPECT_EQ(right, a);
}

TEST(MatmulInto, MatrixTimesColumnVector) {
    // The shape every layer will use: weights(m, k) . x(k, 1) -> m x 1
    const nn::Tensor w = ramp(3, 4, 0.0f);
    const nn::Tensor x = ramp(4, 1, 10.0f);
    nn::Tensor y = garbage(3, 1);

    nn::matmul(w, x, y);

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

// ============================================================================
// Overwrite, not accumulate
// ============================================================================

TEST(MatmulInto, OverwritesPriorContents) {
    const nn::Tensor a = ramp(2, 3, 0.0f);
    const nn::Tensor b = ramp(3, 4, 1000.0f);
    nn::Tensor out = garbage(2, 4);

    nn::matmul(a, b, out);

    // Nothing of kGarbage may survive, and nothing may be added to it.
    EXPECT_EQ(out, matmul_reference(a, b));
}

TEST(MatmulInto, SecondCallReplacesFirst) {
    // Reusing one output buffer across calls is the whole point of this API --
    // it is how a training loop avoids allocating per forward pass. It only
    // works if each call is a full overwrite.
    const nn::Tensor a = ramp(2, 3, 0.0f);
    const nn::Tensor b = ramp(3, 4, 0.0f);
    const nn::Tensor b2 = ramp(3, 4, 500.0f);
    nn::Tensor out(2, 4);

    nn::matmul(a, b, out);
    nn::matmul(a, b2, out);

    EXPECT_EQ(out, matmul_reference(a, b2));
}

// ============================================================================
// Shape contract
// ============================================================================

TEST(MatmulInto, OutWithWrongShapeThrows) {
    const nn::Tensor a = ramp(2, 3, 0.0f);
    const nn::Tensor b = ramp(3, 4, 0.0f);          // out must be 2x4

    nn::Tensor too_few_cols(2, 3);
    nn::Tensor too_many_cols(2, 5);
    nn::Tensor too_few_rows(1, 4);
    nn::Tensor transposed(4, 2);                    // right size, wrong shape

    EXPECT_THROW(nn::matmul(a, b, too_few_cols),   std::invalid_argument);
    EXPECT_THROW(nn::matmul(a, b, too_many_cols),  std::invalid_argument);
    EXPECT_THROW(nn::matmul(a, b, too_few_rows),   std::invalid_argument);
    EXPECT_THROW(nn::matmul(a, b, transposed),     std::invalid_argument);
}

TEST(MatmulInto, TransposedOutIsRejectedDespiteEqualSize) {
    // 2x2 product into a 4x1 buffer: both hold 4 elements. A check on size()
    // alone passes here and silently writes the wrong layout. This test exists
    // to force the rows()/cols() comparison instead.
    const nn::Tensor a = ramp(2, 2, 0.0f);
    const nn::Tensor b = ramp(2, 2, 0.0f);
    nn::Tensor same_size_wrong_shape(4, 1);

    EXPECT_THROW(nn::matmul(a, b, same_size_wrong_shape), std::invalid_argument);
}

TEST(MatmulInto, DefaultConstructedOutThrows) {
    // out is 0x0, so it cannot be the destination. No implicit resize.
    const nn::Tensor a = ramp(2, 2, 0.0f);
    const nn::Tensor b = ramp(2, 2, 0.0f);
    nn::Tensor out;

    EXPECT_THROW(nn::matmul(a, b, out), std::invalid_argument);
}

TEST(MatmulInto, InnerDimensionMismatchThrows) {
    const nn::Tensor a = ramp(2, 3, 0.0f);           // 2x3
    const nn::Tensor b = ramp(4, 2, 0.0f);           // 4x2 -> 3 != 4
    nn::Tensor out(2, 2);

    EXPECT_THROW(nn::matmul(a, b, out), std::invalid_argument);
}

// ============================================================================
// Aliasing
// ============================================================================

TEST(MatmulInto, AliasingOutWithLhsThrows) {
    // Square, so `a` is a shape-valid destination -- otherwise the shape check
    // would trip first and this test would not prove anything about aliasing.
    // If `out` is `a`, every row of `a` is overwritten while later rows still
    // need to read it: a silently wrong answer, which is why it must throw.
    nn::Tensor a = ramp(2, 2, 1.0f);
    const nn::Tensor b = ramp(2, 2, 10.0f);

    EXPECT_THROW(nn::matmul(a, b, a), std::invalid_argument);
}

TEST(MatmulInto, AliasingOutWithRhsThrows) {
    const nn::Tensor a = ramp(2, 2, 1.0f);
    nn::Tensor b = ramp(2, 2, 10.0f);

    EXPECT_THROW(nn::matmul(a, b, b), std::invalid_argument);
}

TEST(MatmulInto, SameOperandTwiceIsAllowed) {
    // a . a is perfectly well defined; the operands may alias each other.
    // Only `out` aliasing an operand is forbidden.
    const nn::Tensor a = ramp(3, 3, 1.0f);
    nn::Tensor out = garbage(3, 3);

    nn::matmul(a, a, out);

    EXPECT_EQ(out, matmul_reference(a, a));
}

// ============================================================================
// Edge cases and purity
// ============================================================================

TEST(MatmulInto, ZeroInnerDimensionZerosOut) {
    // k == 0: the sum is empty, so the product is the additive identity.
    // Same convention as operator*. Note `out` starts full of junk -- this
    // proves the function writes zeros rather than leaving it alone.
    const nn::Tensor a(3, 0);
    const nn::Tensor b(0, 4);
    nn::Tensor out = garbage(3, 4);

    nn::matmul(a, b, out);

    EXPECT_EQ(out, nn::Tensor(3, 4, 0.0f));
}

TEST(MatmulInto, DoesNotModifyOperands) {
    nn::Tensor a = ramp(2, 3, 0.0f);
    nn::Tensor b = ramp(3, 2, 100.0f);
    const nn::Tensor a_before = a, b_before = b;
    nn::Tensor out(2, 2);

    nn::matmul(a, b, out);

    EXPECT_EQ(a, a_before);
    EXPECT_EQ(b, b_before);
}

TEST(MatmulInto, OneByOneTimesOneByOne) {
    nn::Tensor a(1, 1, 6.0f), b(1, 1, 7.0f), out = garbage(1, 1);

    nn::matmul(a, b, out);

    EXPECT_FLOAT_EQ(out(0, 0), 42.0f);
}
