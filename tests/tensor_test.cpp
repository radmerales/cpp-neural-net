#include <gtest/gtest.h>

#include "nn/tensor.hpp"

#include <cstddef>

TEST(Tensor, DefaultCtorIsEmpty) {
    nn::Tensor t;
    EXPECT_EQ(t.rows(), std::size_t{0});
    EXPECT_EQ(t.cols(), std::size_t{0});
    EXPECT_EQ(t.size(), std::size_t{0});
}
