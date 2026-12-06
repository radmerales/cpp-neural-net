#include <gtest/gtest.h>

#include "nn/tensor.hpp"

#include <cstddef>

TEST(Tensor, DefaultCtorIsEmpty) {
    nn::Tensor t;
    EXPECT_EQ(t.rows(), std::size_t{0});
    EXPECT_EQ(t.cols(), std::size_t{0});
    EXPECT_EQ(t.size(), std::size_t{0});
}

TEST(Tensor, WriteReadRoundTrip) {
    nn::Tensor t(2,3);
    t(0, 0) = 1.0f;
    t(1, 2) = 7.5f;
    EXPECT_FLOAT_EQ(t(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(t(1, 2), 7.5f);
}

TEST(Tensor, OverwriteWithFill){
    nn::Tensor t(4,4,1.0f);
    t.fill(10.0f);

    for (int i=0; i<4; i++) {
        for ( int j=0; j<4; j++) {
            EXPECT_FLOAT_EQ(t(i,j), 10.0f);
        }
    }
}