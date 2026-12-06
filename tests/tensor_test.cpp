#include "nn/tensor.hpp"

#include <cstddef>
#include <iostream>

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ \
                      << "   " #cond << "\n"; \
        } \
    } while (false) \
    

static void test_default_ctor() {
    nn::Tensor t;
    CHECK(t.rows() == 0);
    CHECK(t.cols() == 0);
    CHECK(t.size() == 0);
}

int main(){
    test_default_ctor();

    return 0;
}