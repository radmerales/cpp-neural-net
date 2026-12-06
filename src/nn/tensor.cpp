#include "nn/tensor.hpp"

namespace nn {

Tensor::Tensor(std::size_t rows, std::size_t cols)
    : rows_(rows), cols_(cols), data_(std::vector<Scalar>(rows*cols, 0)){};

Tensor::Tensor(std::size_t rows, std::size_t cols, Scalar fill_value)
    : rows_(rows), cols_(cols), data_(rows*cols, fill_value){};

void Tensor::fill(Scalar v) noexcept{
    for (auto &i: data_) i = v;
}

} //namespace nn