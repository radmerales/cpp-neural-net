#include "nn/tensor.hpp"
#include <cassert>
#include <stdexcept>

namespace nn {

Tensor::Tensor(std::size_t rows, std::size_t cols)
    : rows_(rows), cols_(cols), data_(std::vector<Scalar>(rows*cols, 0)){};

Tensor::Tensor(std::size_t rows, std::size_t cols, Scalar fill_value)
    : rows_(rows), cols_(cols), data_(rows*cols, fill_value){};

void Tensor::fill(Scalar v) noexcept{
    for (auto &i: data_) i = v;
}

// operations
Tensor& Tensor::operator+=(const Tensor& rhs){
    if (rows_ != rhs.rows() || cols_ != rhs.cols())
        throw std::invalid_argument("Tensor::operator+=: shape mismatch");

    for ( size_t i=0 ; i < this->size(); ++i){
        data_[i] += rhs.data_[i]; 
    }
    return *this;
}

Tensor& Tensor::operator*=(Scalar s){
    for ( size_t i=0; i < this->size(); ++i){
        data_[i] *= s;
    }
    return *this;
}

Tensor operator+(Tensor lhs, const Tensor& rhs) { lhs += rhs; return lhs; }
Tensor operator*(Tensor lhs, Scalar s)          { lhs *= s;   return lhs; }
Tensor operator*(Scalar s, Tensor t)            { t *= s;     return t; }

} //namespace nn