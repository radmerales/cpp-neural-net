#include "nn/tensor.hpp"
#include <cassert>
#include <stdexcept>

namespace nn {

Tensor::Tensor(std::size_t rows, std::size_t cols)
    : rows_(rows), cols_(cols), data_(rows * cols, 0) {};

Tensor::Tensor(std::size_t rows, std::size_t cols, Scalar fill_value)
    : rows_(rows), cols_(cols), data_(rows * cols, fill_value) {};

void Tensor::fill(Scalar v) noexcept {
  for (auto &i : data_)
    i = v;
}

// operations
Tensor &Tensor::operator+=(const Tensor &rhs) {
  if (rows_ != rhs.rows() || cols_ != rhs.cols())
    throw std::invalid_argument("Tensor::operator+=: shape mismatch");

  for (size_t i = 0; i < this->size(); ++i) {
    data_[i] += rhs.data_[i];
  }
  return *this;
}

Tensor &Tensor::operator*=(Scalar s) {
  for (size_t i = 0; i < this->size(); ++i) {
    data_[i] *= s;
  }
  return *this;
}

Tensor operator*(const Tensor &lhs, const Tensor &rhs) {
  if (lhs.cols() != rhs.rows()) {
    if (rhs.cols() == lhs.rows())
      std::invalid_argument("L_cols x R_rows mismatch. but R_cols and L_rows "
                            "match, maybe the tensors are in the wrong order.");
    throw std::invalid_argument("L_cols x R_rows mismatch.");
  }

  Tensor result(lhs.rows(), rhs.cols(), 0);

  for (size_t r = 0; r < lhs.rows(); r++) {
    for (size_t k = 0; k < lhs.cols(); k++) {
      for (size_t c = 0; c < rhs.cols(); c++) {
        result.data()[r * rhs.cols() + c] +=
            lhs.data()[r * lhs.cols() + k] * rhs.data()[k * rhs.cols() + c];
      }
    }
  }

  return result;
}

void matmul(const Tensor &a, const Tensor &b, Tensor &out) {
  out.fill(0.0f);
  if (a.cols() != b.rows()) {
    if (b.cols() == a.rows())
      std::invalid_argument("L_cols x R_rows mismatch. but R_cols and L_rows "
                            "match, maybe the tensors are in the wrong order.");
    throw std::invalid_argument("L_cols x R_rows mismatch.");
  }

  if (a.rows() != out.rows() || b.cols() != out.cols()) {
    throw std::invalid_argument("Out has wrong dimensions");
  }

  if (&a == &out || &b == &out) {
    throw std::invalid_argument("Inputs cannot be the out");
  }

  for (size_t r = 0; r < a.rows(); r++) {
    for (size_t k = 0; k < a.cols(); k++) {
      for (size_t c = 0; c < b.cols(); c++) {
        out.data()[r * b.cols() + c] +=
            a.data()[r * a.cols() + k] * b.data()[k * b.cols() + c];
      }
    }
  }
}

Tensor operator+(Tensor lhs, const Tensor &rhs) {
  lhs += rhs;
  return lhs;
}
Tensor operator*(Tensor lhs, Scalar s) {
  lhs *= s;
  return lhs;
}
Tensor operator*(Scalar s, Tensor t) {
  t *= s;
  return t;
}

} // namespace nn
