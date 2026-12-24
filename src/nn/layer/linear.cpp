#include "nn/layer/linear.hpp"
#include "nn/tensor.hpp"
#include <stdexcept>

namespace nn {
namespace layer {

Linear::Linear(const Tensor &weights, const Tensor &bias)
    : weights_(weights), bias_(bias) {
  if (bias.rows() != 1)
    throw std::invalid_argument("bias must be a row tensor");
  if (weights.cols() != bias.cols())
    throw std::invalid_argument(
        "matmul expected output has different dimension with bias");
  if (weights.rows() < 1 || weights.cols() < 1 || bias.cols() < 1)
    throw std::invalid_argument("tensor size cannot be zero");
}

Tensor Linear::Forward(const Tensor &input) const {
  // Forward layer will have a scalar of input of size input_dimension
  // and output of output_dimension
  return input * weights_ + bias_;
}

void Linear::set_weights(const Tensor &new_weights) {
  if (weights_.rows() != new_weights.rows() ||
      weights_.cols() != new_weights.cols())
    throw std::invalid_argument(
        "new_weights has a size mismatch with weights.");
  weights_ = new_weights;
}

void Linear::set_bias(const Tensor &new_bias) {
  if (bias_.rows() != new_bias.rows() || bias_.cols() != new_bias.cols())
    throw std::invalid_argument("new_bias has a size mismatch with bias.");

  bias_ = new_bias;
}
} // namespace layer
} // namespace nn
