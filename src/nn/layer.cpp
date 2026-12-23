#include "nn/layer.hpp"
#include "nn/tensor.hpp"
#include <stdexcept>

namespace nn {
Layer::Layer(std::size_t in_dim, std::size_t out_dim)
    : weights(Tensor(in_dim, out_dim, 0.0f)), bias(Tensor(1, out_dim, 0.0f)) {}

Tensor Layer::Forward(Tensor &input) {
  // Forward layer will have a scalar of input of size input_dimension
  // and output of output_dimension
  return input * weights + bias;
}

void Layer::set_weights(Tensor &new_weights) {
  if (weights.rows() != new_weights.rows() ||
      weights.cols() != new_weights.cols())
    throw std::invalid_argument(
        "new_weights has a size mismatch with weights.");
  weights = new_weights;
}

void Layer::set_bias(Tensor &new_bias) {
  if (bias.rows() != new_bias.rows() || bias.cols() != new_bias.cols())
    throw std::invalid_argument("new_bias has a size mismatch with bias.");

  bias = new_bias;
}

} // namespace nn
