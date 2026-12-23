#pragma once

#include "nn/tensor.hpp"

#include <cstddef>
#include <vector>

namespace nn {

// A dense (linear) layer: y = x * W + b
// Forward pass first; backward pass comes later.
class Layer {
public:
  Layer(std::size_t in_dim, std::size_t out_dim);

  Tensor Forward(Tensor &input);
  void set_weights(Tensor &new_weights);
  void set_bias(Tensor &new_bias);

private:
  std::size_t input_dimension;
  std::size_t output_dimension;

  Tensor weights;
  Tensor bias;
};

} // namespace nn
