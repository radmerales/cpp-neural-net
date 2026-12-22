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

private:
  std::size_t input_dimension;
  std::size_t output_dimension;

  std::vector<Scalar> weights;
  std::vector<Scalar> bias;
};

} // namespace nn
