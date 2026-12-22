#include "nn/layer.hpp"

namespace nn {

Layer::Layer(std::size_t in_dim, std::size_t out_dim)
    : input_dimension(in_dim), output_dimension(out_dim),
      weights(in_dim * out_dim), bias(out_dim) {}

} // namespace nn
