#pragma once

#include "nn/layer/layer.hpp"

#include <cmath>

namespace nn {
namespace layer {

class Sigmoid : public Layer {
public:
  Sigmoid() = default;
  Tensor Forward(const Tensor &input) const override {
    return input.map([](Scalar x) { return 1 / (1 + std::exp(-x)); });
  }
};
} // namespace layer
} // namespace nn
