#pragma once

#include "layer.hpp"

namespace nn {
namespace layer {

class ReLU : public Layer {
public:
  ReLU() = default;
  Tensor Forward(const Tensor &in) const override {
    return in.map([](Scalar x) { return x > 0 ? x : Scalar{0}; });
  }
};

} // namespace layer
} // namespace nn
