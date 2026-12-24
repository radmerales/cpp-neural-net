#pragma once

#include "nn/tensor.hpp"

#include <cstddef>

namespace nn {
namespace layer {
// We define Layer to be the base class of all Layers.
// It will contain the high level functions that the derived
// classes will override.
class Layer {
protected:
  Layer() = default;

public:
  virtual Tensor Forward(const Tensor &input) const = 0;
  virtual ~Layer() = default;
};
} // namespace layer
} // namespace nn
