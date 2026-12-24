#pragma once

#include "nn/layer/layer.hpp"
#include "nn/tensor.hpp"

namespace nn {
namespace layer {
class Linear : public Layer {

public:
  // constructors
  Linear() = delete;
  Linear(const Tensor &weights, const Tensor &bias);

  // functions
  Tensor Forward(const Tensor &input) const override;
  void set_weights(const Tensor &new_weights);
  void set_bias(const Tensor &new_bias);

private:
  Tensor weights_;
  Tensor bias_;
};
} // namespace layer
} // namespace nn
