# Layer

A neural network layer is a function that takes in a Tensor and outputs a new Tensor.

```mermaid
flowchart LR  

  a[Layer]
  b[Linear Layer]
  c[Activation Layer]

  a --> b
  a --> c

```

Create a base class for the layer classes. Variants should inherit from it. We can just mark functions as overrides.

- **Linear Layer** - uses a matrix multiplication with a bias
- **Activation Layer** - uses a non-linear function to change the input Tensor
