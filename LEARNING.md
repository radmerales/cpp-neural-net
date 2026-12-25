# Learning Checklist

Progress tracker for the project. Check items off as they land in `main`.
Two tracks: **C++** (goals 1, 2) and **ML Implementation** (goals 3, 4).

---

## Track A — C++

### A1. Structuring a C++ application (Goal 1)
- [x] Directory layout: `include/`, `src/`, `apps/`, `tests/`
- [x] Thin `main()` — argument parsing + wiring only
- [x] Core logic isolated in a library target (no I/O in core)
- [x] Clear dependency direction (core does not depend on app/IO)
- [x] CMake: one library target + thin executable targets
- [x] Namespaces mirroring directory structure (`nn::` in `include/nn/`)
- [x] Header/implementation split, and why it exists
- [x] Interface targets for shared settings (`nn_warnings`, `nn_sanitize`)
- [x] `PRIVATE` / `PUBLIC` / `INTERFACE` chosen on purpose, not by copy-paste
- [x] Dependency fetched and marked `SYSTEM` (gtest headers stay quiet)
- [x] Single-command loop: `cmake --build --preset check`
- [x] `benchmarks/` target, separate from tests (`NN_BENCHMARKS` option, `--preset bench`)
- [ ] Third-party math library added as a real dependency (Eigen/blas)

### A2. Core language + advanced C++ (Goal 2)
- [x] `const` correctness: const/non-const accessor pair, `const&` params
- [x] `noexcept` on accessors that cannot fail
- [x] Rule of 0 — `std::vector` owns storage, no hand-written copy/move/dtor
- [x] Value semantics for operators (`operator+` takes by value, mutates, returns)
- [x] Exceptions for contract violations (`std::invalid_argument` on shape mismatch)
- [x] Defaulted comparison (`operator== = default`)
- [ ] Value categories, references, `const` correctness (deep pass)
- [ ] RAII and deterministic destruction
- [ ] Rule of 0/3/5 — move semantics
- [ ] Smart pointers: `unique_ptr` vs `shared_ptr` vs raw non-owning
- [ ] Templates and generic numeric code
- [ ] Exceptions vs error codes (`std::expected` in C++23)
- [ ] Multithreading: `std::thread`, `std::mutex`, `std::atomic`
- [ ] Data races, false sharing, thread pools
- [ ] Tooling: sanitizers (ASan/TSan/UBSan), clang-format, clang-tidy, static analysis

---

## Track B — ML Implementation

### B1. Optimization techniques (Goal 3)
- [x] Correct-but-slow baseline (naive `i-j-k` matmul exists)
- [x] Correct-but-slow baseline, **measured** (`i-k-j`, Release: ~13 GFLOPS at n=128–256, 10.8 at n=512)
- [x] Contiguous memory layout for tensors (row-major `std::vector<Scalar>`)
- [x] Loop ordering / cache-friendly traversal (`i-k-j`)
- [~] Avoiding allocations in hot loops
  - [x] Contract tests for `nn::matmul(a, b, out)` (`tests/matmul_into_test.cpp`)
  - [x] `nn::matmul` declaration + definition (no allocation, overwrites `out`)
  - [x] `operator*` reimplemented on top of `nn::matmul` (one kernel, two entry points)
  - [ ] Benchmark: 4-lambda decomposition (harness / alloc / alloc+matmul / matmul alone)
- [ ] SIMD / vectorization
- [ ] Multithreaded matmul or batch processing
- [~] Benchmark harness (reports timings; no layout comparison yet, allocates per rep)
- [ ] Profiling before/after each change

### B2. Implementing ML at a low level (Goal 4)
- [x] Tensor type: 2D shape, contiguous row-major storage
- [x] Element-wise arithmetic (`+=`, `*=`, `+`, `*` both orders)
- [x] Matrix multiply (the actual hot path) — correct, `i-k-j`, ~13 GFLOPS at n=128–256
- [ ] Generalize tensor to N-d shapes / strides
- [x] Dense/linear layer (forward pass)
- [x] Activation functions (ReLU, Sigmoid forward pass)
- [ ] Loss function
- [ ] Backpropagation / autodiff
  - [ ] Stage 0: scalar chain rule by hand
  - [ ] Tensor transpose helper (or direct loops) for weight gradients
  - [ ] `Layer`: non-const `Forward` + pure virtual `Backward`
  - [ ] Cache forward state in Linear / ReLU / Sigmoid
  - [ ] `Linear::Backward`: `dX`, `dW`, `dB` + gradient accessors
  - [ ] `Sigmoid::Backward`: `g * y * (1 - y)`
  - [ ] `ReLU::Backward`: `g * (x > 0)`
  - [ ] MSE loss forward + gradient
  - [ ] Finite-difference gradient check for each layer
  - [ ] Finite-difference gradient check for a full network
  - [ ] Sequential network container + reverse pass loop
  - [ ] SGD update step
- [ ] Optimizer (SGD, then Adam)
- [ ] Dataset loading
- [ ] Training loop + evaluation
- [ ] Model save/load

---

## Milestones
- [ ] M1: Single-file toy network trains XOR
- [~] M2: Split into `nn` library + `apps/train.cpp` (library split done, `train` app pending)
- [ ] M3: MNIST ingests and trains
- [ ] M4: Baseline performance measured and documented
- [ ] M5: At least one optimization proven with benchmarks
