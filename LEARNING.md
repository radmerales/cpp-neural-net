# Learning Checklist

Progress tracker for the project. Check items off as they land in `main`.
Two tracks: **C++** (goals 1, 2) and **ML Implementation** (goals 3, 4).

---

## Track A — C++

### A1. Structuring a C++ application (Goal 1)
- [ ] Directory layout: `include/`, `src/`, `apps/`, `tests/`, `benchmarks/`
- [ ] Thin `main()` — argument parsing + wiring only
- [ ] Core logic isolated in a library target (no I/O in core)
- [ ] Clear dependency direction (core does not depend on app/IO)
- [ ] CMake: one library target + thin executable targets
- [ ] Namespaces mirroring directory structure
- [ ] Header/implementation split, and why it exists

### A2. Core language + advanced C++ (Goal 2)
- [ ] Value categories, references, `const` correctness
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
- [ ] Correct-but-slow baseline, measured
- [ ] Contiguous memory layout for tensors
- [ ] Loop ordering / cache-friendly traversal
- [ ] Avoiding allocations in hot loops
- [ ] SIMD / vectorization
- [ ] Multithreaded matmul or batch processing
- [ ] Benchmark harness (report timings, compare layouts)
- [ ] Profiling before/after each change

### B2. Implementing ML at a low level (Goal 4)
- [ ] Tensor type (shape, strides, storage)
- [ ] Dense/linear layer
- [ ] Activation functions
- [ ] Loss function
- [ ] Backpropagation / autodiff
- [ ] Optimizer (SGD, then Adam)
- [ ] Dataset loading
- [ ] Training loop + evaluation
- [ ] Model save/load

---

## Milestones
- [ ] M1: Single-file toy network trains XOR
- [ ] M2: Split into `nn` library + `apps/train.cpp`
- [ ] M3: MNIST ingests and trains
- [ ] M4: Baseline performance measured and documented
- [ ] M5: At least one optimization proven with benchmarks
