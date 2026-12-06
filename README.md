# cpp-neural-net

A neural network library written from scratch in modern C++ — no ML frameworks, no
BLAS, no autodiff library. Tensors, layers, backpropagation, and optimizers are all
implemented by hand so the low-level behaviour is visible and measurable.

This is a learning project. The goals and progress live in [LEARNING.md](LEARNING.md).

---

## Status

Early. The build, test harness, and CI-shaped tooling are in place; the tensor is
partially implemented.

| Component | State |
|---|---|
| Build system (CMake + Ninja + presets) | ✅ |
| Test harness (GoogleTest, per-test ctest entries) | ✅ |
| `nn::Tensor` — construction, shape, `fill` | ✅ |
| `nn::Tensor` — `operator()`, `data()` | ⚠️ declared, not yet defined |
| Matmul / dense layer | ⬜ |
| Backpropagation | ⬜ |
| Optimizer (SGD / Adam) | ⬜ |
| MNIST loading | ⬜ |
| Benchmarks | ⬜ |

---

## Requirements

| Tool | Minimum | Notes |
|---|---|---|
| CMake | 3.20 | presets need 3.21+; `FetchContent(SYSTEM)` needs 3.25 |
| C++20 compiler | GCC 11 / Clang 14 | |
| Ninja | any | the presets select it explicitly |
| Git | any | used to fetch GoogleTest on first configure |
| Network | — | first configure only, to clone GoogleTest |

Verified on Ubuntu 22.04 with CMake 4.4.3 and GCC 11.4.0.

> **GCC 11 caveat.** GCC 11's C++20 support is incomplete: `<format>` and
> `std::expected` are **not** available. Use GCC 13+ or Clang 17+ if those are wanted.
> Clang 14 is present on this machine as an alternative.

---

## Quick start

```bash
git clone https://github.com/radmerales/cpp-neural-net.git
cd cpp-neural-net

cmake --preset dev            # configure  (downloads GoogleTest, ~3s first time)
cmake --build --preset check  # build what changed, then run the tests
```

That's the whole loop. Re-run `cmake --preset dev` only after editing
`CMakeLists.txt` or `CMakePresets.json`.

### Commands

| Command | Effect |
|---|---|
| `cmake --preset dev` | Configure `build/`: Debug, ASan+UBSan, Ninja, `compile_commands.json` |
| `cmake --build --preset dev` | Build only |
| `cmake --build --preset check` | Build what changed, then run all tests ← **the loop** |
| `cmake --preset release` | Configure `build-rel/`: `-O3 -DNDEBUG`, no sanitizers |
| `cmake --build --preset release` | Build optimized (for benchmarks) |
| `./build/nn` | Run the app |
| `./build/nn_tests` | Run tests directly (shows full output, unlike `ctest`) |

> `--preset check` builds **only** `nn_tests`, so `./build/nn` does not exist until
> you run `cmake --build --preset dev` once.

Without presets, the equivalent is:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DNN_SANITIZE=ON
cmake --build build --target check
```

### Running a single test

`gtest_discover_tests` registers each `TEST()` as its own ctest entry:

```bash
ctest --test-dir build -N                     # list all test names
ctest --test-dir build -R RowMajor --output-on-failure
./build/nn_tests --gtest_filter='Tensor.*'    # via gtest directly
```

---

## Project layout

```
.
├── CMakeLists.txt         # targets: nn_lib, nn, nn_tests, check
├── CMakePresets.json      # dev / release configurations
├── include/nn/            # PUBLIC headers — the only thing consumers may include
│   └── tensor.hpp
├── src/nn/                # implementations; every .cpp lives here
│   └── tensor.cpp
├── apps/                  # thin executables: argument parsing + wiring only
│   └── main.cpp
├── tests/
│   └── tensor_test.cpp
├── .vscode/               # editor config driven by build/compile_commands.json
├── .clangd                # same compilation database, for clangd
├── LEARNING.md            # goals and progress checklists
└── README.md
```

Three rules the layout encodes:

1. **`include/` holds declarations, `src/` holds every implementation.** A `.cpp`
   under `include/` would leak into the public interface and get shipped.
2. **Headers keep an `nn/` prefix** (`#include "nn/tensor.hpp"`), so a header named
   `tensor.hpp` cannot collide with another library's.
3. **Core logic lives in `nn_lib`, not in `main()`.** `nn_lib` has no `main`, does no
   I/O, and never prints — so it is testable and benchmarkable in isolation.

### Build targets

| Target | Kind | Purpose |
|---|---|---|
| `nn_lib` | static library | all logic; `PUBLIC` include dir, so consumers get `-Iinclude` |
| `nn` | executable | thin app, links `nn_lib` |
| `nn_tests` | executable | GoogleTest suite, links `nn_lib` + `GTest::gtest_main` |
| `nn_warnings` | INTERFACE | shared `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` |
| `nn_sanitize` | INTERFACE | ASan + UBSan, enabled by `NN_SANITIZE=ON` |
| `check` | custom | builds `nn_tests`, then runs ctest |

---

## Dependencies

**GoogleTest v1.17.0**, fetched at configure time with `FetchContent` and pinned by
tag. It lives in `build/_deps/` — not in the repo, not installed system-wide.

```cmake
FetchContent_Declare(
    googletest
    SYSTEM
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.17.0
    GIT_SHALLOW    TRUE
)
```

`SYSTEM` marks Google's headers as system headers, so `-Wconversion` does not fire
inside them. To upgrade, change `GIT_TAG` and re-run `cmake --preset dev`.

Nothing else is a dependency yet. When a math library is needed (Eigen, or a BLAS),
it gets added here the same way, with a pinned tag.

---

## Editor setup

IntelliSense/clangd read `build/compile_commands.json`, which CMake generates on
every configure. This means editor flags always match the real build — no
hand-maintained include paths.

- **VS Code**: `.vscode/` is committed and points at the compilation database.
  Install `ms-vscode.cpptools` and `ms-vscode.cmake-tools`, then reload the window.
- **clangd**: `.clangd` points at the same database.

> `compile_commands.json` is generated. After `rm -rf build`, run
> `cmake --preset dev` again or the editor will lose its include paths.

---

## Design notes

- **2D tensors only.** A dense network plus batching is all 2D. Higher rank gets added
  when convolutions arrive, not before.
- **`float`, aliased as `nn::Scalar`.** Twice the SIMD lanes and half the memory
  traffic of `double`; the alias makes a future switch a one-line change.
- **One flat `std::vector<Scalar>`, row-major.** Contiguous storage is what makes every
  later optimization possible: `index = i * cols_ + j`.
- **Rule of 0.** No hand-written destructor, copy, or move. `std::vector` already does
  it correctly; a custom aligned allocator replaces it later, deliberately and with
  measurements.
- **Hot accessors are inline in the header**, constructors and bulk operations are in
  the `.cpp`. `operator()` and `data()` should never cross a function-call boundary.
- **Sanitizers on by default in the dev preset.** ASan/UBSan report the line of an
  out-of-bounds write instead of letting it corrupt memory silently.

---

## Roadmap

Taken from [LEARNING.md](LEARNING.md):

- **M1** — single-file network trains XOR
- **M2** — split into `nn_lib` + `apps/train.cpp`
- **M3** — MNIST ingests and trains
- **M4** — baseline performance measured and documented
- **M5** — at least one optimization proven by benchmark

---

## License

Not yet specified. If this should be reusable, add a `LICENSE` file — MIT is the
conventional choice for a project like this.
