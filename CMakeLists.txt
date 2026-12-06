cmake_minimum_required(VERSION 3.20)

project(cpp_neural_net LANGUAGES CXX)

# --- Language settings -------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Interface targets: settings that get *shared*, not duplicated -----------
# INTERFACE library = a bag of usage requirements. Nothing is compiled.
add_library(nn_warnings INTERFACE)
target_compile_options(nn_warnings INTERFACE
    -Wall -Wextra -Wpedantic
    -Wconversion        # catches double->float, size_t->int narrowing
    -Wshadow            # catches a local hiding an outer name
)

option(NN_SANITIZE "Build with AddressSanitizer + UBSan" OFF)
add_library(nn_sanitize INTERFACE)
if(NN_SANITIZE)
    target_compile_options(nn_sanitize INTERFACE
        -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(nn_sanitize INTERFACE
        -fsanitize=address,undefined)
endif()

# --- Core library: all the logic, no main() ---------------------------------
add_library(nn_lib
    src/nn/tensor.cpp
)
target_include_directories(nn_lib PUBLIC include)
target_link_libraries(nn_lib PRIVATE nn_warnings nn_sanitize)

# --- Executables: thin, one per use case ------------------------------------
add_executable(nn apps/main.cpp)
target_link_libraries(nn PRIVATE nn_lib nn_sanitize)

# --- Tests ------------------------------------------------------------------
include(CTest)
include(FetchContent)

# `SYSTEM` marks the dependency's include dirs as system headers, so the
# -Wconversion/-Wshadow flags from nn_warnings don't fire inside gtest's own
# headers. Fetched once into build/_deps/, then cached.
FetchContent_Declare(
    googletest
    SYSTEM
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.17.0
    GIT_SHALLOW    TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)   # keeps MSVC happy
FetchContent_MakeAvailable(googletest)

add_executable(nn_tests
    tests/tensor_test.cpp
)
target_link_libraries(nn_tests PRIVATE
    nn_lib
    nn_warnings
    nn_sanitize
    GTest::gtest_main
)

# gtest_main supplies main(); gtest_discover_tests() registers each TEST() as
# its own ctest entry, so `ctest -N` lists them and you can run one by name.
# GTEST_BRIEF=1 keeps the per-binary output to failures + a summary line.
include(GoogleTest)
gtest_discover_tests(nn_tests
    PROPERTIES ENVIRONMENT "GTEST_BRIEF=1"
)

# Convenience target: build what changed, then run the tests.
#   cmake --build --preset check
add_custom_target(check
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS nn_tests
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    USES_TERMINAL
)
