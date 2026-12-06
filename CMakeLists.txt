cmake_minimum_required(VERSION 3.20)

project(cpp_neural_net LANGUAGES CXX)

# --- Language settings -------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)   # fail loudly instead of silently downgrading
set(CMAKE_CXX_EXTENSIONS OFF)         # -std=c++20, not -std=gnu++20

# --- Executable --------------------------------------------------------------
add_executable(nn
    apps/main.cpp
)

# Only this target sees include/ (yet). PRIVATE = not propagated to anything else.
target_include_directories(nn PRIVATE include)

# Warnings on for us, not for third-party targets.
target_compile_options(nn PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# --- Optional: sanitizers ----------------------------------------------------
option(NN_SANITIZE "Build with AddressSanitizer + UBSan" OFF)
if(NN_SANITIZE)
    target_compile_options(nn PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(nn PRIVATE -fsanitize=address,undefined)
endif()
