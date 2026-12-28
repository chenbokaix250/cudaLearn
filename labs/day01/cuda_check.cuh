#pragma once

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>

inline void checkCuda(cudaError_t status, const char* expression, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, expression, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(expression) checkCuda((expression), #expression, __LINE__)

inline int parsePositive(const char* text, const char* name, int maximum) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 1 || value > maximum) {
        std::fprintf(stderr, "%s must be an integer in [1, %d]\n", name, maximum);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(value);
}
