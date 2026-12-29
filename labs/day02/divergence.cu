#include "../day01/cuda_check.cuh"

#include <cstdint>
#include <vector>

constexpr int threads = 256;
constexpr int lanes = 32;

__host__ __device__ constexpr std::uint32_t multiplier(bool pathA) {
    return pathA ? 1664525u : 22695477u;
}

__host__ __device__ constexpr std::uint32_t increment(bool pathA) {
    return pathA ? 1013904223u : 1u;
}

template <bool pathA>
__device__ __noinline__ std::uint32_t runPath(std::uint32_t value, int steps) {
    for (int step = 0; step < steps; ++step) {
        value = value * multiplier(pathA) + increment(pathA);
    }
    return value;
}

__global__ void choosePath(std::uint32_t* output, int steps, bool mixed) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const bool pathA = mixed ? (threadIdx.x % 2 == 0) : (threadIdx.x / lanes % 2 == 0);
    if (pathA) {
        output[index] = runPath<true>(index, steps);
    } else {
        output[index] = runPath<false>(index, steps);
    }
}

__global__ void chooseShort(std::uint32_t* output) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    output[index] = (threadIdx.x % 2 == 0) ? index + 7u : index - 3u;
}

bool benchmark(bool mixed, int blocks, int steps, int repeats, std::uint32_t* device,
               std::vector<std::uint32_t>& output, cudaEvent_t start, cudaEvent_t stop) {
    const auto bytes = output.size() * sizeof(output.front());
    CUDA_CHECK(cudaMemset(device, 0, bytes));
    choosePath<<<blocks, threads>>>(device, steps, mixed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(output.data(), device, bytes, cudaMemcpyDeviceToHost));
    for (unsigned index = 0; index < output.size(); ++index) {
        const bool pathA = mixed ? (index % 2 == 0) : (index / lanes % 2 == 0);
        std::uint32_t expected = index;
        for (int step = 0; step < steps; ++step) {
            expected = expected * multiplier(pathA) + increment(pathA);
        }
        if (output[index] != expected) {
            std::fprintf(stderr, "mismatch at index %u\n", index);
            return false;
        }
    }
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        choosePath<<<blocks, threads>>>(device, steps, mixed);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("%s PASS %.5f ms/launch\n", mixed ? "mixed-warp" : "uniform-warp", ms / repeats);
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [blocks [steps [repeats]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int blocks = argc > 1 ? parsePositive(argv[1], "blocks", 16384) : 1024;
    const int steps = argc > 2 ? parsePositive(argv[2], "steps", 1024) : 64;
    const int repeats = argc > 3 ? parsePositive(argv[3], "repeats", 10000) : 50;
    std::vector<std::uint32_t> output(blocks * threads);
    const auto bytes = output.size() * sizeof(output.front());
    std::uint32_t* device = nullptr;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Run the short form once so its code and result can both be inspected.
    chooseShort<<<blocks, threads>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(output.data(), device, bytes, cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < output.size(); ++i) {
        if (output[i] != (i % 2 == 0 ? i + 7u : i - 3u)) {
            std::fprintf(stderr, "short branch mismatch at index %u\n", i);
            return EXIT_FAILURE;
        }
    }
    std::puts("short-choice PASS");

    const bool uniform = benchmark(false, blocks, steps, repeats, device, output, start, stop);
    const bool mixed = benchmark(true, blocks, steps, repeats, device, output, start, stop);
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(device));
    return uniform && mixed ? EXIT_SUCCESS : EXIT_FAILURE;
}
