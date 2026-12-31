#include "../day01/cuda_check.cuh"

#include <algorithm>
#include <vector>

constexpr int threads = 256;

template <bool cacheL1>
__device__ __forceinline__ unsigned readWord(const unsigned* pointer) {
    const auto address = static_cast<unsigned long long>(__cvta_generic_to_global(pointer));
    unsigned value;
    // Force one actual load per pass with the selected cache operator.
    if constexpr (cacheL1) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    } else {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    }
    return value;
}

template <bool cacheL1>
__global__ void scan(const unsigned* input, unsigned* sums, int n, int passes) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    unsigned sum = 0;
    for (int pass = 0; pass < passes; ++pass) {
        for (int i = tid; i < n; i += step) {
            sum += readWord<cacheL1>(input + i);
        }
    }
    sums[tid] = sum;
}

template <bool cacheL1>
bool measure(const unsigned* input, unsigned* output, int n, int passes, int blocks,
             int repeats, const std::vector<unsigned>& expected, cudaEvent_t start,
             cudaEvent_t stop) {
    std::vector<unsigned> actual(expected.size());
    const std::size_t bytes = actual.size() * sizeof(unsigned);
    CUDA_CHECK(cudaMemset(output, 0xff, bytes));
    scan<cacheL1><<<blocks, threads>>>(input, output, n, passes);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(actual.data(), output, bytes, cudaMemcpyDeviceToHost));
    if (actual != expected) {
        std::fprintf(stderr, "checksum mismatch for %s\n", cacheL1 ? ".ca" : ".cg");
        return false;
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        scan<cacheL1><<<blocks, threads>>>(input, output, n, passes);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const double averageMs = static_cast<double>(ms) / repeats;
    std::printf("%s %.5f ms/launch", cacheL1 ? ".ca" : ".cg", averageMs);
    if (averageMs > 0.0) {
        const double readBytes = static_cast<double>(n) * sizeof(unsigned) * passes;
        std::printf(" %.2f GB/s logical reads", readBytes / (averageMs * 1.0e6));
    }
    std::puts(" PASS");
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [working_set_kib [passes [repeats]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int kib = argc > 1 ? parsePositive(argv[1], "working_set_kib", 1 << 19) : 1024;
    const int passes = argc > 2 ? parsePositive(argv[2], "passes", 64) : 8;
    const int repeats = argc > 3 ? parsePositive(argv[3], "repeats", 10000) : 20;
    const int n = kib * (1024 / sizeof(unsigned));
    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    const int blocks = std::min((n - 1) / threads + 1, properties.multiProcessorCount * 4);
    const int launched = blocks * threads;
    std::printf("%s L2=%d B working_set=%d KiB passes=%d blocks=%d\n",
                properties.name, properties.l2CacheSize, kib, passes, blocks);

    std::vector<unsigned> data(n);
    std::vector<unsigned> expected(launched);
    for (int i = 0; i < n; ++i) {
        const unsigned value = (static_cast<unsigned>(i) ^ 0x9e3779b9u) * 2654435761u;
        data[i] = value;
        expected[i % launched] += value * static_cast<unsigned>(passes);
    }
    unsigned *input = nullptr, *output = nullptr;
    const std::size_t bytes = data.size() * sizeof(unsigned);
    CUDA_CHECK(cudaMalloc(&input, bytes));
    CUDA_CHECK(cudaMalloc(&output, expected.size() * sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpy(input, data.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const bool ca = measure<true>(input, output, n, passes, blocks, repeats, expected, start, stop);
    const bool cg = measure<false>(input, output, n, passes, blocks, repeats, expected, start, stop);
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(input));
    return ca && cg ? EXIT_SUCCESS : EXIT_FAILURE;
}
