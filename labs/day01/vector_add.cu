#include "cuda_check.cuh"

#include <vector>

__global__ void addOnePerThread(const float* a, const float* b, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

__global__ void addGridStride(const float* a, const float* b, float* c, int n) {
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = start; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

bool verify(const char* name, const std::vector<float>& a,
            const std::vector<float>& b, const std::vector<float>& c) {
    for (std::size_t i = 0; i < c.size(); ++i) {
        const float expected = a[i] + b[i];
        if (c[i] != expected) {
            std::fprintf(stderr, "%s mismatch at %zu: expected %g, got %g\n",
                         name, i, expected, c[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [elements [threads [stride_blocks]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int n = argc > 1 ? parsePositive(argv[1], "elements", 1 << 24) : 1003;
    const int threads = argc > 2 ? parsePositive(argv[2], "threads", 1024) : 128;
    const int fullGrid = (n - 1) / threads + 1;
    const int strideGrid = argc > 3 ? parsePositive(argv[3], "stride_blocks", fullGrid) : 1;

    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i % 127);
        b[i] = static_cast<float>(i % 61);
    }
    const std::size_t bytes = a.size() * sizeof(float);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b.data(), bytes, cudaMemcpyHostToDevice));

    // The expected results are nonnegative, so byte pattern 0xff marks unwritten floats.
    CUDA_CHECK(cudaMemset(dC, 0xff, bytes));
    addOnePerThread<<<fullGrid, threads>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c.data(), dC, bytes, cudaMemcpyDeviceToHost));
    const bool onePerThreadOk = verify("one-per-thread", a, b, c);

    CUDA_CHECK(cudaMemset(dC, 0xff, bytes));
    addGridStride<<<strideGrid, threads>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c.data(), dC, bytes, cudaMemcpyDeviceToHost));
    const bool gridStrideOk = verify("grid-stride", a, b, c);

    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dA));
    if (!(onePerThreadOk && gridStrideOk)) {
        return EXIT_FAILURE;
    }
    std::printf("PASS n=%d threads=%d one_per_thread_blocks=%d grid_stride_blocks=%d\n",
                n, threads, fullGrid, strideGrid);
    return EXIT_SUCCESS;
}
