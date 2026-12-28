#include "cuda_check.cuh"

#include <vector>

constexpr int tileSize = 32;
constexpr int blockRows = 8;

__global__ void transposeNaive(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * tileSize + threadIdx.x;
    const int y = blockIdx.y * tileSize + threadIdx.y;
    for (int row = 0; row < tileSize; row += blockRows) {
        if (x < width && y + row < height) {
            output[x * height + y + row] = input[(y + row) * width + x];
        }
    }
}

template <int padding>
__global__ void transposeTiled(const float* input, float* output, int width, int height) {
    __shared__ float tile[tileSize][tileSize + padding];
    const int x = blockIdx.x * tileSize + threadIdx.x;
    const int y = blockIdx.y * tileSize + threadIdx.y;
    for (int row = 0; row < tileSize; row += blockRows) {
        if (x < width && y + row < height) {
            tile[threadIdx.y + row][threadIdx.x] = input[(y + row) * width + x];
        }
    }
    __syncthreads();
    const int outX = blockIdx.y * tileSize + threadIdx.x;
    const int outY = blockIdx.x * tileSize + threadIdx.y;
    for (int row = 0; row < tileSize; row += blockRows) {
        if (outX < height && outY + row < width) {
            output[(outY + row) * height + outX] = tile[threadIdx.x][threadIdx.y + row];
        }
    }
}

using TransposeKernel = void (*)(const float*, float*, int, int);

bool benchmark(const char* name, TransposeKernel kernel, dim3 grid, dim3 block,
               const float* input, float* output, int width, int height, int repeats,
               const std::vector<float>& expected, std::vector<float>& actual,
               cudaEvent_t start, cudaEvent_t stop) {
    const std::size_t bytes = expected.size() * sizeof(float);
    CUDA_CHECK(cudaMemset(output, 0xff, bytes));
    kernel<<<grid, block>>>(input, output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(actual.data(), output, bytes, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "%s mismatch at %zu: expected %g, got %g\n",
                         name, i, expected[i], actual[i]);
            return false;
        }
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        kernel<<<grid, block>>>(input, output, width, height);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    const double ms = static_cast<double>(totalMs) / repeats;
    std::printf("%-14s PASS  %10.5f ms", name, ms);
    if (ms > 0.0) {
        std::printf("  %9.2f GB/s effective", 2.0 * bytes / (ms * 1.0e6));
    }
    std::printf("\n");
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [width [height [repeats]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int width = argc > 1 ? parsePositive(argv[1], "width", 8192) : 4096;
    const int height = argc > 2 ? parsePositive(argv[2], "height", 8192) : 3072;
    const int repeats = argc > 3 ? parsePositive(argv[3], "repeats", 10000) : 50;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    const std::size_t bytes = count * sizeof(float);
    std::vector<float> input(count), expected(count), actual(count);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int index = y * width + x;
            // Spread nearby reference values across the exactly representable integer range.
            const float value = static_cast<float>((index * 2654435761u) >> 8);
            input[index] = value;
            expected[x * height + y] = value;
        }
    }

    float *dInput = nullptr, *dOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&dInput, bytes));
    CUDA_CHECK(cudaMalloc(&dOutput, bytes));
    CUDA_CHECK(cudaMemcpy(dInput, input.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const dim3 block(tileSize, blockRows);
    const dim3 grid((width - 1) / tileSize + 1, (height - 1) / tileSize + 1);
    std::printf("input=%d x %d (width x height), repeats=%d\n", width, height, repeats);
    const bool naiveOk = benchmark("naive", transposeNaive, grid, block, dInput, dOutput,
                                   width, height, repeats, expected, actual, start, stop);
    const bool tiledOk = benchmark("tiled", transposeTiled<0>, grid, block, dInput, dOutput,
                                   width, height, repeats, expected, actual, start, stop);
    const bool paddedOk = benchmark("tiled-padded", transposeTiled<1>, grid, block, dInput,
                                    dOutput, width, height, repeats, expected, actual, start, stop);

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(dOutput));
    CUDA_CHECK(cudaFree(dInput));
    return naiveOk && tiledOk && paddedOk ? EXIT_SUCCESS : EXIT_FAILURE;
}
