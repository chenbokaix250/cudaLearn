#include "../day01/cuda_check.cuh"

#include <string_view>
#include <vector>

__global__ void gatherWords(const unsigned* input, unsigned* output, int n,
                            int offset, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = input[offset + i * stride];
    }
}

int main(int argc, char** argv) {
    if (argc > 5) {
        std::fprintf(stderr, "usage: %s [offset [stride [elements [repeats]]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    // The existing parser requires positive integers. Handle the literal zero separately.
    const int offset = argc > 1 && std::string_view(argv[1]) != "0"
        ? parsePositive(argv[1], "offset", 4096) : 0;
    const int stride = argc > 2 ? parsePositive(argv[2], "stride", 32) : 1;
    const int n = argc > 3 ? parsePositive(argv[3], "elements", 1 << 22) : (1 << 20) + 3;
    const int repeats = argc > 4 ? parsePositive(argv[4], "repeats", 10000) : 50;
    const int inputCount = offset + (n - 1) * stride + 1;
    std::vector<unsigned> source(inputCount);
    for (int i = 0; i < inputCount; ++i) {
        source[i] = static_cast<unsigned>(i);
    }
    std::vector<unsigned> result(n);
    const auto inputBytes = source.size() * sizeof(unsigned);
    const auto outputBytes = result.size() * sizeof(unsigned);
    unsigned *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, inputBytes));
    CUDA_CHECK(cudaMalloc(&output, outputBytes));
    CUDA_CHECK(cudaMemcpy(input, source.data(), inputBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0xff, outputBytes));
    constexpr int threads = 256;
    const int blocks = (n - 1) / threads + 1;

    gatherWords<<<blocks, threads>>>(input, output, n, offset, stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(result.data(), output, outputBytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (result[i] != static_cast<unsigned>(offset + i * stride)) {
            std::fprintf(stderr, "mismatch at output %d\n", i);
            return EXIT_FAILURE;
        }
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        gatherWords<<<blocks, threads>>>(input, output, n, offset, stride);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const double averageMs = static_cast<double>(ms) / repeats;
    std::printf("offset=%d stride=%d n=%d input_span=%zu B %.5f ms/launch",
                offset, stride, n, inputBytes, averageMs);
    if (averageMs > 0.0) {
        std::printf(" %.2f GB/s effective", 2.0 * outputBytes / (averageMs * 1.0e6));
    }
    std::puts(" PASS");

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(input));
    return EXIT_SUCCESS;
}
