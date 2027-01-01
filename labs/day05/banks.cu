#include "../day01/cuda_check.cuh"

#include <cstring>
#include <vector>

constexpr int threads = 256;
constexpr int tileWords = 32 * 33;

__global__ void readBanks(unsigned* output, int stride, int rounds) {
    __shared__ volatile unsigned tile[tileWords];
    for (int word = threadIdx.x; word < tileWords; word += blockDim.x) {
        tile[word] = static_cast<unsigned>(word + blockIdx.x);
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    unsigned sum = 0;
    for (int round = 0; round < rounds; ++round) {
        sum += tile[lane * stride + (round % 32)];
    }
    output[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

int main(int argc, char** argv) {
    if (argc > 5) {
        std::fprintf(stderr, "usage: %s [stride [blocks [rounds [repeats]]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int stride = 1;
    if (argc > 1) {
        stride = std::strcmp(argv[1], "0") == 0 ? 0 : parsePositive(argv[1], "stride", 33);
    }
    const int blocks = argc > 2 ? parsePositive(argv[2], "blocks", 8192) : 1024;
    const int rounds = argc > 3 ? parsePositive(argv[3], "rounds", 16384) : 512;
    const int repeats = argc > 4 ? parsePositive(argv[4], "repeats", 10000) : 20;

    unsigned phaseSum = 0;
    for (int round = 0; round < rounds; ++round) {
        phaseSum += round % 32;
    }
    std::vector<unsigned> host(blocks * threads);
    const std::size_t bytes = host.size() * sizeof(unsigned);
    unsigned* result = nullptr;
    CUDA_CHECK(cudaMalloc(&result, bytes));
    CUDA_CHECK(cudaMemset(result, 0xff, bytes));
    readBanks<<<blocks, threads>>>(result, stride, rounds);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(host.data(), result, bytes, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
        const unsigned expected = (i / threads + (i % 32) * stride) * rounds + phaseSum;
        if (host[i] != expected) {
            std::fprintf(stderr, "mismatch at index %zu\n", i);
            return EXIT_FAILURE;
        }
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int repeat = 0; repeat < repeats; ++repeat) {
        readBanks<<<blocks, threads>>>(result, stride, rounds);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("stride=%d blocks=%d rounds=%d %.5f ms/launch PASS\n",
                stride, blocks, rounds, ms / repeats);

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(result));
    return EXIT_SUCCESS;
}
