#include "../day01/cuda_check.cuh"

#include <cmath>
#include <vector>

constexpr float factor = 1.0001220703125f;
constexpr float offset = 0.03125f;
constexpr int blockSize = 128;

template <int chains>
__global__ void accumulate(float* output, int rounds) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    float a = static_cast<float>(index % 251u) / 256.0f;
    float b = a + 0.25f;
    float c = a + 0.5f;
    float d = a + 0.75f;

    // Keep the same loop trip count and four FMA operations per iteration.
    #pragma unroll 1
    for (int i = 0; i < rounds; ++i) {
        if constexpr (chains == 1) {
            a = __fmaf_rn(a, factor, offset);
            a = __fmaf_rn(a, factor, offset);
            a = __fmaf_rn(a, factor, offset);
            a = __fmaf_rn(a, factor, offset);
        } else {
            a = __fmaf_rn(a, factor, offset);
            b = __fmaf_rn(b, factor, offset);
            c = __fmaf_rn(c, factor, offset);
            d = __fmaf_rn(d, factor, offset);
        }
    }
    if constexpr (chains == 1) {
        output[index] = a;
    } else {
        output[index] = ((a + b) + c) + d;
    }
}

float reference(unsigned index, int rounds, int chains) {
    const float start = static_cast<float>(index % 251u) / 256.0f;
    if (chains == 1) {
        float value = start;
        for (int i = 0; i < rounds * 4; ++i) {
            value = std::fma(value, factor, offset);
        }
        return value;
    }

    float sum = 0.0f;
    for (int chain = 0; chain < 4; ++chain) {
        float value = start + static_cast<float>(chain) * 0.25f;
        for (int i = 0; i < rounds; ++i) {
            value = std::fma(value, factor, offset);
        }
        sum += value;
    }
    return sum;
}

template <int chains>
bool measure(float* device, std::vector<float>& host, int blocks, int rounds,
             int repeats, cudaEvent_t start, cudaEvent_t stop) {
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, accumulate<chains>));
    int residentBlocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &residentBlocks, accumulate<chains>, blockSize, 0));
    const std::size_t bytes = host.size() * sizeof(float);
    CUDA_CHECK(cudaMemset(device, 0xff, bytes));
    accumulate<chains><<<blocks, blockSize>>>(device, rounds);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
    // The seed cycles every 251 threads, so each CPU result only needs to be computed once.
    float expected[251];
    for (unsigned i = 0; i < 251; ++i) {
        expected[i] = reference(i, rounds, chains);
    }
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (host[i] != expected[i % 251]) {
            std::fprintf(stderr, "mismatch with %d chains at %zu: expected %g, got %g\n",
                         chains, i, expected[i % 251], host[i]);
            return false;
        }
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int repeat = 0; repeat < repeats; ++repeat) {
        accumulate<chains><<<blocks, blockSize>>>(device, rounds);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    const double ms = static_cast<double>(totalMs) / repeats;
    std::printf("chains=%d regs/thread=%d local/thread=%zu B blocks/SM=%d "
                "%.5f ms/launch",
                chains, attributes.numRegs, attributes.localSizeBytes, residentBlocks, ms);
    if (ms > 0.0) {
        std::printf(" %.2f GFMA/s", 4.0 * rounds * host.size() / (ms * 1.0e6));
    }
    std::puts(" PASS");
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [blocks [rounds [repeats]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int blocks = argc > 1 ? parsePositive(argv[1], "blocks", 8192) : 256;
    const int rounds = argc > 2 ? parsePositive(argv[2], "rounds", 4096) : 256;
    const int repeats = argc > 3 ? parsePositive(argv[3], "repeats", 10000) : 50;
    std::vector<float> host(blocks * blockSize);
    float* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(float)));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::printf("blocks=%d threads/block=%d rounds=%d\n", blocks, blockSize, rounds);
    const bool serial = measure<1>(device, host, blocks, rounds, repeats, start, stop);
    const bool parallel = measure<4>(device, host, blocks, rounds, repeats, start, stop);
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(device));
    return serial && parallel ? EXIT_SUCCESS : EXIT_FAILURE;
}
