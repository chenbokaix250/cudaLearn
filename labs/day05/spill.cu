#include "../day01/cuda_check.cuh"

#include <vector>

constexpr int threads = 128;
constexpr int scratchWords = 32;

__host__ __device__ unsigned seed(unsigned index, int slot) {
    return (index + 1u) * 2654435761u + static_cast<unsigned>(slot);
}

__host__ __device__ unsigned advance(unsigned value) {
    return (value ^ (value >> 11)) * 1664525u + 1013904223u;
}

template <int width>
__global__ void keepStates(unsigned* output, int rounds) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned state[width];
    #pragma unroll
    for (int slot = 0; slot < width; ++slot) {
        state[slot] = seed(index, slot);
    }

    #pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
        #pragma unroll
        for (int slot = 0; slot < width; ++slot) {
            state[slot] = advance(state[slot]);
        }
    }

    unsigned sum = 0;
    #pragma unroll
    for (int slot = 0; slot < width; ++slot) {
        sum += state[slot];
    }
    output[index] = sum;
}

__global__ void indexedArray(unsigned* output, int offset) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    volatile unsigned scratch[scratchWords];
    for (int slot = 0; slot < scratchWords; ++slot) {
        scratch[slot] = seed(index, slot);
    }
    output[index] = scratch[(index + offset) % scratchWords];
}

using Kernel = void (*)(unsigned*, int);

bool measure(const char* name, Kernel kernel, int parameter, int blocks, int repeats,
             int width, unsigned* output, std::vector<unsigned>& actual,
             cudaEvent_t start, cudaEvent_t stop) {
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const auto bytes = actual.size() * sizeof(unsigned);
    CUDA_CHECK(cudaMemset(output, 0xff, bytes));
    kernel<<<blocks, threads>>>(output, parameter);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(actual.data(), output, bytes, cudaMemcpyDeviceToHost));
    for (unsigned index = 0; index < actual.size(); ++index) {
        unsigned expected = 0;
        if (width == 0) {
            expected = seed(index, (index + parameter) % scratchWords);
        } else {
            for (int slot = 0; slot < width; ++slot) {
                unsigned value = seed(index, slot);
                for (int round = 0; round < parameter; ++round) {
                    value = advance(value);
                }
                expected += value;
            }
        }
        if (actual[index] != expected) {
            std::fprintf(stderr, "%s mismatch at %u\n", name, index);
            return false;
        }
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int repeat = 0; repeat < repeats; ++repeat) {
        kernel<<<blocks, threads>>>(output, parameter);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("%s regs/thread=%d local/thread=%zu B %.5f ms/launch PASS\n",
                name, attributes.numRegs, attributes.localSizeBytes, ms / repeats);
    return true;
}

int main(int argc, char** argv) {
    if (argc > 4) {
        std::fprintf(stderr, "usage: %s [blocks [rounds [repeats]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int blocks = argc > 1 ? parsePositive(argv[1], "blocks", 4096) : 64;
    const int rounds = argc > 2 ? parsePositive(argv[2], "rounds", 512) : 32;
    const int repeats = argc > 3 ? parsePositive(argv[3], "repeats", 10000) : 30;

    std::vector<unsigned> host(blocks * threads);
    unsigned* output = nullptr;
    CUDA_CHECK(cudaMalloc(&output, host.size() * sizeof(unsigned)));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const bool small = measure("states-8", keepStates<8>, rounds, blocks, repeats,
                               8, output, host, start, stop);
    const bool large = measure("states-64", keepStates<64>, rounds, blocks, repeats,
                               64, output, host, start, stop);
    const bool indexed = measure("indexed-array", indexedArray, 7, blocks, repeats,
                                 0, output, host, start, stop);
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(output));
    return small && large && indexed ? EXIT_SUCCESS : EXIT_FAILURE;
}
