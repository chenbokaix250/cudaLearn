#include "../day01/cuda_check.cuh"

#include <vector>

__global__ void square(const unsigned* input, unsigned* output, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        output[index] = input[index] * input[index];
    }
}

bool measure(int threads, std::size_t reserveBytes, const cudaDeviceProp& device,
             const unsigned* input, unsigned* output, std::vector<unsigned>& host,
             int repeats, cudaEvent_t start, cudaEvent_t stop) {
    int residentBlocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &residentBlocks, square, threads, reserveBytes));
    const int blockWarps = (threads + device.warpSize - 1) / device.warpSize;
    const int maxWarps = device.maxThreadsPerMultiProcessor / device.warpSize;
    const double potential = 100.0 * residentBlocks * blockWarps / maxWarps;
    const int n = static_cast<int>(host.size());
    const int grid = (n - 1) / threads + 1;
    const std::size_t bytes = host.size() * sizeof(unsigned);
    if (residentBlocks == 0) {
        std::printf("threads=%d shared=%zu: no resident block\n", threads, reserveBytes);
        return true;
    }

    CUDA_CHECK(cudaMemset(output, 0xff, bytes));
    square<<<grid, threads, reserveBytes>>>(input, output, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(host.data(), output, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const unsigned value = static_cast<unsigned>(i) % 4096u;
        if (host[i] != value * value) {
            std::fprintf(stderr, "mismatch at %d, block size %d\n", i, threads);
            return false;
        }
    }

    CUDA_CHECK(cudaEventRecord(start));
    for (int repeat = 0; repeat < repeats; ++repeat) {
        square<<<grid, threads, reserveBytes>>>(input, output, n);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("threads=%3d grid=%6d shared=%5zu B blocks/SM=%2d occupancy=%6.2f%% "
                "%.5f ms/launch PASS\n",
                threads, grid, reserveBytes, residentBlocks, potential, ms / repeats);
    return true;
}

int main(int argc, char** argv) {
    if (argc > 3) {
        std::fprintf(stderr, "usage: %s [elements [repeats]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int n = argc > 1 ? parsePositive(argv[1], "elements", 1 << 24) : (1 << 20) + 3;
    const int repeats = argc > 2 ? parsePositive(argv[2], "repeats", 10000) : 50;
    cudaDeviceProp device{};
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    CUDA_CHECK(cudaGetDeviceProperties(&device, id));
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, square));
    std::printf("%s SMs=%d regs/thread=%d static shared=%zu B local/thread=%zu B\n",
                device.name, device.multiProcessorCount, attributes.numRegs,
                attributes.sharedSizeBytes, attributes.localSizeBytes);

    std::vector<unsigned> host(n);
    for (int i = 0; i < n; ++i) {
        host[i] = static_cast<unsigned>(i) % 4096u;
    }
    const std::size_t bytes = host.size() * sizeof(unsigned);
    unsigned *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, bytes));
    CUDA_CHECK(cudaMalloc(&output, bytes));
    CUDA_CHECK(cudaMemcpy(input, host.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (const int threads : {32, 64, 96, 128, 256, 512}) {
        if (threads > attributes.maxThreadsPerBlock || threads > device.maxThreadsPerBlock) {
            continue;
        }
        for (const std::size_t reserveBytes : {0u, 16384u, 32768u}) {
            if (reserveBytes > static_cast<std::size_t>(attributes.maxDynamicSharedSizeBytes) ||
                reserveBytes + attributes.sharedSizeBytes > device.sharedMemPerBlock) {
                continue;
            }
            if (!measure(threads, reserveBytes, device, input, output, host, repeats, start, stop)) {
                return EXIT_FAILURE;
            }
        }
    }

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(input));
    return EXIT_SUCCESS;
}
