#include "../day01/cuda_check.cuh"

#include <algorithm>
#include <chrono>
#include <vector>

constexpr int threads = 256;

__host__ __device__ unsigned transform(unsigned value) {
    return (value ^ (value >> 13)) * 1664525u + 1013904223u;
}

__global__ void processChunk(unsigned* data, int size, int rounds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        unsigned value = data[i];
        for (int round = 0; round < rounds; ++round) {
            value = transform(value);
        }
        data[i] = value;
    }
}

float runPipeline(int n, int chunks, int rounds, const unsigned* input, unsigned* output,
                  unsigned* device, const std::vector<cudaStream_t>& workers,
                  cudaStream_t coordinator, cudaEvent_t start, cudaEvent_t stop,
                  const std::vector<cudaEvent_t>& done) {
    CUDA_CHECK(cudaEventRecord(start, coordinator));
    for (const auto stream : workers) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, start, 0));
    }

    const int base = n / chunks;
    const int remainder = n % chunks;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int offset = chunk * base + std::min(chunk, remainder);
        const int size = base + (chunk < remainder);
        const auto bytes = static_cast<std::size_t>(size) * sizeof(unsigned);
        const auto stream = workers[chunk % workers.size()];
        CUDA_CHECK(cudaMemcpyAsync(device + offset, input + offset, bytes,
                                   cudaMemcpyHostToDevice, stream));
        processChunk<<<(size - 1) / threads + 1, threads, 0, stream>>>(device + offset, size, rounds);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(output + offset, device + offset, bytes,
                                   cudaMemcpyDeviceToHost, stream));
    }

    for (std::size_t i = 0; i < workers.size(); ++i) {
        CUDA_CHECK(cudaEventRecord(done[i], workers[i]));
        CUDA_CHECK(cudaStreamWaitEvent(coordinator, done[i], 0));
    }
    CUDA_CHECK(cudaEventRecord(stop, coordinator));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

bool measure(int n, int chunks, int rounds, int streams, const unsigned* input, unsigned* output,
             unsigned* device) {
    std::vector<cudaStream_t> workers(streams);
    std::vector<cudaEvent_t> done(streams);
    for (int i = 0; i < streams; ++i) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&workers[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }
    cudaStream_t coordinator;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaStreamCreateWithFlags(&coordinator, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    runPipeline(n, chunks, rounds, input, output, device, workers, coordinator, start, stop, done);
    std::fill_n(output, n, 0u);
    const auto begin = std::chrono::steady_clock::now();
    const float ms = runPipeline(n, chunks, rounds, input, output, device, workers,
                                 coordinator, start, stop, done);
    const auto finish = std::chrono::steady_clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(finish - begin).count();

    unsigned expected[251];
    for (unsigned i = 0; i < 251; ++i) {
        unsigned value = i + 1;
        for (int round = 0; round < rounds; ++round) {
            value = transform(value);
        }
        expected[i] = value;
    }
    bool correct = true;
    for (int i = 0; i < n; ++i) {
        if (output[i] != expected[i % 251]) {
            std::fprintf(stderr, "%d streams: mismatch at %d\n", streams, i);
            correct = false;
            break;
        }
    }
    std::printf("streams=%d event_span=%.4f ms host_wall=%.4f ms %s\n",
                streams, ms, wallMs, correct ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaStreamDestroy(coordinator));
    for (int i = 0; i < streams; ++i) {
        CUDA_CHECK(cudaEventDestroy(done[i]));
        CUDA_CHECK(cudaStreamDestroy(workers[i]));
    }
    return correct;
}

int main(int argc, char** argv) {
    if (argc > 5) {
        std::fprintf(stderr, "usage: %s [elements [chunks [streams [rounds]]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int n = argc > 1 ? parsePositive(argv[1], "elements", 1 << 25) : (1 << 22) + 3;
    const int chunks = argc > 2 ? parsePositive(argv[2], "chunks", std::min(n, 1024)) : std::min(n, 8);
    const int streams = argc > 3 ? parsePositive(argv[3], "streams", std::min(chunks, 64))
                                 : std::min(chunks, 4);
    const int rounds = argc > 4 ? parsePositive(argv[4], "rounds", 4096) : 64;
    const auto bytes = static_cast<std::size_t>(n) * sizeof(unsigned);
    cudaDeviceProp properties{};
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, id));
    std::printf("%s asyncEngineCount=%d elements=%d chunks=%d rounds=%d\n",
                properties.name, properties.asyncEngineCount, n, chunks, rounds);

    unsigned *input = nullptr, *output = nullptr, *device = nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&input), bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&output), bytes));
    CUDA_CHECK(cudaMalloc(&device, bytes));
    for (int i = 0; i < n; ++i) {
        input[i] = i % 251 + 1;
    }

    const bool serial = measure(n, chunks, rounds, 1, input, output, device);
    const bool parallel = streams == 1 || measure(n, chunks, rounds, streams, input, output, device);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(output));
    CUDA_CHECK(cudaFreeHost(input));
    return serial && parallel ? EXIT_SUCCESS : EXIT_FAILURE;
}
