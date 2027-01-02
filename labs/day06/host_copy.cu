#include "../day01/cuda_check.cuh"

#include <algorithm>
#include <chrono>
#include <vector>

using Clock = std::chrono::steady_clock;

unsigned pattern(std::size_t index) {
    return static_cast<unsigned>(index) * 2654435761u + 1u;
}

void measure(const char* memory, const char* direction, void* dst, const void* src,
             std::size_t bytes, cudaMemcpyKind kind, int repeats, cudaStream_t stream,
             cudaEvent_t start, cudaEvent_t stop) {
    CUDA_CHECK(cudaEventRecord(start, stream));
    const auto before = Clock::now();
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
    }
    const auto submitted = Clock::now();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    const auto completed = Clock::now();
    float spanMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&spanMs, start, stop));
    const double submitMs = std::chrono::duration<double, std::milli>(submitted - before).count();
    const double wallMs = std::chrono::duration<double, std::milli>(completed - before).count();
    std::printf("%-8s %s submit=%.4f ms/copy complete=%.4f ms/copy "
                "stream_span=%.4f ms/copy",
                memory, direction, submitMs / repeats, wallMs / repeats, spanMs / repeats);
    if (spanMs > 0.0f) {
        std::printf(" %.2f GB/s (stream span)", static_cast<double>(bytes) * repeats / (spanMs * 1e6));
    }
    std::puts("");
}

bool runMode(bool pinned, std::size_t count, int repeats, unsigned* device,
             cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
    const auto bytes = count * sizeof(unsigned);
    std::vector<unsigned> pageableInput, pageableOutput;
    unsigned *input = nullptr, *output = nullptr;
    if (pinned) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&input), bytes));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&output), bytes));
    } else {
        pageableInput.resize(count);
        pageableOutput.resize(count);
        input = pageableInput.data();
        output = pageableOutput.data();
    }
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = pattern(i);
    }
    std::fill_n(output, count, 0u);

    CUDA_CHECK(cudaMemcpyAsync(device, input, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(output, device, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemsetAsync(device, 0, bytes, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fill_n(output, count, 0u);

    const char* memory = pinned ? "pinned" : "pageable";
    measure(memory, "H2D", device, input, bytes, cudaMemcpyHostToDevice,
            repeats, stream, start, stop);
    measure(memory, "D2H", output, device, bytes, cudaMemcpyDeviceToHost,
            repeats, stream, start, stop);

    const bool correct = std::equal(input, input + count, output);
    std::printf("%s round trip %s\n", memory, correct ? "PASS" : "FAIL");
    if (pinned) {
        CUDA_CHECK(cudaFreeHost(output));
        CUDA_CHECK(cudaFreeHost(input));
    }
    return correct;
}

int main(int argc, char** argv) {
    if (argc > 3) {
        std::fprintf(stderr, "usage: %s [size_mib [repeats]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int mib = argc > 1 ? parsePositive(argv[1], "size_mib", 256) : 32;
    const int repeats = argc > 2 ? parsePositive(argv[2], "repeats", 10000) : 20;
    const auto bytes = static_cast<std::size_t>(mib) * 1024 * 1024;
    std::printf("%d MiB per copy, %d copies per direction\n", mib, repeats);

    unsigned* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    cudaStream_t stream;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const auto count = bytes / sizeof(unsigned);
    const bool pageable = runMode(false, count, repeats, device, stream, start, stop);
    const bool pinned = runMode(true, count, repeats, device, stream, start, stop);
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(device));
    return pageable && pinned ? EXIT_SUCCESS : EXIT_FAILURE;
}
