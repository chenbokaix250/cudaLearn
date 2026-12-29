#include "../day01/cuda_check.cuh"

#include <vector>

constexpr int threads = 128;
constexpr int lanes = 32;
constexpr unsigned fullMask = 0xffffffffu;

struct LaneResult {
    unsigned valid;
    unsigned selected;
    int rank;
    int leaderIndex;
};

__global__ void inspectMasks(LaneResult* results, int n, int period) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const bool inBounds = index < n;
    const unsigned valid = __ballot_sync(fullMask, inBounds);
    const unsigned selected = __ballot_sync(fullMask, inBounds && index % period == 0);
    LaneResult result{valid, selected, -1, -1};
    if ((selected & (1u << lane)) != 0) {
        const int leaderLane = __ffs(selected) - 1;
        result.rank = __popc(selected & ((1u << lane) - 1u));
        result.leaderIndex = __shfl_sync(selected, index, leaderLane);
    }
    results[index] = result;
}

bool verify(const std::vector<LaneResult>& results, int n, int period) {
    for (int base = 0; base < static_cast<int>(results.size()); base += lanes) {
        unsigned valid = 0;
        unsigned selected = 0;
        int leader = -1;
        for (int lane = 0; lane < lanes && base + lane < n; ++lane) {
            valid |= 1u << lane;
            if ((base + lane) % period == 0) {
                selected |= 1u << lane;
                if (leader == -1) {
                    leader = base + lane;
                }
            }
        }
        int rank = 0;
        for (int lane = 0; lane < lanes; ++lane) {
            const auto& actual = results[base + lane];
            const bool isSelected = (selected & (1u << lane)) != 0;
            const int expectedRank = isSelected ? rank++ : -1;
            if (actual.valid != valid || actual.selected != selected ||
                actual.rank != expectedRank || actual.leaderIndex != (isSelected ? leader : -1)) {
                std::fprintf(stderr, "mask, rank or leader mismatch at index %d\n", base + lane);
                return false;
            }
        }
        if (base < 3 * lanes) {
            std::printf("warp %d valid=0x%08x selected=0x%08x leader=%d\n",
                        base / lanes, valid, selected, leader);
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc > 3) {
        std::fprintf(stderr, "usage: %s [elements [period]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int n = argc > 1 ? parsePositive(argv[1], "elements", 1 << 20) : 45;
    const int period = argc > 2 ? parsePositive(argv[2], "period", 1 << 20) : 3;
    const int blocks = (n - 1) / threads + 1;
    std::vector<LaneResult> results(blocks * threads);
    const std::size_t bytes = results.size() * sizeof(LaneResult);

    LaneResult* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaMemset(device, 0xff, bytes));
    inspectMasks<<<blocks, threads>>>(device, n, period);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(results.data(), device, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device));

    if (!verify(results, n, period)) {
        return EXIT_FAILURE;
    }
    std::printf("PASS n=%d period=%d\n", n, period);
    return EXIT_SUCCESS;
}
