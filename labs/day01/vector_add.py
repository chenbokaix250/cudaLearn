"""按 CUDA 线程编号模拟两种向量加法的索引覆盖。"""

import argparse


def assignments(n, threads, blocks, grid_stride):
    stride = threads * blocks
    for block in range(blocks):
        for lane in range(threads):
            first = block * threads + lane
            if grid_stride:
                indices = range(first, n, stride)
            else:
                indices = (first,) if first < n else ()
            yield block, lane, indices


def check(n, threads, blocks, grid_stride):
    left = [i % 127 for i in range(n)]
    right = [i % 61 for i in range(n)]
    output = [None] * n
    name = "grid-stride" if grid_stride else "one-per-thread"
    print(f"{name}: blocks={blocks}, threads={threads}")
    for block, lane, indices in assignments(n, threads, blocks, grid_stride):
        if block == 0 and lane < 8:
            sample = list(indices[:8])
            suffix = " ..." if len(indices) > len(sample) else ""
            print(f"  block {block}, thread {lane} -> {sample}{suffix}")
        for index in indices:
            if output[index] is not None:
                raise RuntimeError(f"duplicate write at {index}")
            output[index] = left[index] + right[index]
    if output != [a + b for a, b in zip(left, right)]:
        raise RuntimeError(f"{name}: missing or incorrect output")
    print(f"  PASS: all {n} elements written exactly once")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elements", type=int, nargs="?", default=19)
    parser.add_argument("threads", type=int, nargs="?", default=8)
    parser.add_argument("stride_blocks", type=int, nargs="?", default=1)
    args = parser.parse_args()
    n, threads, blocks = args.elements, args.threads, args.stride_blocks
    if n < 1 or threads < 1:
        parser.error("elements and threads must be positive")
    full_grid = (n + threads - 1) // threads
    if not 1 <= blocks <= full_grid:
        parser.error(f"stride_blocks must be in [1, {full_grid}]")
    check(n, threads, full_grid, grid_stride=False)
    check(n, threads, blocks, grid_stride=True)


if __name__ == "__main__":
    main()
