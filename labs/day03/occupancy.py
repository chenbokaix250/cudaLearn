"""在一个假想 SM 上计算驻留 block 的资源上限。"""

import argparse

WARP_SIZE = 32
MAX_WARPS = 64
MAX_BLOCKS = 16
REGISTERS = 65536
SHARED_BYTES = 65536


def estimate(threads, registers_per_thread, shared_bytes):
    warps = (threads + WARP_SIZE - 1) // WARP_SIZE
    # Round to complete warps, omitting architecture-specific allocation granularity.
    regs_per_block = warps * WARP_SIZE * registers_per_thread
    limits = {
        "block": MAX_BLOCKS,
        "warp": MAX_WARPS // warps,
        "register": REGISTERS // regs_per_block,
    }
    if shared_bytes:
        limits["shared"] = SHARED_BYTES // shared_bytes
    blocks = min(limits.values())
    bottlenecks = [name for name, limit in limits.items() if limit == blocks]
    return blocks, blocks * warps, bottlenecks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, nargs="+", default=[32, 96, 128, 256, 512])
    parser.add_argument("--registers", type=int, default=32)
    parser.add_argument("--shared-kib", type=int, default=0)
    args = parser.parse_args()
    if any(not 1 <= threads <= 1024 for threads in args.threads):
        parser.error("threads per block must be in [1, 1024]")
    if args.registers < 1 or args.shared_kib < 0:
        parser.error("registers must be positive and shared-kib cannot be negative")

    print("Model SM: 16 blocks, 64 warps, 65536 registers, 64 KiB shared")
    for threads in args.threads:
        blocks, warps, bottlenecks = estimate(threads, args.registers, args.shared_kib * 1024)
        print(f"threads={threads:4d}  blocks={blocks:2d}  warps={warps:2d}  "
              f"occupancy={warps / MAX_WARPS:6.1%}  limit={','.join(bottlenecks)}")


if __name__ == "__main__":
    main()
