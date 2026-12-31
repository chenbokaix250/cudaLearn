"""枚举标量读地址覆盖的 32 字节 sector。"""

import argparse

LANES = 32
WORD_BYTES = 4
SECTOR_BYTES = 32


def sectors(offset, stride, warp, active_lanes):
    first_element = warp * LANES
    return {
        WORD_BYTES * (offset + (first_element + lane) * stride) // SECTOR_BYTES
        for lane in range(active_lanes)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, default=0, help="偏移的元素数")
    parser.add_argument("--stride", type=int, default=1, help="相邻线程的元素距离")
    parser.add_argument("--elements", type=int, default=64)
    args = parser.parse_args()
    if args.offset < 0 or args.stride < 1 or not 1 <= args.elements <= 1048576:
        parser.error("offset >= 0, stride >= 1, and 1 <= elements <= 1048576 required")

    all_sectors = set()
    requests = 0
    for warp, first in enumerate(range(0, args.elements, LANES)):
        active = min(LANES, args.elements - first)
        touched = sectors(args.offset, args.stride, warp, active)
        all_sectors.update(touched)
        requests += len(touched)
        if warp < 4:
            print(f"warp={warp} lanes={active} sectors={len(touched)} ids={sorted(touched)}")
    efficiency = args.elements * WORD_BYTES / (requests * SECTOR_BYTES)
    print(f"sector requests={requests}, unique sectors={len(all_sectors)}, "
          f"modeled request efficiency={efficiency:.1%}")


if __name__ == "__main__":
    main()
