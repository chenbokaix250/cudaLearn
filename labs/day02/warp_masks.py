"""用 Python 模拟 ballot、lane 排名与 leader 的广播。"""

import argparse


LANES = 32


def inspect_warp(base, n, period):
    valid = sum(1 << lane for lane in range(LANES) if base + lane < n)
    selected = sum(
        1 << lane
        for lane in range(LANES)
        if valid & (1 << lane) and (base + lane) % period == 0
    )
    leader = (selected & -selected).bit_length() - 1 if selected else None
    ranks = {
        lane: bin(selected & ((1 << lane) - 1)).count("1")
        for lane in range(LANES)
        if selected & (1 << lane)
    }
    return valid, selected, leader, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elements", type=int, nargs="?", default=45)
    parser.add_argument("period", type=int, nargs="?", default=3)
    args = parser.parse_args()
    if args.elements < 1 or args.period < 1:
        parser.error("elements and period must be positive")
    n = args.elements
    period = args.period
    # CUDA uses blocks of 128, including physically launched lanes past n.
    for base in range(0, 128 * ((n + 127) // 128), LANES):
        valid, selected, leader, ranks = inspect_warp(base, n, period)
        expected = [i - base for i in range(base, min(base + LANES, n)) if i % period == 0]
        if list(ranks.items()) != [(lane, rank) for rank, lane in enumerate(expected)]:
            raise RuntimeError(f"rank mismatch at warp {base // LANES}")
        if leader != (expected[0] if expected else None):
            raise RuntimeError(f"leader mismatch at warp {base // LANES}")
        print(f"warp {base // LANES}: valid=0x{valid:08x} selected=0x{selected:08x}")
        print(f"  ranks={ranks}, leader index={base + leader if leader is not None else '-'}")
    print("PASS")


if __name__ == "__main__":
    main()
