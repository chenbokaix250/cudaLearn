"""比较相同路径分布下，warp 内混合与 warp 间分组的发散。"""

import argparse


LANES = 32
FULL_MASK = (1 << LANES) - 1


def path_masks(warp, mixed):
    if mixed:
        mask_a = sum(1 << lane for lane in range(0, LANES, 2))
    else:
        mask_a = FULL_MASK if warp % 2 == 0 else 0
    return mask_a, FULL_MASK ^ mask_a


def summarize(warps, mixed):
    slots = 0
    path_counts = [0, 0]
    for warp in range(warps):
        masks = path_masks(warp, mixed)
        if masks[0] & masks[1] or (masks[0] | masks[1]) != FULL_MASK:
            raise RuntimeError("paths do not partition the warp")
        if warp < 4:
            print(f"  warp {warp}: A=0x{masks[0]:08x} B=0x{masks[1]:08x}")
        slots += sum(mask != 0 for mask in masks)
        for path, mask in enumerate(masks):
            path_counts[path] += bin(mask).count("1")
    print(f"  lane counts A/B={path_counts}, modeled warp-path instances={slots}")
    return path_counts, slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warps", type=int, nargs="?", default=8)
    args = parser.parse_args()
    if args.warps < 2 or args.warps % 2:
        parser.error("warps must be positive and even")
    print("uniform-warp")
    uniform_counts, uniform_slots = summarize(args.warps, mixed=False)
    print("mixed-warp")
    mixed_counts, mixed_slots = summarize(args.warps, mixed=True)
    if uniform_counts != mixed_counts or mixed_slots != 2 * uniform_slots:
        raise RuntimeError("unexpected path accounting")
    print("PASS")


if __name__ == "__main__":
    main()
