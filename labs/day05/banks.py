"""枚举一个 warp 的标量共享内存读请求及广播。"""

import argparse
from collections import defaultdict

BANKS = 32


def group_words(stride, lanes, offset):
    words_by_bank = defaultdict(set)
    for lane in range(lanes):
        word = offset + lane * stride
        words_by_bank[word % BANKS].add(word)
    return dict(words_by_bank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, nargs="+", default=[0, 1, 2, 16, 32, 33])
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.lanes <= 32 or args.offset < 0 or any(s < 0 for s in args.stride):
        parser.error("lanes must be in [1, 32]; stride and offset must be nonnegative")
    for stride in args.stride:
        banks = group_words(stride, args.lanes, args.offset)
        distinct = sum(map(len, banks.values()))
        busiest = max(map(len, banks.values()))
        group = max(banks, key=lambda bank: len(banks[bank]))
        print(f"stride={stride:2} lanes={args.lanes:2} banks={len(banks):2} "
              f"distinct_words={distinct:2} max_words_per_bank={busiest:2} "
              f"merged_requests={args.lanes - distinct:2}")
        print(f"  example bank {group}: {sorted(banks[group])}")


if __name__ == "__main__":
    main()
