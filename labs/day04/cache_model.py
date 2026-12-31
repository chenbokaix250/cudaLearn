"""用按行计数的 LRU 模型演示工作集、复用与 L1/L2 命中。"""

import argparse
from collections import OrderedDict


class LruCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.lines = OrderedDict()

    def touch(self, line):
        if line in self.lines:
            self.lines.move_to_end(line)
            return True
        if self.capacity:
            self.lines[line] = None
            if len(self.lines) > self.capacity:
                self.lines.popitem(last=False)
        return False


def simulate(working_lines, l1_lines, l2_lines, sms, passes):
    l1 = [LruCache(l1_lines) for _ in range(sms)]
    l2 = LruCache(l2_lines)
    for _ in range(passes):
        l1_hits = l2_hits = misses = 0
        for line in range(working_lines):
            sm = line % sms
            if l1[sm].touch(line):
                l1_hits += 1
            elif l2.touch(line):
                l2_hits += 1
            else:
                misses += 1
        yield l1_hits, l2_hits, misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-lines", type=int, default=12)
    parser.add_argument("--l1-lines", type=int, default=4, help="每个 SM 的行数，0 表示绕过")
    parser.add_argument("--l2-lines", type=int, default=16)
    parser.add_argument("--sms", type=int, default=2)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if (not 1 <= args.working_lines <= 100000 or not 1 <= args.sms <= 64
            or args.l1_lines < 0 or args.l2_lines < 0 or not 1 <= args.passes <= 100):
        parser.error("invalid working set, cache capacity, SM count, or pass count")

    results = simulate(args.working_lines, args.l1_lines, args.l2_lines, args.sms, args.passes)
    for pass_index, (l1_hits, l2_hits, misses) in enumerate(results, 1):
        print(f"pass={pass_index} L1_hits={l1_hits} L2_hits={l2_hits} misses={misses}")


if __name__ == "__main__":
    main()
