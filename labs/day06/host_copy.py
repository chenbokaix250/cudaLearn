"""模拟一次 H2D 拷贝中的 CPU 交付、可选暂存和 DMA 完成。"""

import argparse


def timeline(mode, enqueue, staging, dma):
    stages = [("CPU submit", 0, enqueue)]
    if mode == "pageable":
        stages.append(("CPU staging", enqueue, enqueue + staging))
    submitted = stages[-1][2]
    stages.append(("DMA H2D", submitted, submitted + dma))
    return stages, submitted, submitted + dma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enqueue", type=int, default=1)
    parser.add_argument("--staging", type=int, default=3)
    parser.add_argument("--dma", type=int, default=5)
    args = parser.parse_args()
    if args.enqueue < 0 or args.staging < 0 or args.dma < 1:
        parser.error("enqueue/staging must be nonnegative; DMA must be positive")

    for mode in ("pageable", "pinned"):
        stages, submitted, completed = timeline(mode, args.enqueue, args.staging, args.dma)
        print(mode)
        for name, start, finish in stages:
            print(f"  {name:12} [{start:2}, {finish:2})")
        print(f"  CPU submit returns at {submitted}, copy completes at {completed}")


if __name__ == "__main__":
    main()
