"""构造按 chunk 提交的 H2D → kernel → D2H 流水线显示时间表。"""

import argparse
from collections import defaultdict


def schedule(chunks, streams, copy_engines, durations):
    stream_ready = [0] * streams
    engine_ready = defaultdict(int)
    copy_in = "H2D" if copy_engines == 2 else "copy"
    copy_out = "D2H" if copy_engines == 2 else "copy"
    resources = (copy_in, "compute", copy_out)
    operations = []
    for chunk in range(chunks):
        stream = chunk % streams
        for stage, resource, duration in zip(("H2D", "kernel", "D2H"), resources, durations):
            start = max(stream_ready[stream], engine_ready[resource])
            stop = start + duration
            operations.append((chunk, stream, stage, resource, start, stop))
            stream_ready[stream] = engine_ready[resource] = stop
    return operations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--streams", type=int, default=3)
    parser.add_argument("--copy-engines", type=int, choices=(1, 2), default=2)
    parser.add_argument("--h2d", type=int, default=3)
    parser.add_argument("--kernel", type=int, default=5)
    parser.add_argument("--d2h", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.streams <= args.chunks <= 1000 or min(args.h2d, args.kernel, args.d2h) < 1:
        parser.error("use 1–1000 chunks, 1–chunks streams, and positive durations")
    durations = (args.h2d, args.kernel, args.d2h)
    timeline = schedule(args.chunks, args.streams, args.copy_engines, durations)
    for chunk, stream, stage, resource, start, stop in sorted(timeline, key=lambda op: op[4]):
        print(f"chunk={chunk:2} stream={stream:2} {stage:6} "
              f"engine={resource:7} [{start:3}, {stop:3})")
    serial = args.chunks * sum(durations)
    elapsed = max(op[5] for op in timeline)
    print(f"modeled makespan={elapsed}, one-stream makespan={serial}")


if __name__ == "__main__":
    main()
