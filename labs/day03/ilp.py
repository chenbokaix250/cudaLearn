"""单发射调度器模型，比较增加驻留 warp 与增加独立依赖链。"""

import argparse


def simulate(warps, chains, latency, instructions_per_warp):
    next_instruction = [0] * warps
    ready_at = [[0] * chains for _ in range(warps)]
    trace = []
    issue_cycle = 0
    next_warp = 0
    total = warps * instructions_per_warp
    while len(trace) < total:
        earliest = None
        for offset in range(warps):
            warp = (next_warp + offset) % warps
            if next_instruction[warp] == instructions_per_warp:
                continue
            chain = next_instruction[warp] % chains
            ready = ready_at[warp][chain]
            if ready <= issue_cycle:
                trace.append((issue_cycle, warp, chain))
                ready_at[warp][chain] = issue_cycle + latency
                next_instruction[warp] += 1
                next_warp = (warp + 1) % warps
                issue_cycle += 1
                break
            earliest = ready if earliest is None else min(earliest, ready)
        else:
            issue_cycle = earliest
    return trace, trace[-1][0] + latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warps", type=int, default=1)
    parser.add_argument("--chains", type=int, default=1)
    parser.add_argument("--latency", type=int, default=4)
    parser.add_argument("--instructions", type=int, default=32)
    args = parser.parse_args()
    if not (1 <= args.warps <= 64 and 1 <= args.chains <= 16 and args.latency >= 1
            and 1 <= args.instructions <= 10000):
        parser.error("use 1–64 warps, 1–16 chains, positive latency, 1–10000 instructions")
    trace, cycles = simulate(args.warps, args.chains, args.latency, args.instructions)
    print(f"first instructions (cycle, warp, chain): {trace[:12]}")
    idle_before_last = trace[-1][0] + 1 - len(trace)
    print(f"issued={len(trace)} cycles_through_completion={cycles} "
          f"idle_before_last_issue={idle_before_last} instructions/cycle={len(trace) / cycles:.3f}")


if __name__ == "__main__":
    main()
