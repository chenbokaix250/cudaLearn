"""在两个等价的玩具指令序列中计算同时存活的值。"""

import argparse


def program(width, rounds, batch_size):
    # Each instruction lists its output and inputs. The observed result is acc.
    yield "acc", ()
    for start in range(0, width, batch_size):
        states = [f"s{i}" for i in range(start, min(start + batch_size, width))]
        for state in states:
            yield state, ()
        for _ in range(rounds):
            for state in states:
                yield state, (state,)
        for state in states:
            yield "acc", ("acc", state)


def peak_live(instructions):
    live = {"acc"}
    peak = live.copy()
    for output, inputs in reversed(list(instructions)):
        live.discard(output)
        live.update(inputs)
        if len(live) > len(peak):
            peak = live.copy()
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    if (not 1 <= args.states <= 256 or not 1 <= args.batch <= args.states
            or not 1 <= args.rounds <= 256 or args.budget < 1):
        parser.error("invalid states, batch size, rounds, or budget")
    for name, batch in (("all-states", args.states), ("batched", args.batch)):
        live = peak_live(program(args.states, args.rounds, batch))
        print(f"{name}: peak_live={len(live)}, budget={args.budget}, "
              f"excess_live_values={max(0, len(live) - args.budget)}")
        print(f"  sample live variables: {sorted(live)[:8]}")


if __name__ == "__main__":
    main()
