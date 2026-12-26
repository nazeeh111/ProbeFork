"""Sharp clarification at widths h+1 and h+2. No simulator or packaged planner imports."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SINGLE = (4974, 5022)
DOUBLE = (58980, 59028, 59796)
ROOTS = {
    4974: (1, 1, 1, 1),
    5022: (2, 1, 1, 1),
    58980: (1, 2, 1, 1),
    59028: (2, 1, 1, 1),
    59796: (1, 1, 1, 1),
}


def check(cond, *why):
    if not cond:
        raise ValueError(*why)


def parity(x):
    return x.bit_count() % 2


def one_spare(h):
    """Two perfect settings. The common prefix has length h-1."""
    n = 1 << (h-1)
    left = [x + v*n for x in range(n) for v in (0, 2 - parity(x))]
    return [left, [w ^ 1 for w in left]]


def lift(mask, h, a):
    """Lift the two low seed coordinates into parity groups of sizes a and h-a."""
    words = []
    for w in range(16):
        if mask >> w & 1:
            for u, v in product(range(1 << (a-1)), range(1 << (h-a-1))):
                x = (w & 1) ^ parity(u) ^ (2*u)
                y = (w >> 1 & 1) ^ parity(v) ^ (2*v)
                words.append(x + (y << a) + ((w >> 2) << h))
    return words


def histogram(rows, subset):
    return Counter(word & subset for word in rows)


def distinguish(arms, subset):
    return any(histogram(u, subset) != histogram(arms[0], subset) for u in arms[1:])


def changed_margins(arms, subset):
    """All proper subsets on which the winner counts of this batch differ."""
    winners = [[x for x, count in histogram(u, subset).items() if count == 1] for u in arms]
    return {k for k in range(subset) if k & subset == k and distinguish(winners, k)}


def verify_spare(arms, h):
    check(all(len(set(u)) == len(u) == 1 << h for u in arms), "perfect support")
    check(all(x ^ y == 1 for x, y in zip(*arms, strict=True)), "one reversed test")
    s = (1 << (h-1)) - 1
    check(not distinguish(arms, s), "prefix")
    all_bits = (1 << (h+1)) - 1
    for j in range(h-1):
        check(not distinguish(arms, all_bits ^ (1 << j)), "other batch", j)
    for j in (h-1, h):
        check(changed_margins(arms, s | (1 << j)) == {s}, "missing face", h, j)


def verify_lift(arms, h, a, single):
    check(all(len(set(u)) == len(u) == 1 << (h+1) for u in arms), "support")
    for x, y in combinations(arms, 2):
        check({u ^ v for u, v in zip(x, y, strict=True)} == {0, 1}, "detector")
    all_bits = (1 << (h+2)) - 1
    for j in range(h):
        check(not distinguish(arms, all_bits ^ (1 << j)), "outside primary", j)
    primary = (1 << h) - 1
    left, right = (1 << a) - 1, primary ^ ((1 << a) - 1)
    check(distinguish(arms, primary), "unchanged designated test")
    hist = [histogram(rows, primary) for rows in arms]
    check(all(sum(v == 1 for v in q.values()) == 1 << (h-2) for q in hist), "winners")
    if single:
        check(sorted(hist[0].values()) == sorted(hist[1].values()), "primary profile")
        changed = {left}
    else:
        changed = {s for s in range(primary) if (s & left) == left or (s & right) == right}
    check(changed_margins(arms, primary) == changed, "winner margins", h, a)


def verify_prices(name, q, costs, solved, cost):
    kind, h, a, i = map(int, name.split("-"))
    check(solved == max(q), "scalar count", name)
    check(cost == min(t for s, t in zip(q, costs, strict=True) if s == solved),
          "minimum purchases", name)
    if kind == 0:
        if i == 2:
            check(solved == 1 << h, "pooled perfect pair", h)
        else:
            check((solved, cost) == (1 << h, h << h), "perfect", h)
        return
    b, per = h-a, 1 << (h-2)
    if i == 3:
        check(solved == 3*per, "pooled conditional ceiling", h, a)
        return
    key = (SINGLE if kind == 1 else DOUBLE)[i]
    seed_q = ROOTS[key]
    expected = [max(seed_q) if a > 1 else seed_q[0]]*a
    expected.extend([max(seed_q) if b > 1 else seed_q[1]]*b)
    expected.extend(seed_q[2:])
    check(q == [z*per for z in expected], "forced scores", name)
    if key not in DOUBLE[:2]:
        return
    # A first paid choice from the wrong parity block loses score.
    # A first free share from that block keeps the score but wastes
    # one purchase on each missed auxiliary outcome.
    wrong, misses = (a, 2) if i == 0 else (b, 3)
    minimal = (8*h - misses*(wrong-1))*per
    check(cost == minimal, "total cost", name)
    good = set(range(a, h)) if i == 0 else set(range(a))
    chosen = set()
    for j in range(h+2):
        if q[j] == solved:
            check(costs[j] == minimal + (0 if j in good else misses*per),
                  "cost at a maximizing opening", name, j)
            if costs[j] == minimal:
                chosen.add(j)
    check(chosen == good, "minimum-cost first tests", name)


def inputs():
    """Labels encode family, budget, first share group length and setting."""
    def job(name, h, m, settings):
        payload = [v for rows in settings for v in rows]
        return " ".join(map(str, [name, m, h, len(settings[0]), len(settings), *payload]))

    for h in range(2, 11):
        pair = one_spare(h)
        verify_spare(pair, h)
        for i, rows in enumerate(pair):
            yield job(f"0-{h}-0-{i}", h, h+1, [rows])
        yield job(f"0-{h}-0-2", h, h+1, pair)
        for kind, masks in ((1, SINGLE), (2, DOUBLE)):
            for a in ((h-1,) if kind == 1 else range(1, h)):
                arms = [lift(mask, h, a) for mask in masks]
                verify_lift(arms, h, a, kind == 1)
                for i, rows in enumerate(arms):
                    yield job(f"{kind}-{h}-{a}-{i}", h, h+2, [rows])
                if kind == 2:
                    yield job(f"2-{h}-{a}-3", h, h+2, arms[:2])


def run(scratch):
    source = HERE / "ternary.cpp"
    scratch.mkdir(parents=True, exist_ok=True)
    program = scratch / ("ternary-" + sha256(source.read_bytes()).hexdigest()[:12])
    tmp = program.with_suffix(f".{os.getpid()}.bin")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", str(source),
                    "-o", str(tmp)], check=True)
    tmp.replace(program)
    jobs = list(inputs())
    text = "\n".join(jobs) + "\n"
    output = subprocess.run([str(program.resolve())], text=True, input=text,
                            capture_output=True, check=True).stdout
    cases = {}
    for job, line in zip(jobs, output.splitlines(), strict=True):
        tag, *nums = line.split()
        states, score, cost, *details = map(int, nums)
        check(len(details) == 2*int(job.split()[1]) and tag == job.split()[0],
              "output shape", tag)
        q, t = details[::2], details[1::2]
        verify_prices(tag, q, t, score, cost)
        cases[tag] = dict(success=score, cost=cost, openings=q, forced_cost=t)
    check(len(cases) == len(jobs) == 225, "job count")
    return dict(inputs=sha256(text.encode()).hexdigest(), cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scratch", type=Path, default=Path("work/native"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = run(args.scratch)
    if args.check:
        saved = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf8"))
        check(saved == result, "price receipt mismatch")
        print("Verified narrow examples, 45 splits, 225 separate or pooled evaluations.")
    else:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
