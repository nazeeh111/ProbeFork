"""Full finite comparison with a candidate-level oracle and the exact one-bit decoder."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

from probefork import BatchDecoder, BatchMargins, Oracle, Table
from probefork.profiles import _named_records, _records
from probefork.realize import _decode, seed

HERE = Path(__file__).resolve().parent


def require(ok, *args):
    if not ok:
        raise ValueError(*args)


def cases():
    for idx, (n, w, x, y) in enumerate(_records()):
        yield "five", idx, w, _decode(5, x), _decode(5, y)
    for idx, (n, w, *c) in enumerate(_named_records()):
        yield "six", idx, w, Table(n, c[:-2]), Table(n, (*c[:-3], c[-2]))
    for key in ("different-starts", "fixed-value", "fixed-opening"):
        yield key, 0, 1, *seed(key)


def inspect(t, h=3):
    report, bits = BatchMargins.collect(t, h)
    decoder = BatchDecoder(report)
    recovered = decoder.policy(bits)
    low, high = decoder.bounds()
    oracle = Oracle(t)
    forced = oracle.q(h)
    require(all(low[i] <= v <= high[i] for i, v in enumerate(forced)), "bounds")
    n = 0
    for length in range(h):
        for batch in combinations(range(t.m), length):
            for values in product((0, 1), repeat=length):
                history = tuple(zip(batch, values, strict=True))
                live = t.full
                for i, x in history:
                    live &= t.columns[i] if x else ~t.columns[i]
                if not live:
                    continue
                require(oracle.value(h-length, live) == recovered.value(history), "optimal value")
                q = {j: v for j, v in enumerate(oracle.q(h-length, live)) if j not in batch}
                require(q == recovered.q(history), "action values")
                require(oracle.choose(h-length, live) == recovered.choose(history), "purchase")
                n += 1
    return report, bits, {
        "states": n, "questions": len(bits),
        "pinned_q": int(low == high),
        "pinned_value": int(max(low.values()) == max(high.values())),
        "pinned_score": int(max(low.values()).solved == max(high.values()).solved),
        "openings": [v.solved for v in forced],
    }


def run():
    totals = {}
    count = 0
    for key, i, w, a, b in cases():
        event = totals.setdefault(key, Counter())
        replies = [inspect(t) for t in (a, b)]
        event.update(representatives=1, pairs=w, arms=2*w)
        for _, bits, record in replies:
            event.update(histories=record["states"], orientation_bits=w*len(bits),
                         exact_actions=w*record["pinned_q"], exact_value=w*record["pinned_value"],
                         exact_count=w*record["pinned_score"])
            event[f"bit_count_{len(bits)}"] += w
            count += record["states"]
        if replies[0][0] == replies[1][0]:
            require(replies[0][1] != replies[1][1] and
                    replies[0][-1]["openings"] != replies[1][-1]["openings"],
                    "this catalog was selected for a disagreement", key, i)
            event.update(indistinguishable=w, identical_representatives=1)
        if not i % 1000:
            print(key, i, count, "states compared", flush=True)
    return {key: dict(sorted(event.items())) for key, event in totals.items()}


if __name__ == "__main__":
    result = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    path = HERE / "catalog.json"
    if path.exists():
        require(path.read_text(encoding="utf8") == result, "catalog mismatch")
    else:
        with path.open("x", encoding="utf8") as f:
            f.write(result)
    print(result, end="")
