"""Reconstruct every design from raw text with exact rational arithmetic."""

import csv
import gzip
import itertools
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "probefork/data/recordings"
PLAN = ROOT / "experiments/archival/PROTOCOL.md"
SOURCES = ("airfoil", "iras")
INPUTS = {
    "airfoil.dat": "10ee06e6cfb27dae6b44213d421d217012fb1f9b697592e73a4e4016b52d425f",
    "iras.csv": "76683f33f450be3f092ffcf14cb312e9bfb80ba38efccc7dfe9a300c16a704ae",
    "airfoil": "57975d49e53d9033a015e80b73425c031b535ba8580bc189469c71ee095329f4",
    "iras": "1d147f2dd3257a3cad07954fc88329671eb5f741c36f1678c926f57fc2c7c4ff",
    "plan": "3796bb00d96f7e18527be356e7667cdfa7ab12b2b55053b2389664fd0ceb0402",
    "weights": "b87376968d4c8bebbe2745a3e869eb5b75100130fbf0c115d84cb45d6c42bc1a",
}


def check(valid, *detail):
    if not valid:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def raw(domain):
    if domain == "airfoil":
        path = RECORDS / "airfoil.dat"
        check(digest(path) == INPUTS[path.name], path)
        frequencies = (800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300)
        records = {}
        for line in path.read_text(encoding="ascii").splitlines():
            freq, *name, value = line.split()
            row = records.setdefault(tuple(name), {})
            check(int(freq) not in row, "duplicate reading", name)
            row[int(freq)] = Fraction(value)
        check(len(records) == 106 and sum(map(len, records.values())) == 1503, "airfoil data")
        names = [
            (name, [r[f] for f in frequencies])
            for name, r in records.items()
            if set(frequencies) <= r.keys()
        ]
        check(len(names) == 80, "complete airfoil cases")
        return names, [f"{f} Hz" for f in frequencies], 6, 1000

    path = RECORDS / "iras.csv"
    check(digest(path) == INPUTS[path.name], path)
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.DictReader(f)
        bands = [(b, i) for b, length in (("blue", 44), ("red", 49)) for i in range(1, length + 1)]
        cols = [f"{b}-band-flux_{i}" for b, i in bands]
        check(rows.fieldnames[10:] == cols, "IRAS channel order")
        names = [((row["LRS-name"],), [Fraction(row[c]) for c in cols]) for row in rows]
    check(len(names) == 531, "IRAS rows")
    return names, [f"{b} {i}" for b, i in bands], 44, 10**6


def partitions(cols):
    words = [tuple((x >> i) & 1 for x in cols) for i in range(16)]
    return {tuple(i for i, v in enumerate(words) if v == w) for w in set(words)}


def resolve(item, library):
    source, channels, ordinary, scale = library
    rows = [source[i] for i in item["archive_indices"]]
    f = item["family"]
    base = f["base"]
    check(
        base["apparatus"] == {"channels": channels, "ordinary": ordinary, "scale": scale},
        "apparatus",
        item["id"],
    )
    check(
        len(base["hypotheses"]) == len(rows) == 16 and base["domain"] == item["domain"],
        "record count",
    )
    for record, (label, values) in zip(base["hypotheses"], rows, strict=True):
        check(record["source"] == list(label), "record identifier")
        check(record["values"] == [v * scale for v in values], "raw readings", label)

    def comparator(probe, flip, added=False):
        a, b = probe["channel"], probe["minus"]
        check(
            0 <= b < a < len(channels) and (a >= ordinary) == (b >= ordinary) == added,
            "invalid band",
        )
        check((item["domain"] == "airfoil" or a - b == 1) and flip in (0, 1), "comparator")
        values = [v[a] - v[b] for _, v in rows]
        cut = Fraction(probe["twice_cut"], 2 * scale)
        levels = sorted(set(values))
        check(any(x + y == 2 * cut for x, y in itertools.pairwise(levels)), "non-midpoint")
        return sum(((v > cut) ^ flip) << i for i, v in enumerate(values))

    fixed = [comparator(q, bit) for q, bit in zip(base["probes"], base["invert"], strict=True)]
    x, y, z = (comparator(*f["arms"][a], True) for a in ("left", "right", "control"))
    check(len(fixed) == 6 and 0 <= f["slot"] <= 6, "design shape")
    old = partitions(fixed)
    refined = partitions([*fixed, x])
    check(
        old == partitions([*fixed, z]) and old != refined == partitions([*fixed, y]),
        "response partitions",
    )
    check(
        x.bit_count() == y.bit_count() == z.bit_count() and 4 <= (x ^ y).bit_count() <= 12,
        "supplementary channels",
    )
    check(any(sum(((x >> i) & 1) - ((y >> i) & 1) for i in g) for g in old), "trivial swap")
    cuts = {min(c, c ^ 65535) for c in [*fixed, x, y, z]}
    check(len(cuts) == 9 and 0 not in cuts, "repeated test")
    for col in fixed:

        def triples(change, col=col):
            return Counter((len(g), (col >> i) & 1, (change >> i) & 1) for g in refined for i in g)

        check(triples(x) == triples(y), "stratified histogram")
    result = []
    for key, additional in (("left", x), ("right", y)):
        all_tests = fixed[:]
        all_tests.insert(f["slot"], additional)
        check(all_tests == item["columns"][key], "comparator mismatch", item["id"], key)
        result.extend(sum(((c >> i) & 1) << j for j, c in enumerate(all_tests)) for i in range(16))
    return tuple(result)


def designs():
    check(digest(PLAN) == INPUTS["plan"], "protocol hash")
    for number, domain in enumerate(SOURCES):
        dataset = ROOT / f"results/recordings/data/{domain}-paired.jsonl.gz"
        check(digest(dataset) == INPUTS[domain], dataset)
        library = raw(domain)
        indices = list(range(len(library[0])))
        Random(472131 + number).shuffle(indices)
        with gzip.open(dataset, "rt", encoding="utf8") as lines:
            rows = [json.loads(x) for x in lines]
        check(len(rows) == 4 * (len(indices) // 16), "expected four designs per group")
        for i, item in enumerate(rows):
            g, d = divmod(i, 4)
            check(
                item["archive_indices"] == indices[g * 16 : g * 16 + 16], "source group membership"
            )
            check(
                (item["domain"], item["group"], item["design"], item["id"])
                == (domain, g, d, f"{domain}-paired-{g:02d}-{d}"),
                "design order",
            )
            yield item, resolve(item, library)
