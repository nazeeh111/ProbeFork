"""Seven-test pairs and fresh single instruments. Uses no learned policy."""

from __future__ import annotations

import argparse
from collections import Counter
from gzip import GzipFile, decompress
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import subprocess

from probefork import Oracle, Table
from probefork.core import DOMAINS
from probefork.generate import _library, _panel
from probefork.realize import seed as seed_pair

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / "probefork/data/seven.tsv.gz"
START = {"circuit": 94000000, "optics": 95000000}
KEY, DRAWS, STRATUM = 240029, 40_000_000, 96
PANEL_COUNT = 128


def require(ok, *msg):
    if not ok:
        raise ValueError(*msg)


def digest(data):
    return sha256(data).hexdigest()


def save(path, data, check):
    if path.exists() or check:
        old = path.read_bytes()
        if path.suffix == ".gz":
            old = decompress(old)
        require(old == data, "different archived output", path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".gz":
        raw = BytesIO()
        with GzipFile(mode="wb", fileobj=raw, mtime=0) as dst:
            dst.write(data)
        data = raw.getvalue()
    with path.open("xb") as out:
        out.write(data)


def word_list(t):
    return tuple(sum(b << j for j, b in enumerate(w)) for w in t.rows())


def key(t):
    """Different keys exclude every signed test permutation and row relabeling."""
    rows = word_list(t)
    return tuple(sorted(bytes(sorted((x ^ y).bit_count() for x in rows)) for y in rows))


def records():
    """Reproduce the complete deterministic candidate stream."""
    # As with the policy replay kernel, retain the native build under work/.
    source = HERE / "seven.cpp"
    exe = ROOT / "work/native" / ("seven-" + digest(source.read_bytes())[:12])
    exe.parent.mkdir(exist_ok=True, parents=True)
    temp = exe.with_suffix(f".{os.getpid()}.bin")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                    str(source), "-o", str(temp)], check=True)
    temp.replace(exe)
    return subprocess.check_output([str(exe), str(KEY), str(DRAWS)])


def control(table, doubles):
    """Split no original class. Match the number of positive answers."""
    target = table.columns[-1].bit_count()
    require(target == 16 and doubles.bit_count() == 14, "specified geometry")
    occupied = Table(table.n, table.columns[:-1])
    pairs = [z for z in occupied.blocks if z.bit_count() == 2]
    require(len(pairs) == 14, "expected 14 doubletons")
    avoid = set(table.columns) | {table.full ^ v for v in table.columns}
    for offset in range(len(pairs)):
        mask = sum((pairs+pairs)[offset:offset+8])
        if mask not in avoid:
            return mask
    raise ValueError("failed to create control")


def verify(a, b):
    """Literal fixed diagnoses, fixed profiles, frequencies and forced values."""
    require(a.columns[:-1] == b.columns[:-1] and a.columns[-1] != b.columns[-1],
            "different common measurements")
    wa, wb = word_list(a), word_list(b)
    require(len(set(wa)) == len(set(wb)) == a.n == b.n == 34, "repeated name")
    for subset in range(128):
        left, right = Counter(w & subset for w in wa), Counter(w & subset for w in wb)
        require(sorted(left.values()) == sorted(right.values()), "batch profile", subset)
        if subset.bit_count() <= 2:
            require(left == right, "labeled law", subset)
        for x, y in zip(wa, wb, strict=True):
            require((left[x & subset] == 1) == (right[y & subset] == 1),
                    "different winners", subset)
    f = [[v.solved for v in Oracle(t).q(3)] for t in (a, b)]
    left, right = map(max, f)
    require(max(x+y for x, y in zip(*f, strict=True)) < left+right, "common opening")
    return left, right


def select(stream, check):
    seen = {key(t) for t in seed_pair("fixed-value")}
    kept = [0, 0]
    counters = Counter()
    rows = []
    cursor = -1
    for line in stream.splitlines():
        candidate, doubles, flips, *columns, left, right = map(int, line.split())
        require(cursor < candidate < DRAWS and len(columns) == 8, "bad stream")
        cursor = candidate
        group = int(left != right)
        counters["candidates"] += 1
        counters["different_optimum"] += group
        if kept[group] >= STRATUM:
            counters["stratum_full"] += 1
            continue
        a = Table(34, columns[:-1])
        b = Table(34, columns[:-2]+columns[-1:])
        if any(len({min(x, t.full ^ x) for x in t.columns} | {0}) != 8 for t in (a, b)):
            counters["invalid_columns"] += 1
            continue
        u, v = key(a), key(b)
        if u == v or u in seen or v in seen:
            counters["distance_collision"] += 1
            continue
        require(verify(a, b) == (left, right), "conflict scores")
        seen.update((u, v))
        c = control(a, doubles)
        for t in (a, b):
            require(c not in t.columns and t.full ^ c not in t.columns, "control duplication")
        kept[group] += 1
        record = (candidate, doubles, flips, left, right, *columns, c)
        rows.append("\t".join(map(str, record)) + "\n")
    require(kept == [STRATUM, STRATUM], "too few pairs")
    data = "".join(rows).encode("ascii")
    save(DEST, data, check)
    return dict(seed=KEY, draws=DRAWS, per_stratum=STRATUM, counts=dict(counters),
                stream=digest(stream), records=digest(data), last=int(rows[-1].split()[0]))


def one_panel(domain, mode, number, seen):
    """One retained instrument per independent seed. No score filter."""
    rng = Random(number)
    for trial in range(1, 513):
        bank = DOMAINS[domain].bank(rng, 16, mode)
        if bank is None:
            continue
        ordinary, extra = _library(bank)
        # Prefer an ordinary physical realization of a duplicated partition.
        available = {**extra, **ordinary}
        keys = sorted(available)
        if len(keys) < 7:
            continue
        for attempt in range(1, 129):
            draw = rng.sample(keys, 7)
            preview = Table(16, tuple(draw))
            if len(preview.blocks) < 16:
                continue
            label = key(preview)
            if label in seen:
                continue
            chosen = [(available[i][0], rng.randrange(2)) for i in draw]
            panel = _panel(bank, chosen)
            table = panel.compile()
            require(key(table) == label, "sampled geometry disagrees")
            seen.add(label)
            return dict(domain=domain, mode=mode, seed=number, bank=trial, attempt=attempt,
                        n=16, width=7, panel=panel.as_dict(), columns={"random": table.columns})
    raise RuntimeError("no fully separated panel", domain, mode, number)


def singles(domain, out, seen, check):
    records = []
    for i in range(PANEL_COUNT):
        mode = "structure" if i % 2 else "mechanism"
        record = one_panel(domain, mode, START[domain]+i, seen)
        records.append(record)
        if i % 32 == 31:
            print(domain, i+1, "distinct panels", flush=True)
    data = "".join(json.dumps(z, sort_keys=True, separators=(",", ":")) + "\n"
                   for z in records).encode("ascii")
    save(out / (domain+".jsonl.gz"), data, check)
    return dict(start=START[domain], size=len(records), decoded=digest(data),
                banks=sum(r["bank"] for r in records),
                largest_bank_count=max(r["bank"] for r in records))


def generate(out, check=False):
    seen = set()
    census = {domain: singles(domain, out, seen, check) for domain in START}
    print("generating the paired challenge", flush=True)
    census["pairs"] = select(records(), check)
    item = (json.dumps(census, sort_keys=True, indent=2)+"\n").encode("ascii")
    save(out / "source.json", item, check)
    print(item.decode("ascii"), end="")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("out", type=Path)
    cmd.add_argument("--check", action="store_true")
    args = cmd.parse_args()
    generate(args.out, args.check)
