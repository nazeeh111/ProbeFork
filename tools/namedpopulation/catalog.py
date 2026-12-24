"""Build the support catalog from the six-test census. No model inputs are used."""

import os
import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import NamedTuple

from tools.sixcheck.__main__ import materialize, prescribed
from tools.sixcheck.patterns import candidates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "work" / "sixcheck"
SPECTRUM = HERE.parent / "sixcheck" / "spectrum.txt"
RECORDS = HERE / "records.tsv"
TABLE = ROOT / "results" / "namedsix" / "population.tsv"
HEADER = "n\tweight\tx\ty\tcolumns\tqa\tqb\n"
RAW_HEADER = "pattern\tdoubles\tswaps\n"


class Entry(NamedTuple):
    n: int
    weight: int
    x: int
    y: int
    columns: tuple[int, ...]
    qa: tuple[int, ...]
    qb: tuple[int, ...]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def population_text(entries):
    def csv(numbers):
        return ",".join(map(str, numbers))

    return HEADER + "".join(
        f"{n}\t{weight}\t{x}\t{y}\t{csv(cols)}\t{csv(a)}\t{csv(b)}\n"
        for n, weight, x, y, cols, a, b in sorted(entries)
    )


def records_text(records):
    return RAW_HEADER + "".join(f"{i}\t{d}\t{s}\n" for i, d, s in sorted(records))


def baseline():
    coverage = []
    spectrum = Counter()
    for line in SPECTRUM.read_text().splitlines():
        cells = line.split()
        if cells[0] == "P":
            coverage.append(line)
        elif cells[0] == "S" and int(cells[5]) > 0:
            spectrum[tuple(map(int, cells[1:6]))] += int(cells[6])
    check(len(coverage) == 21 and spectrum.total() == 1608, "six-test baseline changed")
    return coverage, spectrum


def collect_text(output, coverage):
    rows = output.splitlines()
    check([line for line in rows if line.startswith("P ")] == coverage, "placement coverage")
    return records_text(tuple(map(int, line.split())) for line in rows if not line.startswith("P "))


def native(name, text):
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / f"{name}-{os.getpid()}"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            str(HERE / f"{name}.cpp"),
            "-o",
            str(exe),
        ],
        env={**os.environ, "TMPDIR": str(WORK)},
        check=True,
    )
    return subprocess.check_output([str(exe)], text=True, input=text)


def recollect(coverage):
    _, patterns = candidates()
    check(patterns == [line.split()[1] for line in coverage], "different singleton patterns")
    return collect_text(native("collect", "\n".join(patterns) + "\n"), coverage)


def support(rows):
    return sum(1 << word for word in rows)


def inputs(records, coverage):
    pairs = []
    for i, doubles, swaps in records:
        check(1 <= i <= len(coverage), "out-of-range pattern number")
        code = coverage[i - 1].split()[1]
        pairs.append(materialize(code, doubles, swaps))
    return pairs


def words(mask):
    return [w for w in range(64) if mask >> w & 1]


def certificates(rows):
    """A 64-bit signature records exactly which fixed batches isolate each word."""
    names = dict.fromkeys(rows, 0)
    for batch in range(64):
        counts = Counter(w & batch for w in rows)
        for w in rows:
            if counts[w & batch] == 1:
                names[w] |= 1 << batch
    return names


def aligned(x, y):
    """Within each ordinary word, pair equal signatures in increasing reading order."""
    a = sorted(words(x), key=lambda w: (w & 31, w >> 5))
    b = words(y)
    first, second = certificates(a), certificates(b)
    choices = defaultdict(deque)
    for w in b:
        choices[w & 31, second[w]].append(w)
    right = []
    for w in a:
        possible = choices[w & 31, first[w]]
        check(possible, "no alignment preserving named diagnoses")
        right.append(possible.popleft())
    check(len(right) == len(b), "different populations")
    return a, right


def representative(x, y, weight):
    a, b = aligned(x, y)
    columns = tuple(
        sum(((w >> min(j, 5)) & 1) << i for i, w in enumerate(a if j < 6 else b)) for j in range(7)
    )
    return Entry(len(a), weight, x, y, columns, tuple(prescribed(a)), tuple(prescribed(b)))


def reduce_pairs(pairs):
    sends = "".join(f"{support(a)} {support(b)}\n" for a, b in pairs)
    lines = native("orbits", sends).splitlines()
    check(len(lines) == len(pairs), "incomplete orbit response")
    weights = {}
    for line in lines:
        x, y, weight = map(int, line.split())
        check(weights.setdefault((x, y), weight) == weight, "inconsistent orbit weight")
    return sorted(representative(x, y, weight) for (x, y), weight in weights.items())
