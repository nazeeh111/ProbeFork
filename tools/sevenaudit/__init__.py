"""Independent finite checks of the 34-name, seven-test split."""

from __future__ import annotations

from dataclasses import dataclass
from gzip import decompress
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "probefork/data/seven.tsv.gz"
RECORDS = "2a6e6577e82554bde80d686cbf60c0f6bbea3d33a73ff27c4c3b0a26d2f3ab74"
STREAM = "9b30af795c5289165ba7d7a6bc35eea98fef9dd0d50d4d6853a7efb749e9b41c"


def check(ok, *details):
    if not ok:
        raise ValueError(*details)


def digest(blob):
    return sha256(blob).hexdigest()


@dataclass(frozen=True)
class Entry:
    draw: int
    pairs: int
    switches: int
    left: int
    right: int
    columns: tuple[int, ...]

    def arms(self):
        return tuple(unpack((*self.columns[:6], c)) for c in self.columns[6:])

    def line(self):
        fields = (self.draw, self.pairs, self.switches, self.left, self.right, *self.columns)
        return "\t".join(map(str, fields)) + "\n"


def unpack(columns):
    """Decode column integers to one full low-bit-first word per row."""
    check(all(type(c) is int and 0 < c < (1 << 34)-1 for c in columns), "column range")
    return tuple(sum(((col >> i) & 1) << j for j, col in enumerate(columns))
                 for i in range(34))


def read(raw=None):
    if raw is None:
        raw = decompress(SOURCE.read_bytes())
    check(digest(raw) == RECORDS, "unexpected input contents")
    rows = []
    for line in raw.splitlines():
        values = list(map(int, line.split(b"\t")))
        check(len(values) == 14, "field count")
        rows.append(Entry(*values[:5], tuple(values[5:])))
    check(len(rows) == 192 and sum(r.left == r.right for r in rows) == 96, "strata")
    check(all(a.draw < b.draw for a, b in zip(rows, rows[1:])), "order")
    check(raw == "".join(r.line() for r in rows).encode("ascii"), "format")
    return tuple(rows)
