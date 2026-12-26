"""Independent occupancy draw and admission replay. No policy imports."""

from __future__ import annotations

from collections import Counter
import os
import subprocess

from . import Entry, HERE, STREAM, check, digest, read, unpack


def distance_key(words):
    """Histogram of Hamming distances around each name, ignoring its index."""
    rows = []
    for center in words:
        counts = Counter((w ^ center).bit_count() for w in words)
        rows.append(tuple(counts[d] for d in range(8)))
    return tuple(sorted(rows))


def exclusions():
    """The previous 34-name value example, written as two sets of words."""
    doubles = (26, 27, 40, 41, 24, 25, 8, 9, 16, 17, 28, 29, 56, 45)
    fixed = (60, 61) + tuple(x + y for x in doubles for y in (0, 64))
    return {distance_key(fixed + side) for side in ((0, 65, 66, 3), (64, 1, 2, 67))}


def control(common, left):
    """The first eligible cyclic window of eight ordinary doubletons."""
    occupied = unpack(common)
    pairs = []
    for x in sorted(set(occupied)):
        name_mask = sum(1 << i for i, site in enumerate(occupied) if site == x)
        if name_mask.bit_count() == 2:
            pairs.append(name_mask)
    check(len(pairs) == 14, "ordinary population")
    for i in range(14):
        candidate = sum(pairs[(i+j) % 14] for j in range(8))
        if all((v ^ candidate).bit_count() not in (0, 34) for v in (*common, left)):
            return candidate
    raise ValueError("no eligible control")


def admit(stream):
    """Apply stratum quotas, distinct cuts, signature exclusions and alignment."""
    used = exclusions()
    count = Counter()
    hits = []
    for line in stream.splitlines():
        i, doubles, changes, *cols, x, y = map(int, line.split())
        check(len(cols) == 8, "candidate fields")
        group = "equal" if x == y else "different"
        count["drawn_" + group] += 1
        if count["kept_" + group] == 96:
            count["full_stratum"] += 1
            continue
        common = tuple(cols[:6])
        twins = [(*common, extra) for extra in cols[6:]]
        if any(len({min(z, ((1 << 34)-1) ^ z) for z in arm} - {0}) < 7 for arm in twins):
            count["invalid"] += 1
            continue
        keys = {distance_key(unpack(side)) for side in twins}
        if len(keys) != 2 or keys & used:
            count["collision"] += 1
            continue
        used.update(keys)
        count["kept_" + group] += 1
        c = control(common, cols[-2])
        hits.append(Entry(i, doubles, changes, x, y, (*cols, c)))
    check(tuple(hits) == read(), "different admitted records")
    return dict(count)


def run(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    source = HERE / "replay.cpp"
    exe = scratch / ("draw-" + digest(source.read_bytes())[:14])
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                    str(source), "-o", str(exe)], check=True)
    replay = subprocess.run([str(exe.resolve())], capture_output=True, check=True)
    check(digest(replay.stdout) == STREAM, "different candidate stream")
    return dict(proposals=40_000_000, seed=240029, eligible=int(replay.stderr),
                stream=STREAM, selection=admit(replay.stdout))
