"""Build and check the standalone raw-readings versus forecasts experiment."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import re
import subprocess

from probefork import Implicit, shared_start

HERE = Path(__file__).resolve().parent
PAGE = HERE / "calibration.html"
DATA = re.compile(r'(<script id="design" type="application/json">\n)(.*?)(\n</script>)', re.S)


def plan(opening, h=()):
    if len(h) == 4:
        return None
    j = shared_start(3, h, opening=opening)
    if j is None:
        return None
    return [j, *(plan(opening, h + ((j, answer),)) for answer in (0, 1))]


def design():
    arms = ("left", "right")
    devices = [Implicit(3, arm) for arm in arms]
    names = [devices[0].unrank(i) for i in range(54)]
    words = []
    for d in devices:
        computed = []
        for name in names:
            measured = d.specimen(name).compile()
            row = measured.rows()[0]
            word = sum(x << j for j, x in enumerate(row))
            if word != d.word(name):
                raise ValueError("grating and symbolic reading disagree")
            computed.append(word)
        words.append(computed)
    return dict(names=names, words=words, trees=[plan(arm) for arm in arms])


def reference():
    arms = [Implicit(3, arm) for arm in ("left", "right")]
    records = []
    for raw in product((-1, 0, 1), repeat=7):
        h = tuple((j, answer) for j, answer in enumerate(raw) if answer >= 0)
        counts = [d.count(h) for d in arms]
        forecasts = [d.branches(h) if size else None for d, size in zip(arms, counts, strict=True)]
        records.append([h, counts, forecasts])
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    data = design()
    content = PAGE.read_text()
    if args.refresh:
        body = json.dumps(data, separators=(",", ":"))
        new, count = DATA.subn(lambda m: m[1] + body + m[3], content)
        if count != 1:
            raise ValueError("expected one data block")
        if new != content:
            PAGE.write_text(new)
    match = DATA.search(PAGE.read_text())
    if match is None or json.loads(match[2]) != data:
        raise ValueError("embedded designs differ from executed instruments")
    subprocess.run(["node", str(HERE / "calibration.mjs")],
                   input=json.dumps(reference()), text=True, check=True)


if __name__ == "__main__":
    main()
