"""Generate the two-device example and check the offline page with Node 18+."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from probefork.domains.optics import intensity
from probefork.pooled import PooledOracle
from probefork.realize import construction, realize
from tools.poolcheck.finite import laws, words
from tools.poolcheck.schedule import serial

HERE = Path(__file__).resolve().parent
PAGE = HERE / "deadline.html"
BLOCK = re.compile(r'(<script id="masks" type="application/json">\n)(.*?)(\n</script>)', re.S)


def inputs(arms):
    a, b = [panel.as_dict() for panel in arms]
    assert a["hypotheses"] == b["hypotheses"]
    assert a["apparatus"] == b["apparatus"] == {"period": 4, "radius": 2}
    assert a["invert"] == b["invert"] == [0] * 6
    assert a["probes"][:-1] == b["probes"][:-1]
    assert [p["probes"][-1]["ref"] for p in (a, b)] == [[0, 2], [0, -2]]
    sites = [h["sites"] for h in a["hypotheses"]]
    assert len(sites) == 24
    assert all(w == 1 and max(abs(x), abs(y)) <= 2 for s in sites for x, y, w in s)
    return {"sites": sites, "detectors": [a["probes"], b["probes"]]}


def states(table, ordered):
    """Enumerate all supports with informative actions, preserving the device order."""
    values = {}

    def best(a, b, h):
        key = a, b, h
        if key not in values:
            if a.bit_count() == b.bit_count() == 1:
                v = 1
            elif h == 0:
                v = 0
            else:
                choices = []
                for j in table.splitters(a):
                    x = a & table.columns[j]
                    choices.append(best(x, b, h - 1) + best(a ^ x, b, h - 1))
                if not ordered or a.bit_count() == 1:
                    for j in table.splitters(b):
                        y = b & table.columns[j]
                        choices.append(best(a, y, h - 1) + best(a, b ^ y, h - 1))
                v = max(choices)
            values[key] = v
        return values[key]

    top = best(table.full, table.full, 9)
    if ordered:
        histograms, _ = laws(words(24, table.columns), 6)
        assert list(serial(histograms, 2))[-1][9] == top
    else:
        assert PooledOracle(table).value(2, 9) * 576 == top
    return [[*k, v] for k, v in values.items()]


def reference(panel):
    raw = panel.as_dict()
    t = panel.compile()
    return {
        "signals": [
            [intensity(raw["apparatus"], h, p) for p in raw["probes"]] for h in raw["hypotheses"]
        ],
        "columns": t.columns,
        "modes": [states(t, ordered) for ordered in (False, True)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="update inline optical data")
    args = parser.parse_args()
    pair = realize(construction("pooled"))
    arms = pair.left, pair.right
    data = inputs(arms)
    html = PAGE.read_text(encoding="utf-8")
    assert len(BLOCK.findall(html)) == 1
    if args.refresh:
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        assert "<" not in payload
        updated = BLOCK.sub(lambda m: m[1] + payload + m[3], html)
        if updated != html:
            PAGE.write_text(updated, encoding="utf-8")
    assert json.loads(BLOCK.search(PAGE.read_text(encoding="utf-8"))[2]) == data
    subprocess.run(
        ["node", str(HERE / "deadline.mjs")],
        input=json.dumps([reference(p) for p in arms], separators=(",", ":")),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
