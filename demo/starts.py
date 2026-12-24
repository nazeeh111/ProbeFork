"""Rebuild the offline decision tree figure and verify it against physical replay."""

import argparse
import json
import re
import subprocess
from itertools import combinations
from pathlib import Path

from probefork import Oracle
from probefork.domains.optics import intensity
from probefork.realize import construction, realize
from tools.sixcheck.seven import evaluate

HERE = Path(__file__).resolve().parent
PAGE = HERE / "starts.html"
BLOCK = re.compile(r'(<script id="masks" type="application/json">\n)(.*?)(\n</script>)', re.S)


def inputs(arms):
    a, b = [panel.as_dict() for panel in arms]
    assert a["hypotheses"] == b["hypotheses"]
    assert a["apparatus"] == b["apparatus"] == {"period": 4, "radius": 2}
    assert a["invert"] == b["invert"] == [0] * 7
    assert a["probes"][:-1] == b["probes"][:-1]
    assert [p["probes"][-1]["ref"] for p in (a, b)] == [[0, 2], [0, -2]]
    assert [(p["u"], p["v"]) for p in a["probes"]] == [
        (0, 2),
        (2, 0),
        (2, 2),
        (1, 0),
        (1, 1),
        (1, 2),
        (0, 1),
    ]
    sites = [h["sites"] for h in a["hypotheses"]]
    assert len(sites) == 38
    assert all(w == 1 and abs(x) <= 2 and abs(y) <= 2 for s in sites for x, y, w in s)
    return {"sites": sites, "detectors": [a["probes"], b["probes"]]}


def check(arms):
    a, b = (p.compile() for p in arms)
    truth = evaluate(a.n, [*a.columns, b.columns[-1]])
    archived = json.loads((HERE.parent / "tools/sixcheck/seven.json").read_text())
    assert json.loads(json.dumps(truth)) == archived
    results = []
    for key, panel in zip("AB", arms, strict=True):
        device, table = panel.as_dict(), panel.compile()
        oracle = Oracle(table)
        assert [v.solved for v in oracle.q(3)] == truth[key]["forced"]
        assert oracle.fixed(3)[0] == truth["fixed_count"]
        results.append(
            {
                "bits": table.rows(),
                "power": [
                    [intensity(device["apparatus"], h, p) for p in device["probes"]]
                    for h in device["hypotheses"]
                ],
            }
        )
    # Inspect the explanation on the opening page. Every listed target
    # has just one completion after buying 6, shared by both arms.
    for i, pair in ((0, (1, 5)), (36, (4, 5)), (14, (3, 4)), (29, (1, 3))):
        possibles = [
            js
            for js in combinations(range(6), 2)
            if i in truth["best_batches"].get("".join(map(str, (*js, 6))), [])
        ]
        assert possibles == [pair]
    return {"truth": truth, "tables": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="update embedded geometry")
    args = parser.parse_args()
    pair = realize(construction("different-starts"))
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
        html = PAGE.read_text(encoding="utf-8")
    assert json.loads(BLOCK.search(html)[2]) == data
    subprocess.run(
        ["node", str(HERE / "starts.mjs")], check=True, text=True, input=json.dumps(check(arms))
    )


if __name__ == "__main__":
    main()
