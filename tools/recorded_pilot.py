"""Reproduce the failed single-band matched search that motivated contrast probes."""
from __future__ import annotations

import json
from random import Random

from probefork.domains.recorded import airfoil, records
from probefork.generate import _candidates, _library


def main():
    rng=Random(43)
    report={"domain":"airfoil","difference":False,"seed":43,"groups":128,
            "candidates":16,"ordinary":6,"matched":0,"eligible_bins":[]}
    for _ in range(report["groups"]):
        ids=rng.sample(range(len(records("airfoil"))),16)
        old,extra=_library(airfoil.panel_bank(ids,difference=False))
        report["eligible_bins"].append([len(old),len(extra)])
        report["matched"]+=sum(1 for _ in _candidates(rng,16,6,old,extra))
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
