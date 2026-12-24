"""Build a file-level receipt for seven fresh fits against the archived records."""

import hashlib
import json
from pathlib import Path

import numpy as np


def run(D: Path):
    numkeys = numarrays = numfiles = numequal = 0

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    def normalized(path):
        nonlocal numkeys
        with np.load(path, allow_pickle=False) as archive:
            fields = {}
            for key in sorted(archive):
                x = archive[key]
                assert x.dtype.kind in "biuf" and np.all(np.isfinite(x))
                fields[key] = [x.dtype.str, list(x.shape), sha(x.tobytes(order="C"))]
            numkeys += len(fields)
        return sha(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def compare(original, fresh):
        nonlocal numfiles, numequal, numarrays
        a = sha(original.read_bytes())
        b = sha(fresh.read_bytes())
        detail = dict(archive_sha256=a, refit_sha256=b, byte_equal=a == b)
        if original.suffix == ".npz":
            u, v = normalized(original), normalized(fresh)
            assert u == v, original
            detail["common_array_digest"] = u
            numarrays += 1
        else:
            assert a == b, original
        numfiles += 1
        numequal += int(a == b)
        return detail

    raw = Path("results/pooled-ppo")
    receipts = {}
    for folder in sorted(raw.glob("*-*")):
        other = D / "reruns" / folder.name
        paths = [*sorted(folder.glob("*.npz")), folder / "summary.json"]
        assert len(paths) == 10
        for p in paths:
            receipts[str(p)] = compare(p, other / p.name)
    single = Path("results/sb3/rollouts.json")
    receipts[str(single)] = compare(single, D / "reruns/single/rollouts.json")
    assert numfiles == 61 and numarrays == 54 and numkeys % 2 == 0
    totals = dict(
        fits=7,
        compared=numfiles,
        raw_byte_equal=numequal,
        raw_json_equal=numfiles - numarrays,
        archives_numerically_equal=numarrays,
        numeric_fields_equal=numkeys // 2,
    )
    print(totals)
    (D / "archive-comparison.json").write_text(
        json.dumps(dict(totals=totals, files=receipts), indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
