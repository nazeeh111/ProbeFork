"""Compare a new study directory with all declared outputs of the reference study.

Strict same-runtime check. Checkpoint headers may change field order. ZIP
and gzip containers may differ. Recorded durations may change. Numerical
values, array types, actions, optimizer diagnostics and CSV scores may not.
Verify the source release separately with tools.evidence.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

from .study import PLAN, SPEC, RELEASE, validate_destination, digest

READERS = ("readers", "witness")
BANKS = ("smol", "qwen", "smol-rich", "qwen-rich")
SCORES = ("policies", "seedwise", "pairs", "impact", "contrasts", "upgrade")
REPORTS = ("confusion", "reports", "report_intervals", "calibration", "bins")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def different(a, b):
    if a.samefile(b):
        raise ValueError(f"expected a separate file for {a}")


def compare_npz(a, b, event="live"):
    different(a, b)
    h = sha256()
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        if (
            sorted(x.files) != sorted(y.files)
            or event not in x.files
            or len(set(x.files)) != len(x.files)
        ):
            raise ValueError(f"unexpected members {b}")
        for key in sorted(x.files):
            u, v = x[key], y[key]
            if u.dtype != v.dtype or u.shape != v.shape or u.tobytes() != v.tobytes():
                raise ValueError(f"array mismatch for {key} in {b}")
            h.update(canonical([key, u.dtype.str, u.shape]))
            h.update(u.tobytes())
            if key == event:
                events = u.size
    return dict(arrays=h.hexdigest(), entries=events, reference=digest(a), replay=digest(b))


def compare_csv(a, b, timed=False):
    different(a, b)

    def values(path):
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            columns = tuple(reader.fieldnames or ())
            if not columns or len(set(columns)) != len(columns):
                raise ValueError(f"unexpected header {path}")
            rows = list(reader)
        if not rows or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"bad CSV shape {path}")
        if timed:
            for row in rows:
                for key in ("cpu_s", "wall_s"):
                    secs = float(row.pop(key))
                    if not np.isfinite(secs) or secs < 0:
                        raise ValueError(f"bad time {path}")
        return columns, rows

    x, y = values(a), values(b)
    if x != y:
        raise ValueError(f"CSV mismatch for {b}")
    return dict(
        rows=len(x[1]),
        fields=sha256(canonical(x)).hexdigest(),
        reference=digest(a),
        replay=digest(b),
    )


def archive_names(*, text=False):
    spec = json.loads((SPEC / "test.json").read_text(encoding="utf-8"))
    for name, cfg in spec.items():
        if text and cfg["n"] != 16:
            continue
        arms = ["random"] if cfg["kind"] == "ordinary" else ["left", "right", "base", "control"]
        for h in PLAN["horizons"]:
            for arm in arms:
                yield f"{name}-{h}-{arm}.npz"


def archives(dest, folder, *, text=False, event="live"):
    expected = list(archive_names(text=text))
    results = {}
    for root in (RELEASE, dest):
        if sorted(f.name for f in (root / folder).glob("*.npz")) != sorted(expected):
            raise ValueError(f"archive roster mismatch for {root / folder}")
    for name in expected:
        results[name] = compare_npz(RELEASE / folder / name, dest / folder / name, event)
    return dict(total=sum(r["entries"] for r in results.values()), panels=results)


def tables(dest, folder, names):
    return {
        n: compare_csv(
            RELEASE / folder / f"{n}.csv",
            dest / folder / f"{n}.csv",
            timed=n in ("training", "text_training"),
        )
        for n in names
    }


def reader_fit(a, b, seed):
    from experiments.refit import tensors

    different(a, b)
    x, y = a.with_suffix(".json"), b.with_suffix(".json")
    different(x, y)
    log = json.loads(x.read_bytes())
    if log["seed"] != seed or canonical(log) != canonical(json.loads(y.read_bytes())):
        raise ValueError(f"reader training history mismatch for {b}")
    h = tensors(a)
    if tensors(b) != h:
        raise ValueError(f"reader weights mismatch for {b}")
    return dict(
        seed=seed,
        steps=log["steps"],
        windows=len(log["log"]),
        canonical_history=sha256(canonical(log)).hexdigest(),
        tensors=h,
        original_log=digest(x),
        regenerated_log=digest(y),
        reference=digest(a),
        replay=digest(b),
    )


def readers(dest, kind):
    weights = {}
    for s in PLAN["seeds"]:
        f = f"reader-{s}.safetensors"
        weights[f] = reader_fit(RELEASE / kind / f, dest / kind / f, s)
    prefix = "" if kind == "readers" else "witness-"
    paths = archives(dest, prefix + "reports", event="accepted")
    return dict(weights=weights, reports=paths, tables=tables(dest, prefix + "tables", REPORTS))


def selector(dest, *, text):
    from experiments.refit import compare

    if text:
        base = Path("text")
        modes = [f"{bank}-{mode}" for bank in BANKS for mode in ("paired", "standard")]
    else:
        from experiments.provenance import verify

        verify(dest)
        base = Path()
        modes = PLAN["modes"]

    weights = {}
    for s in PLAN["seeds"]:
        for mode in modes:
            stem = f"{mode}-{s}"
            values = compare(RELEASE / base / "weights", dest / base / "weights", stem)
            weights[stem] = {k: v for k, v in values.items() if k not in ("wall_s", "cpu_s")}
    paths = archives(dest, base / "paths", text=text)
    metrics = tables(dest, base / "tables", SCORES)
    metrics.update(tables(dest, "tables", ["text_training" if text else "training"]))
    result = dict(weights=weights, paths=paths, tables=metrics)
    if text:
        logits = {}
        for bank in BANKS:
            key = base / "logits" / f"{bank}.npz"
            logits[bank] = compare_npz(RELEASE / key, dest / key, event="names")
        result["logits"] = logits
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("readers", "main", "text", "all"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = validate_destination(a.output)
    import safetensors
    import torch

    torch.set_num_threads(1)
    report = dict(
        schema=1,
        stage=a.stage,
        machine=platform.machine(),
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
        safetensors=safetensors.__version__,
        original_plan=digest(SPEC / "run.json"),
        comparator=digest(Path(__file__)),
    )
    if a.stage in ("main", "all"):
        report["main"] = selector(out, text=False)
    if a.stage in ("readers", "all"):
        for kind in READERS:
            report[kind] = readers(out, kind)
    if a.stage in ("text", "all"):
        report["text"] = selector(out, text=True)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
