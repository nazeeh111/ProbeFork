"""Helpers for alternative calculations, using public evidence only."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("run verification with Python assertions enabled")

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = RESULTS / "datasets"
REPL = RESULTS / "replication"
REVIEW = RESULTS / "audit/review"
T = ("left", "right")


def compare(path, record, reference):
    if isinstance(record, dict):
        if set(reference) != set(record):
            raise ValueError(f"changed keys at {path}")
        for k in record:
            compare(f"{path}.{k}", record[k], reference[k])
    elif isinstance(record, list):
        for i, (a, b) in enumerate(zip(record, reference, strict=True)):
            compare(f"{path}[{i}]", a, b)
    elif isinstance(record, float) and isinstance(reference, float):
        if not math.isclose(record, reference, rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError(f"changed value at {path}: {record} vs {reference}")
    elif record != reference:
        raise ValueError(f"changed value at {path}: {record} vs {reference}")


def check(name, values):
    def standard(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    actual = json.loads(json.dumps(values, allow_nan=False, default=standard))
    expected = read(REVIEW / (name + ".json"))
    compare(name, actual, expected)
    print(name, "matched the independent estimate", flush=True)


def read(file):
    return json.loads(Path(file).read_text())


def spec(name):
    return read(ROOT / name)


def pin(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(name, folder=DATA):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt") as stream:
        return [json.loads(line) for line in stream]


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def state(path):
    buf = Path(path).read_bytes()
    n = int.from_bytes(buf[:8], "little")
    raw = json.loads(buf[8 : n + 8])
    d = {}
    for name, entry in raw.items():
        if name == "__metadata__":
            continue
        assert entry["dtype"] == "F32"
        a, b = entry["data_offsets"]
        d[name] = np.frombuffer(buf[n + 8 + a : n + 8 + b], dtype="<f4").reshape(entry["shape"])
        assert np.isfinite(d[name]).all()
    return d


def binary(columns, n):
    return (
        (
            np.asarray(columns, dtype=np.uint32)[..., None, :]
            >> np.arange(n, dtype=np.uint32)[:, None]
        )
        & 1
    ).astype(bool)


def bits(masks):
    return (masks @ (1 << np.arange(masks.shape[-1], dtype=np.uint32))).astype(np.uint32)


def replay(columns, paths, *, early=()):
    """Check explicit predictions against accessible evidence. No oracle or project evaluator."""
    k, p, n, b = paths.shape
    table = binary(columns, n)  # system, candidate, probe
    ok = np.ones((k, p, n, n), bool)  # policy, system, truth, candidate
    cell = (table[:, :, None, :] == table[:, None, :, :]).all(-1)
    responses = np.full_like(paths, -1)
    stopped = np.zeros((k, p, n), bool)
    assert (paths >= -1).all() and (paths < columns.shape[-1]).all()
    same_reps = 0
    for t in range(b):
        a = paths[:, :, :, t]
        active = a >= 0
        if (active & stopped).any():
            raise ValueError("continued after stop")
        # Every still viable alternative must choose the same next action as truth.
        if (ok & (a[..., None] != a[:, :, None, :])).any():
            raise ValueError("history leak")
        same_reps += int(ok.sum() - ok.size // n)
        stopped |= ~active
        proposed = table.transpose(0, 2, 1)[np.arange(p)[None, :, None], a]
        response = np.diagonal(proposed, axis1=-2, axis2=-1)
        responses[:, :, :, t] = np.where(active, response, -1)
        agrees = proposed == response[..., None]
        if (active & ~(ok & ~agrees).any(-1)).any():
            raise ValueError("uninformative test")
        ok &= (~active[..., None]) | agrees
    if (cell & ~ok).any():
        raise ValueError("lost possible truth")
    resolved = (cell == ok).all(-1)
    strict = np.ones(k, bool)
    strict[list(early)] = False
    if (stopped[strict] & ~resolved[strict]).any():
        raise ValueError("premature stop")
    kind = np.where(resolved, np.where(ok.sum(-1) == 1, 1, 2), 0)
    return kind, bits(ok), bits(cell), responses, same_reps


def bootstrap(d, draws=10000, seed=81281):
    """Resample all cells at Cartesian product of matched indices."""
    rng = np.random.default_rng(seed)
    m, n = d.shape
    seeds = rng.integers(m, size=(draws, m))
    systems = rng.integers(n, size=(draws, n))
    out = np.empty(draws)
    for i in range(0, draws, 256):
        sl = slice(i, i + 256)
        out[sl] = d[seeds[sl, :, None], systems[sl, None, :]].mean((1, 2))
    return out


def assert_close(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def order():
    run = spec("experiments/run.json")
    labels = ["init", "smol", "smol_init", *run["modes"][1:]]
    return (
        ["entropy", "classes", "ec2", "rollout", "oracle", "fixed"]
        + [f"random:{i}" for i in range(8)]
        + [f"{mode}:{s}" for s in run["seeds"] for mode in labels]
    )


def group(indices, names):
    return {k: [i for i, j in enumerate(names) if j.partition(":")[0] == k] for k in indices}


def pairing(a, b, level):
    d = a - b
    draws = bootstrap(d)
    p = (1 - level) / 2
    lo, hi = np.quantile(draws, [p, 1 - p])
    return dict(
        diff=d.mean(),
        lo=lo,
        hi=hi,
        seeds=len(d),
        systems=d.shape[1],
        level=level,
        favoring_a=int((d.mean(1) > 0).sum()),
        by_seed=d.mean(1),
    )


def check_against_table(row, expected):
    for k, v in expected.items():
        actual = np.fromstring(row[k], sep=" ") if k == "by_seed" else float(row[k])
        assert_close(actual, v)
