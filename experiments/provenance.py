"""Verify the numerical selection study, or independently regenerate its path ledger.

The default check needs NumPy only. Full replay additionally needs the training
extra and the CPU kernels. No command in this module rewrites evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform

import numpy as np

from .native import CLASSICAL

SPEC = Path(__file__).resolve().parent
RESULTS = SPEC.parent / "results"
LEDGER = Path("audit/provenance/ledger.json")
META = ("columns", "ids", "slot", "q", "cost", "never", "fixed", "subset", "cell")
OUTPUTS = ("names", "traces", "live")
REFERENCES = [*CLASSICAL, *(f"random:{j}" for j in range(8))]
SOURCES = (
    "run.json", "test.json", "catalog.py", "evaluate.py", "train.py", "smol.py",
    "native.py", "kernels.cpp", "audit_runs.py", "provenance.py",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def design():
    """Both specifications are fixed by the original local analysis plan."""
    pins = json.loads((RESULTS / "audit/freeze.json").read_text())["files"]
    digests = {f["path"]: f["sha256"] for f in pins}
    contents = []
    for key in ("run.json", "test.json"):
        raw = (SPEC / key).read_bytes()
        if sha(raw) != digests[f"experiments/{key}"]:
            raise ValueError(f"changed frozen specification {key}")
        contents.append(json.loads(raw))
    return tuple(contents)


def arms(cfg):
    return ("random",) if cfg["kind"] == "ordinary" else ("left", "right", "base", "control")


def roster(run, seeds):
    modes = ["init", *run["modes"]]
    modes.insert(modes.index("smol") + 1, "smol_init")
    return REFERENCES + [f"{mode}:{seed}" for seed in seeds for mode in modes]


def ordered_seeds(run, seeds):
    if not seeds or [s for s in run["seeds"] if s in seeds] != list(seeds):
        raise ValueError("expected a nonempty, ordered subset of the configured seeds")
    return list(seeds)


def filenames(run, spec):
    for name, cfg in spec.items():
        for b in run["horizons"]:
            for arm in arms(cfg):
                yield f"{name}-{b}-{arm}.npz"


def snapshot(results, run, spec):
    """Derive the required input inventory from the plan, never from directory contents."""
    paths = [f"datasets/{name}.jsonl.gz" for name in (*spec, "matched", "unconditioned")]
    paths += [f"oracles/{name}-34.{ext}" for name in spec for ext in ("jsonl.gz", "json")]
    paths += [
        f"weights/{mode}-{seed}.{ext}" for seed in run["seeds"]
        for mode in run["modes"] for ext in ("safetensors", "jsonl")
    ]
    inputs = {key: sha((results / key).read_bytes()) for key in paths}
    for name in spec:
        summary = json.loads((results / f"oracles/{name}-34.json").read_text())
        if (summary["file"] != f"{name}.jsonl.gz" or summary["horizons"] != run["horizons"]
                or summary["source_sha256"] != inputs[f"datasets/{name}.jsonl.gz"]
                or summary["sha256"] != inputs[f"oracles/{name}-34.jsonl.gz"]):
            raise ValueError(f"oracle and catalog identity mismatch for {name}")
    return dict(sources={k: sha((SPEC / k).read_bytes()) for k in SOURCES}, inputs=inputs,
                policies=roster(run, run["seeds"]), schema=1)


def arrays_digest(data, keys, take=slice(None)):
    """Bind array names, types, shapes and values independently of ZIP compression."""
    digest = hashlib.sha256()
    for key in keys:
        a = data[key][take]
        digest.update(canonical([key, a.dtype.str, a.shape]))
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


def blocks(data, run, seeds):
    """One reference block and one complete set of conditions for each training seed."""
    n = len(REFERENCES)
    size = len(run["modes"]) + 2
    result = {"references": arrays_digest(data, OUTPUTS, slice(n))}
    for seed in seeds:
        result[str(seed)] = arrays_digest(data, OUTPUTS, slice(n, n + size))
        n += size
    return result


def load_archive(path):
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        if sorted(f.files) != sorted(META + OUTPUTS):
            raise ValueError(f"unexpected or duplicate array in {path}")
        data = {k: f[k] for k in f.files}
    return data, sha(raw)


def identity(data, run, name, cfg, budget, arm, seeds):
    ordered_seeds(run, seeds)
    file = f"{name}-{budget}-{arm}.npz"
    if budget not in run["horizons"] or arm not in arms(cfg):
        raise ValueError(f"unexpected panel {file}")
    if sorted(data) != sorted(META + OUTPUTS) or data["names"].tolist() != roster(run, seeds):
        raise ValueError(f"incorrect policy or seed order at {file}")
    count, n = cfg["count"], cfg["n"]
    if data["ids"].tolist() != [f"{name}-{i:05d}" for i in range(count)]:
        raise ValueError(f"incomplete, duplicate or misordered systems at {file}")
    shape = (len(data["names"]), count, n)
    if data["traces"].shape != (*shape, budget) or data["live"].shape != shape:
        raise ValueError(f"incorrect budget or trajectory shape at {file}")
    return file


def authenticate(data, ledger, run, name, cfg, budget, arm, seeds):
    """Check an in-memory panel, including a requested diagnostic tranche."""
    file = identity(data, run, name, cfg, budget, arm, seeds)
    record = ledger["archives"][file]
    if arrays_digest(data, META) != record["metadata"]:
        raise ValueError(f"catalog, arm or oracle mismatch at {file}")
    for label, digest in blocks(data, run, seeds).items():
        if record["blocks"][label] != digest:
            raise ValueError(f"unverified policy trajectories at {file}, block {label}")


def validate_ledger(results=RESULTS, path=None):
    run, spec = design()
    path = results / LEDGER if path is None else path
    ledger = json.loads(path.read_text())
    expected = snapshot(results, run, spec)
    if any(ledger.get(k) != v for k, v in expected.items()):
        raise ValueError("study inputs, checkpoint, policy roster or evaluation source changed")
    if set(ledger["archives"]) != set(filenames(run, spec)):
        raise ValueError("incomplete archive inventory")
    return ledger


def totals(entries):
    counts = Counter()
    for item in entries.values():
        counts.update(item["counts"])
    return dict(counts)


def describe(data, digest, run):
    n = data["live"].size
    counts = dict(episodes=n, tests=int((data["traces"] >= 0).sum()),
                  certificates=int((data["live"] == data["cell"]).sum()))
    return dict(sha256=digest, metadata=arrays_digest(data, META),
                blocks=blocks(data, run, run["seeds"]), counts=counts)


def verify(results=RESULTS, path=None):
    run, spec = design()
    ledger = validate_ledger(results, path)
    for name, cfg in spec.items():
        for b in run["horizons"]:
            for arm in arms(cfg):
                file = f"{name}-{b}-{arm}.npz"
                data, digest = load_archive(results / "paths" / file)
                identity(data, run, name, cfg, b, arm, run["seeds"])
                if ledger["archives"][file] != describe(data, digest, run):
                    raise ValueError(f"archive does not match checkpoint replay at {file}")
    if ledger["totals"] != totals(ledger["archives"]):
        raise ValueError("incorrect ledger totals")
    return ledger


def match_oracles(data, rows, budget, arm):
    """Compare the input matrices, scores and costs with the separate oracle records."""
    n, m = data["columns"].shape
    if len(rows) != n:
        raise ValueError("incomplete oracle records")
    for i, row in enumerate(rows):
        t = row["arms"][arm]
        if (data["ids"][i] != row["id"] or row["budget"] != budget
                or row["n"] != data["cell"].shape[1] or len(t["rows"]) != row["n"]
                or data["slot"][i] != row.get("slot", -1)
                or data["fixed"][i] != t["fixed_count"]
                or data["never"][i] != t.get("never", {}).get("count", -1)
                or data["q"][i].tolist() != [t["count"], *t["root_scores"]]
                or data["cost"][i].tolist() != [t["cost"], *t["root_costs"]]):
            raise ValueError(f"oracle record mismatch at {row['id']} {arm}")
        if any(len(word) != m or set(word) - {"0", "1"} for word in t["rows"]):
            raise ValueError("invalid oracle matrix")
        bits = [sum(int(word[j]) << r for r, word in enumerate(t["rows"])) for j in range(m)]
        if bits != data["columns"][i].tolist():
            raise ValueError("mechanism replay mismatch")


def checkpoint_agents(results, run):
    """Restore real weights, check training metadata and recreate both initializations."""
    from safetensors import safe_open

    from .audit_runs import read_log
    from .evaluate import load_agents
    from .train import read_pairs

    data, weights = results / "datasets", results / "weights"
    training = {k: sha(read_pairs(data / (k + ".jsonl.gz"))[1].tobytes())
                for k in ("matched", "unconditioned")}
    for seed in run["seeds"]:
        for mode in run["modes"]:
            stem = f"{mode}-{seed}"
            cfg, _ = read_log(weights, stem, run)
            with safe_open(str(weights / (stem + ".safetensors")), framework="pt") as f:
                metadata = f.metadata()
            source = "unconditioned" if mode == "smol_ordinary" else "matched"
            alpha = 0. if mode in {"standard", "smol_standard", "smol_ordinary"} else run["alpha"]
            if (json.loads(metadata["config"]) != cfg or cfg["tables"] != training[source]
                    or cfg["alpha"] != alpha):
                raise ValueError(f"training metadata mismatch at {stem}")
    return load_agents(weights, run["modes"], run["seeds"])


def publish(path, value):
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != raw:
            raise ValueError(f"incompatible existing file at {path}")
        return
    tmp = path.with_suffix(".pending")
    tmp.write_text(raw)
    tmp.rename(path)


def regenerate(results, progress=None):
    """Rescore against the catalog before touching each saved trajectory array."""
    import torch

    from .catalog import records
    from .evaluate import match_archive, panel
    from .native import OBJECT

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run, spec = design()
    header = snapshot(results, run, spec)
    header["runtime"] = dict(numpy=np.__version__, torch=str(torch.__version__),
                             python=platform.python_version(), machine=platform.machine(),
                             system=platform.system(), threads=torch.get_num_threads(),
                             kernel_sha256=sha(OBJECT.read_bytes()))
    version = sha(canonical(header))
    models = checkpoint_agents(results, run)
    entries = {}
    systems = set()
    for name, cfg in spec.items():
        rows = list(records(results / f"datasets/{name}.jsonl.gz"))
        keys = {r["system"] for r in rows}
        if (len(keys) != cfg["count"] or not systems.isdisjoint(keys)
                or [r["id"] for r in rows] != [f"{name}-{i:05d}" for i in range(cfg["count"])]
                or any(r["n"] != cfg["n"] or set(r["columns"]) != set(arms(cfg)) for r in rows)):
            raise ValueError(f"noncanonical or duplicate systems at {name}")
        systems.update(keys)
        with gzip.open(results / f"oracles/{name}-34.jsonl.gz", "rt", encoding="utf-8") as f:
            oracle_rows = [json.loads(line) for line in f]
        for budget in run["horizons"]:
            batch = [r for r in oracle_rows if r["budget"] == budget]
            for arm in arms(cfg):
                file = f"{name}-{budget}-{arm}.npz"
                path = results / "paths" / file
                saved = None if progress is None else progress / (file + ".json")
                resumed = saved is not None and saved.is_file()
                if not resumed:
                    fresh = panel(rows, arm, budget, models, run["seeds"])
                data, digest = load_archive(path)
                identity(data, run, name, cfg, budget, arm, run["seeds"])
                match_oracles(data, batch, budget, arm)
                entry = describe(data, digest, run)
                receipt = dict(version=version, file=file, entry=entry)
                if resumed:
                    if json.loads(saved.read_text()) != receipt:
                        raise ValueError(f"stale replay progress at {saved}, use a fresh directory")
                else:
                    match_archive(data, fresh, path)
                    if saved is not None:
                        publish(saved, receipt)
                entries[file] = entry
                print(file, "resumed" if resumed else "matched", entry["counts"], flush=True)
    if any(header[k] != v for k, v in snapshot(results, run, spec).items()):
        raise ValueError("study inputs changed during replay")
    if header["runtime"]["kernel_sha256"] != sha(OBJECT.read_bytes()):
        raise ValueError("native library changed during replay")
    for file, entry in entries.items():
        if sha((results / "paths" / file).read_bytes()) != entry["sha256"]:
            raise ValueError(f"archive changed during replay at {file}")
    return dict(**header, archives=entries, totals=totals(entries))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--ledger", type=Path, help="read a ledger outside the default results tree")
    p.add_argument("--replay", action="store_true", help="regenerate every action and terminal set")
    p.add_argument("--progress", type=Path, help="reuse verified receipts from a trusted local run")
    p.add_argument("--write", type=Path, help="create a new ledger only after full replay")
    args = p.parse_args()
    if (args.progress or args.write) and not args.replay:
        p.error("--progress and --write require --replay")
    if args.write and args.ledger:
        p.error("choose either --write or --ledger")
    if args.replay:
        ledger = regenerate(args.results, args.progress)
        if args.write:
            publish(args.write, ledger)
        else:
            expected = validate_ledger(args.results, args.ledger)
            if any(v != expected[k] for k, v in ledger.items() if k != "runtime"):
                raise ValueError("new replay disagrees with the recorded ledger")
    else:
        ledger = verify(args.results, args.ledger)
    print(len(ledger["archives"]), "archives", len(ledger["policies"]), "policies", ledger["totals"])


if __name__ == "__main__":
    main()
