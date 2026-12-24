"""Check the frozen archive inventory before comparing handoff arrays."""

import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from .projections import recompute, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
SOURCE = RESULTS / "paths"
TARGET = RESULTS / "prefix"
LEDGER = RESULTS / "audit/provenance/ledger.json"
DIGEST = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"


def panel_arms(cfg):
    return ("random",) if cfg["kind"] == "ordinary" else ("left", "right", "base", "control")


def study_arms(cfg):
    return ("random",) if cfg["kind"] == "ordinary" else ("left", "right")


def design():
    raw = LEDGER.read_bytes()
    require(sha256(raw).hexdigest() == DIGEST, "different input ledger")
    ledger = json.loads(raw)
    values = []
    for key in ("run.json", "test.json"):
        blob = (ROOT / "experiments" / key).read_bytes()
        require(sha256(blob).hexdigest() == ledger["sources"][key], f"different {key}")
        values.append(json.loads(blob))
    run, spec = values
    require(run["horizons"] == [3, 4] and len(set(run["seeds"])) == 12, "study scope")
    require(spec["optics"]["count"] == 320 and spec["optics"]["n"] == 16, "optics design")
    names = ["entropy", "classes", "ec2", "rollout", "oracle", "fixed"]
    names.extend(f"random:{j}" for j in range(8))
    modes = ["init", run["modes"][0], "smol_init", *run["modes"][1:]]
    names.extend(f"{mode}:{seed}" for seed in run["seeds"] for mode in modes)
    require(len(set(names)) == 158 and names == ledger["policies"], "policy inventory")
    files = {}
    for name, cfg in spec.items():
        for arm in panel_arms(cfg):
            for horizon in run["horizons"]:
                files[f"{name}-{horizon}-{arm}.npz"] = (name, arm, horizon)
    require(len(files) == 76 and files.keys() == ledger["archives"].keys(), "archive inventory")
    require({p.name for p in SOURCE.glob("*.npz")} == files.keys(), "raw archive set")
    return run, spec, names, ledger, files


def panel(data, cfg, cohort, arm, b, names):
    ids = [f"{cohort}-{i:05d}" for i in range(cfg["count"])]
    require(
        data["ids"].tolist() == ids and data["names"].tolist() == names, "policy or system order"
    )
    require(data["traces"].shape == (158, cfg["count"], cfg["n"], b), "incomplete paths")
    m = cfg["m"] + int(arm != "base")
    require(data["columns"].shape == (cfg["count"], m), "unexpected test width")
    h = recompute(data)
    require(np.array_equal(h[names.index("fixed"), :, -1], data["fixed"]), "fixed actor")
    require(np.all(h[names.index("oracle")] == h[0, :, 0, None]), "suboptimal oracle")
    rollout = h[names.index("rollout")]
    require(np.array_equal(rollout[:, -2], rollout[:, -1]), "suboptimal rollout final purchase")
    inventory = {
        "episodes": int(data["live"].size),
        "tests": int((data["traces"] >= 0).sum()),
        "certificates": int(h[:, :, -1].sum()),
    }
    return h, inventory


def verify_target(path, h, ids, names):
    with np.load(path, allow_pickle=False) as z:
        require(sorted(z.files) == ["h", "ids", "names"], f"unexpected fields in {path.name}")
        require(
            np.array_equal(z["ids"], ids) and np.array_equal(z["names"], names),
            f"order at {path.name}",
        )
        actual = z["h"]
        require(
            actual.dtype == np.uint8 and actual.shape == h.shape, f"count format at {path.name}"
        )
        if not np.array_equal(actual, h):
            i, j, t = np.argwhere(actual != h)[0]
            raise ValueError(f"handoff mismatch at {path.name}, {names[i]}, {ids[j]}, t={t}")


def audit(target):
    run, spec, names, ledger, files = design()
    manifest = json.loads((target / "evaluation.json").read_bytes())
    require(manifest["archives"].keys() == files.keys(), "incomplete handoff manifest")
    for key, filename in (("plan", "PREFIX.md"), ("source", "prefix.cpp")):
        blob = (ROOT / "experiments" / filename).read_bytes()
        require(sha256(blob).hexdigest() == manifest[key], f"manifest {key}")
    require(
        {p.name for p in (target / "data").glob("*.npz")} == files.keys(), "handoff archive set"
    )
    all_h = {}
    totals = Counter()
    for file, (name, arm, b) in files.items():
        raw = (SOURCE / file).read_bytes()
        expected = ledger["archives"][file]
        require(sha256(raw).hexdigest() == expected["sha256"], f"different archive {file}")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            data = {key: z[key] for key in z.files}
        h, observed = panel(data, spec[name], name, arm, b, names)
        require(observed == expected["counts"], f"different totals {file}")
        totals.update(observed)
        verify_target(target / "data" / file, h, data["ids"], data["names"])
        metadata = {
            "budget": b,
            "systems": h.shape[1],
            "policies": h.shape[0],
            "episodes": observed["episodes"],
            "source": expected["sha256"],
            "counts": sha256(h.tobytes()).hexdigest(),
        }
        require(metadata == manifest["archives"][file], f"manifest fields at {file}")
        all_h[name, arm, b] = h
    require(totals == ledger["totals"], "unreconciled input totals")
    return run, spec, names, all_h, totals
