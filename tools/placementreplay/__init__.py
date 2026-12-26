"""Independent, NumPy-only replay of the instrument-placement experiment."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.unknownreplay import CLASSICAL as BASE
from tools.unknownreplay import COHORTS, ROOT, digest, require

HERE = Path(__file__).resolve().parent
STUDY = ROOT / "experiments/placement"
ARCHIVE = ROOT / "results/placement"
DATA = ARCHIVE / "data"
OLDER = ROOT / "results/unknown"
PLAN = "8e36d69a8d840fcb76b1ebd08891cda8dc8606477382f595605f98eec5018007"
DATA_PLAN = "1f97f613963cef82c682d0a3eacecaa39378ebe4301d06061a62790df4c49ce8"
CATALOG = "9d6cf6c6fe474d18cb6f7b5ac17838c14c5ad11d2d2fb4eac5268520a7f20764"
TRAIN = "05ac0c343595eeb390adfefc15fba900d6f6b55b2e448136de0a938a8ae50a72"
SEEDS = tuple(range(26001, 26025))
BASELINES = tuple("expert" if k == "assisted" else k for k in BASE) + (
    "replan",
    "ordinary_replan",
    "ordinary",
    "guess",
    "potential",
    "shared",
    "hand",
)
FITS = (
    "plan",
    "near",
    "next",
    "masked",
    "assisted",
    "default",
    "net",
    "sample",
    "together",
    "apart",
    "together_rl",
    "apart_rl",
)
SAMPLED = {"sample", "together_rl", "apart_rl"}
METHODS = ("initial", "initial_default", "initial_net", *FITS, "previous")
FIT_CODE = (
    "DATA.md",
    "cohorts.json",
    "generate.py",
    "model.py",
    "train.py",
    "../unknown/model.py",
    "../unknown/train.py",
    "../merge.py",
)
EVAL_CODE = (
    "evaluate.py",
    "references.py",
    "../unknown/evaluate.py",
    "../unknown/references.py",
    "../../tools/unknownavoid/classical.py",
)


def logical(items):
    return sha256(
        json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def fingerprint(x):
    """Bind shape and dtype as well as values, in C index order."""
    require(x.dtype.kind in "uibU", "non-discrete evidence")
    head = f"{x.shape}/{x.dtype.str}/".encode()
    h = sha256(head)
    h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()


def pin():
    require(
        digest(STUDY / "PROTOCOL.md") == PLAN and digest(STUDY / "DATA.md") == DATA_PLAN,
        "source protocols changed",
    )
    path = DATA / "receipt.json"
    require(digest(path) == CATALOG, "catalog fingerprint")
    report = json.loads(path.read_bytes())
    require(
        report["cohorts"] == digest(STUDY / "cohorts.json") and report["plan"] == DATA_PLAN,
        "catalog design",
    )
    require(report["generated"]["train"]["logical"] == TRAIN, "training pool")
    specs = json.loads((STUDY / "cohorts.json").read_bytes())
    require(tuple(specs) == ("train", *COHORTS), "cohort order")
    return report, specs
