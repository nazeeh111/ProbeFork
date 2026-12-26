"""Independent deployment replay for measurement under an unknown setting."""

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/unknown"
DATA = ROOT / "results/unknown/data"
PROTOCOL = "db366f9ac5cf01e2dbf72159bd6ab6d80a8e2aba2b9f1032504d814b4a089192"
PUBLIC = "5b21881f5561131fa3f43587dc33c361364bb86451c3d25817d62e416c30ffbe"
TRAIN = "224038a16baa384f90d96fb65ca4d22c29785141df68de698ae09e62574c93b9"
SOURCES = {
    "cohorts.json": "03d9d8fba0e93a921c972b734f406a0e01053f2dd88e8dca28d974fcce4700c1",
    "data.py": "38979c9261effc981b69f53c19c7c4acd9465b14c7b5baf31aafecf15b420168",
    "model.py": "3ecca955ef87b9a31d150fd911325b8bd1f609e4e0691301e52b5a6990352d4c",
    "train.py": "658844d943ee7adc4b01a688eb2d9cf427ecace892851120de3077a8c3130472",
}
SEEDS = tuple(range(25101, 25125))
COHORTS = ("aperture", "phase", "homometry", "rewire", "adder")
GOALS = ("assisted", "specimen", "joint")
CLASSICAL = ("priority", "entropy", "edge", "fixed", "last", "rollout", *GOALS)
SAMPLED = ("own", "informed", "partner")
MODES = ("specimen", "assisted", "joint", "masked", *SAMPLED)
ACTORS = ("initial", "initial_masked", *MODES)


def require(ok, *args):
    if not ok:
        raise ValueError(*args)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pin():
    require(digest(STUDY / "PROTOCOL.md") == PROTOCOL, "study plan")
    require(digest(DATA / "receipt.json") == PUBLIC, "cohort manifest")
    for file, h in SOURCES.items():
        require(digest(STUDY / file) == h, "source changed", file)
    spec = json.loads((STUDY / "cohorts.json").read_bytes())
    require(tuple(spec) == ("train", *COHORTS), "cohort order")
