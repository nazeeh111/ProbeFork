"""Independent training reconstruction for hidden-setting control."""

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/unknown"
DEFAULT = ROOT / "results/unknown"
DATA = DEFAULT / "data/train.jsonl.gz"
PLAN = "db366f9ac5cf01e2dbf72159bd6ab6d80a8e2aba2b9f1032504d814b4a089192"
TRAIN = "2326cb749788997ab39ec9c29a0d41a0df9260c0e9f4cbed5feb270e2a4b7c8f"
SEEDS = tuple(range(25101, 25125))
EXACT = ("specimen", "assisted", "joint", "masked")
SAMPLED = ("own", "informed", "partner")
METHODS = EXACT + SAMPLED


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, *message):
    if not ok:
        raise ValueError(*message)


def target(method):
    require(method in METHODS, "unknown credit type", method)
    if method in ("assisted", "informed"):
        return 1
    return 2 if method == "joint" else 0
