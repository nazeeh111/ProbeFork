"""Reconstruct the structure study's training policies from circuit descriptions."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = "887f66f8a7663e8caa82505ecef0f2c5a0905ffa204ace8d5d15e8ae7e69286f"
CATALOG = "6271cb254bbd554ad0a085e6daa17d6941911abc70c5a846be47ef31b33f9017"
REFERENCE = ROOT / "results/structure"
TRAINING = REFERENCE / "data/train.jsonl.gz"
SEEDS = tuple(range(27101, 27125))
METHODS = ("plan", "sample")
POOLS = ("circuit", "shuffle", "iid", "fixed")
STEPS = 384
SIZE = 1024
