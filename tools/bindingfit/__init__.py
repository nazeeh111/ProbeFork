"""Independent replay of the fixed-certificate binding study."""

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "results/binding"
DESIGN = ROOT / "experiments/binding"
STRICT = ROOT / "probefork/data/strict.tsv.gz"
PLAN = "6dbd636f1e6ffa1382eedfb269940a5e051174aab33dca5d9e598d4916ed2eb6"
PROJECTION = "76b14e6db48a46d8bae35d440911b4d84ed8ac09c4a5f7beaa2300e614306af7"
SEEDS = tuple(range(23101, 23117))
VIEWS = ("joint", "marginal", "total")
MODES = (*VIEWS, "sampled", "partner")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, *message):
    if not ok:
        raise ValueError(*message)
