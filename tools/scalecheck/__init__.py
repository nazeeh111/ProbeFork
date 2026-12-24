"""Independent scale-transfer replay. See README.md for the input contract."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "experiments/run.json"
WEIGHTS = ROOT / "results/weights"
WIDTH, HORIZON, PREFIX = 9, 6, 29
ARMS = ("left", "right")
BOUNDARIES = ("distance", "union")


def require(condition, message):
    if not condition:
        raise ValueError(message)
