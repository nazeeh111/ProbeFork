"""Independent reconstruction of the learned-selector handoff study."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
MODELS = {"L": "smol", "I": "smol_init", "C": "smol_standard", "O": "smol_ordinary"}
BASELINES = ("classes", "ec2", "rollout", "oracle", "fixed")
FULL = 65535


def require(ok, reason):
    if not ok:
        raise ValueError(reason)
