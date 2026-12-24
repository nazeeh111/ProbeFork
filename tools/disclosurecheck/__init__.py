"""Independent response, information, and optimization checks for disclosure."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = "c3caecc88a5c9ae1e2098f4fc4918525ddb3cd8e9c225e67dba4a6f7db89ea11"
VIEWS = ("raw", "mask", "counts", "known")


def require(ok, *context):
    if not ok:
        raise ValueError(*context)
