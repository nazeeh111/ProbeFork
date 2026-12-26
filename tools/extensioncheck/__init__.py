"""Independent audit of one-copy deployment and Fixed extrapolation."""

import json
from pathlib import Path

from tools.structurecheck import ROOT, digest, logical, require
from tools.structurecheck.__main__ import frozen as inherited_freeze
from tools.unknowncheck.inputs import unique

HERE = Path(__file__).resolve().parent
DESIGN = "f9769d6750ba0480ba5f00cce029e0ab685d3bd0a55f3a526db35c42df52241a"
DEPENDENCIES = "336632ad79fde0b93896faacad2eb96c0df7a188cb7cf5e818569460f6ed9bab"
SOURCE = ROOT / "results/structure"
GROUPS = (
    "plan-fixed",
    "plan-extended",
    "plan-circuit",
    "sample-fixed",
    "sample-extended",
    "sample-circuit",
    "initial",
    "projected",
    "hand",
    "flat",
)


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def freeze():
    require(digest(ROOT / "experiments/extension/PROTOCOL.md") == DESIGN, "protocol drift")
    require(inherited_freeze() == DEPENDENCIES, "upstream replay drift")
    sources = {path.name: digest(path) for path in HERE.glob("*.py")}
    return logical([DESIGN, DEPENDENCIES, sources])
