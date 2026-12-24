"""Decision schedules and design constants, with no dependency on model code."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
COHORTS = json.loads((HERE / "cohorts.json").read_text())
SEEDS = tuple(json.loads((HERE.parent / "run.json").read_text())["seeds"])
LEARNED = {"L": "smol", "I": "smol_init", "C": "smol_standard", "O": "smol_ordinary"}
BASE = ("EEE", "EEX", "EED")
CROSS = tuple("".join(x) for x in product("EL", "EL", "ELX"))
SEEDED = tuple(code for code in CROSS if code not in BASE) + ("ELD", "EIX", "ECX", "EOX")
CLASSICAL = ("classes", "ec2", "rollout", "oracle", "fixed")
BUDGETS = (3, 4)
ARMS = ("left", "right")
N = 16
DRAWS = 20000
RNG = 976121
CONTRASTS = (("ELX", "EEX", "avg"), ("ELX", "LLL", "avg"), ("ELD", "EED", 4))


def require(cond, message):
    if not cond:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def schedule(code, budget):
    """Expand a first / interior / last code to the actual rule at each depth."""
    require(budget in BUDGETS and type(budget) is int, "expected three or four purchases")
    if code in CLASSICAL:
        return "-" * budget
    require(code in (*BASE, *SEEDED), "unknown schedule")
    if code.endswith("D"):
        return code[0] + code[1] * (budget - 3) + "DX"
    return code[0] + code[1] * (budget - 2) + code[2]


def policies(seeds=SEEDS):
    require(seeds and len(seeds) == len(set(seeds)), "empty or duplicate seeds")
    return (*BASE, *(f"{c}:{s}" for s in seeds for c in SEEDED), *CLASSICAL)


def names_for_scores(seeds=SEEDS):
    return tuple(f"{mode}:{s}" for s in seeds for mode in LEARNED.values())


def stages_for(names, budget):
    return [list(schedule(name.split(":")[0], budget)) for name in names]


def path_names():
    for cohort in COHORTS:
        for budget in BUDGETS:
            for arm in ARMS:
                yield f"{cohort}-{budget}-{arm}.npz"


def save_text(path, text, check):
    if path.exists() or check:
        require(path.is_file() and path.read_bytes() == text.encode(), f"changed output {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(text.encode())
