"""Fixed experimental design. This module imports no evaluation data."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
PAIRS = RESULTS / "datasets/matched.jsonl.gz"
PROTOCOL = "53b10675de0afc7305609fdff2b67eef9e075d63c658564daa6607181577eb84"
POLICY = "ab6ffb381e2a98bd4f8313d355c497e7861b1e957963122e2214c599de987874"
COHORTS = json.loads((HERE / "cohorts.json").read_text())
SEEDS = tuple(range(18101, 18117))
TRIAL = (408,)
MODES = ("paired", "own", "pooled")
STEPS = 384
BUDGETS = (3, 4)
ARMS = ("left", "right")
CLASSICAL = ("entropy", "classes", "rollout", "fixed", "oracle")
PRIORITY = 1_994_000
DRAWS = 30_000
GENERATOR = 973151
CONTROLS = ("initial", "own", "pooled")
LEVEL = 1 - 0.05 / len(CONTROLS)
PARAMS = 1645


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def design():
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed incidence protocol")
    require(digest(HERE / "policy.py") == POLICY, "changed incidence model")
    require(
        digest(HERE / "cohorts.json")
        == "d40a9bd70f5ef2e26dbb3f11f7e2ae668ecf98885919d97ae51113366bf343f6",
        "changed cohort definitions",
    )
    require(
        digest(PAIRS) == "08e0d6c3f4215b4cff267cfb6b8d020eadfa11b2dbc3ab3e7515dc83a680cebc",
        "changed source population",
    )


def configuration(mode, seed, steps):
    require(
        (seed in SEEDS and steps == STEPS) or (seed in TRIAL and steps == 8),
        "wrong optimization roster",
    )
    require(mode in MODES, "unknown condition")
    return dict(
        seed=seed,
        mode=mode,
        steps=steps,
        parameters=PARAMS,
        pairs=48,
        population=digest(PAIRS),
        protocol=PROTOCOL,
        policy=POLICY,
        budget=list(BUDGETS),
        alpha=0.0 if mode == "own" else 0.5,
        entropy=0.005,
        lr=0.005,
    )
