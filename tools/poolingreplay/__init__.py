"""Independent replay for follow-up aggregation, using NumPy and the standard library."""

from tools.bindingreplay import ROOT, digest, pin as earlier_pin, require

PROTOCOL = "4a1e79549099a7d2ad83119491a127f89e8447c53011e3abd48c14df5efc1d09"
FROZEN = {
    "binding/data.py": "7aea74c189eef644774d7a6745c41715b09fb0724c10d786e2dd4c9dd78f7a92",
    "binding/policy.py": "9272e07ef5967a2b2986300ff857d1ba1bc4fa863c0ac76146fdd2edad73e2b4",
    "binding/train.py": "64942447a1f6d10860891291d419ea1b50cec1d7d10bb57363c7f4d71e69a151",
    "model.py": "58c0f8486a47e569cb7f33b347e1d6210e5e0c7acf5d40f2aeaabaa0cfdcf3fe",
    "train.py": "821d3e553f4205fab849ba9c94142ee184622fbbf234c1f4377f6bfe9a77c69b",
}
POOLS = ("mean", "eligible", "next", "opposite", "max")
MODES = (*POOLS, "sampled", "partner")
SWAPS = (("next", "eligible"), ("next", "opposite"), ("mean", "next"), ("max", "mean"))
REFERENCES = ("random", "entropy", "last", "rollout", "witness", "fixed", "analytic", "shared")
SEEDS = tuple(range(24201, 24225))
VARY = ("circuit", "optics")
CHUNKS = (
    *(f"paired-{i:02}" for i in range(12)),
    *(f"{key}-{i:02}" for key in VARY for i in range(4)),
    *(f"named-{n}" for n in (26, 28, 30, 32, 34)),
)


def native(mode):
    require(mode in MODES, "unrecognized fit", mode)
    return mode if mode in POOLS else "next"


def variants():
    return (
        *(("initial", pool) for pool in POOLS),
        *((key, native(key)) for key in MODES),
        *SWAPS,
    )


def actors(seeds):
    return [f"{mode}:{seed}:{pool}" for seed in seeds for mode, pool in variants()]


def pin():
    earlier_pin()
    folder = ROOT / "experiments"
    require(digest(folder / "pooling/PROTOCOL.md") == PROTOCOL, "changed study plan")
    for key, expected in FROZEN.items():
        path = folder / (key if "/" in key else "pooling/" + key)
        require(digest(path) == expected, "training source drift", key)
