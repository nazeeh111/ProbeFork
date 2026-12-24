"""Independent audit of the six-test transfer and seven-test diagnostic."""

from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SIZES = (26, 28, 30, 32, 34)
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
NEW = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069)
MAIN = (
    "init",
    "smol",
    "smol_init",
    "smol_standard",
    "smol_shuffled",
    "smol_ordinary",
    "smol_summary",
    "smol_frozen",
    "random_bank",
    "grid",
    "paired",
    "standard",
)
STRICT = tuple(
    "strict_" + label
    for label in (
        "initial",
        "together",
        "apart",
        "paired",
        "restricted",
        "replaced",
    )
)
NAMES = (
    "entropy",
    "last",
    *(f"{mode}:{s}" for s in SEEDS for mode in MAIN),
    *(f"{mode}:{s}" for s in NEW for mode in STRICT),
)
RESTRICTED = ("smol_summary", "strict_restricted")
POPULATION = "70cbd7ad77b80924a95cc5dfca8415ed1e6872525bf98628b93e211a0a45b4c0"
WITNESS = ROOT / "tools/sixcheck/seven.json"
PINS = {
    "experiments/namedsix/PROTOCOL.md": "f64172ff9c0565f3c652c52749ee1b5e880904f583cca2a7c51d0b268cd676a5",
    "experiments/strict/PROTOCOL.md": "b04edbdb789b95d05c4fca538d3f00e02c28abd4028a8e3f217b2ac4dd318e8e",
    "experiments/kernels.cpp": "27c8772e58947fbca1cfee57f9bcd076c9b138d73e429662e50e3f79bea7f455",
    "experiments/run.json": "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99",
    "tools/sixcheck/seven.json": "416a1939bba025d4e54551849a06994a05bab6c1c3d125c09281282885cf7088",
}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_inputs():
    for path, expected in PINS.items():
        require(digest(ROOT / path) == expected, f"changed design input {path}")
