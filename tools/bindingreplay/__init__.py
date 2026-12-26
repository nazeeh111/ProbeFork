"""Independent checks of the fixed-certificate association experiment."""

from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "6dbd636f1e6ffa1382eedfb269940a5e051174aab33dca5d9e598d4916ed2eb6"
SEEDS = tuple(range(23101, 23117))


def require(test, *details):
    if not test:
        raise ValueError(*details)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin():
    require(digest(ROOT / "experiments/binding/PROTOCOL.md") == PROTOCOL, "changed study plan")
