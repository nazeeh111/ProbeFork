"""Pin original fit and deployment inputs and the exact files from this replay."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/"results/placement"
COHORTS = ("aperture", "phase", "homometry", "rewire", "adder")


def hashes(paths, base):
    values = {}
    for path in paths:
        with path.open("rb") as stream:
            values[path.relative_to(base).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return values


def record(folder):
    inputs = [Path(__file__).with_name("PROTOCOL.md"), ROOT/"probefork/depth.py"]
    inputs += [STUDY/f"fit/{actor}-{seed}.npz"
               for actor in ("plan", "sample", "next") for seed in range(26001, 26025)]
    inputs += [STUDY/f"deployment/{key}.npz" for key in COHORTS]
    planned = ["checks.json", "copies.csv", "copies-seeds.csv", "depth.csv"]
    planned += [f"depth-{k}.npz" for k in range(2, 6)]
    planned += [f"labels-{d}.npz" for d in (1, 2, 4, 16)]
    posthoc = ["branches.csv", "shared-costs.csv"]
    return dict(inputs=hashes(inputs, ROOT),
                planned=hashes([folder/x for x in planned], folder),
                followup=hashes([folder/x for x in posthoc], folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"results/refinement")
    parser.add_argument("--write", action="store_true", help="create a new record exclusively")
    args = parser.parse_args()
    path = args.folder/"manifest.json"
    data = record(args.folder)
    if args.write:
        with path.open("x", encoding="utf-8") as out:
            out.write(json.dumps(data, sort_keys=True, indent=2)+"\n")
    if json.loads(path.read_bytes()) != data:
        raise ValueError("source or evidence file mismatch")
    print("Verified SHA-256 digests for", sum(map(len, data.values())), "files.")


if __name__ == "__main__":
    main()
