"""Optional integration test of seed-to-mechanism identity.

Unlike the separate optical and split oracle checks in population.py this
calls the original cohort generator. No learner or optimized value is used.
"""

from __future__ import annotations

from hashlib import sha256
import json

from .common import COHORTS, ROOT, SOURCE, canonical, digest, get_pins, records, require


def run(folder=SOURCE):
    from experiments.catalog import example

    get_pins()
    parents = ("experiments/catalog.py", "probefork/generate.py", "probefork/domains/optics.py")
    result = {"source": {p: digest(ROOT / p) for p in parents}}
    configuration = json.loads((ROOT / "experiments/incentives/panels.json").read_text())
    for name, (start, count) in COHORTS.items():
        spec = configuration[name].copy()
        require(
            spec.pop("start") == start and spec.pop("count") == count, "generator configuration"
        )
        h = sha256()
        bank_count = 0
        skipped = 0
        for seed, row in zip(
            range(start, start + count), records(folder / "data" / f"{name}.jsonl.gz"), strict=True
        ):
            generated = example(seed, **spec)
            expected = {k: v for k, v in row.items() if k not in ("id", "config")}
            require(canonical(expected) == canonical(generated), f"unexpected generation {seed}")
            h.update(canonical(generated) + b"\n")
            bank_count += generated["search"]["banks"]
            skipped += generated["search"]["banks"] - 1
        result[name] = dict(
            admitted=count,
            banks=bank_count,
            additional_banks=skipped,
            rows_without_archive_metadata=h.hexdigest(),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
