"""Check the local release, including timing, trial counts, runs and checksums.

The default path uses only the standard library. An alternate evidence folder
can also be checked for completeness and internal consistency after a fresh run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RELEASE = HERE / "evidence"
MANIFEST = HERE / "SHA256SUMS"
COHORTS = dict(optics=(320, 16), circuit=(160, 16), rewire=(128, 16), wide=(96, 22))
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FITS = ("count", "pattern", "row", "frozen")
SENSITIVITY = tuple(
    f"{design}-{method}"
    for design in ("sparse-fixed", "uniform-moving", "sparse-moving")
    for method in ("count", "row")
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_signals(folder, seeds, steps):
    """Require a completed secondary reward audit before accepting a run."""
    summary = folder / "sensitivity/signals.csv"
    check(summary.is_file(), "missing secondary training audit")
    rows = read_table(summary)
    methods = ("uniform-fixed-count", "uniform-fixed-row", *SENSITIVITY)
    check(
        [(int(r["seed"]), f"{r['design']}-{r['group']}") for r in rows]
        == [(s, m) for s in seeds for m in methods],
        "missing or shuffled secondary training audit",
    )
    for r in rows:
        base = r["design"] == "uniform-fixed"
        target = folder if base else folder / "sensitivity"
        mode = r["group"] if base else f"{r['design']}-{r['group']}"
        name = f"{mode}-{r['seed']}.json"
        model = read_json(target / "training" / name)
        refit = read_json(folder / "sensitivity/refit" / name) if base else None
        first = int(r["first_valid"]) if r["first_valid"] else None
        accepted = int(r["valid"])
        check(
            model["first_valid"] == first
            and 0 <= accepted <= steps * 96
            and (first is None) == (accepted == 0)
            and float(r["fit_seconds"]) == model["seconds"]["cpu"]
            and float(r["refit_seconds"]) == (refit["seconds"]["cpu"] if base else 0)
            and (not base or accepted == model["progress"][-1]["valid"]),
            f"inconsistent training audit for {name}",
        )


def fit_totals(directory, modes, seeds, steps):
    count = 0
    episodes = 0
    cpu = 0.0
    for s in seeds:
        deployed = read_json(directory / "deploy" / f"{s}.json")
        if tuple(modes) == FITS:
            deployed_modes = {*FITS, "blind", "initial"}
            check(
                set(deployed) == deployed_modes and deployed["blind"] == deployed["count"],
                f"unexpected ablation at seed {s}",
            )
        else:
            check(set(deployed) == set(modes), f"unexpected deployment at seed {s}")
        for name, deployment in deployed.items():
            temperatures = deployment["params"]["temperatures"]
            heads = deployment["heads"]
            check(
                len(heads) == len(temperatures) == 2
                and all(
                    len(row) == 5
                    and all(
                        math.isclose(v, math.exp(t * i), rel_tol=2e-15, abs_tol=0)
                        for i, v in enumerate(row)
                    )
                    for t, row in zip(temperatures, heads, strict=True)
                ),
                f"invalid normalization at {name}-{s}",
            )
        for mode in modes:
            p = directory / "training" / f"{mode}-{s}.json"
            info = read_json(p)
            cfg = info["config"]
            expected = [1, *range(32, steps, 32), steps]
            check(
                cfg["seed"] == s
                and cfg["mode"] == mode
                and cfg["steps"] == info["progress"][-1]["step"] == steps
                and [x["step"] for x in info["progress"]] == expected
                and cfg["batch"] == 48
                and math.isfinite(info["seconds"]["cpu"])
                and info["seconds"]["cpu"] > 0
                and (mode != "count" or info["initial"] == deployed["initial"]["params"])
                and cfg.get("protocol", cfg.get("parent")) == hash_file(HERE / "PROTOCOL.md")
                and (
                    mode in FITS
                    or cfg["design"]
                    == hash_file(HERE / ("BASIS.md" if mode == "basis" else "SENSITIVITY.md"))
                )
                and info["archive"] == hash_file(p.with_suffix(".npz"))
                and info["weights"]
                == deployed[mode]["params"]
                == info["progress"][-1]["parameters"],
                f"training mismatch at {p}",
            )
            count += 1
            episodes += 2 * steps * cfg["batch"]
            cpu += info["seconds"]["cpu"]
    return dict(fits=count, episodes=episodes, cpu_s=cpu)


def check_updates(folder, seeds):
    """Check the per-fit receipts from the independent analytical reconstruction."""
    rows = read_json(folder / "derivatives.json")
    check(
        [(r["seed"], r["mode"]) for r in rows]
        == [(s, mode) for s in seeds for mode in ("count", "basis")],
        "missing or duplicate update receipt",
    )
    for r in rows:
        base = folder if r["mode"] == "count" else folder / "basis"
        path = base / "training" / f"{r['mode']}-{r['seed']}.npz"
        check(
            r["updates"] == 384
            and r["checkpoints"] == 13
            and r["episodes"] == 36864
            and r["tolerance"] == 1e-8
            and r["matched_archive"] == hash_file(path),
            f"incorrect update receipt at {path}",
        )
    return {key: sum(r[key] for r in rows) for key in ("updates", "checkpoints", "episodes")}


def refit_totals(folder, seeds, steps):
    cpu = 0.0
    for s in seeds:
        for mode in ("count", "row"):
            p = folder / "training" / f"{mode}-{s}.json"
            refit = read_json(folder / "sensitivity/refit" / p.name)
            check(
                refit["seed"] == s
                and refit["mode"] == mode
                and refit["parameters"] == hash_file(p)
                and refit["evidence"] == hash_file(p.with_suffix(".npz")),
                f"refit receipt at {p}",
            )
            cpu += refit["seconds"]["cpu"]
    return dict(fits=2 * len(seeds), episodes=2 * len(seeds) * steps * 96, cpu_s=cpu)


def checked_replays(folder, method_count, seeds, populations):
    lines = (folder / "replay.jsonl").read_text(encoding="utf-8").splitlines()
    replays = [json.loads(x) for x in lines]
    expected = [(s, name) for s in seeds for name in populations]
    check(
        [(x["seed"], x["cohort"]) for x in replays] == expected,
        "missing or shuffled replay",
    )
    for replay in replays:
        s, name = replay["seed"], replay["cohort"]
        systems, n = populations[name]
        path = folder / "evaluation" / f"{name}-{s}.npz"
        check(
            hash_file(path) == replay["sha256"]
            and replay["trials"] == method_count * systems * n * 4
            and replay["decisions"] > 0
            and 0 < replay["claims"] <= replay["trials"],
            f"replay mismatch for {path}",
        )
    return {k: sum(x[k] for x in replays) for k in ("trials", "decisions", "claims")}


def inspect(folder, *, pilot=False):
    seeds = (107,) if pilot else SEEDS
    steps = 8 if pilot else 384
    menus = {"matched": (8, 16)} if pilot else COHORTS
    transfer = menus if pilot else {"optics": COHORTS["optics"]}
    extra = folder / "sensitivity"
    training = dict(
        original=fit_totals(folder, FITS, seeds, steps),
        secondary=fit_totals(extra, SENSITIVITY, seeds, steps),
        repeated=refit_totals(folder, seeds, steps),
    )
    check_signals(folder, seeds, steps)
    deployment = dict(
        original=checked_replays(folder, 6, seeds, menus),
        secondary=checked_replays(extra, 6, seeds, transfer),
    )
    certificate = (folder / "training-check.txt").read_text().splitlines()
    check(
        certificate[-1] == f"{training['original']['episodes']} training reports checked"
        and len(certificate) == training["original"]["fits"] + 1,
        "training referee count",
    )
    if not pilot:
        basis = folder / "basis"
        training["basis"] = fit_totals(basis, ("basis",), seeds, steps)
        deployment["basis"] = checked_replays(basis, 1, seeds, menus)
        for run, base, methods, systems in (
            ("original", folder, (*FITS, "blind", "initial"), menus),
            ("secondary", extra, SENSITIVITY, transfer),
            ("basis", basis, ("basis",), menus),
        ):
            episodes = read_json(base / "episodes.json")
            count = len(systems) * len(methods) * len(seeds) * 4
            check(
                episodes["episodes"] == count
                and episodes["index"] == 0
                and tuple(episodes["systems"]) == tuple(systems)
                and tuple(episodes["seeds"]) == seeds
                and tuple(episodes["policies"]) == methods
                and episodes["hidden_rows"] == list(range(len(seeds))),
                f"device check in {run}",
            )
            deployment[run]["device_replays"] = count
        ranks = read_json(folder / "greedy/rank.json")
        check(
            set(map(int, ranks)) == set(SEEDS)
            and all(row["limit"] == 22 for row in ranks.values()),
            "incomplete entropy check",
        )
        ties = read_json(folder / "ties.json")
        check(all(z["selected"] == min(z["tied"]) for z in ties), "noise tie convention")
        proofs = read_json(folder / "conflict/profiles.json")
        check(
            [z["profiles"] for z in proofs] == [32, 32, 256, 512]
            and all(z["devices"]["verilog"] for z in proofs[:2]),
            "incomplete batch-profile study",
        )
        pairs = read_json(folder / "conflict/paired.json")
        check(
            [p["budget"] for p in pairs] == [3, 4] and all(p["verilog"] for p in pairs),
            "missing circuit cross-check",
        )
        for section, expected in ((folder, 72), (extra, 8), (basis, 8)):
            values = read_table(section / "rates.csv")
            check(
                len(values) == expected
                and len(read_table(section / "seedwise.csv")) == expected * len(seeds),
                f"incomplete evaluation summary at {section}",
            )
            for row in values:
                valid = float(row["valid"])
                unresolved = float(row["unresolved"])
                certified = float(row["certified"])
                check(
                    abs(certified + unresolved - valid) < 1e-12
                    and abs(certified + valid - 1 - float(row["reward"])) < 1e-12,
                    "rate decomposition failed",
                )
    report = dict(training=training, evaluation=deployment)
    if not pilot:
        report["reconstructed"] = check_updates(folder, seeds)
    return report


def inventory():
    # Anchor all local sources, study inputs, external reference values and
    # evidence. Ignore editor files, caches and unrelated project contents.
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.md")) + list(HERE.glob("*.svg"))
    files += [p for p in RELEASE.rglob("*") if p.is_file() and not p.name.startswith(".")]
    files += [PROJECT / "results/datasets" / f"{name}.jsonl.gz" for name in ("matched", *COHORTS)]
    files += [
        PROJECT / "results/paths" / f"{name}-{b}-{arm}.npz"
        for name in COHORTS
        for b in (3, 4)
        for arm in ("left", "right")
    ]
    return "".join(f"{hash_file(p)}  {p.relative_to(PROJECT).as_posix()}\n" for p in sorted(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="a fresh study directory with pilot/ included")
    parser.add_argument("--seal", action="store_true", help="write the first release manifest")
    args = parser.parse_args()
    folder = args.data or RELEASE
    check(not args.seal or folder == RELEASE, "only seal published folder")
    full = inspect(folder)
    pilot = inspect(folder / "pilot", pilot=True)
    seconds = sum(x["cpu_s"] for study in (full, pilot) for x in study["training"].values())
    if folder == RELEASE:
        expected = inventory()
        if args.seal and not MANIFEST.exists():
            with MANIFEST.open("x", encoding="ascii") as f:
                f.write(expected)
        check(
            MANIFEST.read_text(encoding="ascii") == expected,
            "release checksum mismatch",
        )
        print("Verified SHA-256", len(expected.splitlines()), "files")
    print(json.dumps(dict(study=full, pilot=pilot, training_cpu_s=seconds), indent=2))


if __name__ == "__main__":
    main()
