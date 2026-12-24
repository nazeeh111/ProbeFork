"""Check scheduled draws, row evidence, centered rewards and log hashes.

Each sorted support uses one bit for every five-test response word. The
checker explicitly tracks which words fit the observed bits. No native
simulator, production actor or reference label is used.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools import check_census as census
from tools import check_contexts as checks

from .population import (
    FOLDER,
    MODES,
    PROTOCOL,
    ROOT,
    SEEDS,
    SOURCES,
    arrays,
    digest,
    require,
    training_population,
)

BANK = ROOT / "results/models/smol-bank.npz"
COLUMNS = np.asarray(census.COLUMNS, dtype="u4")


def bank():
    require(digest(BANK) == checks.BANK_HASH, "wrong pretrained vectors")
    return {
        key: value for key, value in checks.archive(BANK).items() if key in ("gate", "base", "norm")
    }


def schedule(folder, weights, seed, steps):
    path = folder / "draws" / f"{seed}.npz"
    draws = arrays(
        path,
        {
            "index": ((steps, 48), "u2"),
            "orientation": ((steps, 48), "u1"),
            "rows": ((steps, 48), "u4"),
            "order": ((steps, 48, 5), "u1"),
            "noise": ((steps, 48, 2, 3, 5), "f4"),
        },
    )
    rng = np.random.Generator(np.random.PCG64(83000000 + seed))
    n = 48 * steps
    # Sample from the expanded list in file order, then shuffle each five-test ordering.
    expanded = np.repeat(np.arange(len(weights)), weights.astype(int))
    ranks = expanded[rng.integers(len(expanded), size=n)]
    faces = rng.integers(2, size=n, dtype="u1")
    cases = rng.integers(16, size=n, dtype="u4")
    order = np.tile(np.arange(5, dtype="u1"), (n, 1))
    for axes in order:
        rng.shuffle(axes)
    gumbels = rng.gumbel(size=n * 30).astype("f4")
    for name, expected in zip(draws, (ranks, faces, cases, order, gumbels), strict=True):
        require(np.array_equal(draws[name].ravel(), expected.ravel()), f"wrong {name} draw")
    return draws


def stream(data, words, draws, mode):
    """Compose ordered episode records directly from (update, slot, side)."""
    steps = len(draws["rows"])
    side = np.arange(96) % 2
    source = (np.arange(steps)[:, None] - (steps // 2 if mode == "apart" else 0) * side) % steps
    position = np.arange(96) // 2
    ids = (96 * source + np.arange(96)).astype("u4")
    require(np.bincount(ids.ravel()).tolist() == [1] * (steps * 96), "lost or repeated episode")
    # Every row/gumbel draw associated with a shifted arm moves together with it.
    ri = (source, position)
    arm = draws["orientation"][ri] ^ side
    select = (draws["index"][ri], arm)
    label = "replaced" if mode == "replaced" else "strict"
    menu = words[label][select]
    row = draws["rows"][ri]
    physical = np.take_along_axis(menu, row[..., None], axis=-1)[..., 0]
    support = np.left_shift(np.uint32(1), menu).sum(2, dtype="u4")
    perm = draws["order"][ri]
    cols = data[label][select]
    ordered = cols[np.arange(steps)[:, None, None], np.arange(96)[:, None], perm]
    noise = draws["noise"][source, position, side].swapaxes(1, 2)
    return (ids, ordered, row, noise), (support, physical, perm)


def read(folder, seed, mode, steps, data, bank):
    stem = folder / "weights" / f"{mode}-{seed}"
    path, log, saved = [stem.with_suffix(x) for x in (".npz", ".jsonl", ".safetensors")]
    pins = {p.name: digest(p) for p in (path, log, saved)}
    logs = [checks.decode(r) for r in log.read_bytes().splitlines()]
    metadata, weights = checks.load_weights(saved, bank)
    alpha = 0.5 if mode in {"restricted", "paired"} else 0.0
    expected = dict(
        study="strict",
        protocol=PROTOCOL,
        mode=mode,
        seed=seed,
        steps=steps,
        stream=83000000,
        alpha=alpha,
        batch=96,
        n=16,
        m=5,
        budget=3,
        lr=0.005,
        cap=1.0,
        entropy=0.005,
        bank=checks.BANK_HASH,
        sources=SOURCES,
        population=sha256(
            b"".join(data[k].tobytes() for k in ("strict", "replaced", "weights", "support"))
        ).hexdigest(),
    )
    require(metadata == expected and logs[0] == dict(config=expected), "unexpected configuration")
    require(
        logs[-1]["archive"] == pins[path.name] and logs[-1]["weights"] == pins[saved.name],
        "run hashes do not agree",
    )
    milestones = sorted({1, steps, *range(32, steps, 32)})
    require([r["step"] for r in logs[1:]] == milestones, "incomplete log")
    obs = arrays(
        path,
        {
            "ids": ((steps, 96), "u4"),
            "tests": ((steps, 96, 3), "i1"),
            "reward": ((steps, 96), "u1"),
            "multiplier": ((steps, 96), "f4"),
            "gradient": ((28033,), "f4"),
        },
    )
    return obs, {r["step"]: r for r in logs[1:]}, weights, pins


def evidence(mode, draws, states, observed, reports):
    """Check every trajectory, without inferring any action from hidden truth."""
    require(np.array_equal(observed["ids"], draws[0]), "wrong exogenous episodes")
    live, truth, permutation = states
    require((np.bitwise_count(live) == 16).all(), "non-unique full words")
    ones = np.uint32(1) << truth
    tests = observed["tests"]
    for t in range(3):
        choice = tests[:, :, t]
        require(((live & ones) != 0).all(), "truth no longer possible")
        done = live == ones
        require(
            np.all(np.where(done, choice == -1, (choice >= 0) & (choice < 5))),
            "early stop or extra test",
        )
        axis = np.take_along_axis(permutation, np.maximum(choice, 0)[..., None], axis=2)[..., 0]
        yes = COLUMNS[axis] & live
        no = live ^ yes
        require(np.all(done | ((yes > 0) & (no > 0))), "constant or repeated test")
        live = np.where((yes & ones) > 0, yes, no)
    require(
        np.array_equal((live == ones).astype("u1"), observed["reward"]), "wrong evidence reward"
    )

    # Derive each advantage using the running scalar and the other reward.
    schedule_hash, trace = sha256(), sha256()
    previous = 0.5
    paired = mode in {"paired", "restricted"}
    window = shots = 0
    for i, reward in enumerate(observed["reward"].astype("f4")):
        center = reward - previous
        subtract = 0.5 * center[np.arange(96) ^ 1] if paired else 0.0
        require(np.array_equal(center - subtract, observed["multiplier"][i]), "credit assignment")
        previous = 0.95 * previous + 0.05 * float(reward.mean())
        for values in draws:
            schedule_hash.update(values[i].tobytes())
        for name in ("tests", "reward", "multiplier"):
            trace.update(observed[name][i].tobytes())
        shots += int(np.count_nonzero(tests[i] >= 0))
        window += 1
        if i + 1 in reports:
            line = reports[i + 1]
            require(
                line["measurements"] == shots
                and line["window"] == window
                and line["episodes"] == 96 * (i + 1)
                and line["exposure"] == schedule_hash.hexdigest()
                and line["trace"] == trace.hexdigest(),
                "stale log counts, exposures or trajectory hashes",
            )
            window = 0
    return dict(
        steps=len(tests),
        episodes=tests.shape[0] * 96,
        measurements=shots,
        successes=int(observed["reward"].sum()),
        trace=trace.hexdigest(),
        exposure=schedule_hash.hexdigest(),
        gradient=sha256(observed["gradient"].tobytes()).hexdigest(),
    )


def audit(folder, pilot=False):
    checks.load_numeric()
    data, words = training_population(folder)
    model_inputs = bank()
    steps = 8 if pilot else 384
    out = []
    for seed in (907,) if pilot else SEEDS:
        rng = schedule(folder, data["weights"], seed, steps)
        rows = {}
        for mode in MODES:
            obs, logs, _, _ = read(folder, seed, mode, steps, data, model_inputs)
            draws, states = stream(data, words, rng, mode)
            metrics = evidence(mode, draws, states, obs, logs)
            rows[mode] = metrics
            out.append(dict(seed=seed, mode=mode, **metrics))
        equal = {rows[m]["exposure"] for m in ("together", "paired", "restricted")}
        require(
            len(equal) == 1 and len({r["exposure"] for r in rows.values()}) == 3,
            "wrong exposure controls",
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.folder, args.pilot), indent=2))
