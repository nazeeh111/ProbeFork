"""Recreate complete public draws, private Gumbels and reciprocal assignments."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from tools.strictcheck import records
from tools.strictcheck.population import ROOT, digest, require

FOLDER = ROOT / "results/confirmation"
SEEDS = tuple(range(17001, 17065))
MODES = ("together", "paired", "rotated")
PROTOCOL = "498d68f12d73dd2755ab3c3e25791a142f78df89aab5be53dd3fe0375103e91e"


def plan():
    require(
        digest(ROOT / "experiments/confirmation/PROTOCOL.md") == PROTOCOL,
        "changed confirmation plan",
    )


def schedule(seed, weights, steps=384):
    """Sample ranks from expanded multiplicities and shuffle each priority separately."""
    rng = np.random.Generator(np.random.PCG64(83_000_000 + seed))
    expanded = np.repeat(np.arange(len(weights), dtype="u2"), weights.astype(int))
    require(len(expanded) == 161280, "unexpected training weight")
    count = steps * 48
    ranks = expanded[rng.choice(len(expanded), size=count)]
    orient = rng.integers(2, size=count, dtype="u1")
    rows = rng.integers(16, size=count, dtype="u4")
    order = np.tile(np.arange(5, dtype="u1"), (count, 1))
    for axes in order:
        rng.shuffle(axes)
    noise = rng.gumbel(size=30 * count).astype("f4")
    return {
        "index": ranks.reshape(steps, 48),
        "orientation": orient.reshape(steps, 48),
        "rows": rows.reshape(steps, 48),
        "order": order.reshape(steps, 48, 5),
        "noise": noise.reshape(steps, 48, 2, 3, 5),
    }


def offsets(seed, steps=384):
    rng = np.random.Generator(np.random.PCG64(91_000_000 + seed))
    return 1 + rng.choice(47, size=steps)


def rotations(shift):
    """Pair even slots with shifted odd slots, then explicitly fill the inverse."""
    require(shift.ndim == 1 and ((shift >= 1) & (shift < 48)).all(), "bad offset")
    partners = np.full((len(shift), 96), -1, dtype=np.int64)
    even = np.arange(0, 96, 2)
    for row, d in zip(partners, shift, strict=True):
        odd = np.roll(even + 1, -int(d))
        row[even] = odd
        row[odd] = even
    slots = np.arange(96)
    require(
        (partners >= 0).all()
        and (partners % 2 != slots % 2).all()
        and (partners // 2 != slots // 2).all()
        and (np.take_along_axis(partners, partners, axis=1) == slots).all(),
        "nonreciprocal assignment",
    )
    return partners


def exposure(data, words, draws):
    """All conditions see exactly the same public and hidden inputs."""
    ordered, states = records.stream(data, words, draws, "together")
    ids = ordered[0]
    require(np.array_equal(ids.ravel(), np.arange(ids.size)), "shifted exogenous draw")
    hasher = sha256()
    hashes = []
    for update in zip(*ordered, strict=True):
        for arr in update:
            hasher.update(arr.tobytes())
        hashes.append(hasher.hexdigest())
    return ordered, states, hashes


def regenerate(path, seed, weights, steps):
    """Rebuild the full noise array even though only its digest is stored."""
    draws = schedule(seed, weights, steps)
    shifts = offsets(seed, steps)
    noise_hash = sha256(draws["noise"].tobytes()).hexdigest()
    fields = {k: v for k, v in draws.items() if k != "noise"}
    fields.update(offsets=shifts, noise_sha256=np.asarray(noise_hash))
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(fields), "unexpected schedule fields")
        for name, expected in fields.items():
            value = archive[name]
            require(
                value.dtype == expected.dtype and np.array_equal(value, expected),
                f"seed {seed} schedule differs in {name}",
            )
    return draws, shifts
