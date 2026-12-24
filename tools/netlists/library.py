"""Enumerate the externally detectable response classes over every input vector."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import NamedTuple

from .devices import DESIGNS, N, Network, device, require


class Fault(NamedTuple):
    signal: str
    site: int
    stuck: int

    def mechanism(self):
        return dict(site=self.site, stuck=self.stuck)


@dataclass
class Library:
    chip: Network
    words: list[tuple[bytes, ...]]
    aliases: list[list[Fault]]

    def manifest(self):
        return dict(
            inputs=16,
            outputs=len(self.chip.outputs),
            vectors=N,
            circuit=self.chip.apparatus(),
            external_wires=self.chip.outputs,
            classes=[
                dict(
                    aliases=[f._asdict() for f in group],
                    responses_sha256=sha256(b"".join(words)).hexdigest(),
                )
                for group, words in zip(self.aliases, self.words, strict=True)
            ],
        )

    def nominal(self):
        return self.words[0]


def build(name):
    chip = device(name)
    limit = 1 << 13

    def pack(f):
        return tuple(v.to_bytes(limit, "little") for v in chip.truth(f.site, f.stuck))

    healthy = Fault("healthy", chip.one, 1)
    grouped = {pack(healthy): [healthy]}
    for signal, site in chip.names.items():
        for bit in (0, 1):
            f = Fault(signal, site, bit)
            grouped.setdefault(pack(f), []).append(f)
    require(len(grouped) >= 16, "too few detectable classes")
    return Library(chip, list(grouped), list(grouped.values()))


def code(response, vector):
    return (response[vector // 8] >> (vector % 8)) & 1


def response(columns, vector):
    return sum(code(y, vector) << i for i, y in enumerate(columns))


def expected(name, vector):
    if name == DESIGNS[0]:
        selector = max(0, vector.bit_length() - 1)
        return int(bool(vector)) | (selector << 1) | (1 << (5 + selector))
    a, b = vector % 256, vector // 256
    return a + b if name.startswith("add") else a * b


def diagnostics(lib):
    chip = lib.chip
    total = maximum = changed = 0
    for v in range(N):
        diff = abs(expected(chip.name, v) - response(lib.nominal(), v))
        total += diff
        maximum = max(diff, maximum)
        changed += int(diff != 0)
    if chip.name in (DESIGNS[0], DESIGNS[1], DESIGNS[3]):
        require(total == 0, "nominal implementation mismatch")
    return dict(
        vectors=N,
        deviations=changed,
        mae=total / N,
        maximum=maximum,
        named_signals=len(chip.names),
        external_classes=len(lib.words),
        ineffective=len(lib.aliases[0]) - 1,
        detectable_aliases=sum(len(a) - 1 for a in lib.aliases[1:]),
    )


def choose(rng: Random, lib: Library):
    """One nominal candidate and fifteen physically distinguishable faults."""
    keys = [0, *rng.sample(range(1, len(lib.words)), 15)]
    rng.shuffle(keys)
    faults = [lib.aliases[g][0] if not g else rng.choice(lib.aliases[g]) for g in keys]
    return keys, faults


def candidates(lib, keys, rng):
    """Build distinct one-bit cuts, preserving the original pin and stimulus."""
    stimuli = list(range(1)) + [1 << i for i in range(16)] + [N - 1] + rng.sample(range(N), 96)
    rng.shuffle(stimuli)
    full = (1 << len(keys)) - 1
    pins = list(range(len(lib.chip.outputs)))
    rng.shuffle(pins)
    base, pools = {}, {}
    for pin in pins:
        outputs = [lib.words[g][pin] for g in keys]
        pool = {}
        for vector in stimuli:
            col = response(outputs, vector)
            if col == 0 or col == full:
                continue
            key = min(col, full - col, key=lambda x: (x.bit_count(), x))
            entry = (dict(vector=vector + (1 << 16), wire=lib.chip.outputs[pin]), int(key != col))
            base.setdefault(key, entry)
            pool.setdefault(key, entry)
        pools[pin] = pool
    return base, pools
