"""Whole-aperture resampling, with the study's NumPy draw stream pinned."""

from fractions import Fraction
from hashlib import sha256
from itertools import islice, pairwise
from struct import pack

from . import VIEWS, require

# NumPy 2.5.5 default_rng(141120).bit_generator.state["state"].
STATE = 264569836566366990291613682016335538117
INCREMENT = 210006918040664720957567814852228332225
# Digest of default_rng(141120).integers(0,320,(20000,320)).astype("<u2").tobytes().
INDEX_PIN = "87cd09c246f2ff264a7c52d569150f1849ff8066d8169ede6ddddc7f595b1130"


def indices():
    """Recreate the bounded 32-bit sampler on this one fixed PCG64 stream."""
    state = STATE
    threshold = 2**32 % 320
    while True:
        state = (state * 47026247687942121848144207491837523525 + INCREMENT) % 2**128
        r = state >> 122
        x = (state ^ (state >> 64)) & (2**64 - 1)
        value = ((x >> r) | (x << (64 - r))) & (2**64 - 1)
        for half in (value & (2**32 - 1), value >> 32):
            product = half * 320
            if product & (2**32 - 1) >= threshold:
                yield product >> 32


def bounds(sums, scale):
    """Evaluate linearly interpolated order statistics in exact arithmetic."""
    order = sorted(sums)
    result = []
    for p in (1, 39):
        low, f = divmod((len(sums) - 1) * p, 40)
        value = Fraction((40 - f) * order[low] + f * order[low + 1], 40 * scale)
        result.append(round(float(value), 12))
    return result


def intervals(trials):
    """Each row holds the pooled success counts out of 32, by view."""
    require(len(trials) == 320, "primary group")
    gains = list(zip(*(tuple(y - x for x, y in pairwise(row)) for row in trials)))
    totals = [[], [], []]
    improvements = [[], [], []]
    stream = indices()
    fingerprint = sha256()
    for _ in range(20000):
        ids = tuple(islice(stream, 320))
        fingerprint.update(pack("<320H", *ids))
        for j, vector in enumerate(gains):
            sampled = [vector[i] for i in ids]
            totals[j].append(sum(sampled))
            improvements[j].append(320 - sampled.count(0))
    require(fingerprint.hexdigest() == INDEX_PIN, "resampling matrix")
    return {
        f"{b}-{a}": {"rate": bounds(totals[j], 32 * 320), "improved": bounds(improvements[j], 320)}
        for j, (a, b) in enumerate(pairwise(VIEWS))
    }
