"""Coherent diffraction with switchable reference phase and one-bit detectors.

A site (x, y, w) contributes w * (-i)**(u*x + v*y). All four roots are
Gaussian integers. The two quadratures and detector intensity are exact.
"""

from __future__ import annotations

from itertools import product
from random import Random

# Nonzero spatial frequencies modulo four, one per conjugate pair. Both signs
# of the imaginary reference are available, so the reflected pixels add no cuts.
_PIXELS = tuple(
    (u, v) for u, v in product(range(4), repeat=2) if (0, 0) < (u, v) <= (-u % 4, -v % 4)
)
_GRID = tuple(product(range(-2, 3), repeat=2))
_Mask = tuple[tuple[int, int, int], ...]


def _field(sites, u: int, v: int) -> tuple[int, int]:
    phases = [0, 0, 0, 0]
    for x, y, w in sites:
        phases[(u * x + v * y) % 4] += w
    return phases[0] - phases[2], phases[3] - phases[1]


def intensity(apparatus: dict, hypothesis: dict, probe: dict) -> int:
    """Return normalized intensity at one pixel, before thresholding."""
    if apparatus.get("geometry") == "grating":
        # A complete grating cancels all phases except multiples of pi/2.
        # Explicitly sum every site and check that precondition at the pixel.
        p = apparatus["period"]
        if type(p) is not int or p < 4 or p & (p - 1):
            raise ValueError("expected a power-of-two pitch period")
        counts = [0] * p
        for x, y, w in hypothesis["sites"]:
            counts[(probe["u"] * x + probe["v"] * y) % p] += w
        if any(counts[i] != counts[i + p // 2] for i in range(p // 2) if i % (p // 4)):
            raise ValueError("non-quadrature field at this grating detector")
        real = counts[0] - counts[p // 2]
        imag = counts[3 * p // 4] - counts[p // 4]
        a, b = probe["ref"]
        return (real + a) ** 2 + (imag + b) ** 2
    if apparatus["period"] != 4:
        raise ValueError("The calibrated detector requires a four-pitch period")
    real, imag = _field(hypothesis["sites"], probe["u"], probe["v"])
    a, b = probe["ref"]
    return (real + a) ** 2 + (imag + b) ** 2


def measure(apparatus: dict, hypothesis: dict, probe: dict) -> int:
    """Return the physical bit with comparator threshold cut + one half."""
    return int(intensity(apparatus, hypothesis, probe) > probe["cut"])


def describe(apparatus: dict, hypothesis: dict) -> str:
    """Render the mounted mask as rows from high to low y."""
    if apparatus.get("geometry") == "grating":
        return f"{len(hypothesis['sites'])} openings on {apparatus['stripes']} stripes"
    r = apparatus["radius"]
    cells = {(x, y): "#" if w == 1 else "-" for x, y, w in hypothesis["sites"]}
    return "/".join(
        "".join(cells.get((x, y), ".") for x in range(-r, r + 1)) for y in range(r, -r - 1, -1)
    )


def describe_probe(apparatus: dict, probe: dict) -> str:
    a, b = probe["ref"]
    ref = f"{b:+d}i" if b else f"{a}"
    return (
        f"k=({probe['u']},{probe['v']})/{apparatus['period']} reference {ref}  I > {probe['cut']}.5"
    )


def _normalized(mask: _Mask) -> _Mask:
    x0, y0, _ = mask[0]
    return tuple((x - x0, y - y0, w) for x, y, w in mask)


def _inverse(mask: _Mask) -> _Mask:
    return tuple(sorted((-x, -y, w) for x, y, w in mask))


def _direct_sum(rng: Random) -> tuple[_Mask, _Mask] | None:
    # A+B and A-B have Fourier amplitudes F_A F_B and F_A conjugate(F_B)
    # when every site has one representation. Require physically distinct shapes.
    a, b = rng.sample(_GRID, 3), rng.sample(_GRID, 4)
    plus, minus = (
        tuple(sorted((x + s * i, y + s * j, 1) for x, y in a for i, j in b)) for s in (1, -1)
    )
    if len(set(plus)) != 12 or len(set(minus)) != 12:
        return None
    if _normalized(plus) in (_normalized(minus), _normalized(_inverse(minus))):
        return None
    return plus, minus


def _masks(rng: Random, n: int, mode: str) -> list[dict] | None:
    # Sample before selecting any hidden row. Pairs and distractors share area.
    pairs = rng.randint(max(1, n // 8), n // 4)
    count = rng.choice((6, 7, 8))
    flips = rng.choice((1, 2)) if mode == "mechanism" else 0
    masks = []
    seen = set()
    for _ in range(100 * n):
        if mode == "structure":
            pair = _direct_sum(rng)
            if pair is None:
                continue
            mask, twin = pair
        else:
            mask = tuple(
                sorted(
                    (x, y, -1 if i < flips else 1)
                    for i, (x, y) in enumerate(rng.sample(_GRID, count))
                )
            )
            twin = _inverse(mask)
        fields = [_field(mask, u, v) for u, v in _PIXELS]
        signature = tuple(a * a + b * b for a, b in fields)
        if signature in seen:
            continue
        # Each planted pair must be separable by some imaginary reference.
        if pairs and all(b == _field(twin, u, v)[1] for (_, b), (u, v) in zip(fields, _PIXELS)):
            continue
        seen.add(signature)
        masks.append(mask)
        if pairs:
            masks.append(twin)
            pairs -= 1
        if len(masks) == n:
            rng.shuffle(masks)
            return [{"sites": [list(site) for site in m]} for m in masks]
    return None


def _sweep(fields: list[tuple[int, int]], a: int, b: int) -> dict[int, int]:
    """Group hypotheses by their integer intensity for a threshold sweep."""
    bins = {}
    for i, (x, y) in enumerate(fields):
        value = (x + a) ** 2 + (y + b) ** 2
        bins[value] = bins.get(value, 0) | (1 << i)
    return bins


def bank(rng: Random, n: int, mode: str = "train") -> dict | None:
    """Generate a bank of legal detectors, including candidate reference arms."""
    if type(n) is not int or not 8 <= n <= 24:
        raise ValueError("Expected 8 to 24 masks")
    if mode not in ("train", "mechanism", "structure"):
        raise ValueError(f"Unknown optical mode {mode!r}")
    hypotheses = _masks(rng, n, mode)
    if hypotheses is None:
        return None
    base, extra = [], []
    base_bits, extra_bits = [], []
    full = (1 << n) - 1
    for u, v in _PIXELS:
        fields = [_field(h["sites"], u, v) for h in hypotheses]
        for strength in range(4):
            if strength:
                refs = [(0, strength), (0, -strength), (strength, 0), (-strength, 0)]
                probes, bits = extra, extra_bits
            else:
                refs = [(0, 0)]
                probes, bits = base, base_bits
            sweeps = [_sweep(fields, a, b) for a, b in refs]
            # Use the union of thresholds so phase-only comparisons are possible.
            cols = [full] * len(refs)
            cuts = sorted(set().union(*sweeps))
            for cut in cuts[:-1]:
                for i, ((a, b), sweep) in enumerate(zip(refs, sweeps)):
                    cols[i] ^= sweep.get(cut, 0)
                    if cols[i] not in (0, full):
                        probes.append({"u": u, "v": v, "ref": [a, b], "cut": cut})
                        bits.append(cols[i])
    return {
        "domain": "optics",
        "apparatus": {"radius": 4 if mode == "structure" else 2, "period": 4},
        "hypotheses": hypotheses,
        "base": base,
        "extra": extra,
        "bits": base_bits + extra_bits,
    }
