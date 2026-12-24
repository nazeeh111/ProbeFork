"""One-bit comparisons of actual archived wind-tunnel and infrared readings.

These tasks identify a row of a fixed empirical library. No independent
repeat measurement, noise distribution or extrapolation is assumed.
"""

from __future__ import annotations

import csv
from decimal import Decimal
from functools import cache
from importlib.resources import files
from itertools import pairwise
from random import Random


def exact(text, scale):
    x = Decimal(text) * scale
    if not x.is_finite() or int(x) != x:
        raise ValueError("unexpected measurement resolution")
    return int(x)


@cache
def records(domain):
    folder = files("probefork").joinpath("data", "recordings")
    if domain == "airfoil":
        channels = (800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300)
        rows = {}
        with folder.joinpath("airfoil.dat").open(encoding="ascii") as f:
            for line in f:
                frequency, *labels, y = line.split()
                spectrum = rows.setdefault(tuple(labels), {})
                if int(frequency) in spectrum:
                    raise ValueError("duplicate observation")
                spectrum[int(frequency)] = exact(y, 1000)
        return tuple(
            (key, tuple(values[c] for c in channels))
            for key, values in rows.items()
            if all(c in values for c in channels)
        )
    if domain == "iras":
        with folder.joinpath("iras.csv").open(encoding="ascii", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header[10:] != [
                f"{band}-band-flux_{i + 1}"
                for band, n in (("blue", 44), ("red", 49))
                for i in range(n)
            ]:
                raise ValueError("unrecognized spectral channels")
            return tuple(((r[0],), tuple(exact(y, 10**6) for y in r[10:])) for r in reader)
    raise ValueError("unknown recording")


class Library:
    def __init__(self, domain):
        self.domain = domain

    @staticmethod
    def measure(apparatus, hypothesis, probe):
        i = probe["channel"]
        values = hypothesis["values"]
        if (
            type(i) is not int
            or not 0 <= i < len(values)
            or type(values[i]) is not int
            or type(probe["twice_cut"]) is not int
        ):
            raise ValueError("invalid recorded measurement")
        j = probe["minus"]
        if j is not None and (
            type(j) is not int or not 0 <= j < len(values) or type(values[j]) is not int
        ):
            raise ValueError("invalid difference channel")
        return int(2 * (values[i] - (0 if j is None else values[j])) > probe["twice_cut"])

    @staticmethod
    def describe(apparatus, hypothesis):
        return " / ".join(hypothesis["source"])

    @staticmethod
    def describe_probe(apparatus, probe):
        c = apparatus["channels"][probe["channel"]]
        if probe["minus"] is not None:
            c += " minus " + apparatus["channels"][probe["minus"]]
        t = probe["twice_cut"] / (2 * apparatus["scale"])
        return f"{c} > {t:g}"

    def panel_bank(self, ids, *, difference=True):
        source = records(self.domain)
        hs = [dict(source=list(source[i][0]), values=list(source[i][1])) for i in ids]
        if self.domain == "airfoil":
            channels = [
                f"{x} Hz" for x in (800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300)
            ]
            setup = dict(scale=1000, channels=channels, ordinary=6)
        else:
            channels = [
                f"{band} {i + 1}" for band, n in (("blue", 44), ("red", 49)) for i in range(n)
            ]
            setup = dict(scale=10**6, channels=channels, ordinary=44)
        base, extra, bits = [], [], []
        for j in range(len(channels)):
            # Wind-tunnel comparisons use within-band pairs. Spectra use
            # adjacent channels within a single detector array.
            if difference:
                start = 0 if j < setup["ordinary"] else setup["ordinary"]
                if self.domain == "iras":
                    start = max(j - 1, start)
                refs = range(start, j)
            else:
                refs = (None,)
            for i in refs:
                readings = [h["values"][j] - (0 if i is None else h["values"][i]) for h in hs]
                order = sorted(set(readings))
                for low, high in pairwise(order):
                    q = dict(channel=j, minus=i, twice_cut=low + high)
                    (base if j < setup["ordinary"] else extra).append(q)
                    bits.append(sum((2 * y > low + high) << k for k, y in enumerate(readings)))
        return dict(
            domain=self.domain, apparatus=setup, hypotheses=hs, base=base, extra=extra, bits=bits
        )

    def bank(self, rng: Random, n, mode):
        if mode != "train":
            raise ValueError("the recorded libraries have one domain per archive")
        return self.panel_bank(rng.sample(range(len(records(self.domain))), n))


airfoil = Library("airfoil")
iras = Library("iras")
