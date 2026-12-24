"""Recompute each exported detector directly in the power-of-two cyclotomic basis."""

from __future__ import annotations

from collections import Counter

from probefork.implicit import Implicit, ImplicitEpisode
from tools.highstarts.construction import rows

from . import ARMS, check
from .large import Reference


def readings(export):
    """For pitch p, reduce z**(p/2) = -1 before extracting quadratures."""
    check(export["domain"] == "optics" and len(export["hypotheses"]) == 1, "not one optical mask")
    hardware = export["apparatus"]
    p, bands = hardware["period"], hardware["stripes"]
    check(
        hardware["geometry"] == "grating"
        and p >= 4
        and not p & (p - 1)
        and bands % 4 == 0
        and p >= bands // 4,
        "invalid grating",
    )
    sites = export["hypotheses"][0]["sites"]
    check(len(sites) == p * bands, "wrong grating area")
    slots = set()
    for x, y, w in sites:
        check(
            type(x) is type(y) is type(w) is int and 0 <= x < p * bands and 0 <= y < p and w == 1,
            "non-binary or off-mask opening",
        )
        slots.add((x // p, y))
    check(len(slots) == len(sites), "missing or duplicated stripe position")
    expected = []
    for j, probe in enumerate(export["probes"]):
        u, v = probe["u"], probe["v"]
        check((u, v) == (1, j) and probe["cut"] == 5 * p**2, "wrong detector")
        check(export["invert"][j] == 0, "flipped detector")
        coeff = [0] * (p // 2)
        for x, y, _ in sites:
            sign, index = divmod((u * x + v * y) % p, p // 2)
            coeff[index] += 1 - 2 * sign
        check(
            all(c == 0 for i, c in enumerate(coeff) if i not in (0, p // 4)),
            "non-cancelling phase terms",
        )
        a, b = probe["ref"]
        intensity = (a + coeff[0]) ** 2 + (b - coeff[p // 4]) ** 2
        expected.append(int(intensity > probe["cut"]))
    return tuple(expected)


def specimen(k, name, a, b, *, execute=False):
    e = k + 3
    masks = []
    references = {}
    for arm, word in zip(ARMS, (a, b, name % (1 << e)), strict=True):
        model = Implicit(k, arm)
        panel = model.specimen(name)
        raw = panel.as_dict()
        masks.append((raw["apparatus"], raw["hypotheses"]))
        p = raw["apparatus"]["period"]
        check(raw["apparatus"]["stripes"] == 4 * (k + 4), "wrong number of optical stripes")
        probes = raw["probes"]
        check(all(pr["ref"] == [0, 0] for pr in probes[:e]), "ordinary detector uses reference")
        if arm != "base":
            references[arm] = probes[e]["ref"]
        expected = tuple((word >> j) & 1 for j in range(model.m))
        check(readings(raw) == expected, "independent physical readings differ")
        check(panel.compile().columns == expected, "public panel compiler differs")
        if execute:
            game = ImplicitEpisode(model, name, model.m, grating=True)
            for j in reversed(range(model.m)):
                obs = game.measure(j)
                check(obs.history[-1] == (j, expected[j]), "episode read a different bit")
            check(game.submit(model.prove(obs.history)).reward == 1, "optical episode rejected")
    check(masks[0] == masks[1] == masks[2], "changed geometry between instruments")
    check(references == {"left": [0, p], "right": [0, -p]}, "wrong optical references")
    return 3 * e + 2


def optics(k):
    values = Counter()
    if k <= 6:
        data = list(rows(k))
    else:
        ref = Reference(k)
        anchors = {0, 3, 56, 63, 64, 65, ref.indicator - 1, ref.routes[-1].anchor}
        data = [(x, ref.word(x, "right")) for s in sorted(anchors) for x in ref.names(s)]
        ref.clear()
    for i, (a, b) in enumerate(data):
        run = i in {0, len(data) // 2, len(data) - 1}
        values["readings"] += specimen(k, a, a, b, execute=run)
        values["masks"] += 1
        values["full_episodes"] += 3 * int(run)
    return dict(values)
