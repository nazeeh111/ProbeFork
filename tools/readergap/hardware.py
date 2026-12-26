"""Materialize and independently replay a single apparatus per placement."""

from collections import Counter

from probefork import Family, Panel, Table
from probefork.placement import Placement, attempt
from probefork.realize import circuit, grating
from tools import optical_replay, verilog_replay

from .examples import PILOTS, PROFILES, SEED, TIE, capacity
from .prices import require, rows


def materialize(n, cols, paired, device):
    old = tuple(cols[:-4] if paired else cols[:-3])
    choices = tuple(cols[len(old):])
    if paired:
        # Place x,y,z on the same pixel with three different reference fields.
        choices = (choices[-1], *choices[:-1])
    all_columns = (*old, *choices)
    tags = ()
    if device == "grating":
        # Distinct masks can agree on every installed detector. Separate repeated
        # codes in extra pixels absent from every installed measurement list.
        seen, ranks = Counter(), []
        for v in rows(all_columns, n):
            ranks.append(seen[v])
            seen[v] += 1
        tags = tuple(sum(((rank >> j) & 1) << i for i, rank in enumerate(ranks))
                     for j in range(max(ranks).bit_length()))
    make = circuit if device == "circuit" else grating
    spec, probes = make(Table(n, (*tags, *all_columns)))
    require(len(set(map(str, spec["hypotheses"]))) == n, "indistinct specimens")
    probes = probes[len(tags):]

    def panel(purchases):
        return Panel.from_dict(dict(**spec, probes=purchases, invert=[0]*len(purchases)))

    combined = panel(probes)
    require(combined.compile().columns == all_columns, "physical predictions")
    replay = verilog_replay.replay if device == "circuit" else optical_replay.replay
    require(replay(combined.as_dict()) == list(map(list, rows(all_columns, n))), "simulation")
    ordinary = probes[:len(old)]
    arms = [panel([*ordinary, probe]) for probe in probes[len(old):]]
    if paired:
        control, x, y, z = arms
    else:
        x, y, control = arms
    base = panel(ordinary)
    f = Family(base, x, y, control, len(old))
    f.check()
    if paired:
        Family(base, x, z, control, len(old)).check()
        return Placement.from_dict(Placement(f, z).as_dict())
    return f


def verify():
    totals = {}
    for device in ("circuit", "grating"):
        count = 0
        for n, cols in ((16, SEED), (16, TIE), (24, capacity(4, 8))):
            materialize(n, cols, False, device)
            count += n*len(cols)
        starts = 0
        for _, loss, _, cols in PROFILES:
            case = materialize(16, cols, True, device)
            try:
                case.check()
            except ValueError as error:
                require(not loss and str(error) == "shared optimal first test", error)
            else:
                require(loss > 0, "invalid opening screen")
                starts += 1
            count += 16*len(cols)
        totals[device] = dict(positions=count, accepted=starts, cases=3+len(PROFILES))
    for kind, seed, domain in (("output", 124000022, "circuit"), ("aperture", 124000000, "optics")):
        case, _ = attempt(seed, domain)
        tables = case.tables()
        require(case.initial.slot == 3, "pilot index")
        columns = (*tables["base"].columns, *(tables[t].columns[3] for t in ("x","y","z","control")))
        require(columns == PILOTS[kind], "pilot generation")
        forced = case.check()
        totals[kind] = dict(seed=seed, forced=forced)
    return totals
