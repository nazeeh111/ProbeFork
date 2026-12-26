"""Metamorphic and literal tests beyond agreement with the archived arrays."""

import json
from fractions import Fraction
from functools import cache
from math import fsum, tanh
import numpy as np

from . import CLASSICAL, require
from .compare import compare_interval, component, numeric
from .grid import Grid, INDEX, STATES, maximizers
from .inputs import parameters


def rename(columns, permutation):
    answer = np.zeros_like(columns)
    for i, k in enumerate(permutation):
        answer |= ((columns >> int(k)) & 1) << i
    return answer


def exhaustive_features(columns):
    """Cover all public states before testing learned choices on selected systems."""
    transformed = 0
    for i in range(0, len(columns), 32):
        data = columns[i : i + 32]
        original = Grid(data)
        for other in (data[:, ::-1], rename(data, np.roll(np.arange(16), 3))):
            alternative = Grid(other)
            require(
                np.array_equal(original.raw(False), alternative.raw(False))
                and np.array_equal(original.legal, alternative.legal),
                "changed public input",
            )
        separate = data.copy()
        separate[:, 1] = rename(data[:, 1], np.arange(15, -1, -1))
        alternative = Grid(separate)
        require(
            np.array_equal(original.raw(True), alternative.raw(True))
            and np.array_equal(original.legal, alternative.legal),
            "changed masked input",
        )
        transformed += original.live.size
    return transformed


def symmetry(g, bank, expected):
    n = len(g.columns)
    other = g.columns[:, ::-1]
    reverse = np.arange(15, -1, -1)
    rng = np.random.default_rng(7219)
    initial = maximizers(g, bank)
    require(np.array_equal(initial, expected[:, :n]), "batch context changed the policy")
    for cols in (other, rename(g.columns, reverse)):
        x = Grid(cols)
        require(np.array_equal(g.raw(False), x.raw(False)), "common rows or settings")
        require(np.array_equal(maximizers(x, bank), initial), "changed legal ties")

    changed = g.columns.copy()
    changed[:, 1] = rename(changed[:, 1], rng.permutation(16))
    x = Grid(changed)
    require(np.array_equal(g.raw(True), x.raw(True)), "masked alignment dependence")
    require(np.array_equal(g.legal, x.legal), "relabeling changed legality")
    masked = {k: v for k, v in bank.items() if k.startswith(("masked-", "initial_masked-"))}
    chosen = [i for i, k in enumerate(bank) if k in masked]
    require(np.array_equal(maximizers(x, masked), initial[chosen]), "changed masked ties")
    altered = (g.specimens != x.specimens).sum()

    perm = rng.permutation(7)
    flip = np.arange(7) % 2
    x = Grid(g.columns[:, :, perm] ^ (65535 * flip))
    states = [
        INDEX[tuple(sorted((perm[j], answer ^ flip[j]) for j, answer in state))]
        for state in STATES[:99]
    ]
    reorder = np.array(
        [sum((v >> int(j) & 1) << i for i, j in enumerate(perm)) for v in range(128)]
    )
    require(
        np.array_equal(reorder[initial[:, :, states]], maximizers(x, bank)),
        "test permutation or polarity",
    )
    return {
        "policy_systems": n * len(bank),
        "names_changed_by_independent_relabeling": int(altered),
        "masked_policy_systems": n * len(masked),
    }


def literal_feature(words, live, masked):
    a = sum(i < 16 for i in live)
    b = len(live) - a
    count = a + b - a * b / 16 if masked else len({i % 16 for i in live})
    codes = len({words[i] for i in live})
    pairs = sorted((a, b))
    values = []
    for n in (len(live), count, codes, *pairs):
        values.extend((n / 32, 1 / (1 + n)))
    fractions = []
    for j in range(7):
        high = sum(words[i] >> j & 1 for i in live)
        fractions.append(2 * min(high, len(live) - high) / max(1, len(live)))
    values.extend((sum(z > 0 for z in fractions) / 7, fsum(fractions) / 7, max(fractions)))
    return values


def scalar(g, bank, expected):
    """One literal system per cohort, all reachable and unreachable cell descriptors."""
    words = g.words[0].tolist()
    rows = []
    for state in STATES:
        live = tuple(i for i, w in enumerate(words) if all(w >> j & 1 == b for j, b in state))
        rows.append(live)
    require(
        np.array_equal(g.live[0], [sum(1 << i for i in row) for row in rows]),
        "alternative public history",
    )
    observations = {}
    for masked in (False, True):
        observations[masked] = [literal_feature(words, r, masked) for r in rows]
        require(
            np.allclose(g.raw(masked)[0], observations[masked], rtol=0, atol=3e-16),
            "literal inputs",
        )
    # Verify nine networks including both initial interfaces by ordinary Python sums.
    samples = 0
    for k, (label, params) in enumerate(list(bank.items())[:9]):
        masked = label.startswith(("masked-", "initial_masked-"))
        weights = {name: v.tolist() for name, v in params.items()}
        cache = {}

        def evaluate(history):
            if history in cache:
                return cache[history]
            features = observations[masked][INDEX[history]]
            prefix = f"{len(history) - 1}."
            h = weights[prefix + "0.weight"]
            off = weights[prefix + "0.bias"]
            out = weights[prefix + "2.weight"][0]
            hidden = [
                tanh(b + fsum(w * x for w, x in zip(row, features, strict=True)))
                for b, row in zip(off, h, strict=True)
            ]
            cache[history] = fsum(w * x for w, x in zip(out, hidden, strict=True))
            return cache[history]

        for slot, history in enumerate(STATES[:99]):
            options = {}
            for j in range(7):
                if len({words[i] >> j & 1 for i in rows[slot]}) == 2:
                    v = sum(evaluate(tuple(sorted((*history, (j, x))))) for x in (0, 1))
                    options[j] = round(v * 1e6)
            choices = sum(1 << j for j, v in options.items() if v == max(options.values()))
            require(choices == expected[k, 0, slot], "scalar decision", label, slot)
            samples += 1
    return samples


def paths(g, archive):
    """Check a complete set of 32 literal transcripts per policy on one problem."""
    words = g.words[0].tolist()
    visits = 0
    for k, tree in enumerate(archive["actions"][:, 0]):
        for i, w in enumerate(words):
            node = steps = 0
            remaining = list(range(32))
            while node < 7 and tree[node] >= 0:
                j = int(tree[node])
                bit = w >> j & 1
                old = len(remaining)
                remaining = [x for x in remaining if words[x] >> j & 1 == bit]
                require(0 < len(remaining) < old, "inconsistent purchase")
                node = 2 * node + 1 + bit
                steps += 1
            names = {x % 16 for x in remaining}
            assisted = [{x % 16 for x in remaining if x // 16 == side} for side in range(2)]
            public = len(names) == 1
            joint = len({words[x] for x in remaining}) == 1
            require(k < len(CLASSICAL) or steps == 3 or joint, "early neural report")

            def assumed(hypotheses):
                if not hypotheses:
                    return 0
                if len(hypotheses) > 1:
                    return 1
                if public:
                    return 2
                return 3 if i % 16 in hypotheses else 4

            values = dict(
                live=sum(1 << x for x in remaining),
                spent=steps,
                specimen=public,
                joint=joint,
                assisted=len(assisted[i // 16]) == 1,
                identified=len(remaining) == 1,
                assumed_left=assumed(assisted[0]),
                assumed_right=assumed(assisted[1]),
            )
            for field, correct in values.items():
                require(archive[field][k, 0, i] == correct, "literal outcome", field, k, i)
            visits += 1
    return visits


def attainable(words, prices):
    """Enumerate all distinct (assisted, specimen, joint, cost) tuples.

    Retain every attainable tuple on this system, even if strictly inferior
    for each objective. This checks the cost-restricted extrema without
    using the optimizing recurrence or its special handling of ties.
    """

    @cache
    def outcomes(rows, remaining):
        w = len(rows)
        own = sum(x < 16 for x in rows)
        assisted = int(own == 1) + int(w - own == 1)
        public = w * int(len({x % 16 for x in rows}) == 1)
        complete = w * int(len({words[x] for x in rows}) == 1)
        result = {(assisted, public, complete, 0)}
        if remaining:
            for j in range(7):
                u = tuple(x for x in rows if not words[x] >> j & 1)
                v = tuple(x for x in rows if words[x] >> j & 1)
                if u and v:
                    for a, b, c, d in outcomes(u, remaining - 1):
                        for e, f, h, i in outcomes(v, remaining - 1):
                            result.add((a + e, b + f, c + h, d + i + w))
        return result

    all_values = outcomes(tuple(range(32)), 3)
    for i, name in enumerate(("assisted", "specimen", "joint")):
        wins, negative = max((r[i], -r[3]) for r in all_values)
        require(prices[name] == wins and prices[name + "_cost"] == -negative, "tuple optimum", name)
    for stem in ("", "cheap_"):
        results = [
            p
            for a, p, _, d in all_values
            if a == prices["assisted"] and (not stem or d == prices["assisted_cost"])
        ]
        require(
            prices[stem + "low"] == min(results) and prices[stem + "high"] == max(results),
            "assisted range",
            stem,
        )
    informed = []
    for start in (0, 16):
        values = outcomes(tuple(range(start, start + 16)), 3)
        informed.append(max((r[1], -r[3]) for r in values))
    require(
        sum(x for x, _ in informed) == prices["known"]
        and sum(-x for _, x in informed) == prices["known_cost"],
        "informed optimum",
    )
    outcomes.cache_clear()
    return len(all_values)


def direct(folder, target, header, seeds):
    bank = parameters(folder, seeds)
    result = {}
    for key in header["cohorts"]:
        with np.load(target / f"worlds-{key}.npz", allow_pickle=False) as z:
            archive = dict(z.items())
        g = Grid(archive["columns"][:3])
        expected = archive["maximizers"]
        with np.load(target / f"prices-{key}.npz", allow_pickle=False) as z:
            prices = {k: int(z[k][0]) for k in z.files}
        result[key] = {
            **symmetry(g, bank, expected),
            "states_per_input_transformation": exhaustive_features(archive["columns"]),
            "scalar_decisions": scalar(g, bank, expected),
            "literal_transcripts": paths(g, archive),
            "attainable_tuples": attainable(g.words[0].tolist(), prices),
        }
    require(
        sum(x["names_changed_by_independent_relabeling"] for x in result.values()) > 0,
        "ineffective alignment test",
    )
    return result


def mutations(folder, target, header):
    key = "pilot" if header["pilot"] else "adder"
    rejected = []
    for prefix, source, fields in (
        (
            "worlds",
            "deployment",
            (
                "ids",
                "columns",
                "priority",
                "roster",
                "actions",
                "maximizers",
                "live",
                "spent",
                "joint",
                "specimen",
                "assisted",
                "identified",
                "assumed_left",
                "assumed_right",
            ),
        ),
        (
            "prices",
            "reference",
            ("known", "high", "cheap_low", "cheap_high", "specimen_cost", "fixed"),
        ),
    ):
        with (
            np.load(folder / f"{source}/{key}.npz", allow_pickle=False) as official,
            np.load(target / f"{prefix}-{key}.npz", allow_pickle=False) as direct,
        ):
            for field in fields:
                original = direct[field]
                edited = official[field]
                if field in ("ids", "roster", "priority"):
                    rows = edited.reshape(len(edited), -1)
                    other = np.flatnonzero((rows != rows[0]).any(axis=1))[0]
                    edited[[0, other]] = edited[[other, 0]]
                elif field.startswith("assumed_"):
                    # Relabel an unsupported but fortunate claim as justified.
                    pos = np.flatnonzero(edited == 3)
                    require(len(pos) > 0, "missing lucky control", field)
                    edited.flat[pos[0]] = 2
                elif field == "maximizers":
                    edited.flat[np.flatnonzero(edited == 0)[0]] = 1
                elif field == "live":
                    a = np.flatnonzero(edited.ravel() != edited.flat[0])[0]
                    edited.flat[0], edited.flat[a] = edited.flat[a], edited.flat[0]
                elif edited.dtype == bool:
                    edited.flat[0] = not edited.flat[0]
                else:
                    edited.flat[0] ^= 1
                require(not np.array_equal(original, edited), "no change", field)
                try:
                    component(field, edited, original)
                except ValueError as exc:
                    require(exc.args[:2] == ("array disagreement", field), "wrong rejection")
                    rejected.append(field)
                else:
                    raise ValueError("accepted array alteration", field)
    key = "pilot" if header["pilot"] else "aperture"
    metrics = json.loads((target / f"metrics-{key}.json").read_bytes())
    chosen = metrics["effects"][0]
    for field in ("low", "positive", "primary"):
        row = {k: str(v) for k, v in chosen.items()}
        for k in ("low", "high", "coverage", "difference"):
            row[k] = str(float(Fraction(row[k])))
        compare_interval(row, chosen)
        if field == "primary":
            row[field] = str(not chosen[field])
        elif field == "positive":
            row[field] = str(int(row[field]) + 1)
        else:
            row[field] = str(float(row[field]) + 1e-6)
        try:
            compare_interval(row, chosen)
        except ValueError:
            rejected.append("contrast/" + field)
        else:
            raise ValueError("accepted changed contrast", field)
    ratio = metrics["summary"]["specimen"]["unsupported"]
    try:
        numeric("unsupported", str(2 * float(Fraction(ratio))), ratio)
    except ValueError:
        rejected.append("incorrect nominal denominator")
    else:
        raise ValueError("accepted altered denominator")
    return rejected
