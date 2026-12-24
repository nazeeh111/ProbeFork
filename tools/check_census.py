"""Independent verification of the five-test census. Reads only release artifacts.

Use --population-only for a Python standard-library audit of the complete
enumeration and the exact opening bounds. The default also needs NumPy 2 and
replays the policies from saved logits. Add --weights to reconstruct those
logits using PyTorch and safetensors. No project implementation is imported.

Retrospective diagnostics measure the best pointwise ordering and last-step
errors. Use --suffix to certify the final purchase on all five-bit supports
at the five evaluated sizes. These diagnostics extend the census protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product
from math import isclose, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SIZES = {12: 5760, 14: 25344, 16: 161280, 18: 105216, 20: 58752}
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FAMILIES = ("smol", "smol_init", "smol_standard", "smol_ordinary", "smol_summary", "grid")
POLICIES = ("entropy", "last") + tuple(f"{m}:{s}" for s in SEEDS for m in FAMILIES)
COLUMNS = tuple(sum(1 << w for w in range(32) if w & (1 << j)) for j in range(5))
ORDERS = tuple(permutations(range(5)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bits(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x ^= bit


def trades():
    """Choose signed incidences on 11 old vertices. Solve the other five."""
    free = [w for w in range(16) if w.bit_count() >= 2]
    indices = [[i for i, w in enumerate(free) if w & (1 << j)] for j in range(4)]
    out = set()
    for chosen in product((-1, 0, 1), repeat=11):
        units = [-sum(chosen[i] for i in ix) for ix in indices]
        origin = -sum(chosen) - sum(units)
        if abs(origin) > 1 or max(map(abs, units)) > 1:
            continue
        p = q = 0
        for w, value in zip(free + [1, 2, 4, 8, 0], (*chosen, *units, origin), strict=True):
            if value == 1:
                p |= 1 << w
            elif value == -1:
                q |= 1 << w
        if p < q:
            out.add((p, q))
    return out


def orbits():
    """An affine coordinate change and its complement act on all cases equally."""
    unseen = trades()
    for p, q in sorted(unseen):
        if (p, q) not in unseen:
            continue
        images = set()
        for axes in permutations((1, 2, 4, 8)):
            perm = [sum(1 << i for i, axis in enumerate(axes) if axis & w) for w in range(16)]
            for flip in range(16):
                pair = [sum(1 << (perm[w] ^ flip) for w in bits(x)) for x in (p, q)]
                images.add(tuple(sorted(pair)))
        require(images.issubset(unseen), "old-word orbit incomplete")
        unseen -= images
        yield p, q, len(images)
    require(not unseen, "old-word orbit omitted")


@cache
def singleton_count(s):
    """One purchase remains. Buying a constant bit also allows an early stop."""
    return max(int((s & c).bit_count() == 1) + int((s & ~c).bit_count() == 1) for c in COLUMNS)


@cache
def two_steps(s):
    return max(singleton_count(s & c) + singleton_count(s & ~c) for c in COLUMNS)


def optimum(s):
    return tuple(two_steps(s & c) + two_steps(s & ~c) for c in COLUMNS)


def exact_population():
    """Exhaust by moments of projected cell counts, then check the stored weights.

    For d old tests a layer has cell sizes 0..2^(4-d). Equal power sums
    through that order determine the histogram (Vandermonde). For d=2,3
    the only missing moments are 2..4 and 2 respectively. The other subset
    sizes already match by the old counts, the signed equations and uniqueness.
    """
    parts = []
    for mask in range(16):
        d = mask.bit_count()
        if d not in (2, 3):
            continue
        buckets = Counter()
        for x in range(16):
            buckets[x & mask] |= 1 << x
        for k in range(2, (1 << (4 - d)) + 1):
            parts.append((tuple(buckets.values()), tuple(v**k for v in range(5))))
    matched = ntrades = norbits = 0
    cases = []
    for p, q, count in orbits():
        norbits += 1
        ntrades += count
        groups = defaultdict(list)
        rest = tuple(bits(65535 ^ (p | q)))
        for k in range(1, len(rest) + 1):
            for subset in combinations(rest, k):
                t = sum(1 << w for w in subset)
                a, b = t | p, t | q
                key = tuple(
                    sum(power[(a & m).bit_count()] - power[(b & m).bit_count()] for m in cells)
                    for cells, power in parts
                )
                groups[key].append(t)
                # Equal layers always qualify as matched. Complementing bit
                # five maps one support to the other, so the optimal roots agree.
                matched += 2 * count
        for group in groups.values():
            for h, lo in combinations(sorted(group), 2):
                if not h & lo:
                    continue
                # Two orientations of the signed change and two layer orders.
                # The relative order of all purchases is marginalized separately.
                weight = 4 * count
                matched += weight
                a = (h | q) * 65536 + (lo | p)
                b = (h | p) * 65536 + (lo | q)
                x, y = optimum(a), optimum(b)
                if all(u < max(x) or v < max(y) for u, v in zip(x, y, strict=True)):
                    cases.append((a.bit_count(), weight, a, b, x, y))
    require(
        (ntrades, norbits, matched) == (6849, 71, 19590876),
        f"wrong trade or match totals {ntrades}, {norbits}, {matched}",
    )
    two_steps.cache_clear()
    singleton_count.cache_clear()
    return sorted(cases)


def read_population(folder):
    with (folder / "population.tsv").open(encoding="utf8") as stream:
        rows = csv.reader(stream, delimiter="\t")
        require(
            next(rows) == ["n", "weight", "support_a", "support_b", "qa", "qb"],
            "bad population header",
        )
        return [
            (
                int(n),
                int(w),
                int(a),
                int(b),
                tuple(map(int, x.split(","))),
                tuple(map(int, y.split(","))),
            )
            for n, w, a, b, x, y in rows
        ]


def check_population(records):
    require(records == exact_population(), "weighted population differs from enumeration")
    totals = Counter()
    for n, mult, a, b, x, y in records:
        totals[n] += mult
        require(a.bit_count() == b.bit_count() == n, "different library sizes")
        for mask in range(32):
            left, right = [Counter(word & mask for word in bits(s)) for s in (a, b)]
            if mask.bit_count() <= 2 or mask == 15:
                require(left == right, "labeled response mismatch")
            require(sorted(left.values()) == sorted(right.values()), "batch profiles differ")
            if mask == 15:
                require(max(left.values()) == 2, "no strict refinement")
        require(max(x) + max(y) > max(i + j for i, j in zip(x, y, strict=True)), "shared root")
    require(totals == SIZES, "unexpected conditional population")
    return {
        "weighted_records": len(records),
        "ordered_pairs": totals.total(),
        "labeled_pairs_checked": len(records) * 10,
        "profiles_checked": len(records) * 32,
    }


@cache
def describe(s):
    """Integer sufficient statistics for one side of a split on distinct words."""
    words = tuple(bits(s))
    w = len(words)
    m = [(s & col).bit_count() for col in COLUMNS]
    sizes = [min(i, w - i) for i in m]
    # Orient each bipartition toward the smallest survivor.
    cuts = {s & (col if (col >> words[0]) & 1 else ~col) for col in COLUMNS} - {s}
    prefix = (w, max(sizes), sum(sizes), sum(i > 0 for i in sizes), len(cuts))
    if w == 1:
        return (*prefix, 0, 0, 0, 0, 0)
    distances = [(u ^ v).bit_count() for u, v in combinations(words, 2)]
    nearest = sum(min((u ^ v).bit_count() for v in words if v != u) for u in words)
    smallest = [min(m[j] if u >> j & 1 else w - m[j] for j in range(5)) for u in words]
    return (
        *prefix,
        distances.count(1),
        distances.count(2),
        nearest,
        smallest.count(1),
        max(smallest),
    )


def action_key(n, h, left, right, limited=False):
    """Sorted integer keys retain exactly the public observation, including n.

    The third coordinate recovers the child size w given h, and the first
    recovers n given w. With n, h and w fixed, every other varying coordinate
    is a positive rescaling of one of these integers. Equal prefix keys remain
    equal when branch order depends on the subsequently suppressed suffix.
    """
    x, y = sorted((describe(left), describe(right)))
    if limited:
        x, y = (row[:4] + (0,) * 6 for row in (x, y))
    return n, h, x, y


@cache
def encoded(key):
    n, h, lo, hi = key

    def normalize(row):
        w, best, total, split = row[:4]
        front = (
            w / n,
            w / n,
            w / (w + 2 ** (h - 1)),
            1 / w,
            1,
            2 * best / w,
            2 * best / w,
            2 * total / (5 * w),
            2 * total / (5 * w),
            split / 5,
        )
        d, e1, e2, nearest, isolated, hard = row[4:]
        pairs = max(w * (w - 1) // 2, 1)
        return front + (d / 5, e1 / pairs, e2 / pairs, nearest / (5 * w), isolated / w, hard / w)

    a, b = normalize(lo), normalize(hi)
    fields = [v for pair in zip(a, b, strict=True) for v in pair]
    return struct.pack("<34f", *fields, h / 8, 1 / 5)


def openings(n, support, limited=False):
    return tuple(action_key(n, 3, support & c, support & ~c, limited) for c in COLUMNS)


def _ordering_cost(menus):
    """Minimize loss over weak orders of feature types in one component.

    One menu maps each type to (multiplicity, loss). At most five tied
    actions are possible. A block at the top incurs the multiplicity-weighted
    mean loss in every menu it meets, then all those menus disappear. Units
    of 1/60 suffice for these means, including menus with unequal multiplicity.
    """
    costs = [{z: 60 * cost for z, (_, cost) in m.items()} for m in menus]
    lower = [
        {z: costs[i][z] * copies // sum(x for x, _ in m.values()) for z, (copies, _) in m.items()}
        for i, m in enumerate(menus)
    ]
    masks = Counter()
    for i, m in enumerate(menus):
        for z in m:
            masks[z] |= 1 << i

    @cache
    def solve(state, budget, allow_ties):
        # Return min(budget, true loss). The highest tied group has to be
        # nonempty. If a type can be first everywhere for free, do that.
        if not state:
            return 0
        choices = []
        for z, mask in masks.items():
            common = mask & state
            if not common:
                continue
            unavoidable = sum(lower[i][z] for i in bits(common))
            if not unavoidable:
                return solve(state ^ common, budget, allow_ties)
            choices.append((unavoidable, z))
        choices.sort()

        def explore(start, block, hit, floor):
            nonlocal budget
            for j in range(start, len(choices)):
                price, z = choices[j]
                # Even tying every feature cannot dilute any contribution
                # more than the total number of copies in its menu.
                if price + floor >= budget:
                    break
                top = (*block, z)
                used = hit | (state & masks[z])
                spent = 0
                for i in bits(used):
                    weighted = count = 0
                    for x in top:
                        if x in menus[i]:
                            copies = menus[i][x][0]
                            count += copies
                            weighted += copies * costs[i][x]
                    spent += weighted // count
                    if spent >= budget:
                        break
                if spent < budget:
                    budget = min(budget, spent + solve(state ^ used, budget - spent, allow_ties))
                if allow_ties:
                    explore(j + 1, top, used, floor + price)

        explore(0, (), 0, 0)
        return budget

    start = (1 << len(menus)) - 1
    cap = 1 + sum(max(c.values()) for c in costs)
    strict = solve(start, cap, False)
    return Fraction(solve(start, strict, True), 60)


def pointwise_cost(lookup):
    """Post-hoc gap to the best arbitrary scalar score of one feature.

    Move any feature optimal everywhere it occurs to the front. On the
    residual menus put an edge x -> y for each strict preference for x.
    Rank strongly connected components in topological order, retaining all
    within-component ties. This cannot hurt any menu. Every member of its
    earliest component is weakly better than every later alternative, since
    the reverse preference would have contributed an edge the other way.
    Consequently each menu belongs exclusively to its earliest component.
    """
    loss = []
    for menu, score in lookup.items():
        high = max(score.values())
        loss.append({z: (menu.count(z), high - value) for z, value in score.items()})
    total = Fraction()
    while loss:
        vertices = {z for menu in loss for z in menu}
        inferior = {z for menu in loss for z, (_, c) in menu.items() if c}
        free = vertices - inferior
        if free:
            loss = [menu for menu in loss if free.isdisjoint(menu)]
            continue
        reach = {z: {z} for z in vertices}
        for m in loss:
            for z, (_, cost) in m.items():
                reach[z].update(x for x, (_, c) in m.items() if c > cost)
        for z in vertices:
            for dest in reach.values():
                if z in dest:
                    dest.update(reach[z])
        # A vertex with largest reachable set lies in a source component.
        root = max(vertices, key=lambda z: len(reach[z]))
        source = {z for z in vertices if root in reach[z]}
        require(source <= reach[root], "inconsistent preference graph")
        group = [
            {z: v for z, v in m.items() if z in source} for m in loss if not source.isdisjoint(m)
        ]
        require(
            all(min(c for _, c in m.values()) == 0 for m in group),
            "top component dropped an optimal feature",
        )
        total += _ordering_cost(group)
        loss = [m for m in loss if source.isdisjoint(m)]
    return total


def opening_bounds(cases, diagnostic=None):
    """Aggregate with integers only, allowing every permutation of equal slots."""
    denominators = lcm(*{n for n, *_ in cases}) * lcm(1, 2, 3, 4, 5)
    sets = [defaultdict(Counter), defaultdict(Counter)]
    identical = [0, 0]
    total = optimal = common = uniform = 0
    words = {}
    for n, mult, a, b, x, y in cases:
        unit = mult * (denominators // n)
        total += mult
        optimal += (max(x) + max(y)) * unit
        common += max(i + j for i, j in zip(x, y, strict=True)) * unit
        uniform += (sum(x) + sum(y)) * (unit // 5)
        for k, lookup in enumerate(sets):
            arms = [openings(n, s, limited=bool(k)) for s in (a, b)]
            identical[k] += mult * (arms[0] == arms[1])
            for menu, q in zip(arms, (x, y), strict=True):
                target = lookup[tuple(sorted(menu))]
                for action, value in zip(menu, q, strict=True):
                    raw = encoded(action)
                    require(words.setdefault(raw, action) == action, "float32 collision among keys")
                    target[action] += value * (unit // menu.count(action))
    full, restricted = (sum(max(slot.values()) for slot in table.values()) for table in sets)
    require(
        uniform <= restricted <= min(common, full) and max(common, full) <= optimal,
        "inconsistent information bounds",
    )
    require(identical[1] == total, "restricted features differ")
    stats = {
        "ordered_pairs": total,
        "full_groups": len(sets[0]),
        "restricted_groups": len(sets[1]),
        "full_same": identical[0],
        "restricted_same": identical[1],
    }
    nums = {
        "random": uniform,
        "restricted": restricted,
        "full": full,
        "shared": common,
        "oracle": optimal,
    }
    for key, num in nums.items():
        value = Fraction(num, 2 * total * denominators)
        stats[key] = float(value)
        stats[key + "_fraction"] = str(value)
    if diagnostic is not None:
        for family, table, value in zip(
            ("full", "restricted"), sets, (full, restricted), strict=True
        ):
            gap = pointwise_cost(table)
            bound = Fraction(value - gap, 2 * total * denominators)
            diagnostic[family] = str(bound)
    return stats


def ceilings(records, diagnostic=None):
    populations = {"all": records}
    for n in SIZES:
        populations[str(n)] = [record for record in records if record[0] == n]
    return [
        dict(rows=key, **opening_bounds(subset, diagnostic if key == "all" else None))
        for key, subset in populations.items()
    ]


def check_csv(path, rows):
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        want = set(rows[0])
        require(
            reader.fieldnames
            and len(reader.fieldnames) == len(want)
            and set(reader.fieldnames) == want,
            f"wrong fields in {path.name}",
        )
        for i, (actual, expected) in enumerate(zip(reader, rows, strict=True), 2):
            require(set(actual) == want, f"malformed {path.name} row {i}")
            for key, value in expected.items():
                got = actual[key]
                if isinstance(value, float):
                    ok = isclose(float(got), value, rel_tol=0, abs_tol=1e-14)
                else:
                    ok = got == str(value)
                require(ok, f"{path.name} row {i}, {key} has {got}, expected {value}")


def exact_logits(inputs, method, seed, directory, ledger):
    """Recreate the frozen grid and last projection without the study's classes."""
    import torch
    from safetensors.torch import load
    from torch.nn.functional import linear, silu

    family = "smol" if method == "smol_init" else method
    key = f"weights/{family}-{seed}.safetensors"
    payload = (directory / key).read_bytes()
    require(sha256(payload).hexdigest() == ledger[key], f"unverified weight bytes {key}")
    state = load(payload)
    if method == "smol_init":
        # The initially zero second matrix makes the adapter vanish, but the
        # random draws for both matrices must still precede the readout.
        torch.manual_seed(seed)
        for layer, (a, b) in (
            ("lora_a", (1536, 8)),
            ("lora_b", (8, 576)),
            ("readout", (576, 4)),
            ("scorer.0", (136, 64)),
            ("scorer.2", (64, 1)),
        ):
            m = torch.nn.Linear(a, b, bias=layer.startswith("scorer"))
            for name, value in m.state_dict().items():
                state[layer + "." + name] = value
        state["lora_b.weight"].zero_()

    def project(x, layer):
        return linear(x, state[layer + ".weight"], state.get(layer + ".bias"))

    if method == "grid":
        grid = state["grid"]
    else:
        residual = state["base"] + project(project(state["gate"], "lora_a"), "lora_b")
        normalized = residual * torch.rsqrt(residual.square().mean(1, keepdim=True) + 1e-5)
        grid = project(normalized * state["norm"], "readout")
    grid = grid - grid.mean(dim=0)
    grid = grid * torch.rsqrt(grid.square().mean(dim=0) + 1e-6)
    pos = inputs.unsqueeze(1) * 16
    lower = pos.floor().clamp(0, 15).long()
    values = torch.lerp(grid[lower], grid[lower + 1], (pos - lower).unsqueeze(-1))
    return project(silu(project(values.flatten(-2), "scorer.0")), "scorer.2")[:, 0, 0]


def score_archive(folder, weigh, directory=RESULTS):
    import numpy as np

    with np.load(folder / "logits.npz", allow_pickle=False) as data:
        require(sorted(data.files) == ["bank", "logits", "names"], "unexpected logit archive")
        labels = tuple(data["names"].tolist())
        require(labels == POLICIES[2:], "wrong checkpoint or initialization IDs")
        bank, logits = data["bank"], data["logits"]
    require(
        bank.dtype == logits.dtype == np.float32
        and bank.shape == (len(bank), 34)
        and logits.shape == (len(labels), len(bank)),
        "logit archive dimensions",
    )
    require(
        np.isfinite(logits).all() and (bank >= 0).all() and (bank <= 1).all(),
        "invalid feature or logit",
    )
    keys = {row.tobytes(): i for i, row in enumerate(bank.astype("<f4", copy=False))}
    require(len(keys) == len(bank), "feature appears twice")
    if weigh:
        import torch

        ledger = json.loads((directory / "audit/provenance/ledger.json").read_text())["inputs"]
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            features = torch.from_numpy(bank)
            for name, saved in zip(labels, logits, strict=True):
                method, raw = name.split(":")
                pred = exact_logits(features, method, int(raw), directory, ledger).numpy()
                require(np.array_equal(pred, saved), f"CPU logits differ for {name}")
    return keys, logits


def inspect_layer(n, h, supports, keys, logits, observed):
    """Derive active splits, both feature maps and top sets from support masks."""
    import numpy as np

    size = np.bitwise_count(supports)
    k = len(size)
    is_open = (size > 1) & (h > 0)
    terminal = np.where(is_open, -1, (size == 1).astype(np.int8))
    # A support mask has one bit for each of the 32 physical response words.
    right = supports[:, None] & np.array(COLUMNS, dtype=np.uint32)
    left = right ^ supports[:, None]
    zero, one = map(np.bitwise_count, (left, right))
    balance = np.minimum(zero, one)
    valid = is_open[:, None] & (balance > 0)
    balance[~valid] = 0
    last = np.zeros_like(balance)
    if h == 1:
        last = ((zero == 1).astype(np.uint8) + (one == 1)) * valid
    features = np.full((2, k, 5), -1, dtype=np.int32)
    for i, j in zip(*np.where(valid), strict=True):
        for mode in (0, 1):
            key = action_key(n, h, int(left[i, j]), int(right[i, j]), bool(mode))
            raw = encoded(key)
            require(raw in keys, "missing numerical feature")
            require(observed.setdefault(raw, key) == key, "float32 collision")
            features[mode, i, j] = keys[raw]

    def winners(points):
        values = np.where(valid, points, -np.inf)
        best = (values == np.max(values, axis=1)[:, None]) & valid
        return np.packbits(best, axis=1, bitorder="little")[:, 0]

    tie = [winners(balance), winners(11 * last + balance)]
    for name, values in zip(POLICIES[2:], logits, strict=True):
        which = int(name.startswith("smol_summary:"))
        tie.append(winners(values[features[which]]))
    return terminal, balance, last, features, np.column_stack(tie), np.stack([left, right], axis=2)


def inspect_graph(n, data, keys, logits, observed):
    """Label every archived node with its actual surviving response words.

    Start from supplied roots. Propagate supports through legal actions and
    independently recompute all measurements, features and base choices.
    """
    import numpy as np

    graph = data["nodes"]
    count = len(graph)
    words = np.zeros(count, dtype=np.uint32)
    depth = np.full(count, -1, dtype=np.int8)
    roots = data["support"].reshape(-1)
    words[: len(roots)] = roots
    depth[: len(roots)] = 3
    levels = {}
    for h in (3, 2, 1, 0):
        here = np.flatnonzero(depth == h)
        require(len(here) > 0, "absent graph layer")
        supports, ids = np.unique(words[here], return_inverse=True)
        stage = inspect_layer(n, h, supports, keys, logits, observed)
        terminal, balance, last, features, ties, children = stage
        require(np.array_equal(graph[here, 0], terminal[ids]), "incorrect stopping count")
        require(np.array_equal(graph[here, 1::3], balance[ids]), "incorrect split balance")
        require(np.array_equal(data["last"][here], last[ids]), "wrong immediate value")
        require(np.array_equal(data["features"][:, here], features[:, ids]), "wrong feature id")
        require(np.array_equal(data["ties"][:, here].T, ties[ids]), "wrong base maximizers")
        if h:
            parents, actions = np.where(balance[ids] > 0)
            children_idx = 2 + 3 * actions
            edge = graph[here[parents, None], children_idx[:, None] + np.array([0, 1])]
            require(
                (edge > here[parents, None]).all()
                and (edge < count).all()
                and (depth[edge] == -1).all(),
                "invalid branch reference",
            )
            expected = children[ids[parents], actions]
            words[edge] = expected
            depth[edge] = h - 1
            # An alias to incompatible children cannot satisfy every occurrence.
            require(np.array_equal(words[edge], expected), "incompatible aliased histories")
        levels[h] = (supports, terminal, balance, ties, children)
    require((depth >= 0).all(), "unreachable record in graph")
    return levels


def separate(matrix):
    """Coalesce identical rows. Used only for memory and running time."""
    import numpy as np

    m = np.ascontiguousarray(matrix)
    width = m.shape[1]
    raw = m.view(f"V{m.dtype.itemsize * width}")
    rows, back = np.unique(raw, return_inverse=True)
    return rows.view(m.dtype).reshape(-1, width), back.ravel()


def decisions(patterns, lower):
    """Play both trees with all priority orders. Return actions and row counts.

    A pattern describes a top set, five balances and two continuation IDs per
    test. The bottom-up state is a pair of reward vectors indexed by the *same*
    global order. Simulations use direct continuation. Execution replans.
    """
    import numpy as np

    ranks = (5 - np.argsort(np.asarray(ORDERS), axis=1)).T.astype(np.int16)
    first = np.zeros((32, 120), np.uint8)
    for mask in range(1, 32):
        allowed = np.array(list(bits(mask)))
        first[mask] = allowed[ranks[allowed].argmax(0)]
    output = np.empty((len(patterns), 120, 4), dtype=np.uint8)
    for offset in range(0, len(patterns), 256):
        part = patterns[offset : offset + 256]
        mass = part[:, 1:6].astype(np.int16)
        left = lower[part[:, 6::2]]
        right = lower[part[:, 7::2]]
        total = left + right
        achievable = total[..., 0]
        # Lexicographic choice by simulated count, then balance, then priority.
        scores = (achievable.astype(np.int16) * 11 + mass[:, :, None]) * 6 + ranks
        scores[mass == 0] = -1
        direct = first[part[:, 0]]
        rollout = scores.argmax(axis=1)
        row = np.arange(len(part))[:, None]
        order = np.arange(120)
        base = achievable[row, direct, order]
        plan = total[row, rollout, order, 1]
        require((plan >= base).all(), "a replanned tree did worse")
        output[offset : offset + len(part)] = np.stack((direct, base, rollout, plan), axis=2)
    return output


def check_decisions(levels, data):
    """Replay every arm, policy and priority order, sharing equivalent subtrees."""
    import numpy as np

    width = len(POLICIES)
    supports, terminal, *_ = levels[0]
    ids = np.repeat(terminal[:, None], width, axis=1)
    streams = np.empty((2, 120, 2), dtype=np.uint8)
    streams[0] = 0
    streams[1] = 1
    for h in (1, 2, 3):
        previous = supports
        supports, terminal, balance, ties, children = levels[h]
        active = np.flatnonzero(terminal < 0)
        features = np.zeros((len(active), width, 16), dtype=np.int32)
        features[:, :, 0] = ties[active]
        features[:, :, 1:6] = balance[active, None, :]
        for j in range(5):
            idx = np.flatnonzero(balance[active, j] > 0)
            pair = children[active[idx], j]
            loc = np.searchsorted(previous, pair)
            require(np.array_equal(previous[loc], pair), "missing child support")
            features[idx, :, 6 + 2 * j] = ids[loc[:, 0]]
            features[idx, :, 7 + 2 * j] = ids[loc[:, 1]]
        patterns, reverse = separate(features.reshape(-1, 16))
        result = decisions(patterns, streams)
        if h == 3:
            require(len(active) == len(supports), "unexpected terminal root")
            root = np.searchsorted(supports, data["support"].reshape(-1))
            codes = reverse.reshape(len(active), width)[root]
            for i, event in enumerate(data["events"]):
                require(
                    np.array_equal(event, result[codes[:, i]]),
                    f"priority replay failed for {POLICIES[i]}",
                )
            return
        values, compressed = separate(result[:, :, 1::2].reshape(len(result), -1))
        streams = np.ones((len(values) + 1, 120, 2), dtype=np.uint8)
        streams[:-1] = values.reshape(-1, 120, 2)
        ids = np.full((len(supports), width), len(values), dtype=np.int32)
        ids[active] = compressed[reverse].reshape(len(active), width)


def read_graph(folder, n, records):
    import numpy as np

    cases = [r for r in records if r[0] == n]
    p = len(cases)
    with np.load(folder / f"rows{n}.npz", allow_pickle=False) as stream:
        count = stream["nodes"].shape[0]
        k = len(POLICIES)
        arrays = {
            "support": ("u4", (p, 2)),
            "q": ("i4", (2 * p, 5)),
            "weights": ("i4", (p,)),
            "nodes": ("i4", (count, 16)),
            "last": ("i2", (count, 5)),
            "features": ("i4", (2, count, 5)),
            "ties": ("u1", (k, count)),
            "events": ("u1", (k, 2 * p, 120, 4)),
        }
        require(sorted(stream.files) == sorted([*arrays, "names"]), "wrong event keys")
        require(tuple(stream["names"].tolist()) == POLICIES, "mislabeled policies")
        data = {name: stream[name] for name in arrays}
    for name, (kind, shape) in arrays.items():
        require(
            data[name].dtype == np.dtype(kind) and data[name].shape == shape,
            f"bad dimensions or dtype for {name}",
        )
    require(
        np.array_equal(data["support"], [[a, b] for _, _, a, b, *_ in cases]),
        "support identity changed",
    )
    require(np.array_equal(data["weights"], [row[1] for row in cases]), "wrong weights")
    require(np.array_equal(data["q"], [q for row in cases for q in row[4:]]), "wrong optimum")
    return data


def statistics(n, data):
    """Accumulate weighted counts at fixed n. Return exact sums by policy."""
    import numpy as np

    weights = data["weights"].astype(np.int64)
    forced = data["q"]
    maximum = forced.max(axis=1)
    out = {}
    for base, events in zip(POLICIES, data["events"], strict=True):
        for name, index in ((base, 0), ("step_" + base, 2)):
            root = events[:, :, index]
            gains = events[:, :, index + 1]
            true_value = forced[np.arange(len(root))[:, None], root]
            require((gains <= true_value).all(), "policy exceeds true best continuation")
            choice = true_value == maximum[:, None]
            common = (root[::2] == root[1::2]).sum(1)
            if name.startswith("smol_summary:"):
                require((common == 120).all(), "impossible switch under restricted features")
            both = (choice[::2] & choice[1::2]).sum(1)
            repeated = weights.repeat(2)
            out[name] = [
                Fraction(int(repeated @ true_value.sum(1)), 240 * n),
                Fraction(int(repeated @ gains.sum(1, dtype=np.int64)), 240 * n),
                Fraction(int(weights @ (120 - common)), 120),
                Fraction(int(weights @ both), 120),
            ]
    return out


def rate_tables(info, totals):
    """Reproduce every release estimate. Indivisible units are ordered pairs."""
    seedwise, means = [], []
    for row in info:
        scope = row["rows"]
        sizes = tuple(SIZES) if scope == "all" else (int(scope),)
        mass = sum(SIZES[n] for n in sizes)
        common = Fraction(row["shared_fraction"])
        whole = Fraction(row["full_fraction"])
        compressed = Fraction(row["restricted_fraction"])
        groups = defaultdict(list)
        for label in totals[sizes[0]]:
            oracle, success, changed, both = (
                sum(totals[n][label][i] for n in sizes) / mass for i in range(4)
            )
            if not label.startswith("step_"):
                upper = (
                    compressed if label.startswith(("smol_summary:", "entropy", "last")) else whole
                )
                require(oracle <= upper, f"impossible direct choices in {label}")
            policy, _, seed = label.partition(":")
            rates = {
                "opening": oracle,
                "success": success,
                "margin": oracle - common,
                "realized": success - common,
                "switch": changed,
                "both": both,
            }
            groups[policy].append(rates)
            seedwise.append(
                dict(
                    rows=scope,
                    policy=policy,
                    seed=seed,
                    **{key: float(num) for key, num in rates.items()},
                    opening_fraction=str(oracle),
                    success_fraction=str(success),
                )
            )
        for policy, group in groups.items():
            pooled = {key: float(sum(x[key] for x in group) / len(group)) for key in group[0]}
            means.append(dict(rows=scope, policy=policy, runs=len(group), **pooled))
    return seedwise, means


def last_purchase_errors(data):
    """Count states where a priority order can choose a worse final split.

    The graph stores immediate singleton counts only for the last purchase.
    If every action fails, all tie at zero so no ordering can be suboptimal.
    """
    import numpy as np

    last = data["last"]
    legal = data["nodes"][:, 1::3] > 0
    optimal = last.max(axis=1)
    inferior = legal & (last < optimal[:, None])
    take = inferior.any(axis=1)
    mask = np.packbits(inferior[take], axis=1, bitorder="little")[:, 0]
    errors = np.count_nonzero(data["ties"][:, take] & mask, axis=1)
    return int(take.sum()), errors.tolist()


def suffix_certificate(keys, logits):
    """Retrospective guarantee for every distinct five-bit support of a given size.

    At horizon one, two previously purchased columns are fixed. Rotate them
    to the top two bits and complement them to zero. The injective remaining
    support is now any nonempty subset of the three-cube. A split certifies
    its singleton outcomes. It suffices to inspect the score of an action on
    supports where legal tests disagree about the attainable singleton count.
    """
    from math import comb

    needed = set()
    count = Counter()
    margins = {}
    for n in SIZES:
        for s in range(1, 256):
            cuts = [(s & c, s & ~c) for c in COLUMNS[:3] if 0 < s & c < s]
            values = [int(a.bit_count() == 1) + int(b.bit_count() == 1) for a, b in cuts]
            if len(set(values)) < 2:
                continue
            count[n, s.bit_count()] += 1
            by_map = {}
            for limited in (False, True):
                vectors = [encoded(action_key(n, 1, a, b, limited)) for a, b in cuts]
                require(all(v in keys for v in vectors), "absent last-purchase logit")
                needed.update(vectors)
                by_map[limited] = [keys[v] for v in vectors]
            optimal = max(values)
            for name, score in zip(POLICIES[2:], logits, strict=True):
                ids = by_map[name.startswith("smol_summary:")]
                good = max(
                    float(score[j]) for j, v in zip(ids, values, strict=True) if v == optimal
                )
                bad = max(float(score[j]) for j, v in zip(ids, values, strict=True) if v < optimal)
                diff = Fraction(good) - Fraction(bad)
                if name not in margins or margins[name] > diff:
                    margins[name] = diff
    require(
        count == {(n, w): c for n in SIZES for w, c in ((4, 48), (5, 24))},
        "unexpected three-cube cases",
    )
    trained = [v for name, v in margins.items() if not name.startswith("smol_init:")]
    passing = [
        int(name.split(":")[1])
        for name, v in margins.items()
        if name.startswith("smol_init:") and v > 0
    ]
    require(len(trained) == 60 and min(trained) > 0, "a trained policy admits a last-step error")
    return {
        "candidate_counts": list(SIZES),
        "five_bit_supports": sum(comb(32, n) for n in SIZES),
        "suffixes_per_size": 255,
        "decisive_four_word_suffixes": 48,
        "decisive_five_word_suffixes": 24,
        "distinct_required_vectors": len(needed),
        "trained_certified": len(trained),
        "least_trained_logit_gap": str(min(trained)),
        "initializations_certified": passing,
    }


def verify(folder, *, population_only=False, weights=False, directory=RESULTS):
    cases = read_population(folder)
    summary = check_population(cases)
    summary["posthoc_pointwise"] = {}
    info = ceilings(cases, summary["posthoc_pointwise"])
    check_csv(folder / "information.csv", info)
    summary["ceilings"] = {k: v for k, v in info[0].items() if k.endswith("_fraction")}
    if population_only:
        return summary
    keys, logits = score_archive(folder, weights, directory)
    seen, totals = {}, {}
    stats = []
    active, counts = 0, Counter()
    for n in SIZES:
        data = read_graph(folder, n, cases)
        layers = inspect_graph(n, data, keys, logits, seen)
        check_decisions(layers, data)
        totals[n] = statistics(n, data)
        opportunities, misses = last_purchase_errors(data)
        active += opportunities
        counts.update(dict(zip(POLICIES, misses, strict=True)))
        events = int(data["events"].size // 4)
        stats.append({"rows": n, "states": len(data["nodes"]), "arm_policy_orders": events})
        del data, layers
    require(set(keys) == set(seen), "unused feature vectors")
    seedwise, means = rate_tables(info, totals)
    check_csv(folder / "per_seed.csv", seedwise)
    check_csv(folder / "policies.csv", means)
    summary["posthoc_last_purchase"] = {
        "states_with_unequal_choices": active,
        "policies_with_any_suboptimal_maximizer": {k: v for k, v in counts.items() if v},
    }
    summary.update(
        layers=stats,
        feature_vectors=len(seen),
        policies=len(POLICIES),
        parameter_replay=weights,
        reconstructed_orders=sum(d["arm_policy_orders"] for d in stats),
        seed_rows=len(seedwise),
        policy_rows=len(means),
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS / "census")
    parser.add_argument("--results", type=Path, default=RESULTS, help="root for weight replay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", action="store_true", help="require exact CPU weight replay")
    mode.add_argument(
        "--population-only", action="store_true", help="use the standard library only"
    )
    parser.add_argument(
        "--suffix",
        action="store_true",
        help="only certify the final purchase, optionally with --weights",
    )
    args = parser.parse_args()
    if args.suffix:
        if args.population_only:
            parser.error("--suffix requires numerical scores")
        certificate = suffix_certificate(*score_archive(args.folder, args.weights, args.results))
        print(json.dumps({"parameter_replay": args.weights, **certificate}, indent=2))
        return
    print(
        json.dumps(
            verify(
                args.folder,
                population_only=args.population_only,
                weights=args.weights,
                directory=args.results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
