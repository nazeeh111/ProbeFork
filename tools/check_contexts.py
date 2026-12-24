"""Independent audit of the exploratory opening-context experiment.

Run from the repository root. The default checks the six completed datasets
against the released exclusion libraries using only Python's standard library.
Use --prefix N for a bounded, explicitly incomplete inspection of live files.
No policy estimates or confidence intervals are emitted in that mode.

    python -m tools.check_contexts results/contexts
    python -m tools.check_contexts results/contexts --runs
    python -m tools.check_contexts results/contexts --strict

--runs adds NumPy 2 and safetensors. It verifies the schedule, checkpoints,
all recorded decisions against the evidence, and the published tables. --strict
also uses PyTorch to regenerate the first gradients and every learned decision.
--window replays through the second log entry, covering both training budgets.
--refit additionally redoes all optimization and requires identical final weights.
Bit-exact training checks require compatible CPU arithmetic and library versions.
This file imports no study, simulator or solver modules. It makes no writes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, islice
from math import isclose, isfinite
from pathlib import Path

SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
ROLES = ("split", "shared")
ARMS = ("left", "right")
METHODS = ("paired", "standard")
BASELINES = ("entropy", "classes", "ec2", "rollout", "oracle", "fixed")
LEARNED = tuple(f"{r}_{t}" for r in ROLES for t in METHODS) + ("smol", "smol_standard")
FULL = 65535
ROWS = range(16)
STEPS = 384
BATCH = 48
# Checksums of sorted [filename, file SHA-256] lists. These 22 original archives
# provide an immutable exclusion set, including controls absent from scored arms.
EXCLUSIONS = {
    "datasets": "27c44983afdb2a353facd98c5dc7025b9f3ccb4c0ac52dbfc0ffaf2ad5ecfb81",
    "recordings/data": "c1a6c5c288f93d39b717b41a222bf0579c0babbc184f82570799bb3c44335fa2",
}
BANK_HASH = "469d218512d107b035edf6ffacb9fc3701c54556eb5f1001ea52068c2025c71b"
# Protocol constants are independent of mutable run files and command-line overrides.
CHIPS = {
    "train3": (3, 51_000_000, 512),
    "train4": (4, 52_000_000, 512),
    "test3": (3, 53_000_000, 96),
    "test4": (4, 54_000_000, 96),
}
LIGHT = {"challenge3": (3, 55_100_000, 128), "challenge4": (4, 55_200_000, 128)}
# Bit v is a primary input's value at stimulus v.
INPUTS = [sum(((v >> j) & 1) << v for v in range(256)) for j in range(8)]


def require(test, message):
    if not test:
        raise ValueError(message)


def integer(value, limit):
    return type(value) is int and 0 <= value < limit


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate key")
    return data


def decode(s):
    return json.loads(s, object_pairs_hook=unique)


def records(path, limit=None):
    """Ignore only an unfinished final line of a live generator's staging file."""
    partial = path.suffix == ".partial"
    require(not partial or limit is not None, "partial input requires --prefix")
    with (open if partial else gzip.open)(path, "rb") as stream:
        for line in islice(stream, limit):
            if partial and not line.endswith(b"\n"):
                break
            yield decode(line)


def exclusions(original):
    systems, signatures, sources = set(), set(), []
    optics = []
    for folder, expected in EXCLUSIONS.items():
        files = sorted((original / folder).glob("*.jsonl.gz"))
        hashes = [(p.name, checksum(p)) for p in files]
        require(digest(hashes) == expected, f"missing or changed original libraries in {folder}")
        if folder == "datasets":
            sources = hashes
        for path in files:
            for row in records(path):
                if "system" in row:
                    systems.add(row["system"])
                signatures.update(row["invariants"].values())
                if path.name == "optics.jsonl.gz":
                    optics.append(row)
    return systems, signatures, sources, optics


def circuit(panel):
    """Bit-slice all 256 inputs to check fault distinguishability at the output."""
    chip = panel["apparatus"]
    gates = chip["gates"]
    out = chip["out"]
    require(chip["inputs"] == 8 and out == len(gates) + 7, "incorrect chip terminals")
    for site, (op, u, v) in enumerate(gates, 8):
        require(
            op in {"and", "or", "xor"} and integer(u, site) and integer(v, site), "invalid gate"
        )
    seen, states = set(), []
    for fault in [None, *panel["hypotheses"]]:
        if fault is not None:
            require(
                set(fault) == {"site", "stuck"}
                and integer(fault["site"], out + 1)
                and fault["site"] >= 8
                and integer(fault["stuck"], 2),
                "invalid stuck fault",
            )
        wires = INPUTS.copy()
        for op, u, v in gates:
            x, y = wires[u], wires[v]
            value = (x & y) if op == "and" else (x | y) if op == "or" else (x ^ y)
            if fault and fault["site"] == len(wires):
                value = ((1 << 256) - 1) * fault["stuck"]
            wires.append(value)
        if fault:
            require(
                wires[out] not in seen and 16 <= wires[out].bit_count() <= 240,
                "inadmissible or duplicate output function",
            )
            states.append(wires)
        seen.add(wires[out])

    def measure(probe, invert, added):
        wire, v = probe["wire"], probe["vector"]
        require(
            integer(v, 256)
            and integer(wire, out + 1)
            and (8 <= wire < out if added else wire == out),
            "wrong output or tap stimulus",
        )
        return sum((((w[wire] >> v) & 1) ^ invert) << i for i, w in enumerate(states))

    return measure


def optics(panel):
    """Compute the four quadratures directly from each positive mask."""
    require(panel["apparatus"] == {"period": 4, "radius": 2}, "invalid optical apparatus")
    masks = [h["sites"] for h in panel["hypotheses"]]
    require(
        len({tuple(sorted(map(tuple, sites))) for sites in masks}) == len(masks),
        "duplicate physical aperture",
    )
    for sites in masks:
        require(
            len(sites) == len(masks[0])
            and 6 <= len(sites) <= 8
            and len({tuple(site) for site in sites}) == len(sites)
            and all(type(coord) is int for site in sites for coord in site)
            and all(abs(x) <= 2 and abs(y) <= 2 and w == 1 for x, y, w in sites),
            "invalid aperture",
        )

    def measure(probe, invert, added):
        u, v = probe["u"], probe["v"]
        a, b = probe["ref"]
        require(
            integer(u, 4)
            and integer(v, 4)
            and (u or v)
            and integer(probe["cut"], 256)
            and all(type(x) is int for x in (a, b))
            and a * b == 0
            and (1 <= abs(a + b) <= 3 if added else a == b == 0),
            "wrong detector or reference",
        )
        column = 0
        for i, sites in enumerate(masks):
            phase = Counter((u * x + v * y) % 4 for x, y, _ in sites)
            intensity = (a + phase[0] - phase[2]) ** 2 + (b + phase[3] - phase[1]) ** 2
            column |= ((intensity > probe["cut"]) ^ invert) << i
        return column

    return measure


def partition(cols):
    by_word = defaultdict(int)
    for i in ROWS:
        word = sum(((c >> i) & 1) << j for j, c in enumerate(cols))
        by_word[word] |= 1 << i
    return by_word


def invariant(cols):
    words = [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in ROWS]
    return digest([len(cols), sorted(sorted((u ^ v).bit_count() for v in words) for u in words)])


def orientation(col):
    """The smaller side is canonical. A balanced canonical cut omits row 15."""
    return (col.bit_count(), col) > ((FULL ^ col).bit_count(), FULL ^ col)


def solve(cols, h, ban=None, policy=None):
    """Full and forced optimal vectors. Maximize mass, then minimize total tests."""
    cells = frozenset(partition(cols).values())

    @lru_cache(None)
    def value(rows, left):
        if rows in cells:
            return rows.bit_count(), 0
        best = (0, 0)
        if left:
            for j, col in enumerate(cols):
                if j != ban and 0 < (col & rows) < rows:
                    best = max(best, take(rows, left, col))
        return best

    def take(rows, left, col):
        a, b = value(rows & col, left - 1), value(rows & ~col, left - 1)
        return a[0] + b[0], a[1] + b[1] - rows.bit_count()

    best = value(FULL, h)
    forced = [take(FULL, h, c) for c in cols] if ban is None else []
    if policy is not None:

        def walk(s, depth):
            score = value(s, depth)
            if not depth or not score[1]:
                return
            j = next(
                i for i, c in enumerate(cols) if 0 < (c & s) < s and take(s, depth, c) == score
            )
            for i in ROWS:
                if s >> i & 1:
                    policy[i, h - depth] = j
            walk(s & cols[j], depth - 1)
            walk(s & ~cols[j], depth - 1)

        walk(FULL, h)
    value.cache_clear()
    return [t[0] for t in [best, *forced]], [-t[1] for t in [best, *forced]]


def gap(q):
    """Count only, allowing *every* tied best opening, irrespective of query cost."""
    x, y = q
    return x[0] + y[0] - max(a + b for a, b in zip(x[1:], y[1:], strict=True))


def validate_family(data, domain, m, slot):
    family = data["family"]
    panel = family["base"]
    require(panel["domain"] == domain and len(panel["hypotheses"]) == 16, "wrong mechanism library")
    require(integer(family["slot"], m + 1) and family["slot"] == slot, "wrong tap slot")
    read = (circuit if domain == "circuit" else optics)(panel)
    require(
        len(panel["probes"]) == m
        and len(panel["invert"]) == m
        and all(integer(x, 2) for x in panel["invert"]),
        "wrong base shape or polarity",
    )
    base = [read(q, flip, False) for q, flip in zip(panel["probes"], panel["invert"], strict=True)]
    old = set(partition(base).values())
    columns = {"base": base}
    extra = {}
    require(set(family["arms"]) == {"left", "right", "control"}, "wrong set of refinements")
    for arm, (probe, flip) in family["arms"].items():
        require(integer(flip, 2), "invalid added polarity")
        extra[arm] = read(probe, flip, True)
        cols = base[:slot] + [extra[arm]] + base[slot:]
        cuts = {min(c, FULL ^ c) for c in cols}
        require(
            0 not in cuts and len(cuts) == m + 1,
            f"constant, duplicate or complementary test in {arm}",
        )
        columns[arm] = cols
    x, y, z = (extra[k] for k in (*ARMS, "control"))
    require(
        x not in (y, FULL ^ y)
        and x.bit_count() == y.bit_count() == z.bit_count()
        and orientation(x) == orientation(y) == orientation(z),
        "added measurement balance or orientation",
    )
    refined = set(partition(columns["left"]).values())
    require(
        refined != old
        and refined == set(partition(columns["right"]).values())
        and old == set(partition(columns["control"]).values()),
        "wrong target partitions",
    )
    # Only the extra column changes. Its two-way counts with every old probe
    # and the marginals identify every 2x2 table in each multiplicity stratum.
    strata = defaultdict(int)
    for block in refined:
        strata[block.bit_count()] |= block
    for mask in strata.values():
        for probe in [FULL, *base]:
            require(
                (probe & mask & x).bit_count() == (probe & mask & y).bit_count(),
                "stratified pairwise observations differ",
            )
    for other in (y, FULL ^ y):
        require(
            any((x & s).bit_count() != (other & s).bit_count() for s in old),
            "exchangeable refinements",
        )
    require(encode(columns) == encode(data["columns"]), "observations differ from simulator")
    fingerprints = {k: invariant(v) for k, v in columns.items()}
    require(fingerprints == data["invariants"], "stale table fingerprints")
    return columns


def validate_design(row, optical=False):
    """Return independently checked system key, invariants and split gap in rows."""
    h = row["budget"]
    m = 7 if optical else 6
    require(row["n"] == 16 and row["m"] == m and h in (3, 4), "wrong dimensions")
    if optical:
        require(
            (row["kind"], row["domain"], row["mode"]) == ("stress", "optics", "train"),
            "incorrect optical population",
        )
        groups = [row]
        slot = row["family"]["slot"]
    else:
        require(
            set(row["contexts"]) == set(ROLES)
            and integer(row["changed"], 6)
            and integer(row["slot"], 7),
            "incorrect context keys or positions",
        )
        groups = [row["contexts"][k] for k in ROLES]
        slot = row["slot"]
    domain = "optics" if optical else "circuit"
    menus = [validate_family(g, domain, m, slot) for g in groups]
    base = groups[0]["family"]["base"]
    system = digest([base["apparatus"], sorted(base["hypotheses"], key=encode)])
    require(system == row["system"], "wrong system fingerprint")
    if not optical:
        other = groups[1]["family"]["base"]
        pos = row["changed"]
        require(
            encode(groups[0]["family"]["arms"]) == encode(groups[1]["family"]["arms"]),
            "changed tap settings",
        )
        require(
            all(encode(base[k]) == encode(other[k]) for k in ("hypotheses", "domain", "apparatus")),
            "different chip or candidate order",
        )
        require(
            [j for j in range(m) if base["probes"][j] != other["probes"][j]] == [pos]
            and all(base["invert"][j] == other["invert"][j] for j in range(m) if j != pos),
            "wrong changed stimulus",
        )
        for arm, a in menus[0].items():
            b = menus[1][arm]
            j = pos + int(arm != "base" and slot <= pos)
            require(
                [i for i in range(len(a)) if a[i] != b[i]] == [j]
                and a[j].bit_count() == b[j].bit_count()
                and orientation(a[j]) == orientation(b[j]),
                "substitution changed a balance, polarity or another cut",
            )
            require(
                set(partition(a).values()) == set(partition(b).values()),
                "substitution changed row identities in a target block",
            )
    q = [[solve(menu[side], h)[0] for side in ARMS] for menu in menus]
    require(gap(q[0]) > 0, "disjoint population admits a common optimum")
    if not optical:
        require(gap(q[1]) == 0, "shared population has disjoint optima")
        require([v[0] for v in q[0]] == [v[0] for v in q[1]], "refined optima changed")
    return system, {f for g in groups for f in g["invariants"].values()}, gap(q[0])


def screens(row, spec, previous, ordinal, optical):
    h, start, count = spec
    seed = row["seed"]
    require(
        integer(seed, start + (100_000 if optical else 500_000))
        and seed >= (start if previous is None else previous["seed"] + 1)
        and row["budget"] == h,
        "unordered or out-of-range seed",
    )
    s = row["search"]
    require(all(type(v) is int and v >= 0 for v in s.values()), "invalid screening counters")
    if optical:
        require(
            1 <= s["banks"] <= 2048 and 1 <= s["matched"] <= 48 * s["banks"], "optical screening"
        )
    else:
        require(
            s["banks"] == seed - start + 1
            and s["banks"] * 48 >= s["eligible"] >= s["disjoint"] >= ordinal + 1
            and s["proposed"] >= s["matching"] >= ordinal + 1
            and all(s.get(k, -1) >= v for k, v in (previous or {}).get("search", {}).items()),
            "inconsistent cumulative screening",
        )
    require(ordinal < count, "too many records")


def pairwise_shift(row):
    """Between contexts, only single-test balance is guaranteed.

    Within a context both refined arms have identical two-test counts, so
    comparing their left arms suffices to detect any raw joint-count change.
    """
    a, b = (row["contexts"][role]["columns"]["left"] for role in ROLES)
    return any(
        (a[i] & a[j]).bit_count() != (b[i] & b[j]).bit_count()
        for i, j in combinations(range(len(a)), 2)
    )


def datasets(root, original, limit=None):
    if limit is None:
        for cohort in (*CHIPS, *LIGHT):
            path = root / ("challenge" if cohort in LIGHT else "data") / f"{cohort}.jsonl.gz"
            if not path.is_file():
                raise FileNotFoundError(f"complete archive required, missing {path}")
    systems, seen, prior, original_optics = exclusions(original)
    pools = {"optics": original_optics}
    summary = {}
    for name, spec in {**CHIPS, **LIGHT}.items():
        h, start, count = spec
        optical = name in LIGHT
        parent = root / ("challenge" if optical else "data")
        path = parent / f"{name}.jsonl.gz"
        if limit is not None and not path.exists():
            path = parent / f"{name}.partial"
            if not path.exists():
                continue
        settings = {"budget": h, "start": start, "count": count}
        if optical:
            settings.update(domain="optics", mode="train", kind="stress", n=16, m=7)
            config = digest([settings, prior])
        else:
            config = digest([name, settings])
        rows = list(records(path, limit))
        require(rows and (limit is not None or len(rows) == count), f"incomplete {name}")
        gaps = []
        prefix = sha256()
        for i, row in enumerate(rows):
            key = f"{name}-{i:05d}"
            try:
                require(
                    row["id"] == key and row["config"] == config, "wrong record or design digest"
                )
                screens(row, spec, rows[i - 1] if i else None, i, optical)
                require(row["seed"] != 51_003_290, "rejected control collision reappeared")
                system, tables, delta = validate_design(row, optical)
                require(
                    system not in systems and seen.isdisjoint(tables),
                    "cross-system apparatus or table collision",
                )
                systems.add(system)
                seen.update(tables)
                gaps.append(delta)
                prefix.update(encode(row) + b"\n")
                if name == "train3" and i == 267:
                    require(
                        prefix.hexdigest()
                        == "5f7b08a2c084431085fc598459910edc67ad594dd3cf151f1e613f46e15ace73",
                        "changed pre-correction prefix",
                    )
            except (KeyError, ValueError, IndexError, TypeError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
        if optical and path.suffix == ".gz":
            prior.append((path.name, checksum(path)))
        pools[name] = rows
        summary[name] = {
            "records": len(rows),
            "first": rows[0]["seed"],
            "last": rows[-1]["seed"],
            "gap_range": [min(gaps), max(gaps)],
            "rows_sha256": prefix.hexdigest(),
        }
        if not optical:
            summary[name]["changed_joint_counts"] = sum(map(pairwise_shift, rows))
        if limit is None:
            print(f"Checked {len(rows)} systems in {name}", file=sys.stderr, flush=True)
    require(summary, "no context inputs found")
    return pools, summary


# Everything below is optional for the data-only audit. Import numeric libraries
# lazily so that verifying a release's populations needs no compiled extension.


def load_numeric(strict=False):
    global np, safe_open, torch
    import numpy as np
    from safetensors import safe_open

    if strict:
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)


def columns(rows, role, arm):
    return np.asarray(
        [(r if role is None else r["contexts"][role])["columns"][arm] for r in rows],
        dtype=np.uint32,
    )


def pools_for(data):
    return {
        role: np.stack(
            [
                np.stack([columns(data[f"train{h}"], role, side) for side in ARMS], axis=1)
                for h in (3, 4)
            ]
        )
        for role in ROLES
    }


def schedule(seed, size, steps=STEPS):
    """Rebuild independent Gumbels and one shared truth for each pair."""
    rng = np.random.default_rng(934503 + seed)
    exposure = sha256()
    for step in range(steps):
        index = rng.integers(size, size=BATCH)
        truth = rng.integers(16, size=BATCH, dtype=np.uint32).repeat(2)
        h = 3 + step % 2
        noise = rng.gumbel(size=(h, 2 * BATCH, 7)).astype(np.float32)
        shift = ((np.arange(2 * BATCH) ^ 1) + 2 * int(rng.integers(1, BATCH))) % (2 * BATCH)
        for v in (index, truth, noise, shift):
            exposure.update(v.tobytes())
        yield index, truth, h, noise, exposure.hexdigest()


def check_log(rows, config, draws):
    require(encode(rows[0]) == encode({"config": config}), "wrong training settings or library")
    items = rows[1:]
    steps = config["steps"]
    require(
        [r["step"] for r in items] == sorted({1, steps, *range(32, steps + 1, 32)}),
        "missing or repeated logging window",
    )
    previous = 0
    for entry in items:
        step = entry["step"]
        for key in ("trace", "grad") if step == 1 else ("trace",):
            token = entry[key]
            require(
                isinstance(token, str)
                and len(token) == 64
                and all(c in "0123456789abcdef" for c in token),
                f"invalid {key} digest at update {step}",
            )
        require(
            entry["window"] == step - previous
            and entry["episodes"] == 2 * BATCH * step
            and entry["exposure"] == draws[step - 1][-1],
            "training exposure mismatch",
        )
        require(
            all(
                isfinite(entry[k])
                for k in (
                    "reward",
                    "tests",
                    "entropy",
                    "adv_ms",
                    "loss",
                    "cpu_s",
                    "wall_s",
                    "grad_norm",
                )
            )
            and 0 <= entry["reward"] <= 1
            and 0 <= entry["tests"] <= 4
            and entry["grad_norm"] >= 0,
            "invalid training metrics",
        )
        previous = step
    return items


@lru_cache(maxsize=32768)
def features(cols, live, h):
    """Independent public summaries. No truth, assignment, or value-function input."""
    blocks = partition(cols)
    m = len(cols)

    def side(s):
        if not s:
            return (0.0,) * 16
        items = [(word, block) for word, block in blocks.items() if block & s]
        w, k = s.bit_count(), len(items)
        sizes = [block.bit_count() for _, block in items]
        cuts = [min(c & s, s & ~c) for c in cols if 0 < (c & s) < s]
        rows = [min(c.bit_count(), w - c.bit_count()) for c in cuts]
        counts = [sum(bool(block & c) for _, block in items) for c in cuts]
        balanced = [min(a, k - a) for a in counts]
        head = (
            w / 16,
            k / 16,
            k / (k + 2 ** (h - 1)),
            sum(i * i for i in sizes) / w**2,
            sizes.count(1) / k,
            2 * max(rows, default=0) / w,
            2 * max(balanced, default=0) / k,
            2 * sum(rows) / m / w,
            2 * sum(balanced) / m / k,
            len(cuts) / m,
            len(set(cuts)) / m,
        )
        if k == 1:
            return head + (0.0,) * 5
        one = two = nearest = isolated = hard = 0
        for (word, block), size in zip(items, sizes, strict=True):
            ds = [(v ^ word).bit_count() for v, _ in items if v != word]
            nearest += size * min(ds)
            one += ds.count(1)
            two += ds.count(2)
            smallest = min(v if block & c else k - v for c, v in zip(cuts, counts, strict=True))
            isolated += size * int(smallest == 1)
            hard = max(hard, smallest)
        return head + (
            one / (k * (k - 1)),
            two / (k * (k - 1)),
            nearest / (w * m),
            isolated / w,
            hard / k,
        )

    mat = []
    for c in cols:
        a, b = sorted((side(live & c), side(live & ~c)))
        mat.append([v for pair in zip(a, b, strict=True) for v in pair] + [h / 8, m / 25])
    return np.asarray(mat, dtype=np.float32)


def inputs(cols, live, h):
    x = np.stack([features(tuple(map(int, c)), int(s), h) for c, s in zip(cols, live, strict=True)])
    yes = cols & live[:, None]
    return torch.from_numpy(x), (yes > 0) & (yes != live[:, None])


def actor(seed, bank):
    """Recreate the rank-eight initialization and trainable parameter order."""
    nn = torch.nn
    torch.manual_seed(seed)
    model = nn.Module()
    for k, v in bank.items():
        model.register_buffer(k, torch.from_numpy(v))
    model.lora_a = nn.Linear(1536, 8, bias=False)
    model.lora_b = nn.Linear(8, 576, bias=False)
    nn.init.zeros_(model.lora_b.weight)
    model.readout = nn.Linear(576, 4, bias=False)
    model.scorer = nn.Sequential(nn.Linear(136, 64), nn.SiLU(), nn.Linear(64, 1))
    return model


def logits(model, x, valid):
    hidden = model.base + model.lora_b(model.lora_a(model.gate))
    normalized = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-5) * model.norm
    grid = model.readout(normalized)
    grid = grid - grid.mean(0)
    grid = grid * torch.rsqrt(grid.square().mean(0) + 1e-6)
    p = x * 16
    j = p.long().clamp_max(15)
    code = torch.lerp(grid[j], grid[j + 1], (p - j).unsqueeze(-1))
    y = model.scorer(code.flatten(-2)).squeeze(-1)
    require(torch.isfinite(y).all().item(), "nonfinite model scores")
    return y.masked_fill(~torch.from_numpy(valid), -1e9)


def gradient_step(model, cols, truth, noise, baseline, alpha):
    """Sample decisions without access to the partner's action or any oracle."""
    n = len(truth)
    actions = np.full((n, len(noise)), -1, np.int16)
    live = np.full(n, FULL, np.uint32)
    logprob = entropy = 0.0
    for t, epsilon in enumerate(noise):
        x, valid = inputs(cols, live, len(noise) - t)
        active = valid.any(1)
        valid[~active, 0] = True
        z = logits(model, x, valid)
        lp = z.log_softmax(1)
        entropy = entropy - (lp.exp() * lp).sum(1)
        choice = (z.detach() + torch.from_numpy(epsilon)).argmax(1)
        logprob = logprob + lp.gather(1, choice[:, None]).squeeze(1)
        actions[active, t] = choice.numpy()[active]
        cut = cols[np.arange(n), choice.numpy()]
        result = (cut >> truth) & 1
        live[active] &= np.where(result, cut, FULL ^ cut)[active]
    # Re-derive reward from full signatures rather than a reference label.
    same = np.where((cols >> truth[:, None]) & 1, cols, FULL ^ cols)
    reward = torch.from_numpy((np.bitwise_and.reduce(same, axis=1) == live).astype(np.float32))
    centered = reward - baseline
    advantage = centered - alpha * centered.reshape(-1, 2).flip(1).reshape(-1)
    loss = -(advantage * logprob + 0.005 * entropy).mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    return (
        actions,
        reward,
        {
            "loss": loss.item(),
            "grad_norm": grad.item(),
            "entropy": entropy.mean().item(),
            "adv_ms": advantage.square().mean().item(),
            "tests": (actions >= 0).sum() / n,
            "reward": reward.mean().item(),
        },
    )


def replay_optimizer(pool, bank, draws, config, logs, state, depth):
    model = actor(config["seed"], bank)
    stop = {"first": 1, "window": logs[min(1, len(logs) - 1)]["step"], "all": config["steps"]}[
        depth
    ]
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=0.005) if stop > 1 or depth == "all" else None
    )
    trace = sha256()
    baselines = {3: 0.5, 4: 0.5}
    totals = Counter()
    reports = {v["step"]: v for v in logs}
    for step, (ix, truth, h, noise, _) in enumerate(draws[:stop], 1):
        # Using the assigned budget here is essential. An index-only exposure
        # digest cannot distinguish using train3 for *both* budgets.
        batch = pool[h - 3, ix].reshape(2 * BATCH, 7)
        actions, reward, metrics = gradient_step(
            model, batch, truth, noise, baselines[h], config["alpha"]
        )
        if step == 1:
            gradients = b"".join(p.grad.numpy().tobytes() for p in model.parameters())
            require(sha256(gradients).hexdigest() == logs[0]["grad"], "first gradient mismatch")
        if optimizer:
            optimizer.step()
        baselines[h] = 0.95 * baselines[h] + 0.05 * metrics["reward"]
        trace.update(actions.tobytes() + reward.numpy().tobytes())
        totals.update(metrics)
        if step in reports:
            r = reports[step]
            require(trace.hexdigest() == r["trace"], f"policy replay differs at update {step}")
            require(
                all(
                    isclose(v / r["window"], r[k], rel_tol=1e-7, abs_tol=1e-8)
                    for k, v in totals.items()
                ),
                f"learning metrics differ at update {step}",
            )
            totals.clear()
    if stop == config["steps"] and optimizer:
        require(
            all(
                np.array_equal(value.numpy(), state[key])
                for key, value in model.state_dict().items()
            ),
            "trained tensors differ after refit",
        )


def load_weights(path, bank):
    with safe_open(str(path), framework="np") as f:
        cfg = decode(f.metadata()["config"])
        tensors = f.keys()
        state = {k: f.get_tensor(k) for k in tensors}
    shape = {
        "lora_a.weight": (8, 1536),
        "lora_b.weight": (576, 8),
        "readout.weight": (4, 576),
        "scorer.0.weight": (64, 136),
        "scorer.0.bias": (64,),
        "scorer.2.weight": (1, 64),
        "scorer.2.bias": (1,),
    }
    require(
        state.keys() == set(shape) | set(bank)
        and all(state[k].shape == v for k, v in shape.items())
        and all(v.dtype == np.float32 and np.isfinite(v).all() for v in state.values())
        and state["lora_b.weight"].any()
        and all(np.array_equal(state[k], v) for k, v in bank.items()),
        f"bad checkpoint tensors in {path.name}",
    )
    return cfg, state


def training(root, original, data, *, seeds=SEEDS, steps=STEPS, depth=None):
    """Read the four matched runs per seed and the two original comparators."""
    bankfile = original / "models/smol-bank.npz"
    require(checksum(bankfile) == BANK_HASH, "changed frozen bank")
    with np.load(bankfile, allow_pickle=False) as f:
        bank = {k: f[k] for k in ("gate", "base", "norm")}
    pools = pools_for(data)
    models = {}
    ledger = {}
    for seed in seeds:
        draws = list(schedule(seed, len(pools["split"][0]), steps))
        for role, table in pools.items():
            first = []
            for method in METHODS:
                name = f"{role}-{method}-{seed}"
                path = root / "weights" / (name + ".safetensors")
                cfg, state = load_weights(path, bank)
                expected = {
                    "label": role,
                    "method": method,
                    "seed": seed,
                    "steps": steps,
                    "batch": BATCH,
                    "n": 16,
                    "alpha": 0.5 if method == "paired" else 0.0,
                    "lr": 0.005,
                    "entropy": 0.005,
                    "horizons": [3, 4],
                    "params": 28033,
                    "source": BANK_HASH,
                    "tables": sha256(table.tobytes()).hexdigest(),
                }
                require(encode(cfg) == encode(expected), f"wrong checkpoint configuration {name}")
                rows = [decode(s) for s in path.with_suffix(".jsonl").read_text().splitlines()]
                logs = check_log(rows, expected, draws)
                pin = checksum(path)
                require(pin == logs[-1]["sha256"], f"changed checkpoint {name}")
                if depth:
                    replay_optimizer(table, bank, draws, cfg, logs, state, depth)
                key = (str(seed), role, method)
                ledger[key] = {
                    "params": 28033,
                    "steps": steps,
                    "episodes": steps * 2 * BATCH,
                    "padded": sum(t[2] for t in draws) * 2 * BATCH,
                    "checkpoint": pin,
                    "queries": round(sum(r["tests"] * r["window"] * 2 * BATCH for r in logs)),
                    "rewarded": round(sum(r["reward"] * r["window"] * 2 * BATCH for r in logs)),
                    "wall_s": logs[-1]["wall_s"],
                    "cpu_s": logs[-1]["cpu_s"],
                    "first_trace": logs[0]["trace"],
                    "first_grad": logs[0]["grad"],
                    "exposure": logs[-1]["exposure"],
                    "trace": logs[-1]["trace"],
                }
                first.append(logs[0])
                models[f"{role}_{method}:{seed}"] = state
            require(
                first[0]["trace"] == first[1]["trace"] and first[0]["grad"] != first[1]["grad"],
                f"wrong initial exposure or missing treatment {role} {seed}",
            )
        for mode in ("smol", "smol_standard"):
            cfg, state = load_weights(original / "weights" / f"{mode}-{seed}.safetensors", bank)
            require(
                cfg["seed"] == seed and cfg["mode"] == mode and cfg["steps"] == STEPS,
                "wrong original comparator",
            )
            models[f"{mode}:{seed}"] = state
        print(f"Checked training records for seed {seed}", file=sys.stderr, flush=True)
    return models, ledger


def controls(cols, h):
    """Enumerate optimal fixed plans, reference paths and forced adaptive values."""
    groups = partition(cols)
    focus = list(groups.values())
    cells = [next(s for s in focus if s >> i & 1) for i in ROWS]
    paths = np.full((len(BASELINES), 16, h), -1, np.int8)
    q, cost = solve(cols, h, policy=paths[4])
    fixed, subset = -1, 0
    for tests in combinations(range(len(cols)), h):
        mask = sum(1 << j for j in tests)
        projection = Counter(word & mask for word in groups)
        score = sum(
            block.bit_count() for word, block in groups.items() if projection[word & mask] == 1
        )
        if score > fixed:
            fixed, subset = score, mask

    def classes(s):
        return sum(bool(s & block) for block in focus)

    def uncut(s):
        n = s.bit_count()
        return n * (n * n - sum(k.bit_count() ** 2 for k in focus if k & s))

    def pick(s, j):
        return s & cols[j], s & ~cols[j]

    def balance(s, j):
        return min(v.bit_count() for v in pick(s, j))

    def tail(s, b):
        if s in focus:
            return s.bit_count()
        if not b:
            return 0
        j = max(range(len(cols)), key=lambda i: balance(s, i))
        return sum(tail(v, b - 1) for v in pick(s, j))

    def walk(s, b, mode):
        if not b or s in focus:
            return
        legal = [
            j
            for j, c in enumerate(cols)
            if 0 < (c & s) < s and (mode != "fixed" or (subset >> j) & 1)
        ]
        if not legal:
            return

        def rank(j):
            if mode == "entropy":
                return balance(s, j)
            if mode == "classes":
                return min(map(classes, pick(s, j)))
            if mode == "ec2":
                return -sum(map(uncut, pick(s, j)))
            if mode == "rollout":
                return sum(tail(v, b - 1) for v in pick(s, j)), balance(s, j)
            return -j

        j = max(legal, key=rank)
        for i in ROWS:
            if s >> i & 1:
                paths[BASELINES.index(mode), i, h - b] = j
        for child in pick(s, j):
            walk(child, b - 1, mode)

    for mode in BASELINES:
        if mode != "oracle":
            walk(FULL, h, mode)
    return cells, q, cost, fixed, subset, paths


def replay(cols, traces):
    """Track all still-possible alternatives explicitly and reject anticipation."""
    k, p, n, h = traces.shape
    require(
        n == 16
        and traces.dtype.kind == "i"
        and (traces >= -1).all()
        and (traces < cols.shape[1]).all(),
        "invalid measurement or padding",
    )
    # axes: policy, apparatus, truth, alternative row
    table = ((cols[:, None, :] >> np.arange(16, dtype=np.uint32)[:, None]) & 1).astype(bool)
    same = (table[:, :, None, :] == table[:, None, :, :]).all(-1)
    possible = np.ones((k, p, n, n), bool)
    stopped = np.zeros((k, p, n), bool)
    for t in range(h):
        choice = traces[:, :, :, t]
        acting = choice >= 0
        require(not (acting & stopped).any(), "measurement after stopping")
        require(
            not (possible & (choice[..., None] != choice[:, :, None, :])).any(),
            "choice depends on unobserved truth",
        )
        responses = table.transpose(0, 2, 1)[np.arange(p)[None, :, None], choice]
        equal = responses == np.diagonal(responses, axis1=-2, axis2=-1)[..., None]
        require(not (acting & ~(possible & ~equal).any(-1)).any(), "constant or repeated test")
        possible &= equal | ~acting[..., None]
        stopped |= ~acting
    certified = (possible == same).all(-1)
    require(
        not (stopped[len(BASELINES) :] & ~certified[len(BASELINES) :]).any(),
        "premature stop by a selector",
    )
    masks = possible @ (1 << np.arange(16, dtype=np.uint32))
    return certified, masks


def greedy(cols, h, name, models, seed):
    """Each node represents one public history. Match the study's batching order."""
    rng = np.random.default_rng(80941 + seed) if name == "random" else None
    if rng is None:
        state = models[f"{name}:{seed}"]
        model = actor(seed, {k: state[k] for k in ("gate", "base", "norm")})
        model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    ids = np.arange(len(cols))
    live = np.full(len(ids), FULL, np.uint32)
    out = np.full((len(ids), 16, h), -1, np.int8)
    for t in range(h):
        yes = cols[ids] & live[:, None]
        mask = (yes != 0) & (yes != live[:, None])
        active = mask.any(-1)
        if not active.any():
            break
        ids, live, mask = ids[active], live[active], mask[active]
        if rng is not None:
            selected = (rng.random(mask.shape) * mask).argmax(1)
        else:
            values = []
            with torch.no_grad():
                for i in range(0, len(ids), 1024):
                    sl = slice(i, i + 1024)
                    x, legal = inputs(cols[ids[sl]], live[sl], h - t)
                    values.append(logits(model, x, legal).argmax(1).numpy())
            selected = np.concatenate(values)
        node, row = np.nonzero((live[:, None] >> np.arange(16, dtype=np.uint32)) & 1)
        out[ids[node], row, t] = selected[node]
        child = cols[ids, selected] & live
        ids = np.tile(ids, 2)
        live = np.concatenate([child, live ^ child])
    return out


def roster(seeds):
    return [
        *BASELINES,
        *[f"random:{j}" for j in range(8)],
        *[f"{key}:{s}" for s in seeds for key in LEARNED],
    ]


def archive(path):
    with np.load(path, allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), f"duplicate arrays in {path}")
        return {k: src[k] for k in src.files}


def panel(path, rows, role, arm, h, names, models, strict):
    d = archive(path)
    cols = columns(rows, role, arm)
    slots = np.asarray([r["slot"] if role else r["family"]["slot"] for r in rows])
    p = len(rows)
    require(
        list(d["ids"]) == [r["id"] for r in rows]
        and list(d["names"]) == names
        and np.array_equal(d["columns"], cols)
        and np.array_equal(d["slot"], slots)
        and d["traces"].shape == (len(names), p, 16, h),
        f"wrong evidence roster at {path}",
    )
    ref = [controls(tuple(map(int, c)), h) for c in cols]
    for key, v in zip(
        ("cell", "q", "cost", "fixed", "subset"),
        zip(*(r[:-1] for r in ref), strict=True),
        strict=True,
    ):
        require(np.array_equal(d[key], v), f"invalid {key} at {path}")
    never = [
        solve(tuple(map(int, c)), h, ban=int(j))[0][0] for c, j in zip(cols, slots, strict=True)
    ]
    require(np.array_equal(d["never"], never), f"bad forbidden-test count at {path}")
    require(
        np.array_equal(d["traces"][:6], np.stack([v[-1] for v in ref], axis=1)),
        f"classical policy mismatch at {path}",
    )
    for i, key in enumerate(names[len(BASELINES) :], len(BASELINES)):
        mode, seed = key.split(":")
        if strict or mode == "random":
            regenerated = greedy(cols, h, mode, models, int(seed))
            require(np.array_equal(regenerated, d["traces"][i]), f"wrong policy {key} at {path}")
    solved, live = replay(cols, d["traces"])
    require(np.array_equal(d["live"], live), f"wrong survivor masks at {path}")
    q = np.asarray(d["q"], int)
    start = d["traces"][:, :, 0, 0]
    require(np.all(start >= 0), "missing root")
    opened = q[np.arange(p), start + 1]
    count = solved.sum(-1)
    require(np.all(count <= opened) and np.all(opened <= q[:, 0]), "exceeded attainable score")
    unique = np.bitwise_count(d["cell"].astype(np.uint32)) == 1
    measures = (d["traces"] >= 0).sum(-1)
    metrics = {
        "success": count / 16,
        "identified": (solved & unique).mean(-1),
        "ambiguous": (solved & ~unique).mean(-1),
        "unresolved": 1 - count / 16,
        "tests": measures.mean(-1),
        "regret": (q[:, 0] - count) / 16,
        "optimal_root": opened == q[:, 0],
        "first_regret": (q[:, 0] - opened) / 16,
        "later_regret": (opened - count) / 16,
        "posterior_rows": np.bitwise_count(live).mean(-1),
    }
    return {"root": start, "q": q, "opened": opened, "solved": solved, "metrics": metrics}


def measure(a, b):
    common = (a["q"][:, 1:] + b["q"][:, 1:]).max(-1)
    x, y = a["q"][:, 0], b["q"][:, 0]
    ar, br = a["opened"], b["opened"]
    success = a["solved"], b["solved"]
    margin = (ar + br - common) / 32
    switch = a["root"] != b["root"]
    require((margin[~switch] <= 0).all(), "common first action exceeds common bound")
    paired = {
        "switch": switch,
        "both_optimal": (ar == x) & (br == y),
        "margin": margin,
        "beats_common": margin > 0,
        "common": np.broadcast_to(common / 32, margin.shape),
        "attainable": np.broadcast_to((x + y) / 32, margin.shape),
        "disjoint": np.broadcast_to(x + y > common, margin.shape),
        "both_solved": (success[0] & success[1]).mean(-1),
        "one_solved": (success[0] ^ success[1]).mean(-1),
        "neither": (~success[0] & ~success[1]).mean(-1),
    }
    rates = {k: np.mean([a["metrics"][k], b["metrics"][k]], axis=0) for k in a["metrics"]}
    return paired, rates


@lru_cache(maxsize=5)
def bootstrap_draws(m, sizes, draws, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(m, size=(draws, m))
    samples = []
    for n in sizes:
        weights = np.zeros((draws, n), float)
        np.add.at(weights, (np.arange(draws)[:, None], rng.integers(n, size=(draws, n))), 1)
        samples.append(weights)
    return indices, samples


def estimate(parts, *, draws=10000, seed=81281):
    """The same matched optimization seeds, independent apparatus draws by stratum."""
    require(
        parts
        and all(
            x.ndim == 2 and x.size and len(x) == len(parts[0]) and np.isfinite(x).all()
            for x in parts
        ),
        "invalid matched panels",
    )
    indices, samples = bootstrap_draws(len(parts[0]), tuple(x.shape[1] for x in parts), draws, seed)
    total = np.zeros(draws)
    for matrix, weight in zip(parts, samples, strict=True):
        # Sum over sampled systems before indexing whole matched seed rows.
        clustered = weight @ matrix.T
        total += np.take_along_axis(clustered, indices, axis=1).sum(1) / matrix.size / len(parts)
    lo, hi = np.quantile(total, [0.025, 0.975])
    seedwise = np.mean([x.mean(1) for x in parts], axis=0)
    return {
        "estimate": float(seedwise.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "seeds": len(seedwise),
        "systems": sum(x.shape[1] for x in parts),
        "favoring": int((seedwise > 0).sum()),
        "by_seed": " ".join(f"{x:.12f}" for x in seedwise),
    }


def contrasts(values, groups):
    """Average the population contrast across baselines and keep the interaction unscaled."""
    factor = values.astype(float)
    a, b, c, d, main, _ = (factor[groups[k]] for k in LEARNED)
    return {
        "population": (a + b - c - d) / 2,
        "baseline": (a + c - b - d) / 2,
        "interaction": a - b - c + d,
        "split_minus_shared_paired": a - c,
        "split_minus_shared_standard": b - d,
        "split_paired_minus_main": a - main,
        "split_mean": (a + b) / 2,
        "shared_mean": (c + d) / 2,
        "split_paired": a,
        "split_standard": b,
    }


def compare_csv(path, keys, expected):
    pending = dict(expected)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(
            reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            f"bad header in {path}",
        )
        for row in reader:
            key = tuple(row[k] for k in keys)
            require(key in pending, f"extra or duplicate row {key} in {path}")
            for field, want in pending.pop(key).items():
                actual = row[field]
                if isinstance(want, str):
                    match = actual == want
                else:
                    match = isclose(float(actual), float(want), rel_tol=0.0, abs_tol=1e-11)
                require(match, f"wrong {field} in {path}, row {key}")
    require(not pending, f"missing {len(pending)} rows in {path}")


def evaluation(
    root,
    original,
    data,
    models,
    *,
    seeds=SEEDS,
    strict=False,
    cohorts=(*ROLES, "challenge", "optics"),
):
    names = roster(seeds)
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[name.partition(":")[0]].append(i)
    policies, by_seed, pairs, tests = {}, {}, {}, {}
    joint = defaultdict(list)
    episodes = 0
    for cohort in cohorts:
        role = cohort if cohort in ROLES else None
        for h in (3, 4):
            rows = data[
                f"test{h}" if role else f"challenge{h}" if cohort == "challenge" else "optics"
            ]
            parts = []
            for arm in ARMS:
                path = root / "paths" / f"{cohort}-{h}-{arm}.npz"
                parts.append(panel(path, rows, role, arm, h, names, models, strict))
                episodes += len(names) * len(rows) * 16
                if cohort == "optics":
                    d = archive(path)
                    prior = archive(original / "paths" / path.name)
                    for i, name in enumerate(names):
                        if name.partition(":")[0] in LEARNED[:4]:
                            continue
                        j = list(prior["names"]).index(name)
                        require(
                            np.array_equal(d["traces"][i], prior["traces"][j]),
                            f"changed original comparison {name}",
                        )
            matched, rates = measure(*parts)
            if cohort != "optics":
                require(
                    (matched["disjoint"] == (cohort != "shared")).all(), "cohort assignment drift"
                )
            for name, ix in groups.items():
                key = (cohort, str(h), name)
                for i in ix:
                    individual = {k: v[i].mean() for k, v in rates.items()}
                    individual["panel"] = "study"
                    by_seed[(*key, names[i].partition(":")[2])] = individual
                group = {k: v[ix].mean() for k, v in rates.items()}
                group["per_test"] = group["success"] / group["tests"]
                group["panel"] = "study"
                policies[key] = group
                pairs[key] = {k: v[ix].mean() for k, v in matched.items()}
            for metric in ("margin", "switch", "both_optimal", "success", "tests"):
                for term, delta in contrasts((matched | rates)[metric], groups).items():
                    tests[cohort, str(h), metric, term] = estimate([delta])
                    joint[cohort, metric, term].append(delta)
            print(f"Checked {cohort} at budget {h}", file=sys.stderr, flush=True)
    for (name, metric, term), strata in joint.items():
        require(len(strata) == 2, "one budget missing")
        # Only the old optics panel measures the *same* apparatus at both horizons.
        if name == "optics":
            strata = [(strata[0] + strata[1]) / 2]
        tests[name, "avg", metric, term] = estimate(strata)
    folder = root / "tables"
    key = ("cohort", "budget", "policy")
    compare_csv(folder / "policies.csv", key, policies)
    compare_csv(folder / "pairs.csv", key, pairs)
    compare_csv(folder / "seedwise.csv", (*key, "replicate"), by_seed)
    compare_csv(folder / "contrasts.csv", ("cohort", "budget", "metric", "contrast"), tests)
    return {
        "trajectories": episodes,
        "contrasts": len(tests),
        "policy_rows": len(policies),
        "challenge": {
            k: tests["challenge", "avg", "margin", k]
            for k in ("population", "split_mean", "interaction")
        }
        if "challenge" in cohorts
        else {},
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", nargs="?", type=Path, default=Path("results/contexts"))
    parser.add_argument(
        "--original", type=Path, default=Path("results"), help="original results directory"
    )
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--prefix",
        type=int,
        metavar="N",
        help="diagnostic only, at most N rows per available dataset",
    )
    stages.add_argument(
        "--runs", action="store_true", help="also audit training, paths and all tables"
    )
    stages.add_argument(
        "--strict",
        action="store_true",
        help="as --runs, plus exact first gradients and learned policy replay",
    )
    stages.add_argument(
        "--window",
        action="store_true",
        help="as --strict, but replay the first 32 optimizer updates",
    )
    stages.add_argument(
        "--refit", action="store_true", help="as --strict, plus full CPU reoptimization"
    )
    args = parser.parse_args()
    if args.prefix is not None and args.prefix < 1:
        parser.error("prefix must be positive")
    try:
        data, summary = datasets(args.root, args.original, args.prefix)
        result = {
            "scope": "diagnostic prefix" if args.prefix else "complete populations",
            "datasets": summary,
        }
        if args.runs or args.strict or args.refit or args.window:
            depth = (
                "all"
                if args.refit
                else "window"
                if args.window
                else "first"
                if args.strict
                else None
            )
            load_numeric(bool(depth))
            models, ledger = training(args.root, args.original, data, depth=depth)
            compare_csv(args.root / "tables/training.csv", ("seed", "context", "method"), ledger)
            results = evaluation(args.root, args.original, data, models, strict=bool(depth))
            result.update(
                scope="full archive",
                optimizer_replay=depth or "none",
                learned_replay=bool(depth),
                schedules=len(ledger),
                evaluation=results,
            )
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, IndexError, ImportError, OSError, RuntimeError) as exc:
        sys.exit(f"Context audit failed: {exc}")


if __name__ == "__main__":
    main()
