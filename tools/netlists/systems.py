"""Build ordinary and counterfactual panels from reviewed external RTL."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import gzip
import json
from random import Random

from probefork import Family, Panel, Table
from probefork.generate import _candidates

from .devices import ALL, DESIGNS, DIGESTS, HERE, N, PEER, device, require
from .library import build, candidates, choose, diagnostics, response

RESULTS = HERE / "evidence"
COUNTS = {"pins": 64, "parity": 32}
ROLES = {"pins": ("ordinary",), "parity": ("left", "right")}
REGISTRATION = "fff41fb3705e43f355256755588eca2fda6554eb99a46241cbf9bc36468e900d"


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, f"different prior output at {path}")
    else:
        with path.open("xb") as f:
            f.write(content)


def save(path, obj):
    write(path, (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def pack(path, rows):
    data = b"".join(encode(r) + b"\n" for r in rows)
    if path.exists():
        require(gzip.decompress(path.read_bytes()) == data, f"different prior output at {path}")
    else:
        write(path, gzip.compress(data, mtime=0))
    require(gzip.decompress(path.read_bytes()) == data, "packed archive changed")


def cases(folder=RESULTS):
    for name in DESIGNS:
        with gzip.open(folder / f"{name}.jsonl.gz", "rt") as f:
            yield from map(json.loads, f)


def original_hashes():
    paths = sorted((HERE.parents[1] / "results/datasets").glob("*.jsonl.gz"))
    require(len(paths) == 16, "missing original exclusion archive")
    ledger = json.loads((HERE.parents[1] / "results/audit/provenance/ledger.json").read_text())
    block = set()
    files = {}
    for path in paths:
        files[path.name] = sha256(path.read_bytes()).hexdigest()
        reference = ledger["inputs"].get("datasets/" + path.name)
        if reference:
            require(files[path.name] == reference, "wrong source archive")
        with gzip.open(path, "rt") as f:
            for line in f:
                block.update(json.loads(line)["invariants"].values())
    return block, files


def invariant(cols):
    words = [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(16)]
    return digest((len(cols), sorted(sorted((x ^ y).bit_count() for y in words) for x in words)))


def pin_menu(lib, groups, rng):
    pool, _ = candidates(lib, groups, rng)
    if len(pool) < 7:
        return None

    def unpack(k):
        probe, inv = pool[k]
        mask = 1 << lib.chip.outputs.index(probe["wire"])
        return [mask, probe["vector"] % N, inv ^ rng.randrange(2)]

    return {"ordinary": [unpack(k) for k in rng.sample(list(pool), 7)]}, None


def parity_menu(lib, groups, rng):
    vectors = [0, *(1 << i for i in range(16)), N - 1, *rng.sample(range(N), 32)]
    rng.shuffle(vectors)
    responses = [[response(lib.words[g], v) for g in groups] for v in vectors]
    pools, base = {}, {}
    for mask in rng.sample(range(1, 1 << len(lib.chip.outputs)), 12):
        extra = {}
        for v, vals in zip(vectors, responses, strict=True):
            x = sum(((val & mask).bit_count() & 1) << i for i, val in enumerate(vals))
            if x in (0, N - 1):
                continue
            c = min(x, (N - 1) ^ x, key=lambda k: (k.bit_count(), k))
            extra.setdefault(c, (mask, v, int(c != x)))
            base.setdefault(c, extra[c])
        pools[mask] = extra
    for extra in pools.values():
        sampled = next(_candidates(rng, 16, 6, base, extra), None)
        if not sampled:
            continue
        cuts, x, y, control = sampled
        if rng.randrange(2):
            x, y = y, x
        flip = rng.randrange(2)
        slot = rng.randrange(7)
        old = [[base[k][0], base[k][1], base[k][2] ^ rng.randrange(2)] for k in cuts]
        menus = {"base": old}
        for side, key in zip(("left", "right", "control"), (x, y, control), strict=True):
            mask, vector, bit = extra[key]
            menus[side] = old[:slot] + [[mask, vector, bit ^ flip]] + old[slot:]
        return menus, slot
    return None


def observe(words, test):
    mask, vector, inv = test
    return ((response(words, vector) & mask).bit_count() & 1) ^ inv


def sentinel(lib, groups, peer):
    """First pin and bit with both contrastive and null constant stimuli."""
    for pin, foreign in enumerate(peer):
        external = int.from_bytes(foreign, "little")
        both = [ALL, ALL]
        for g in groups:
            word = int.from_bytes(lib.words[g][pin], "little")
            both[1] &= word
            both[0] &= ALL ^ word
        for bit, support in enumerate(both):
            contrary = support & (ALL ^ external if bit else external)
            agrees = support ^ contrary
            if contrary and agrees:
                return dict(
                    pin=pin,
                    bit=bit,
                    control=(agrees & -agrees).bit_length() - 1,
                    sentinel=(contrary & -contrary).bit_length() - 1,
                )
    return None


def sample_case(lib, regime, rng):
    groups, hypotheses = choose(rng, lib)
    choice = (pin_menu if regime == "pins" else parity_menu)(lib, groups, rng)
    if not choice:
        return None
    probes, slot = choice
    columns = {
        side: [sum(observe(lib.words[g], p) << i for i, g in enumerate(groups)) for p in menu]
        for side, menu in probes.items()
    }
    return dict(
        design=lib.chip.name,
        regime=regime,
        groups=groups,
        faults=[h._asdict() for h in hypotheses],
        slot=slot,
        measurements=probes,
        columns=columns,
    )


def panel(row, chip):
    """Portable Panel or Family. Each [mask, vector, invert] is one reading."""
    require(chip.name == row["design"], "wrong circuit")
    gates = chip.gates.copy()
    observers = {}

    def wire(mask):
        require(0 < mask < 1 << len(chip.outputs), "unknown output combination")
        if mask not in observers:
            selected = [w for j, w in enumerate(chip.outputs) if mask >> j & 1]
            active = selected[0]
            for w in selected[1:]:
                gates.append(["xor", active, w])
                active = 16 + len(gates)
            observers[mask] = active
        return observers[mask]

    def make(menu):
        args = [dict(wire=wire(mask), vector=v + N) for mask, v, _ in menu]
        return {"probes": args, "invert": [p[2] for p in menu]}

    plans = {side: make(probes) for side, probes in row["measurements"].items()}
    raw = dict(
        domain="circuit",
        apparatus=dict(inputs=17, gates=gates, out=chip.outputs[-1]),
        hypotheses=[dict(site=f["site"], stuck=f["stuck"]) for f in row["faults"]],
    )
    panels = {k: Panel.from_dict(dict(**raw, **v)) for k, v in plans.items()}
    for k, p in panels.items():
        require(p.compile() == Table(16, row["columns"][k]), "packaged device response differs")
    if row["regime"] == "pins":
        return panels["ordinary"]
    family = Family(panels["base"], panels["left"], panels["right"], panels["control"], row["slot"])
    family.check()
    return family


def make_cases(lib, regime, blocked, libraries, peer):
    rows = []
    counts = Counter()
    start = (
        62_000_000 + DESIGNS.index(lib.chip.name) * 100_000 + (50_000 if regime == "parity" else 0)
    )
    for seed in range(start, start + 4096):
        counts["attempts"] += 1
        row = sample_case(lib, regime, Random(seed))
        if row is None:
            counts["not_matched" if regime == "parity" else "insufficient"] += 1
            continue
        key = tuple(sorted(row["groups"]))
        if key in libraries:
            counts["duplicate_library"] += 1
            continue
        patterns = {invariant(menu) for menu in row["columns"].values()}
        if patterns & blocked:
            counts["invariant_collision"] += 1
            continue
        blocked.update(patterns)
        libraries.add(key)
        row.update(seed=seed, id=f"{lib.chip.name}-{regime}-{len(rows):03d}")
        if peer is not None:
            row.update(
                peer={
                    k: [observe(peer, p) for p in menu] for k, menu in row["measurements"].items()
                },
                capability=sentinel(lib, row["groups"], peer),
            )
        panel(row, lib.chip)
        rows.append(row)
        counts["accepted"] += 1
        if len(rows) == COUNTS[regime]:
            break
    require(rows, "empty design stratum")
    return rows, dict(counts)


def generate(folder, until=None):
    block, original = original_hashes()
    require(
        sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() == REGISTRATION,
        "study plan changed",
    )
    for name in DESIGNS:
        lib = build(name)
        peer = None
        if name in PEER:
            peer = tuple(x.to_bytes(N // 8, "little") for x in device(PEER[name]).truth())
        rows = []
        libraries, work = set(), {}
        for regime in COUNTS:
            out, counts = make_cases(lib, regime, block, libraries, peer)
            work[regime] = counts
            rows.extend(out)
            print(name, regime, counts, flush=True)
        save(
            folder / f"{name}.json",
            dict(sha256=DIGESTS[name], **lib.manifest(), counts=work, diagnostics=diagnostics(lib)),
        )
        pack(folder / f"{name}.jsonl.gz", rows)
        del lib
        if name == until:
            return
    save(folder / "sampling.json", dict(archives=original, protocol=REGISTRATION))
