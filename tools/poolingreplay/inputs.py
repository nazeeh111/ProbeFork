"""Recover the frozen public observations without invoking the generator."""

from collections import Counter
from gzip import decompress
from hashlib import sha256
import json
import operator

from tools.bindingreplay.population import Pair, columns

from . import ROOT, digest, require

DATA = ROOT / "results/pooling/data"
PUBLIC = {
    "paired": "2a6e6577e82554bde80d686cbf60c0f6bbea3d33a73ff27c4c3b0a26d2f3ab74",
    "circuit": "4a011d50fb2c7ad508f48a4b95a34284a4113bd4e3282971fa822152443e2995",
    "optics": "2448f02581815cc242067a7fafa38bba7fe5969161a043602a84e50ea7f08a0b",
}


def raw(kind):
    path = ROOT / "probefork/data/seven.tsv.gz" if kind == "paired" else DATA / f"{kind}.jsonl.gz"
    payload = decompress(path.read_bytes())
    require(sha256(payload).hexdigest() == PUBLIC[kind], "changed public data", kind)
    return payload.splitlines()


def source():
    report = json.loads((DATA / "source.json").read_bytes())
    require(
        report["pairs"]["records"] == PUBLIC["paired"]
        and all(report[k]["decoded"] == PUBLIC[k] for k in ("circuit", "optics")),
        "source hashes",
    )
    return {**PUBLIC, "source": digest(DATA / "source.json")}


def key(words):
    """Histogram of distances from each row, sorted over row identities."""
    return tuple(
        sorted(tuple(sorted(Counter((w ^ u).bit_count() for u in words).items())) for w in words)
    )


def changed(words, width=7):
    """A test identified by its own split and the winners of its complement batch."""
    candidates = []
    for j in range(width):
        support = Counter(w & ~(1 << j) for w in words)
        ones = sum((w >> j) & 1 for w in words)
        if min(ones, len(words) - ones) == 16 and sum(v == 1 for v in support.values()) == 6:
            candidates.append(j)
    require(len(candidates) == 1, "nonunique changed test", candidates)
    return candidates[0]


def pair_records():
    rows = raw("paired")
    require(len(rows) == 192, "paired population size")
    seen = set()
    last = -1
    for i, line in enumerate(rows):
        candidate, both, flips, lo, hi, *masks, control = map(int, line.split())
        require(last < candidate < 40000000 and len(masks) == 8, "paired record", i)
        require(control.bit_count() == 16 and both.bit_count() == 14, "control size", i)
        full = (1 << 34) - 1
        require(control not in masks and (full ^ control) not in masks, "repeated control")
        for slot in masks[-2:]:
            partitions = {min(c, full ^ c) for c in [*masks[:6], slot]}
            require(len(partitions) == 7 and 0 not in partitions, "degenerate partition")
        last = candidate
        pair = Pair(7, 1, columns(34, masks))
        pair.check()
        a, b = pair.words
        # Recover the ordinary cells directly from the two aligned responses.
        occ = Counter(x & 63 for x in a)
        require(set(k for k, v in occ.items() if v == 1) == {0, 1, 6, 7, 56, 62}, "singleton sites")
        require(sum(1 << k for k, v in occ.items() if v == 2) == both, "doubleton mask")
        require(
            all((x != y) == bool(flips >> (x & 63) & 1) for x, y in zip(a, b, strict=True)),
            "flipped names",
            i,
        )
        no_change = columns(34, [*masks[:6], control, control])[0]
        require(len(set(no_change)) == len(occ), "control splits an ordinary cell")
        for words in pair.words:
            d = key(words)
            require(d not in seen, "duplicate distance profile", i)
            seen.add(d)
            require(changed(words) == 6, "wrong slot", i)
            # Verify detection again after changing both labels and test polarities.
            moved = [
                sum(((w >> j & 1) ^ (j % 2)) << (6 - j) for j in range(7)) for w in words[::-1]
            ]
            require(changed(moved) == 0, "slot is position dependent")
        yield pair, (lo, hi)


def gate_answers(board, hypothesis, probes):
    """Evaluate the seven vectors at once as the bits of each internal signal."""
    ops = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}
    wires = [
        sum(((p["vector"] >> k) & 1) << i for i, p in enumerate(probes))
        for k in range(board["inputs"])
    ]
    used = False
    for op, left, right in board["gates"]:
        args = [left, right]
        if hypothesis["site"] == len(wires):
            used = True
            if "stuck" in hypothesis:
                wires.append((2 ** len(probes) - 1) * hypothesis["stuck"])
                continue
            args[hypothesis["pin"]] = hypothesis["source"]
        wires.append(ops[op](*(wires[k] for k in args)))
    require(used, "unused fault")
    return sum(wires[p["wire"]] & (1 << i) for i, p in enumerate(probes))


def optical_answers(board, hypothesis, probes):
    """Sum exact Gaussian-integer field amplitudes before thresholding."""
    require(board["period"] == 4, "optical period")
    roots = (1, -1j, -1, 1j)
    word = 0
    for i, p in enumerate(probes):
        field = complex(*p["ref"])
        for x, y, a in hypothesis["sites"]:
            field += a * roots[(p["u"] * x + p["v"] * y) % 4]
        energy = field * field.conjugate()
        require(energy.imag == 0 and energy.real.is_integer(), "intensity")
        word += int(energy.real > p["cut"]) << i
    return word


def panels(domain, seen):
    circuit = domain == "circuit"
    execute = gate_answers if circuit else optical_answers
    start = 94_000_000 if circuit else 95_000_000
    rows = raw(domain)
    require(len(rows) == 128, "wrong panel count", domain)
    for i, line in enumerate(rows):
        d = json.loads(line)
        p = d["panel"]
        stratum = "structure" if i % 2 else "mechanism"
        require(
            d["domain"] == p["domain"] == domain
            and d["mode"] == stratum
            and d["seed"] == start + i
            and d["n"] == len(p["hypotheses"]) == 16
            and d["width"] == len(p["probes"]) == len(p["invert"]) == 7,
            "panel",
            domain,
            i,
        )
        flip = sum(v << j for j, v in enumerate(p["invert"]))
        words = tuple(execute(p["apparatus"], h, p["probes"]) ^ flip for h in p["hypotheses"])
        require(len(set(words)) == 16, "indistinguishable hypotheses", domain, i)
        actual = [sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(7)]
        require(d["columns"]["random"] == actual, "apparatus disagrees with table", domain, i)
        require(len({min(c, 65535 ^ c) for c in actual} | {0}) == 8, "duplicate or constant tests")
        label = key(words)
        require(label not in seen, "repeated single-panel fingerprint")
        seen.add(label)
        yield words, stratum
