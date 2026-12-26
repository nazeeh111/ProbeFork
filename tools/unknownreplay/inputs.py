"""Validate fit provenance and execute both settings from their public descriptions."""

from gzip import decompress
from hashlib import sha256
import json
from math import sqrt

import numpy as np

from tools.poolingreplay.inputs import gate_answers, optical_answers

from . import DATA, MODES, PROTOCOL, SEEDS, SOURCES, STUDY, TRAIN, digest, pin, require


def inventory(folder, pilot):
    """Validate the entire model roster before opening any transfer populations."""
    pin()
    seeds = (257,) if pilot else SEEDS
    steps = 8 if pilot else 384
    roster = {f"{m}-{s}" for m in MODES for s in seeds}
    for kind, ext in (("fit", "npz"), ("training", "npz"), ("reports", "json")):
        require({p.stem for p in (folder / kind).glob("*." + ext)} == roster, "run inventory", kind)
    receipts = {}
    for s in seeds:
        draws = digest(folder / f"draws/{s}.npz")
        for m in MODES:
            label = f"{m}-{s}"
            path = folder / f"reports/{label}.json"
            rec = json.loads(path.read_bytes())
            expected = dict(
                mode=m,
                seed=s,
                steps=steps,
                systems=32,
                parameters=720,
                protocol=PROTOCOL,
                training=TRAIN,
                draws=draws,
                source=SOURCES,
            )
            require(expected == rec["config"], "fit settings", label)
            for group in ("fit", "training"):
                require(
                    digest(folder / f"{group}/{label}.npz") == rec[group],
                    "different fit",
                    group,
                    label,
                )
            receipts[label] = digest(path)
    return seeds, receipts


def execute(entry):
    family = entry["family"]
    base = family["base"]
    read = gate_answers if entry["domain"] == "circuit" else optical_answers
    slot = family["slot"]
    require(base["domain"] == entry["domain"] and len(base["hypotheses"]) == 16, "device identity")
    actual = []
    for side in ("left", "right"):
        probes = list(base["probes"])
        reverse = list(base["invert"])
        test, polarity = family["arms"][side]
        probes.insert(slot, test)
        reverse.insert(slot, polarity)
        flips = sum(x << j for j, x in enumerate(reverse))
        words = [read(base["apparatus"], h, probes) ^ flips for h in base["hypotheses"]]
        cols = [sum((w >> j & 1) << k for k, w in enumerate(words)) for j in range(7)]
        require(entry["columns"][side] == cols, "compiled output", entry["id"], side)
        require(cols[:slot] + cols[slot + 1 :] == entry["columns"]["base"], "base")
        actual.append(cols)
    require(actual[0][slot] != actual[1][slot], "no intervention")

    def partition(cols):
        labels = {}
        for i in range(16):
            pattern = tuple(x >> i & 1 for x in cols)
            labels.setdefault(pattern, []).append(i)
        return sorted(labels.values())

    left = partition(actual[0])
    require(
        left == partition(actual[1]) and len(left) > len(partition(entry["columns"]["base"])),
        "not a common refinement",
        entry["id"],
    )
    return actual


def systems(tag):
    pilot = tag == "pilot"
    key = "train" if pilot else tag
    config = json.loads((STUDY / "cohorts.json").read_bytes())[key]
    source = json.loads((DATA / "receipt.json").read_bytes())["generated"][key]
    records = [
        json.loads(row) for row in decompress((DATA / f"{key}.jsonl.gz").read_bytes()).splitlines()
    ]
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(sha256(canonical).hexdigest() == source["logical"], "system digest", tag)
    require(len(records) == config["count"], "population count", tag)
    if pilot:
        require(source["logical"] == TRAIN, "training input")
        records = records[:32]
    ids = []
    columns = []
    for i, item in enumerate(records):
        require(
            item["id"] == f"{key}-{i:05}"
            and item["mode"] == config["mode"]
            and item["domain"] == config["domain"]
            and item["m"] == 6
            and item["n"] == 16
            and item["budget"] == 3,
            "cohort mismatch",
            i,
        )
        ids.append(f"pilot-{i}" if pilot else item["id"])
        columns.append(execute(item))
    return np.array(ids), np.asarray(columns, np.int64)


def initial(seed):
    """CPU MT19937 uniforms, retaining the low 53 bits of consecutive word pairs.

    Linear layers consume the 16 by 13 matrix, the 16 offsets and then
    the scalar readout in that order. All three heads share the stream.
    """
    stream = np.random.RandomState(seed)
    words = stream.randint(0, 1 << 32, (720, 2), dtype=np.uint64)
    mantissa = ((words[:, 0] << 32) | words[:, 1]) & ((1 << 53) - 1)
    centered = mantissa.astype(np.float64) * 2.0**-52 - 1
    gain = sqrt(2 / (1 + sqrt(5) ** 2))
    bound = np.repeat(
        [sqrt(3) * (gain / sqrt(13)), 1 / sqrt(13), sqrt(3) * (gain / sqrt(16))], [208, 16, 16]
    )
    values = centered.reshape(3, 240) * bound
    params = {}
    for h, v in enumerate(values):
        params[f"{h}.0.weight"] = v[:208].reshape(16, 13)
        params[f"{h}.0.bias"] = v[208:224]
        params[f"{h}.2.weight"] = v[224:].reshape(1, 16)
    return params


def parameters(folder, seeds):
    bank = {}
    for s in seeds:
        init = initial(s)
        bank[f"initial-{s}"] = bank[f"initial_masked-{s}"] = init
        for mode in MODES:
            label = f"{mode}-{s}"
            with np.load(folder / f"fit/{label}.npz", allow_pickle=False) as z:
                require(sorted(z.files) == sorted(init), "parameter roster")
                params = dict(z.items())
            for k, v in params.items():
                require(
                    v.shape == init[k].shape and v.dtype == np.float64 and np.isfinite(v).all(),
                    "invalid parameter",
                    label,
                    k,
                )
            bank[label] = params
    return bank
