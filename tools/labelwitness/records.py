"""Read the catalog and selected NPZ arrays with just the standard library."""

import ast
import json
import struct
from fractions import Fraction
from gzip import open as gzopen
from hashlib import sha256
from math import prod
from pathlib import Path
from zipfile import ZipFile

from .bounds import require

ROOT = Path(__file__).resolve().parents[2]
LABEL = "plan-26001"
PLANNED = (1, 2, 4, 16)


def member(archive, name, shape, dtype):
    """Narrow reader for C-order NPY files with exact shape and element checks."""
    data = archive.read(name + ".npy")
    require(data[:8] == b"\x93NUMPY\x01\x00", "NPY version", name)
    begin = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:begin].decode("ascii"))
    require(header == {"shape": shape, "descr": dtype, "fortran_order": False}, name)
    size = int(dtype[2:]) * (4 if dtype.startswith("<U") else 1)
    require(len(data) - begin == prod(shape) * size, name, "byte count")
    return data[begin:]


def catalog():
    fit = ROOT / f"results/placement/fit/{LABEL}.npz"
    model = json.loads((ROOT / "probefork/data/utility.json").read_bytes())
    require(model["fit"] == sha256(fit.read_bytes()).hexdigest(), "checkpoint")
    with ZipFile(fit) as z:
        data = member(z, "weight", (1, 2), "<f8") + member(z, "bias", (1,), "<f8")
        weights = struct.unpack("<ddd", data)
    require(list(weights) == model["weights"], "portable weights")
    with gzopen(ROOT / "results/placement/data/aperture.jsonl.gz") as f:
        rows = [json.loads(s) for s in f]
    ids = "".join(r["id"] for r in rows)
    require(
        len(rows) == 320 and ids == "".join(f"aperture-{i:05}" for i in range(320)), "catalog order"
    )
    with ZipFile(ROOT / "results/placement/deployment/aperture.npz") as z:
        require(member(z, "ids", (320,), "<U14").decode("utf-32-le") == ids, "deployment ids")
        p = member(z, "priority", (640, 7), "|i1")
        orders = [tuple(p[i : i + 7]) for i in range(0, len(p), 7)]
        require(
            orders[::2] == orders[1::2] and all(sorted(x) == list(range(7)) for x in orders),
            "priorities",
        )
    return tuple(map(Fraction, weights)), rows, orders[::2]


def labels(d):
    with ZipFile(ROOT / f"results/refinement/labels-{d}.npz") as z:
        ids = member(z, "ids", (320,), "<U14").decode("utf-32-le")
        require(ids == "".join(f"aperture-{i:05}" for i in range(320)), "refinement ids")
        actors = member(z, "roster", (49,), "<U12").decode("utf-32-le")
        actor = [actors[j : j + 12].rstrip("\x00") for j in range(0, len(actors), 12)].index(LABEL)
        actions = member(z, "actions", (640, 49, 7), "|i1")
        live = member(z, "live", (640, 49, 32), "<u4")
        spent = member(z, "spent", (640, 49, 32), "|u1")
        positive = member(z, "positive", (640, 49, 32), "|b1")
        wins = member(z, "wins", (320, 49), "<i8")
        prices = member(z, "purchases", (320, 49), "<u8")

    def episode(i):
        index = 49 * i + actor
        return {
            "tree": struct.unpack_from("7b", actions, 7 * index),
            "live": struct.unpack_from("<32I", live, 128 * index),
            "spent": struct.unpack_from("32B", spent, 32 * index),
            "positive": struct.unpack_from("32?", positive, 32 * index),
        }

    return [
        {
            "wins": struct.unpack_from("<q", wins, 8 * (49 * i + actor))[0],
            "purchases": struct.unpack_from("<Q", prices, 8 * (49 * i + actor))[0],
            "arms": [episode(2 * i), episode(2 * i + 1)],
        }
        for i in range(320)
    ]


def optical(row):
    """Reconstruct complex fields from aperture coordinates and detector probes."""
    f = row["placement"]
    base, slot = f["base"], f["slot"]
    require(base["apparatus"]["period"] == 4 and base["domain"] == "optics", row["id"])

    def column(q, flip):
        result = 0
        for i, mask in enumerate(base["hypotheses"]):
            real, imag = q["ref"]
            for x, y, w in mask["sites"]:
                phase = (q["u"] * x + q["v"] * y) % 4
                real += (1, 0, -1, 0)[phase] * w
                imag += (0, -1, 0, 1)[phase] * w
            result |= ((real**2 + imag**2 > q["cut"]) ^ flip) << i
        return result

    common = [column(*spec) for spec in zip(base["probes"], base["invert"], strict=True)]
    answers = {}
    for key, desc in (("x", f["arms"]["left"]), ("y", f["arms"]["right"]), ("z", f["alternative"])):
        table = common[:]
        table.insert(slot, column(*desc))
        require(table == row["columns"][key], "physical mismatch", row["id"], key)
        answers[key] = table
    return [
        tuple(a + (b << 16) for a, b in zip(answers["x"], answers[y], strict=True))
        for y in ("y", "z")
    ]
