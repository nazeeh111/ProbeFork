"""Use earlier circuit paths, reports and deliberate corruptions. No new study inputs."""

from __future__ import annotations

from copy import deepcopy
from functools import partial

import numpy as np

from tools import check_contexts as ref
from tools.placementcheck.data import read
from tools.unknowncheck.inputs import require

from .actions import classical, exact, tree
from .designs import COHORTS, PROTOCOL, ROOT, SEEDS, device, seed_order, verify_receipt
from .evidence import geometry, reports, verify_reader
from .models import build, features, frozen, pooled


def rejects(run, token):
    try:
        run()
    except ValueError as err:
        require(token in str(err), "unexpected rejection", err)
    else:
        raise AssertionError(f"missed corruption of {token}")


def check_metadata():
    """Exercise the ledger format without depending on fresh study outputs."""
    files = {"first": "hash"}
    spec = {"start": 10, "count": 2}
    entry = {"last": 12, "size": 2, "logical": "hash", "skipped": {"11": "collision"}}
    receipt = {"protocol": PROTOCOL, "cohorts": COHORTS, "older": files, "generated": {"x": entry}}
    check = partial(verify_receipt, specs={"x": spec}, files=files)
    check(receipt)
    rejects(lambda: check(dict(receipt, older={})), "exclusion file hashes")
    rejects(lambda: check(dict(receipt, protocol="bad")), "plan hashes")
    seeds = partial(seed_order, "x", spec)
    require(seeds(entry) == [10, 12], "skipped seed")
    rejects(lambda: seeds(dict(entry, skipped={"011": "collision"})), "unaccounted seed")
    rejects(lambda: seeds(dict(entry, skipped={"12": "collision"})), "unaccounted seed")
    rejects(lambda: seeds(dict(entry, skipped={"11": "unknown"})), "skip reason")
    rejects(lambda: seeds(dict(entry, skipped=[11])), "skip reason")


def crosscheck(native, reader, cols):
    """Compare the two native computations with separate Python implementations."""
    for h in (4, 3, 2, 1):
        states = np.repeat(65535, len(cols)).astype(np.uint32)
        for j in range(4 - h):
            states &= np.where(cols[:, j] & 1, cols[:, j], 65535 ^ cols[:, j])
        mat = features(native, cols, states, h)
        for c, s, vec in zip(cols, states, mat, strict=True):
            legal = (c & s != 0) & (c & s != s)
            expected = ref.features(tuple(map(int, c)), int(s), h)
            exact(vec[legal], expected[legal], "public inputs")
    diff, _ = geometry(cols)
    dist = np.bitwise_count(diff)
    mis = np.bitwise_count(diff[:, 0] & 43)
    table = reader.edge.reshape(8, 8, 8, 2, 12)
    messages = table[mis[:, :, None], mis[:, None], dist, np.eye(16, dtype=int)]
    aggregate = np.concatenate((messages.max(2), messages.mean(2)), axis=-1)
    exact(aggregate, pooled(native, reader.edge, mis, dist), "edge pooling")


def main():
    check_metadata()
    native, models = build(), frozen()
    print("Loaded frozen models.", flush=True)
    n = 8
    data = read(ROOT / "results/datasets/circuit.jsonl.gz")[:n]
    for r in data:
        device(r, r)
    defective = deepcopy(data[0])
    defective["family"]["base"]["invert"][0] ^= 1
    rejects(lambda: device(defective, defective), "observations differ")
    cols = np.array([[r["columns"][a] for a in ref.ARMS] for r in data], dtype=np.uint32)
    diff, cells = geometry(cols)
    crosscheck(native, models[0][1], np.ascontiguousarray(cols.reshape(-1, 7)))
    print("Cross-checked summaries and messages.", flush=True)
    paths = np.full((1, len(SEEDS), n, 2, 2, 16, 4), -1, np.int8)
    d = {"traces": paths, "columns": cols}
    for a, arm in enumerate(ref.ARMS):
        menus = cols[:, a]
        expected = np.stack([classical(c) for c in menus], axis=1)
        for b, h in enumerate((3, 4)):
            label = f"circuit-{h}-{arm}.npz"
            with np.load(ROOT / "results/paths" / label) as p:
                names = p["names"].tolist()
                ix = [names.index(f"smol:{s}") for s in SEEDS]
                traces = p["traces"]
                exact(
                    expected[:, :, b, :, :h],
                    traces[[names.index(m) for m in ("entropy", "rollout")], :n],
                    "classical",
                )
                full, _ = tree(p["columns"], h, rng=np.random.default_rng(80941))
                exact(full[..., :h], traces[names.index("random:0")], "random")
                paths[0, :, :, b, a, :, :h] = traces[ix, :n]
                for j, (actor, _) in enumerate(models):
                    ours, _ = tree(menus, h, native=native, actor=actor)
                    exact(ours, paths[0, j, :, b, a], "smol", j, arm, h)
                if b == a == 0:
                    altered = ours.copy()
                    altered[0, 0, 0] = -1
                    rejects(partial(exact, ours, altered, "action"), "action")
                live = p["live"][ix, :n]
            with np.load(ROOT / "results/reports" / label) as r:
                for k in ("truth", "logits", "proposal", "accepted", "separator", "live"):
                    value = r[k][:, :n] if k != "live" else live
                    if k not in d:
                        d[k] = np.empty((*paths.shape[:-1], *value.shape[3:]), dtype=value.dtype)
                    d[k][0, :, :, b, a] = value
            print("Matched", label, flush=True)
    d["spent"] = (paths >= 0).sum(-1)
    checks = [verify_reader(native, net, d, j, diff, cells) for j, (_, net) in enumerate(models)]
    for k, token in (
        ("spent", "charge"),
        ("live", "survivors"),
        ("truth", "truth"),
        ("proposal", "membership"),
        ("separator", "separator"),
        ("accepted", "acceptance"),
        ("logits", "reader logit"),
    ):
        old = d[k].flat[0].item()
        d[k].flat[0] = old + 0.001 if k == "logits" else int(old) ^ 1
        rejects(lambda: verify_reader(native, models[0][1], d, 0, diff, cells), token)
        d[k].flat[0] = old
    wrong = paths[0, 0].copy()
    wrong[0, 0, 0, 0, 1] = wrong[0, 0, 0, 0, 0]
    rejects(lambda: reports(wrong, diff, cells), "repeated")
    print(
        f"Verified {d['truth'].size} earlier reports, max deviation {max(x for x, _ in checks):.8g}."
    )
    print("All deliberate corruptions rejected.")


if __name__ == "__main__":
    main()
