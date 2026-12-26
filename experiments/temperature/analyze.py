"""Estimate and compare confidence without changing the reader's verdict or evidence."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.merge import load
from .collect import verify_lock, write
from .data import CALIBRATION, COHORTS, POLICIES, SEEDS, TEST, require, save_json, sha
from .metrics import GRID, evaluate, loss_grid


DRAWS = 20_000
SEED = 261303
ENDS = (.05/8, 1-.05/8)
CONTRASTS = ("raw_minus_matched", "circuit_random_minus_matched",
             "optical_random_minus_matched", "interaction")


def estimates(lock):
    yield "unit", np.ones(len(SEEDS))
    yield "historical", np.asarray(lock["historical"])
    yield "fixed", np.full(len(SEEDS), 1.5)
    for d, domain in enumerate(CALIBRATION):
        for p, policy in enumerate(POLICIES):
            yield domain[4:]+"_"+policy, np.asarray(lock["fitted"][d][p])


def summary(tags, probabilities, y, valid, cost, correct_set):
    """Top-label confidence (including unresolved) is distinct from proof validity."""
    brier, nll, confidence, pred = probabilities
    correct = pred == y
    positive = pred < 2
    high = confidence >= .95
    refused = ~positive
    bad = ~correct
    require(np.array_equal(valid, correct & correct_set), "inconsistent grading", tags)
    k = np.minimum(9, (confidence*10).astype(int)).ravel()
    size = np.bincount(k, minlength=10)
    wins = np.bincount(k, correct.ravel(), minlength=10)
    masses = np.bincount(k, confidence.ravel(), minlength=10)
    counts = dict(trials=y.size, purchases=int(cost.sum()), correct=int(correct.sum()),
                  exact_set=int(correct_set.sum()), accepted=int(valid.sum()),
                  positives=int(positive.sum()), unsupported=int((positive & bad).sum()),
                  invalid_positive=int((positive & ~valid).sum()),
                  missed=int((refused & bad).sum()), confident=int(high.sum()),
                  confident_errors=int((high & bad).sum()),
                  confident_invalid=int((high & ~valid).sum()),
                  confident_positives=int((high & positive).sum()),
                  confident_unsupported=int((high & positive & bad).sum()),
                  confident_invalid_positive=int((high & positive & ~valid).sum()),
                  confident_refusals=int((high & refused).sum()),
                  confident_missed=int((high & refused & bad).sum()))
    metrics = dict(brier=float(brier.mean()), nll=float(nll.mean()),
                   ece=float(np.abs(masses-wins).sum()/y.size),
                   mean_cost=float(cost.mean()), accuracy=float(correct.mean()),
                   mean_confidence=float(confidence.mean()))
    bins = [dict(**tags, bin=i, total=int(size[i]), correct=int(wins[i]),
                 confidence_sum=float(masses[i])) for i in range(10)]
    return {**tags, **metrics, **counts}, bins


def report(key, data, lock, overall, per_seed, bins):
    for p, policy in enumerate(POLICIES):
        z, y = data["logits"][p], data["truth"][p]
        valid, cost = data["accepted"][p], data["spent"][p]
        exact = data["proposal"][p] == data["live"][p]
        for rule, temperatures in estimates(lock):
            tags = dict(cohort=key, policy=policy, calibration=rule)
            risks = evaluate(z, y, temperatures)
            row, hist = summary(tags, risks, y, valid, cost, exact)
            overall.append(row)
            bins.extend(hist)
            for i, seed in enumerate(SEEDS):
                scores = tuple(v[i] for v in risks)
                single = dict(**tags, seed=seed, temperature=float(temperatures[i]))
                record, _ = summary(single, scores, y[i], valid[i], cost[i], exact[i])
                per_seed.append(record)


def combinations(unit_s, scs, scr, sor, rcs, rcr):
    """Last axis follows the order in the protocol. A positive value favors matching."""
    return np.stack([unit_s-scs, scr-scs, sor-scs, (scr-scs)+(rcs-rcr)], axis=-1)


def targets(rows):
    block = {(r["policy"], r["calibration"], r["seed"]): r["brier"]
             for r in rows if r["cohort"] == "optics"}

    def at(method, calibration):
        return np.asarray([block[method, calibration, seed] for seed in SEEDS])

    return combinations(at("smol", "unit"), at("smol", "circuit_smol"),
                        at("smol", "circuit_random"), at("smol", "optics_random"),
                        at("random", "circuit_smol"), at("random", "circuit_random"))


def indices(draws):
    rng = np.random.default_rng(SEED)
    counts = {"seeds": len(SEEDS), **{k: COHORTS[k]["count"] for k in (*CALIBRATION, "optics")}}
    return {k: rng.integers(0, n, size=(draws, n), dtype=np.int64) for k, n in counts.items()}


def frequencies(index):
    n, m = index.shape
    return np.bincount((index+np.arange(n)[:, None]*m).ravel(),
                       minlength=n*m).reshape(n, m).astype(float)


def refit(nll, weights):
    """NLL array has [source policy, seed, instrument, grid] axes."""
    m = np.moveaxis(nll, 2, 0)
    loss = weights @ m.reshape(len(m), -1)
    return loss.reshape(len(weights), *m.shape[1:]).argmin(-1)


def briers(data):
    # [deploying policy, seed, grid, target system]
    return np.stack([[loss_grid(z, y, brier=True).T for z, y in zip(zs, ys, strict=True)]
                     for zs, ys in zip(data["logits"][:2], data["truth"][:2], strict=True)])


def score_replicates(nll, brier, ids, chunk=256):
    """Reweight whole test systems. The optimizing scale changes with each source draw."""
    unit_idx = np.flatnonzero(GRID == 1.)
    require(unit_idx.size == 1, "unit grid point")
    result = []
    for i in range(0, len(ids["seeds"]), chunk):
        group = slice(i, i+chunk)
        weights = {key: frequencies(x[group]) for key, x in ids.items()}
        # Only three of the eight matched-budget scale vectors enter the contrasts.
        c = refit(nll[0, :2], weights["fit_circuit"])
        o = refit(nll[1, 1:2], weights["fit_optics"])
        targets = weights["optics"]
        seeds = weights["seeds"]

        def value(policy, chosen):
            assigned = brier[policy, np.arange(seeds.shape[1]), chosen]
            risk = np.einsum("dsx,dx->ds", assigned, targets)/targets.shape[1]
            return (risk*seeds).mean(axis=1)

        unit = np.full_like(c[:, 0], unit_idx.item())
        result.append(combinations(value(0, unit), value(0, c[:, 0]), value(0, c[:, 1]),
                                   value(0, o[:, 0]), value(1, c[:, 0]), value(1, c[:, 1])))
    return np.concatenate(result)


def bootstrap(data, nll, per_seed):
    brier = briers(data)
    effects = targets(per_seed)
    ids = indices(DRAWS)
    identity = {k: np.arange(v.shape[1])[None] for k, v in ids.items()}
    point = effects.mean(0)
    require(np.allclose(score_replicates(nll, brier, identity)[0], point, atol=1e-12, rtol=0),
            "inconsistent unsampled contrasts")
    draws = score_replicates(nll, brier, ids)
    lo, hi = np.quantile(draws, ENDS, axis=0, method="linear")
    rows = [dict(contrast=k, effect=float(point[i]), low=float(lo[i]), high=float(hi[i]),
                 positive=int((effects[:, i] > 0).sum()), negative=int((effects[:, i] < 0).sum()))
            for i, k in enumerate(CONTRASTS)]
    archive = dict(**ids, contrasts=draws, labels=np.array(CONTRASTS),
                   per_seed=effects, lower=lo, upper=hi)
    return rows, archive


def read(folder, key):
    path = folder/"records"/f"{key}.npz"
    info = json.loads(path.with_suffix(".json").read_bytes())
    require(info["data"] == sha(folder/"data"/f"{key}.jsonl.gz")
            and info["records"] == sha(path) and info["scales"] == sha(folder/"scales.json"),
            "stale deployment", key)
    result = load(path)
    n = COHORTS[key]["count"]
    require(result["seeds"].tolist() == list(SEEDS) and result["policies"].tolist() == list(POLICIES)
            and result["ids"].tolist() == [f"{key}-{i:05d}" for i in range(n)],
            "unexpected order", key)
    shape = (len(POLICIES), len(SEEDS), n, 2, 2, 16)
    require(result["truth"].shape == shape and result["truth"].size == info["trials"],
            "incomplete records", key)
    require(np.array_equal(result["spent"], (result["traces"] >= 0).sum(-1)),
            "inconsistent charges", key)
    return result


def table(path, rows, check):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = buffer.getvalue().encode("utf8")
    if not check and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(payload)
    require(path.read_bytes() == payload, "changed table", path)


def analyze(folder, check=False):
    lock, nll = verify_lock(folder)
    overall, per_seed, bins = [], [], []
    outputs = ["scales.json", "bootstrap.npz"]
    for key in TEST:
        data = read(folder, key)
        outputs.append(f"records/{key}.json")
        report(key, data, lock, overall, per_seed, bins)
        if key == "optics":
            contrasts, archive = bootstrap(data, nll, per_seed)
            write(folder/"bootstrap.npz", check, **archive)
        print(key, data["truth"].size, "verdicts", flush=True)
    for name, records in (("summary", overall), ("per_seed", per_seed), ("bins", bins),
                          ("contrasts", contrasts)):
        path = f"tables/{name}.csv"
        table(folder/path, records, check)
        outputs.append(path)
    save_json(folder/"analysis.json",
              dict(script=sha(Path(__file__)), rng=SEED, resamples=DRAWS, limits=ENDS,
                   products={file: sha(folder/file) for file in outputs}), check)
    for row in contrasts:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    analyze(args.folder, args.check)
