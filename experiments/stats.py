"""Recompute policy, pairing and intervention tables from raw paths. Requires NumPy 2."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

DRAWS = 10_000
RNG_SEED = 81281
SPEC = Path(__file__).parent


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("unexpected empty report")
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(names):
    result = defaultdict(list)
    for i, name in enumerate(names):
        result[str(name).split(":")[0]].append(i)
    return dict(result)


@lru_cache(maxsize=3)
def resamples(m, n, draws, seed):
    """Two independent sets of multinomial weights. Keep the Cartesian product."""
    rng = np.random.default_rng(seed)

    def counts(size):
        a = rng.integers(size, size=(draws, size))
        a += np.arange(draws)[:, None] * size
        return np.bincount(a.ravel(), minlength=draws*size).reshape(draws, size).astype(float)
    return counts(m), counts(n)


def bootstrap(delta, *, draws=DRAWS, seed=RNG_SEED):
    """delta has one row per matched training seed and column per independent system."""
    d = np.asarray(delta, dtype=float)
    if d.ndim != 2 or d.size == 0 or not np.isfinite(d).all():
        raise ValueError("expected a finite non-empty seed by system matrix")
    a, b = resamples(*d.shape, draws, seed)
    return np.einsum("ij,ij->i", a @ d, b) / d.size


def interval(delta, level=.95):
    q = (1 - level)/2
    low, high = np.quantile(bootstrap(delta), [q, 1-q])
    return dict(level=level, lo=low, hi=high)


def value_after_root(data):
    """Use optimal continuations. Stopping solves only a constant menu."""
    root = data["traces"][:, :, 0, 0].astype(int)
    n = data["cell"].shape[-1]
    count = data["q"][np.arange(root.shape[1]), root+1]
    stopped = (data["cell"][:,0] == (1 << n)-1)*n
    return np.where(root == -1, stopped, count)


def outcomes(data):
    cell = data["cell"][None]
    won = data["live"] == cell
    unique = np.bitwise_count(cell) == 1
    n = won.shape[-1]
    after = value_after_root(data)
    best = data["q"][None,:,0]
    credit = won.mean(-1)
    if np.any(credit*n > after + 1e-8) or np.any(after > best):
        raise ValueError("policy exceeds a bound")
    return dict(success=credit, identified=(won & unique).mean(-1), ambiguous=(won & ~unique).mean(-1),
                unresolved=1-credit, tests=(data["traces"] >= 0).sum(-1).mean(-1),
                regret=best/n-credit, optimal_root=(after==best).astype(float),
                first_regret=(best-after)/n, later_regret=after/n-credit,
                posterior_rows=np.bitwise_count(data["live"]).mean(-1))


def avg(*arrays):
    return {key:np.mean([a[key] for a in arrays],axis=0) for key in arrays[0]}


def summarize(tables, name, budget, panel, names, metrics):
    # All quantities are normalized per truth, then within panel and system.
    for mode, idx in groups(names).items():
        group = dict(cohort=name, budget=budget, panel=panel, policy=mode)
        for i in idx:
            row = {k:v[i].mean() for k,v in metrics.items()}
            tables["seedwise"].append(dict(**group, replicate=names[i].partition(":")[2], **row))
        row = {k:v[idx].mean() for k,v in metrics.items()}
        row["per_test"] = row["success"] / row["tests"] if row["tests"] else ""
        tables["policies"].append(dict(**group, **row))


def paired_metrics(left, right):
    """Record both oracle ceilings and the consequences of the policy's own actions."""
    r, s = left["traces"][:,:,0,0], right["traces"][:,:,0,0]
    qa, qb = left["q"], right["q"]
    n = left["cell"].shape[-1]
    if any(not np.array_equal(left[k], right[k]) for k in ("cell","ids","names","slot","never")):
        raise ValueError("incompatible refined panels")
    if (r.shape != s.shape or qa.shape != qb.shape or np.any((left["columns"] != right["columns"]).sum(1) != 1)):
        raise ValueError("expected one substitution")
    a, b = value_after_root(left), value_after_root(right)
    x, y = qa[:,0], qb[:,0]
    common = (qa[:,1:] + qb[:,1:]).max(1)
    same = r == s
    if np.any(a[same] + b[same] > np.broadcast_to(common, a.shape)[same]):
        raise ValueError("common actions beat the common ceiling")
    wins = [d["live"] == d["cell"] for d in (left, right)]
    return dict(switch=(~same).astype(float), both_optimal=((a == x)&(b == y)).astype(float),
                common=np.broadcast_to(common/(2*n),a.shape), attainable=np.broadcast_to((x+y)/(2*n),a.shape),
                margin=(a+b-common)/(2*n), beats_common=(a+b>common).astype(float),
                disjoint=np.broadcast_to((common<x+y).astype(float),a.shape),
                both_solved=(wins[0]&wins[1]).mean(-1),
                one_solved=(wins[0]^wins[1]).mean(-1),
                neither=(~wins[0]&~wins[1]).mean(-1))


def intervention(old, new, *, control):
    """Use the new target throughout except when evaluating the original score."""
    n = old["cell"].shape[-1]
    old_score = old["q"][:,0]
    best = new["q"][:,0]
    first = new["q"][np.arange(len(best)),new["slot"]+1]
    ban = new["never"]
    different = old["cell"] != new["cell"]
    burden, immediate = old_score-ban, np.maximum(first-ban,0)
    timing = best - np.maximum(first,ban)
    if np.any((new["cell"] & old["cell"]) != new["cell"]) or not np.array_equal(new["ids"],old["ids"]):
        raise ValueError("bad refinement or system pairing")
    if (np.any(ban < 0) or np.any(burden<0) or np.any(timing<0)
        or np.any(immediate+timing-burden != best-old_score)
        or control != (not different.any()) or (control and burden.any())
        or (not control and not different.any(1).all())):
        raise ValueError("inconsistent target change")
    return dict(before=old_score/n, after=best/n, forced_first=first/n, forbidden=ban/n,
                burden=burden/n, immediate=immediate/n, timing=timing/n,
                decrease=(best<old_score).astype(float), increase=(best>old_score).astype(float),
                positive_timing=(timing>0).astype(float), split=different.mean(-1))


def emit_pairs(tables, name, b, names, metrics, with_intervals):
    for mode, idx in groups(names).items():
        row = {k:v[idx].mean() for k,v in metrics.items()}
        ci = dict(level="", lo="", hi="")
        if with_intervals and (mode in {"smol", "smol_standard", "rollout", "oracle"} or mode.endswith("_paired")):
            ci = interval(metrics["margin"][idx])
        tables["pairs"].append(dict(cohort=name, budget=b, policy=mode, **row, **ci))
    if "smol_summary" in groups(names) and metrics["switch"][groups(names)["smol_summary"]].any():
        raise ValueError("a restricted policy separated matched arms")


def contrasts(tables, name, budget, names, metrics, comparisons, *, _verified_primary=False):
    """Shared callers are descriptive. Only analyze checks the full primary population."""
    by = groups(names)
    for a, b in comparisons:
        if a not in by or b not in by:
            continue
        ia, ib = by[a], by[b]
        if len(ia)>1 and len(ib)>1 and [names[i].partition(":")[2] for i in ia] != [
                names[i].partition(":")[2] for i in ib]:
            raise ValueError("unpaired replicates")
        delta = metrics["success"][ia]-metrics["success"][ib]
        main = _verified_primary and name=="optics" and budget=="avg" and (a,b) in {
            ("smol","smol_init"),("smol","smol_standard")}
        level = .975 if main else .95
        row = dict(cohort=name,budget=budget,a=a,b=b,primary=int(main),diff=delta.mean())
        row.update(interval(delta,level))
        row.update(favoring_a=(delta.mean(1)>0).sum(),seeds=len(delta),systems=delta.shape[1],
                   by_seed=" ".join(f"{x:.12f}" for x in delta.mean(1)))
        tables["contrasts"].append(row)


def main_comparisons(b, name):
    if b == "avg":
        return [("smol", p) for p in ("smol_init","smol_standard","smol_ordinary",
            "smol_summary","smol_shuffled","smol_frozen","random_bank","grid","paired","entropy",
            "classes","ec2","fixed","rollout","oracle")] + [
            ("paired","standard"), ("paired","init"), ("smol_standard","smol_ordinary")]
    if name == "optics":
        return [("smol", "smol_standard"), ("smol","smol_init"), ("smol","rollout")]
    return []


def by_status(tables,name,b,names,old,new,arm):
    changed = old["cell"] != new["cell"]
    old_win, new_win = [d["live"] == d["cell"] for d in (old,new)]
    buy = (new["traces"] == new["slot"][None,:,None,None]).any(-1)
    for stratum, mask in (("refined",changed),("same",~changed)):
        if not mask.any():
            continue
        for mode, idx in groups(names).items():
            a, z = old_win[idx][:,mask], new_win[idx][:,mask]
            tables["impact"].append(dict(cohort=name,budget=b,arm=arm,policy=mode,
                stratum=stratum,rows=int(mask.sum()),old=a.mean(),new=z.mean(),
                lost=(a&~z).mean(),gained=(~a&z).mean(),
                bought=buy[idx][:,mask].mean()))


def analyze(folder, out, *, cohorts=None, comparisons=main_comparisons,
            diagnostic=False, results=None, ledger=None, checkpoints=None):
    """Require the verified roster for numerical results, including reduced diagnostics."""
    numerical = comparisons is main_comparisons
    if numerical:
        from . import provenance

        run, spec = provenance.design()
        results = provenance.RESULTS if results is None else results
        if checkpoints is None:
            checked = provenance.validate_ledger(results, ledger)
        else:
            if not diagnostic or ledger is not None:
                raise ValueError("fresh checkpoints require diagnostics without a ledger")
            from . import merge

            models = None
        seeds = None if diagnostic else run["seeds"]
        if diagnostic and out.resolve() in {
                (root / "tables").resolve() for root in (results, provenance.RESULTS)}:
            raise ValueError("write diagnostic reports to a separate directory")
    else:
        # Exploratory text analyses supply their own policy roster and comparisons.
        if diagnostic or any(v is not None for v in (results, ledger, checkpoints)):
            raise ValueError("numerical-study options require its comparisons")
        spec = json.loads((SPEC / "test.json").read_text())
        run = json.loads((SPEC / "run.json").read_text())
    cohorts = list(spec if cohorts is None else cohorts)
    if not cohorts or len(set(cohorts)) != len(cohorts) or set(cohorts) - spec.keys():
        raise ValueError("expected distinct configured cohorts")
    if numerical and not diagnostic:
        # A valid replay on replacement systems answers a different question.
        audit = provenance.RESULTS / "audit/datasets.json"
        released = json.loads(audit.read_text())["cohorts"]
        for dataset in (*cohorts, "matched", "unconditioned"):
            if checked["inputs"][f"datasets/{dataset}.jsonl.gz"] != released[dataset]["sha256"]:
                raise ValueError(f"changed population {dataset} requires --diagnostic")
    tables = defaultdict(list)
    for name in cohorts:
        ordinary = spec[name]["kind"] == "ordinary"
        if checkpoints is not None:
            rows = merge.stream(results / "oracles" / f"{name}-34.jsonl.gz")
        budgets, paired = [], []
        names = ids = None
        for b in run["horizons"]:
            arms = ("random",) if ordinary else ("left","right","base","control")
            panels = {}
            for arm in arms:
                path = folder / f"{name}-{b}-{arm}.npz"
                if numerical:
                    data, _ = provenance.load_archive(path)
                    if seeds is None:
                        seeds = [int(k.partition(":")[2]) for k in data["names"]
                                 if k.startswith("init:")]
                        print("Diagnostic subset of seeds", seeds, flush=True)
                    if checkpoints is None:
                        provenance.authenticate(data, checked, run, name, spec[name], b, arm, seeds)
                    else:
                        provenance.identity(data, run, name, spec[name], b, arm, seeds)
                        if models is None:
                            models = merge.rescore_agents(checkpoints, run, seeds)
                        batch = [r for r in rows if r["budget"] == b]
                        merge.check(data, batch, b, arm, seeds=seeds, models=models)
                    panels[arm] = data
                else:
                    panels[arm] = read(path)
            first = panels[arms[0]]
            if names is None:
                names, ids = first["names"], first["ids"]
            if any(not np.array_equal(d["names"], names) or not np.array_equal(d["ids"],ids)
                   for d in panels.values()):
                raise ValueError("inconsistent policies or systems")
            if len(ids) != spec[name]["count"]:
                raise ValueError(f"incomplete cohort {name}")
            scores = {k:outcomes(v) for k,v in panels.items()}
            for key,metrics in scores.items():
                summarize(tables,name,b,key,names,metrics)
            if ordinary:
                score = scores["random"]
            else:
                pair = paired_metrics(panels["left"], panels["right"])
                if (spec[name]["kind"] == "stress" and b == spec[name]["budget"]
                    and not pair["disjoint"].all()):
                    raise ValueError("stress case lacks disjoint roots")
                emit_pairs(tables,name,b,names,pair, name.startswith("stress") or name=="optics")
                paired.append(pair)
                for arm in ("left","right","control"):
                    stats = intervention(panels["base"],panels[arm],control=arm=="control")
                    tables["upgrade"].append(dict(cohort=name,budget=b,arm=arm,
                                           **{k:v.mean() for k,v in stats.items()}))
                    by_status(tables,name,b,names,panels["base"],panels[arm],arm)
                score = avg(scores["left"],scores["right"])
            summarize(tables,name,b,"study",names,score)
            contrasts(tables,name,b,names,score,comparisons(b,name))
            budgets.append(score)
            del panels
        score = avg(*budgets)
        summarize(tables,name,"avg","study",names,score)
        contrasts(tables,name,"avg",names,score,comparisons("avg",name),
                  _verified_primary=numerical and not diagnostic)
        if paired:
            emit_pairs(tables,name,"avg",names,avg(*paired),name=="optics")
        print(name,"scored",len(ids),"systems and",len(names),"policies",flush=True)
    for key, rows in tables.items():
        if diagnostic:
            for row in rows:
                row["diagnostic"] = 1
        dump(out / f"{key}.csv",rows)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cohorts",nargs="+")
    p.add_argument("--diagnostic",action="store_true",
                   help="allow an ordered seed subset and mark every row diagnostic")
    p.add_argument("--results",type=Path,help="root of the verified checkpoint and catalog inputs")
    p.add_argument("--ledger",type=Path,help="path to a separately verified replay ledger")
    p.add_argument("--checkpoints",type=Path,help="rescore fresh checkpoints with --diagnostic")
    args = p.parse_args()
    tables = analyze(args.paths,args.out,cohorts=args.cohorts,diagnostic=args.diagnostic,
                     results=args.results,ledger=args.ledger,checkpoints=args.checkpoints)
    for row in tables["contrasts"]:
        if row["primary"]:
            print(row)


if __name__ == "__main__":
    main()
