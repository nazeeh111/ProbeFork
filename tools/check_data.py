"""Replay every supplied public library and verify split isolation. Standard library only."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import gzip
import hashlib
import json

from .replicate import check_columns, family_matrices, matching, partition, require, simulate


def compact(a):
    return json.dumps(a,sort_keys=True,allow_nan=False,separators=(",",":"))


def key(a):
    return hashlib.sha256(compact(a).encode()).hexdigest()


def invariant(rows):
    """Permutation- and polarity-invariant multiset, recomputed from simulated words."""
    as_int = [int(r,2) for r in rows]
    distances = sorted(sorted((r^s).bit_count() for r in as_int) for s in as_int)
    return key([len(rows[0]), distances])


def verify(r):
    if "family" in r:
        panel = r["family"]["base"]
        arrays, slot = family_matrices(r["family"])
        matching(arrays,slot)
        require(set(arrays) == {"base","left","right","control"},"missing arm")
        require(arrays["left"]!=arrays["right"],"identical tables")
    else:
        panel = r["panel"]
        arrays = {"random":simulate(panel)}
    check_columns(arrays,r["columns"])
    require(panel["domain"] == r["domain"],"domain mismatch")
    for arm, rows in arrays.items():
        width = r["m"] + int(arm!="base")
        require(len(rows) == r["n"] and all(len(row)==width for row in rows),"wrong shape")
        cols = r["columns"][arm]
        cuts = {min(x, (1<<r["n"])-1-x) for x in cols}
        require(0 not in cuts and len(cuts)==width,"trivial or duplicate test")
    inv = {arm:invariant(rows) for arm,rows in arrays.items()}
    require(inv == r["invariants"], "wrong invariant")
    apparatus = key([panel["apparatus"], sorted(panel["hypotheses"],key=compact)])
    require(apparatus == r["system"], "wrong apparatus hash")
    return arrays


def audit(folder):
    path = Path(__file__).resolve().parents[1]/"experiments"
    systems, tables, hashes, results = {}, {}, {}, {}
    collisions = []
    for name, exclude in [("train",[]), ("test",["matched","unconditioned","validation"]),
                          ("replication",["matched","unconditioned","validation","optics"])]:
        specs = json.loads((path/(name+".json")).read_text())
        for cohort,spec in specs.items():
            file = folder/(cohort+".jsonl.gz")
            pin = hashlib.sha256(file.read_bytes()).hexdigest()
            cfg = key([spec,[(k+".jsonl.gz",hashes[k]) for k in exclude]])
            counts = Counter()
            seed = spec["start"]-1
            order = {k:v for k,v in spec.items() if k not in {"count","start"}}
            with gzip.open(file,"rt") as f:
                for i,line in enumerate(f):
                    r = json.loads(line)
                    ident = f"{cohort}-{i:05d}"
                    require(r["id"] == ident and r["config"] == cfg, f"bad record {ident}")
                    require(all(r[k]==v for k,v in order.items()), "specification mismatch")
                    require(seed < r["seed"] < spec["start"]+100000,"wrong seed range")
                    seed = r["seed"]
                    arrays = verify(r)
                    for registry,kind,items in ((systems,"apparatus",[r["system"]]),
                                                (tables,"table",set(r["invariants"].values()))):
                        for k in items:
                            if k in registry:
                                other, prev = registry[k]
                                require(other not in exclude+[cohort],f"{kind} overlaps {prev} {ident}")
                                collisions.append(dict(kind=kind,a=prev,b=ident))
                            registry[k]=(cohort,ident)
                    counts.update(systems=1,panels=len(arrays),
                                  bits=sum(len(rows)*len(rows[0]) for rows in arrays.values()))
                    if "family" in r:
                        counts.update(r["search"])
                        a = len(partition(arrays["base"]))
                        b = len(partition(arrays["left"]))
                        counts.update(before=a,after=b)
            require(counts["systems"]==spec["count"],"wrong count")
            hashes[cohort]=pin
            results[cohort]=dict(sha256=pin,skipped=seed-spec["start"]+1-spec["count"],**counts)
            print(cohort, dict(counts),flush=True)
            exclude.append(cohort)
    totals = {key:sum(r[key] for r in results.values()) for key in ("systems","panels","bits")}
    totals.update(unique_systems=len(systems),unique_invariants=len(tables))
    return dict(totals=totals,cross_study_collisions=collisions,cohorts=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path,nargs="?",default=Path("results/datasets"))
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    result=audit(args.data)
    print(result["totals"],result["cross_study_collisions"])
    if args.save:
        args.save.parent.mkdir(exist_ok=True,parents=True)
        text=json.dumps(result,indent=2,sort_keys=True)+"\n"
        if args.save.exists() and args.save.read_text()!=text:
            raise ValueError("audit differs from the recorded evidence")
        if not args.save.exists():
            args.save.write_text(text)


if __name__=="__main__":
    main()
