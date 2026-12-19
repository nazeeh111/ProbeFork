"""Rebuild public matrices and cross-check exact solvers on whole cohorts.

The two implementations are isolated by their APIs. The reference function
consumes the original mechanism JSON. The batched optimizer sees only the
archived columns. Check success counts, costs, forced first actions, fixed
subsets, and removal of the extra action under the stronger target.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from experiments.catalog import canonical, records
from experiments.native import oracle
from tools.replicate import solve_record


def check(r,b):
    result=solve_record(dict(r,budget=b))
    for name,arm in result["arms"].items():
        cols=[r["columns"][name]]
        solved,cost,fixed,_=oracle(r["n"],cols,b,fixed=True)
        scores=[arm["count"],*arm["root_scores"]]
        costs=[arm["cost"],*arm["root_costs"]]
        if scores!=solved[0].tolist() or costs!=cost[0].tolist() or int(fixed[0])!=arm["fixed_count"]:
            raise ValueError(f"disagreement in {r['id']} {name} at {b}")
        if "never" in arm:
            alt,alt_cost,*_=oracle(r["n"],cols,b,skip=r["family"]["slot"])
            if [int(alt[0,0]),int(alt_cost[0,0])]!=[arm["never"]["count"],arm["never"]["cost"]]:
                raise ValueError(f"omission comparison failed in {r['id']} {name} at {b}")
    return result


def assess(source,out,horizons):
    """All rows and arms. A validation failure never publishes a partial file."""
    prefix=out/(source.name.split(".")[0]+"-"+"".join(map(str,horizons)))
    path=prefix.with_suffix(".jsonl.gz")
    summary=prefix.with_suffix(".json")
    pin=hashlib.sha256(source.read_bytes()).hexdigest()
    if summary.exists():
        old=json.loads(summary.read_text())
        if old["source_sha256"]!=pin or hashlib.sha256(path.read_bytes()).hexdigest()!=old["sha256"]:
            raise ValueError("input or result changed")
        print("verified",path,flush=True)
        return
    tmp=path.with_suffix(".pending")
    total=Counter()
    with tmp.open("xb") as sink,gzip.GzipFile(filename="",fileobj=sink,mode="wb",mtime=0) as stream:
        for r in records(source):
            total["instances"]+=1
            total["bits"]+=r["n"]*sum(map(len,r["columns"].values()))
            for b in horizons or [r["budget"]]:
                row=check(r,b)
                if r["kind"]=="stress" and b==r["budget"] and row["gap"]<=0:
                    raise ValueError("wrong challenge stratum")
                stream.write((canonical(row)+"\n").encode())
                total["panels"]+=len(r["columns"])
                total["forced_roots"]+=sum(map(len,r["columns"].values()))
    tmp.rename(path)
    result={"file":source.name,"source_sha256":pin,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "horizons":horizons or "catalog","counts":dict(total)}
    summary.write_text(canonical(result)+"\n")
    print(path,total,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("catalogs",nargs="+",type=Path)
    p.add_argument("--horizons",type=int,nargs="+")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for path in args.catalogs:
        assess(path,args.out,args.horizons or [])


if __name__=="__main__":
    main()
