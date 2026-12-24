"""Exploratory study of training with disjoint versus shared optimal first decisions.

See CONTEXTS.md. Neither controller observes which family was selected. The
frozen main experiment remains separate. No labels enter the policy gradient.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from . import audit_runs, stats
from .catalog import records, verify_record
from .contexts import SIDES, SOURCES, exclude, remember, verify
from .evaluate import eval_panel
from .merge import write_npz
from .native import oracle
from .optimize import by_horizon, fit_twins
from .smol import Bank
from .train import restore, scoring

METHODS=("paired","standard")
STUDY=Path(__file__).parent
HORIZONS=(3,4)


def settings():
    return json.loads((STUDY/"run.json").read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_bank(path):
    with np.load(path,allow_pickle=False) as raw:
        return Bank(*(torch.from_numpy(raw[k]) for k in Bank._fields))


def columns(rows, role, arm):
    tables=[r if role is None else r["contexts"][role] for r in rows]
    return np.asarray([r["columns"][arm] for r in tables],np.uint32)


def check_orientation(row):
    """Reject polarity-only changes invisible even to balanced-cut counts."""
    full=(1<<row["n"])-1
    def polarity(v):
        return (v.bit_count(),v)>((full^v).bit_count(),full^v)
    flips=[]
    for role in SOURCES:
        tab=row["contexts"][role]["columns"]
        flips.append(polarity(tab["base"][row["changed"]]))
        if len({polarity(tab[k][row["slot"]]) for k in (*SIDES,"control")})!=1:
            raise ValueError("tap orientation changed")
    if len(set(flips))!=1:
        raise ValueError("replacement orientation changed")


def libraries(root):
    batch={key:[] for key in SOURCES}
    spec=json.loads((STUDY/"contexts.json").read_text())
    for h in HORIZONS:
        name=f"train{h}"
        samples=list(records(root/"data"/(name+".jsonl.gz")))
        expected=[f"{name}-{i:05d}" for i in range(spec[name]["count"])]
        if [r["id"] for r in samples]!=expected or any(r["budget"]!=h for r in samples):
            raise ValueError("wrong context training sample")
        for row in samples:
            check_orientation(row)
        for role in SOURCES:
            batch[role].append(np.stack([columns(samples,role,arm) for arm in SIDES],axis=1))
    return {role:np.stack(x) for role,x in batch.items()}


def check_all(root,original,*,reference=False):
    """Check system and invariant exclusions on all disjoint partitions."""
    systems,seen=exclude(original/"datasets",original/"recordings"/"data")
    summary={}
    spec=json.loads((STUDY/"contexts.json").read_text())
    for name,cfg in spec.items():
        path=root/"data"/(name+".jsonl.gz")
        gaps=[]
        last=None
        for i,r in enumerate(records(path)):
            if r["id"]!=f"{name}-{i:05d}" or r["budget"]!=cfg["budget"]:
                raise ValueError("mixed cohorts")
            remember(r,systems,seen)
            check_orientation(r)
            q=verify(r,reference=reference)
            gaps.append(q[0][0]+q[1][0]-max(a+b for a,b in zip(q[0][1:],q[1][1:],strict=True)))
            last=r
        if len(gaps)!=cfg["count"] or any(x<=0 for x in gaps):
            raise ValueError("incomplete context assignment")
        summary[name]=dict(sha256=digest(path),systems=len(gaps),min_gap=min(gaps),
                           max_gap=max(gaps),mean_ceiling=float(np.mean(gaps)/32),
                           search=last["search"])
    spec=json.loads((STUDY/"challenge.json").read_text())
    for name,cfg in spec.items():
        path=root/"challenge"/(name+".jsonl.gz")
        found=[]
        for i,r in enumerate(records(path)):
            vals=set(r["invariants"].values())
            if r["id"]!=f"{name}-{i:05d}" or r["budget"]!=cfg["budget"] or r["system"] in systems or not vals.isdisjoint(seen):
                raise ValueError("held-out optical collision or incorrect cohort")
            systems.add(r["system"])
            seen.update(vals)
            verify_record(r)
            found.append(r["search"])
        if len(found)!=cfg["count"]:
            raise ValueError("incomplete transfer test")
        summary[name]=dict(sha256=digest(path),systems=len(found),
                           search={k:sum(x[k] for x in found) for k in ("banks","matched")})
    return summary


def train(root,original,seeds):
    bank_file=original/"models"/"smol-bank.npz"
    bank=load_bank(bank_file)
    pools=libraries(root)
    spec=settings()
    for seed in seeds:
        for role,pairs in pools.items():
            fit_twins(lambda s:scoring("smol",s,bank),role,seed,16,pairs,
                      root/"weights",spec,source=digest(bank_file))


def audit(root,original,seeds,*,gradients=False):
    """Independently replay all exposures and, if requested, the actual first update."""
    spec=settings()
    pools=libraries(root)
    bank_file=original/"models"/"smol-bank.npz"
    bank=load_bank(bank_file)
    summary=[]
    for seed in seeds:
        ledgers={}
        for role,batch in pools.items():
            memory=sha256()
            panels=sha256()
            expected_panels={}
            expected={}
            for i,draw in enumerate(by_horizon(seed,16,batch,spec["batch"],spec["steps"],HORIZONS),1):
                ix,cols,truth,h,noise,_,shuffle=draw
                if i==1:
                    first=draw
                if h!=HORIZONS[(i-1)%2] or not np.array_equal(cols,batch[(i-1)%2,ix].reshape(len(truth),-1)):
                    raise ValueError("wrong horizon-specific source")
                memory.update(ix.tobytes()+truth.tobytes()+noise.numpy().tobytes()+shuffle.tobytes())
                panels.update(bytes([h])+batch[(i-1)%2,ix].astype("<u4",copy=False).tobytes())
                expected_panels[i]=panels.hexdigest()
                expected[i]=memory.hexdigest()
            if ledgers and expected!=next(iter(ledgers.values())):
                raise ValueError("training conditions use different random streams")
            ledgers[role]=expected
            info=[]
            for method in METHODS:
                stem=f"{role}-{method}-{seed}"
                cfg,entries=audit_runs.read_log(root/"weights",stem,spec)
                file=root/"weights"/(stem+".safetensors")
                agent,meta=restore(file)
                if (cfg!=json.loads(meta["config"]) or cfg["label"]!=role or
                    cfg["method"]!=method or cfg["seed"]!=seed or
                    cfg["alpha"]!=(spec["alpha"] if method=="paired" else 0.) or
                    cfg["source"]!=digest(bank_file) or cfg["tables"]!=sha256(batch.tobytes()).hexdigest()
                    or digest(file)!=entries[-1]["sha256"]
                    or any(r["exposure"]!=expected[r["step"]] for r in entries)
                    or any(r["panels"]!=expected_panels[r["step"]] for r in entries)
                    or any(not torch.equal(getattr(agent,k),getattr(bank,k)) for k in Bank._fields)):
                    raise ValueError(f"inconsistent training archive {stem}")
                if gradients:
                    bank_hash=audit_runs.digest(t.numpy().tobytes() for t in bank)
                    audit_runs.check_first(dict(cfg,mode="smol",bank=bank_hash),
                                           (16,batch[0]),bank,entries[0],first)
                result=audit_runs.resources(cfg,entries)
                info.append(result)
                summary.append(dict(seed=seed,context=role,method=method,
                                    checkpoint=digest(file),**result))
            if (info[0]["first_trace"]!=info[1]["first_trace"] or
                info[0]["first_grad"]==info[1]["first_grad"]):
                raise ValueError("unmatched first decision or missing gradient intervention")
        print("curriculum replay",seed,flush=True)
    return summary

def designs(root,original):
    for b in HORIZONS:
        # Both disjoint and shared contexts on each fresh circuit.
        rows=list(records(root/"data"/f"test{b}.jsonl.gz"))
        for role in SOURCES:
            yield role,b,role,rows
        yield "challenge",b,None,list(records(root/"challenge"/f"challenge{b}.jsonl.gz"))
        yield "optics",b,None,list(records(original/"datasets"/"optics.jsonl.gz"))


def evaluate(root,original,seeds):
    models=[]
    for seed in seeds:
        for role in SOURCES:
            for method in METHODS:
                model,meta=restore(root/"weights"/f"{role}-{method}-{seed}.safetensors")
                cfg=json.loads(meta["config"])
                if (cfg["method"],cfg["label"],cfg["seed"])!=(method,role,seed):
                    raise ValueError("wrong curriculum checkpoint")
                models.append((f"{role}_{method}:{seed}",model,"smol"))
        for mode in ("smol","smol_standard"):
            model,meta=restore(original/"weights"/f"{mode}-{seed}.safetensors")
            if meta["mode"]!=mode or int(meta["seed"])!=seed:
                raise ValueError("wrong main checkpoint")
            models.append((f"{mode}:{seed}",model,mode))
    for name,b,role,rows in designs(root,original):
        ids=np.asarray([r["id"] for r in rows])
        slot=np.asarray([r["family"]["slot"] if role is None else r["slot"] for r in rows])
        for arm in SIDES:
            cols=columns(rows,role,arm)
            d=eval_panel(16,cols,b,models,seeds)
            never=np.empty(len(cols),np.int32)
            for j in np.unique(slot):
                take=slot==j
                never[take]=oracle(16,cols[take],b,skip=int(j))[0][:,0]
            file=root/"paths"/f"{name}-{b}-{arm}.npz"
            write_npz(file,ids=ids,slot=slot,never=never,columns=cols,**d)
            if name=="optics":
                ref=stats.read(original/"paths"/file.name)
                for i,key in enumerate(d["names"]):
                    if key in ref["names"]:
                        where=list(ref["names"]).index(key)
                        if not np.array_equal(ref["traces"][where],d["traces"][i]):
                            raise ValueError("main reference trajectories changed")
            print("evaluated",file.name,len(rows),len(d["names"]),flush=True)


@lru_cache(maxsize=6)
def weights(m,sizes,draws,seed):
    rng=np.random.default_rng(seed)
    def counts(n):
        ix=rng.integers(n,size=(draws,n))
        ix+=np.arange(draws)[:,None]*n
        return np.bincount(ix.ravel(),minlength=draws*n).reshape(draws,n).astype(float)
    return counts(m),[counts(n) for n in sizes]


def estimate(parts,*,draws=10000,seed=81281):
    """Shared seed draws across strata, independent resampling of chips per horizon."""
    if not parts or any(x.ndim!=2 or len(x)!=len(parts[0]) or not x.size for x in parts):
        raise ValueError("expected at least one matched seed-by-system matrix")
    seeds,samples=weights(len(parts[0]),tuple(x.shape[1] for x in parts),draws,seed)
    m=len(parts[0])
    sampled=np.zeros(draws)
    for part,systems in zip(parts,samples,strict=True):
        if not np.all(np.isfinite(part)):
            raise ValueError("nonfinite contrast")
        sampled+=np.einsum("ij,ij->i",seeds@part,systems)/part.size/len(parts)
    lo,hi=np.quantile(sampled,[.025,.975])
    by_seed=np.mean([x.mean(1) for x in parts],axis=0)
    return dict(estimate=float(by_seed.mean()),lo=float(lo),hi=float(hi),seeds=m,
                systems=sum(x.shape[1] for x in parts),favoring=int((by_seed>0).sum()),
                by_seed=" ".join(f"{x:.12f}" for x in by_seed))


def differences(values,names):
    groups=stats.groups(names)
    x=values[groups["split_paired"]]
    y=values[groups["split_standard"]]
    z=values[groups["shared_paired"]]
    w=values[groups["shared_standard"]]
    return {
        "population": ((x-z)+(y-w))/2,
        "baseline": ((x-y)+(z-w))/2,
        "interaction": (x-y)-(z-w),
        "split_minus_shared_paired": x-z,
        "split_minus_shared_standard": y-w,
        "split_paired_minus_main": x-values[groups["smol"]],
        "split_mean":(x+y)/2,
        "shared_mean":(z+w)/2,
        "split_paired":x,
        "split_standard":y,
    }


def tables(root,original,seeds):
    tab=defaultdict(list)
    joint=defaultdict(list)
    for name,b,role,rows in designs(root,original):
        panels=[]
        for arm in SIDES:
            d=stats.read(root/"paths"/f"{name}-{b}-{arm}.npz")
            if (list(d["ids"])!=[r["id"] for r in rows] or
                not np.array_equal(d["columns"],columns(rows,role,arm)) or
                d["traces"].shape[-1]!=b):
                raise ValueError("archived panels do not match source")
            panels.append(d)
        names=panels[0]["names"]
        for label in ("split_paired","split_standard","shared_paired","shared_standard","smol","smol_standard"):
            if [str(k) for k in names if k.partition(":")[0]==label]!=[f"{label}:{i}" for i in seeds]:
                raise ValueError("invalid or unpaired replicate list")
        pairs=stats.paired_metrics(*panels)
        if name!="optics" and not np.all(pairs["disjoint"]==int(name!="shared")):
            raise ValueError("bad holdout")
        outcomes=stats.avg(*(stats.outcomes(x) for x in panels))
        stats.summarize(tab,name,b,"study",names,outcomes)
        stats.emit_pairs(tab,name,b,names,pairs,False)
        for key in ("margin","switch","both_optimal","success","tests"):
            for contrast,value in differences((pairs|outcomes)[key],names).items():
                tab["contrasts"].append(dict(cohort=name,budget=b,metric=key,
                    contrast=contrast,**estimate([value])))
                joint[name,key,contrast].append(value)
    for (name,key,contrast),parts in joint.items():
        if len(parts)!=2:
            raise ValueError("both budgets required")
        if name=="optics":
            parts=[(parts[0]+parts[1])/2]
        tab["contrasts"].append(dict(cohort=name,budget="avg",metric=key,
            contrast=contrast,**estimate(parts)))
    for k,rows in tab.items():
        stats.dump(root/"tables"/(k+".csv"),rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","audit","check","evaluate","tables"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--original",type=Path,default=Path("results"))
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--reference",action="store_true",help="check all circuit roots with Python")
    parser.add_argument("--gradients",action="store_true",help="reproduce first gradients bit for bit")
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds=a.seeds or settings()["seeds"]
    if len(set(seeds))!=len(seeds):
        raise ValueError("duplicate seeds")
    if a.stage=="check":
        print(json.dumps(check_all(a.root,a.original,reference=a.reference),indent=2))
        return
    if a.stage=="train":
        train(a.root,a.original,seeds)
    if a.stage in ("train","audit","evaluate"):
        ledger=audit(a.root,a.original,seeds,gradients=a.gradients)
        stats.dump(a.root/"tables"/"training.csv",ledger)
    if a.stage=="evaluate":
        evaluate(a.root,a.original,seeds)
    if a.stage in ("evaluate","tables"):
        tables(a.root,a.original,seeds)


if __name__=="__main__":
    main()
