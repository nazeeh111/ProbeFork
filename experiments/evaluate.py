"""Whole-apparatus evaluation. Enumerate every hidden row, never just a lucky draw."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch

from .catalog import records
from .native import inputs, oracle, actions, CLASSICAL
from .train import restore, scoring, tip
from .smol import Bank


def replay(n,columns,paths):
    """Independent batched evidence reader with a nonanticipation check.

    Each set of candidates that has the same public history must take
    exactly the same action. This also checks consistency of early stops.
    """
    p,m=columns.shape
    if paths.shape[:2]!=(p,n) or not np.issubdtype(paths.dtype,np.signedinteger):
        raise ValueError("invalid paths")
    full=(1<<n)-1
    live=np.full((p,n),full,dtype=np.uint32)
    done=np.zeros_like(live,bool)
    spent=np.zeros_like(live,np.uint8)
    i=np.arange(p)[:,None]
    shifts=np.arange(n,dtype=np.uint32)[None,:]
    for act in paths.transpose(2,0,1):
        active=act!=-1
        if np.any(active & done) or (act < -1).any() or (act >= m).any():
            raise ValueError("illegal action or acting after stopping")
        lowest=np.frexp(live & (0-live))[1]-1
        if not np.array_equal(act,act[i,lowest]):
            raise ValueError("choices depend on unavailable observations")
        done|=~active
        chosen=columns[i,act]
        response=(chosen>>shifts)&1
        kept=live & np.where(response,chosen,full^chosen)
        if np.any(active & (kept==live)):
            raise ValueError("non-informative measurement in selector track")
        live=np.where(active,kept,live)
        spent+=active
    # A survivor is exchangeable with the truth iff it makes exactly
    # the same predictions for all probes, whether purchased or not.
    cell=np.full_like(live,full)
    for col in columns.T:
        col=col[:,None]
        cell &= np.where((col>>shifts)&1,col,full^col)
    if np.any((live & cell)!=cell):
        raise AssertionError("eliminated an equivalent hypothesis")
    return live,cell,spent


@torch.no_grad()
def learned(agent,mode,n,columns,b,rng=None):
    """Traverse one decision tree per panel, sharing actions across all truths."""
    result=np.full((len(columns),n,b),-1,dtype=np.int8)
    todo=np.arange(len(columns))
    live=np.full(len(columns),(1<<n)-1,dtype=np.uint32)
    shifts=np.arange(n,dtype=np.uint32)
    for step in range(b):
        if not len(todo):
            break
        x,mask=inputs(n,columns[todo],b-step,live)
        ok=mask.any(axis=1)
        live,todo,mask,x=live[ok],todo[ok],mask[ok],x[ok]
        if len(todo)==0:
            break
        if rng is not None:
            a=(rng.random(mask.shape)*mask).argmax(axis=1)
        else:
            picks=[]
            for lo in range(0,len(todo),1024):
                sl=slice(lo,lo+1024)
                logits=agent(tip(x[sl],mode),torch.from_numpy(mask[sl]))
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                picks.append(logits.argmax(1).numpy())
            a=np.concatenate(picks)
        parents,rows=np.nonzero((live[:,None]>>shifts)&1)
        result[todo[parents],rows,step]=a[parents]
        yes=live & columns[todo,a]
        live=np.concatenate([yes,live^yes])
        todo=np.tile(todo,2)
    return result


def eval_panel(n,cols,b,models,seeds,*,random_repeats=8):
    p,m=cols.shape
    q,cost,fixed,static_mask=oracle(n,cols,b,fixed=True)
    names=[]
    paths=[]
    for method in CLASSICAL:
        names.append(method)
        paths.append(actions(n,cols,b,method,static_mask))
    for j in range(random_repeats):
        names.append(f"random:{j}")
        paths.append(learned(None,None,n,cols,b,np.random.default_rng(80941+j)))
    for name,agent,mode in models:
        names.append(name)
        paths.append(learned(agent,mode,n,cols,b))
    live,cell,spent=replay(n,cols,paths[names.index("oracle")])
    if not np.array_equal((live==cell).sum(axis=1),q[:,0]) or not np.array_equal(spent.sum(axis=1),cost[:,0]):
        raise ValueError("oracle path fails to achieve the computed value")
    lives=[]
    for name,path in zip(names,paths):
        live,_,_=replay(n,cols,path)
        wins=(live==cell).sum(axis=1)
        if np.any(wins>q[:,0]) or (name=="fixed" and not np.array_equal(wins,fixed)):
            raise ValueError("oracle ceiling or static comparator disagreement")
        lives.append(live)
    return dict(q=q,cost=cost,fixed=fixed,subset=static_mask,cell=cell,
                names=np.asarray(names),traces=np.stack(paths),live=np.stack(lives))

def load_agents(checkpoints,modes,seeds):
    agents=[]
    if not seeds or len(set(seeds)) != len(seeds) or len(set(modes)) != len(modes):
        raise ValueError("expected distinct seeds and modes")
    for seed in seeds:
        agents.append((f"init:{seed}",scoring("standard",seed).eval(),"standard"))
        for mode in modes:
            path=checkpoints/f"{mode}-{seed}.safetensors"
            agent,meta=restore(path)
            cfg=json.loads(meta["config"])
            if (meta["mode"]!=mode or meta["seed"]!=str(seed)
                or cfg["mode"]!=mode or cfg["seed"]!=seed):
                raise ValueError(f"checkpoint identity mismatch at {path}")
            agents.append((f"{mode}:{seed}",agent,mode))
            if mode=="smol":
                smol=Bank(*(getattr(agent,k).clone() for k in Bank._fields))
                agents.append((f"smol_init:{seed}",scoring("smol",seed,smol).eval(),"smol"))
    return agents


def panel(rows, arm, b, models, seeds):
    """Generate the entire archive from the catalog, without consulting a cache."""
    n=rows[0]["n"]
    data=np.asarray([r["columns"][arm] for r in rows],np.uint32)
    ids=np.asarray([r["id"] for r in rows])
    slot=np.asarray([r.get("family",{}).get("slot",-1) for r in rows])
    scores=eval_panel(n,data,b,models,seeds)
    never=np.full(len(data),-1,dtype=np.int32)
    if arm in {"left","right","control"}:
        for s in np.unique(slot):
            take=slot==s
            never[take]=oracle(n,data[take],b,skip=int(s))[0][:,0]
    return dict(ids=ids,columns=data,slot=slot,never=never,**scores)


def match_archive(saved, expected, path):
    """A legal tree may still be the wrong policy's tree. Compare every field."""
    if sorted(saved) != sorted(expected):
        raise ValueError(f"unexpected archive members at {path}")
    for key, value in expected.items():
        actual = saved[key]
        if actual.dtype != value.dtype or not np.array_equal(actual, value):
            detail = ""
            if key in {"traces", "live"} and actual.shape == value.shape:
                bad = np.nonzero(np.any(actual != value, axis=tuple(range(1, value.ndim))))[0]
                detail = f" for {[str(expected['names'][i]) for i in bad]}"
            raise ValueError(f"{key} mismatch{detail} at {path}")


def evaluate(catalog,out,models,seeds,horizon=None):
    rows=list(records(catalog))
    if (not rows or len({r["id"] for r in rows}) != len(rows)
        or any(r["n"] != rows[0]["n"] or r["columns"].keys() != rows[0]["columns"].keys()
               for r in rows)):
        raise ValueError("empty, duplicate or inconsistent evaluation cohort")
    b=rows[0]["budget"] if horizon is None else horizon
    if len({name for name, _, _ in models}) != len(models):
        raise ValueError("duplicate policy names")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for arm in rows[0]["columns"]:
        path=out/(Path(catalog).name.split(".")[0]+f"-{b}-{arm}.npz")
        result=panel(rows,arm,b,models,seeds)
        if path.is_file():
            with np.load(path,allow_pickle=False) as f:
                match_archive(f,result,path)
            print(path,"regenerated and matched previous run",flush=True)
            continue
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**result)
        with np.load(tmp,allow_pickle=False) as f:
            match_archive(f,result,tmp)
        tmp.replace(path)
        print(path,len(rows),round(time.monotonic()-start,2),flush=True)
        if arm=="left":
            for name,l in zip(result["names"],result["live"]):
                if not name.startswith("random:"):
                    print(name,round(float((l==result["cell"]).mean()),4),end=" ",flush=True)
            print(flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("catalog",type=Path,nargs="+")
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--modes",nargs="+",required=True)
    p.add_argument("--horizons",nargs="+",type=int,default=[None])
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    agents=load_agents(args.checkpoints,args.modes,args.seeds)
    for catalog in args.catalog:
        for h in args.horizons:
            evaluate(catalog,args.out,agents,args.seeds,h)

if __name__=="__main__":
    main()
