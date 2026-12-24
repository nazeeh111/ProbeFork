"""Vectorized one-step policy improvement. Planning has access only to public columns."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .catalog import records
from .native import inputs, oracle, actions
from .evaluate import load_agents, replay
from .merge import write_npz
from . import stats

HEURISTICS = ["entropy", "classes", "ec2", "last"]
MODES = ["smol","smol_standard","smol_ordinary","smol_summary"]
COHORTS = ["optics", "stress-circuit", "stress-optics", "repoptics"]


class Layer:
    """Aggregate all public histories with the same menu, budget and survivors."""

    def __init__(self, n, cols, owner, survivors, reps, cell_sizes, h):
        self.h, self.owner, self.live = h,owner,survivors
        mass = np.bitwise_count(survivors).astype(np.int32)
        classes = np.bitwise_count(survivors & reps[owner]).astype(np.int32)
        self.mass,self.classes = mass,classes
        self.terminal = np.where(classes==1,mass,0)
        self.open = classes>1
        ix = (survivors[:,None]>>np.arange(n,dtype=np.uint32))&1
        sizes = cell_sizes[owner]
        self.uncut = mass*(mass*mass-(sizes*ix).sum(axis=1,dtype=np.int32))
        # At most 2^h leaves. If there are more classes than leaves, at least
        # one leaf must mix classes. This diagnostic bound is never a policy input.
        entries = ix * sizes * ((reps[owner,None]>>np.arange(n,dtype=np.uint32))&1)
        cap = (1<<h)
        self.bound = np.where(classes<=cap,mass,np.sort(entries,axis=1)[:,::-1][:,:cap-1].sum(1))
        if h:
            yes = cols[owner]&survivors[:,None]
            self.mask = (yes!=0)&(yes!=survivors[:,None])
            if not np.array_equal(self.mask.any(1), self.open):
                raise ValueError("wrong partition")
            self.branches = np.stack([yes^survivors[:,None],yes],axis=2)

    def expand(self, n):
        valid=self.mask
        key = (self.owner.astype(np.uint64)[:,None,None]<<n) | self.branches
        unique,index = np.unique(key[valid],return_inverse=True)
        if len(unique)==0:
            # One absorbing state allows padding when all trees end early.
            unique=np.asarray([(int(self.owner[0])<<n)|int(self.live[0])],np.uint64)
        self.next=np.zeros(key.shape,np.int32)
        self.next[valid]=index.reshape(-1,2)
        return (unique>>n).astype(np.int32), (unique&((1<<n)-1)).astype(np.uint32)


def graph(n,cols,b):
    p = len(cols)
    full = (1<<n)-1
    cell = np.full((p,n),full,np.uint32)
    bits = np.arange(n,dtype=np.uint32)
    for c in cols.T:
        c=c[:,None]
        cell &= np.where(c>>bits&1,c,full^c)
    anchors = (cell & (0-cell)) == (1<<bits)
    reps = (anchors.astype(np.uint32)<<bits).sum(1,dtype=np.uint32)
    sizes=np.bitwise_count(cell).astype(np.int32)
    owner=np.arange(p,dtype=np.int32)
    live=np.full(p,full,np.uint32)
    result=[]
    for h in range(b,-1,-1):
        layer=Layer(n,cols,owner,live,reps,sizes,h)
        result.append(layer)
        if h:
            owner,live=layer.expand(n)
    return result


def best(score, layer):
    action=np.where(layer.mask,score,-1).argmax(-1)
    return np.where(layer.open,action,-1).astype(np.int8)


@torch.no_grad()
def selectors(layer, child, cols, n, agents):
    """No other agent's predictions or optimal labels enter any base score."""
    link=layer.next
    balance=child.mass[link].min(2)
    greedy=best(balance,layer)
    # Shift negative EC² scores to keep all legal actions above the mask sentinel.
    ec=best(n**3-child.uncut[link].sum(2),layer)
    last=best(32*child.terminal[link].sum(2)+balance,layer) if layer.h==1 else greedy
    choices=[greedy,best(child.classes[link].min(2),layer),ec,last]
    todo=np.flatnonzero(layer.open)
    if len(todo):
        x,mask=inputs(n,cols[layer.owner[todo]],layer.h,layer.live[todo])
        if not np.array_equal(layer.mask[todo],mask):
            raise ValueError("inconsistent legal sets")
        reduced=x.copy()
        reduced[:,:,20:32]=0
        raw,summary,m=map(torch.from_numpy,(x,reduced,mask))
    for _,model,mode in agents:
        act=np.full(len(layer.live),-1,np.int8)
        for lo in range(0,len(todo),1024):
            sl=slice(lo,lo+1024)
            obs=summary if mode=="smol_summary" else raw
            logits=model(obs[sl],m[sl])
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite rollout")
            act[todo[sl]]=logits.argmax(1).numpy()
        choices.append(act)
    return np.stack(choices),balance


def traverse(n,cols,layers,attr):
    """Greedy deployment. Simulated measurements are discarded after each action."""
    k=len(getattr(layers[0],attr))
    p=len(cols)
    row=np.arange(n,dtype=np.uint32)
    i=np.arange(p)[:,None]
    ix=np.broadcast_to(i,(k,p,n))
    active=np.ones((k,p,n),bool)
    paths=[]
    for layer in layers[:-1]:
        act=getattr(layer,attr)[np.arange(k)[:,None,None],ix]
        active &= act>=0
        paths.append(np.where(active,act,-1))
        bit=cols[i,act]>>row&1
        ix=layer.next[ix,act,bit]
    return np.stack(paths,axis=-1)


def plan(n,cols,b,agents):
    """Return base and improved choice trees, simulated lower and capacity upper bounds."""
    layers=graph(n,cols,b)
    base=HEURISTICS+[name for name,_,_ in agents]
    names=["step_"+a for a in base]+["step_classical"]
    groups=[(0,1,2,3)]
    for i,name in enumerate(base):
        if name.startswith("smol:"):
            names.append("step_hybrid:"+name.split(":")[1])
            groups.append((0,2,3,i))
    count=len(base)
    values=np.broadcast_to(layers[-1].terminal,(count,len(layers[-1].live)))
    for layer,child in zip(reversed(layers[:-1]),reversed(layers[1:]),strict=True):
        layer.base,balance=selectors(layer,child,cols,n,agents)
        enhanced=np.concatenate([values]+[values[list(group)].max(0,keepdims=True) for group in groups])
        lower=enhanced[:,layer.next].sum(-1)
        layer.improved=best(32*lower+balance,layer)
        # Crucial distinction from value iteration: the recursion tracks
        # the fixed base policies' choices, never the maximizing rollout.
        values=np.where(layer.open,lower[np.arange(count)[:,None],np.arange(len(layer.live)),layer.base],
                        layer.terminal)
    # All published menus have only informative actions at the root.
    if not layers[0].mask.all():
        raise ValueError("study menu contains a constant probe")
    upper=layers[1].bound[layers[0].next].sum(-1)
    return (np.asarray(base),np.asarray(names),traverse(n,cols,layers,"base"),
            traverse(n,cols,layers,"improved"),lower.astype(np.uint8),upper.astype(np.uint8),
            np.asarray([layer.open.sum() for layer in layers[:-1]]))

def evaluate(n,cols,b,agents,chunk=64):
    """Plan before asking any solver for a grading reference."""
    pieces=[plan(n,cols[lo:lo+chunk],b,agents) for lo in range(0,len(cols),chunk)]
    base,improved=pieces[0][:2]
    if any(not np.array_equal(part[1],improved) for part in pieces):
        raise AssertionError("inconsistent policy list")
    plain,advanced,lb,ub=[np.concatenate([part[j] for part in pieces],axis=axis)
                         for j,axis in [(2,1),(3,1),(4,1),(5,0)]]
    scored=sum((part[-1] for part in pieces))
    q,cost,*_=oracle(n,cols,b)
    if np.any(lb>q[:,1:]) or np.any(ub<q[:,1:]):
        raise ValueError("forced values outside rollout/capacity bounds")
    for name in ("entropy","classes","ec2"):
        if not np.array_equal(plain[list(base).index(name)],actions(n,cols,b,name)):
            raise ValueError(f"wrong greedy policy for {name}")
    if not np.array_equal(advanced[0],actions(n,cols,b,"rollout")):
        raise ValueError("entropy rollout does not match reference")
    paths=np.concatenate((plain,advanced))
    lives=[]
    for p in paths:
        live,cell,_=replay(n,cols,p)
        lives.append(live)
    live=np.stack(lives)
    wins=(live==cell).sum(-1)
    gain=wins[len(base):]
    if (np.any(gain[:len(base)]<wins[:len(base)]) or np.any(gain<lb.max(-1))
        or np.any(wins>q[:,0])):
        raise ValueError("policy improvement or upper bound failed")
    return dict(columns=cols,q=q,cost=cost,names=np.concatenate((base,improved)),traces=paths,
                live=live,cell=cell,lower=lb,upper=ub,nodes=scored,rollouts=improved)


def run(args):
    run=json.loads((stats.SPEC/"run.json").read_text())
    all_agents=load_agents(args.weights,MODES,args.seeds or run["seeds"])
    agents=[a for a in all_agents if not a[0].startswith("init:")]
    for name in args.cohorts:
        rows=list(records(args.data/f"{name}.jsonl.gz"))
        ids=np.asarray([r["id"] for r in rows])
        n=rows[0]["n"]
        for b in run["horizons"]:
            for arm in ("left","right"):
                file=args.out/"paths"/f"{name}-{b}-{arm}.npz"
                cols=np.asarray([r["columns"][arm] for r in rows],np.uint32)
                t,c=time.monotonic(),time.process_time()
                d=evaluate(n,cols,b,agents)
                slot=np.asarray([r["family"]["slot"] for r in rows])
                never=np.full(len(cols),-1,np.int32)
                for j in np.unique(slot):
                    take=slot==j
                    never[take]=oracle(n,cols[take],b,skip=int(j))[0][:,0]
                write_npz(file,ids=ids,slot=slot,never=never,**d)
                print(json.dumps(dict(file=file.name,policies=len(d["names"]),
                    states=d["nodes"].tolist(),cpu=time.process_time()-c,wall=time.monotonic()-t)),
                    flush=True)


def summarize(folder, cohorts=COHORTS):
    comparisons=[("step_smol",v) for v in
                 ("step_entropy","step_last","step_smol_standard","smol")]
    comparisons.append(("step_hybrid","step_classical"))
    tables=defaultdict(list)
    for name in cohorts:
        paired,metrics=[],[]
        for b in (3,4):
            arms=[stats.read(folder/"paths"/f"{name}-{b}-{k}.npz") for k in ("left","right")]
            names=arms[0]["names"]
            pair=stats.paired_metrics(*arms)
            score=stats.avg(*[stats.outcomes(arm) for arm in arms])
            paired.append(pair)
            metrics.append(score)
            stats.summarize(tables,name,b,"study",names,score)
            stats.emit_pairs(tables,name,b,names,pair,False)
            stats.contrasts(tables,name,b,names,score,comparisons)
            certified=[]
            for arm in arms:
                lower,upper=arm["lower"].astype(int),arm["upper"].astype(int)
                count=len(lower)
                root=arm["traces"][-count:,:,0,0]
                other=np.where(root[:,:,None]==np.arange(upper.shape[1]),-1,upper)
                proved=lower.max(-1)>=other.max(-1)
                if np.any(proved & (arm["q"][np.arange(len(upper)),root+1]!=arm["q"][:,0])):
                    raise ValueError("false optimality proof")
                certified.append(proved)
            lb=sum(arm["lower"].astype(int).max(-1) for arm in arms)
            ub=sum(arm["upper"].astype(int) for arm in arms).max(-1)
            for mode,idx in stats.groups(arms[0]["rollouts"]).items():
                tables["bounded"].append(dict(cohort=name,budget=b,policy=mode,
                        certified_root=np.stack(certified)[:,idx].mean(),
                        prove_pair=(lb[idx]>ub).mean()))
        score=stats.avg(*metrics)
        stats.summarize(tables,name,"avg","study",names,score)
        stats.emit_pairs(tables,name,"avg",names,stats.avg(*paired),False)
        stats.contrasts(tables,name,"avg",names,score,comparisons)
    for key,rows in tables.items():
        stats.dump(folder/"tables"/f"{key}.csv",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cohorts",nargs="+",choices=COHORTS,default=COHORTS)
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--tables-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not a.tables_only:
        run(a)
    summarize(a.out,a.cohorts)


if __name__=="__main__":
    main()
