"""Portable, dependency-free command line entry point."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import sys

from .core import Episode, Panel, Table, Report, prove
from .generate import Family, generate, draw
from .oracle import Oracle, blind_regret, joint_histogram, upgrade
from .policies import Planner
from .verify import check_optimum


def _dump(data):
    print(json.dumps(data,sort_keys=True,indent=2,allow_nan=False))


def _panel(path,arm):
    data=json.loads(path.read_text(encoding="utf-8"))
    if "arms" in data:
        return getattr(Family.from_dict(data),arm)
    return Panel.from_dict(data)


def _solve(t,b):
    opt=Oracle(t)
    v=opt.value(b)
    fixed,subset=opt.fixed(b)
    q=[x.solved for x in opt.q(b)] if b else []
    return dict(candidates=t.n,measurements=t.m,budget=b,classes=len(t.blocks),
                certified=v.solved,total_cost=-v.neg_cost,
                root_counts=q,optimal_roots=[j for j,k in enumerate(q) if k==v.solved],
                fixed=fixed,fixed_subset=list(subset),best_guess_count=opt.best_guesses(b),
                unlimited=t.limits())


def play(panel,policy,budget,row):
    """Replay one world, using only public evidence for each action."""
    ep=Episode(panel,row,budget)
    initial=ep.observe()
    actor=Planner(initial.table,policy,budget)
    while True:
        obs=ep.observe()
        action=actor(obs)
        if type(action) is Report:
            score=ep.submit(action)
            return {"history":obs.history,"report":asdict(action),"result":asdict(score)}
        ep.measure(action)


def _cli():
    p=argparse.ArgumentParser(prog="probefork",description="Choose probes and certify the surviving mechanisms.")
    s=p.add_subparsers(dest="op",required=True)
    g=s.add_parser("generate",help="write a matched family or a single public panel to stdout")
    g.add_argument("--domain",choices=("circuit","optics"),default="circuit")
    g.add_argument("--mode",choices=("train","mechanism","structure"),default="train")
    g.add_argument("--seed",type=int,default=17)
    g.add_argument("--n",type=int,default=16,help="candidate mechanisms")
    g.add_argument("--m",type=int,default=6,help="base probes")
    g.add_argument("--ordinary",action="store_true",help="single unconditioned panel")
    g.add_argument("--disjoint-at",type=int,help="require disjoint optimal first actions")
    for name,help_text in [("solve","compute fixed and adaptive optima"),
                           ("check","verify an optimality proof against its public panel"),
                           ("play","run a reference policy"),
                           ("compare","measure the effect of adding one probe")]:
        parser=s.add_parser(name,help=help_text)
        parser.add_argument("input",type=Path,help="panel or matched family JSON")
        parser.add_argument("--budget",type=int,default=3)
        if name!="compare":
            parser.add_argument("--arm",choices=("base","left","right","control"),default="left")
        if name=="solve":
            parser.add_argument("--proof",type=Path,help="create a checkable Bellman DAG")
        if name=="check":
            parser.add_argument("proof",type=Path)
        if name=="play":
            parser.add_argument("--policy",choices=Planner.methods,default="rollout")
            parser.add_argument("--row",type=int,default=0,help="hidden row for replay")
    a=p.parse_args()
    if a.op=="generate":
        kwargs=dict(domain=a.domain,n=a.n,m=a.m,mode=a.mode)
        if a.ordinary:
            if a.disjoint_at is not None:
                p.error("--ordinary and --disjoint-at cannot be combined")
            _dump(draw(a.seed,extra=True,**kwargs).as_dict())
        else:
            _dump(generate(a.seed,disjoint_at=a.disjoint_at,**kwargs).as_dict())
        return
    if a.budget<0:
        p.error("negative budget")
    if a.op=="compare":
        f=Family.from_dict(json.loads(a.input.read_text()))
        f.check()
        left,right=f.left.compile(),f.right.compile()
        _dump({"slot":f.slot,
               "pairwise_equal":joint_histogram(left)==joint_histogram(right),
               "shared_action_loss":str(blind_regret(left,right,a.budget)),
               "arms": {k:upgrade(getattr(f,k).compile(),f.slot,a.budget) for k in ("left","right","control")}})
        return
    panel=_panel(a.input,a.arm)
    t=panel.compile()
    if a.op=="solve":
        if a.proof:
            proof=Oracle(t).proof(a.budget)
            with a.proof.open("x",encoding="utf8") as stream:
                json.dump(proof,stream,sort_keys=True)
        _dump(_solve(t,a.budget))
    elif a.op=="check":
        if not check_optimum(t,a.budget,json.loads(a.proof.read_text())):
            p.error("proof rejected")
        _dump({"valid":True})
    else:
        _dump(play(panel,a.policy,a.budget,a.row))


def main():
    try:
        _cli()
    except (ValueError, OSError, KeyError, TypeError, IndexError, LookupError) as exc:
        print(f"probefork: {exc}",file=sys.stderr)
        raise SystemExit(2) from exc


if __name__=="__main__":
    main()
