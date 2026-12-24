"""Replay the scalable circuit and grating realizations in independent simulators."""
from __future__ import annotations

import argparse
import json

from probefork.realize import construction, realize
from . import optical_replay, verilog_replay


def check(name,k,r,verilog):
    full=construction(name,k,cell_size=r)
    optical=realize(full,"grating")
    chip=realize(full,"circuit")
    raw=verilog_replay.replay_family(chip.as_dict()) if verilog else {}
    readings=0
    for key in ("base","left","right","control"):
        a,b=getattr(chip,key),getattr(optical,key)
        cases=[list(row) for row in a.compile().rows()]
        if cases!=optical_replay.replay(b.as_dict()) or (verilog and raw[key]!=cases):
            raise ValueError("cross-domain mismatch")
        readings+=len(cases)*len(cases[0])
    return dict(example=name,order=k,cell_size=r,candidates=full.n,
                tests=full.m-2,comparisons=readings,verilog=verilog)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verilog", action="store_true",help="also compile Icarus Verilog netlists")
    args=p.parse_args()
    cases=[("information",k,2) for k in range(2,6)]
    cases.extend([("information",3,5),("regret",3,2),("gap",3,2)])
    for name,k,r in cases:
        print(json.dumps(check(name,k,r,args.verilog)),flush=True)


if __name__=="__main__":
    main()
