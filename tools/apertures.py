"""Verify the fixed 5 by 5 diffraction design and optionally rebuild its mask library."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

from probefork import Panel
from probefork.realize import SEEDS, construction, realize
from .optical_replay import replay
from .replicate import simulate

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "probefork/data/apertures.json"
GRID = list(product(range(-2,3),repeat=2))
FREQ = ((0,2),(2,0),(2,2),(1,0),(1,1),(1,2),(1,3),(2,1),(0,1))
CUT = (1,1,1,5,5,1,9,5)
SPECIAL = ((0,2,10),(0,-2,10),(3,0,7))


def detectors():
    probes=[dict(u=u,v=v,ref=[0,0],cut=c) for (u,v),c in zip(FREQ[:-1],CUT,strict=True)]
    probes.extend(dict(u=0,v=1,ref=[a,b],cut=c) for a,b,c in SPECIAL)
    return probes


def build():
    """Keep the first lexicographic multiplicity vector realizing each word.

    The 25 distinct holes fall into 16 phase classes on the sampled grid.
    This reduction preserves the response at every detector, including the
    instrument with a reference beam. No randomized search is needed here.
    """
    sites=[[] for i in range(16)]
    for pin,(x,y) in enumerate(GRID):
        sites[(x%4)*4+y%4].append(pin)
    waves=[tuple((u*x+v*y)%4 for u,v in FREQ) for x,y in product(range(4),repeat=2)]
    re,im=(1,0,-1,0),(0,-1,0,1)
    book=[None]*2048
    todo=len(book)
    for multiplicities in product(*(range(len(part)+1) for part in sites)):
        if sum(multiplicities)!=11:
            continue
        x=[0]*9
        y=[0]*9
        for m,phases in zip(multiplicities,waves,strict=True):
            if m:
                for j,q in enumerate(phases):
                    x[j]+=m*re[q]
                    y[j]+=m*im[q]
        word=sum((x[j]**2+y[j]**2>q)<<j for j,q in enumerate(CUT))
        word+=sum(((x[8]+a)**2+(y[8]+b)**2>q)<<j for j,(a,b,q) in enumerate(SPECIAL,8))
        if book[word] is None:
            book[word]=sorted(i for holes,m in zip(sites,multiplicities,strict=True) for i in holes[:m])
            todo-=1
            if not todo:
                break
    if todo:
        raise ValueError(f"{todo} missing responses")
    return dict(probes=detectors(),sites=book)


def check(book):
    if book["probes"]!=detectors() or len(book["sites"])!=2048:
        raise ValueError("wrong optical configuration")
    masks=[]
    for chosen in book["sites"]:
        if len(chosen)!=11 or sorted(set(chosen))!=chosen or chosen[0]<0 or chosen[-1]>=25:
            raise ValueError("wrong number or position of openings")
        masks.append(dict(sites=[[*GRID[i],1] for i in chosen]))
    p=dict(domain="optics",apparatus=dict(period=4,radius=2),hypotheses=masks,
           probes=detectors(),invert=[0]*11)
    expected=tuple(tuple(i>>j&1 for j in range(11)) for i in range(2048))
    if Panel.from_dict(p).compile().rows()!=expected:
        raise ValueError("quadrature calculation failed")
    if tuple(map(tuple,replay(p)))!=expected:
        raise ValueError("independent pair-displacement calculation failed")
    return dict(masks=len(masks),openings=11,readings=len(masks)*11,unique_words=2048)


def examples(export):
    totals={device:0 for device in ("circuit","aperture","grating")}
    for name in SEEDS:
        menu = construction(name)
        for device in totals:
            family = realize(menu,device)
            for side,arm in (("plus",family.left),("minus",family.right)):
                data=arm.as_dict()
                expected=arm.compile().rows()
                if tuple(tuple(map(int,r)) for r in simulate(data))!=expected:
                    raise ValueError(f"incorrect {name} {device}")
                if device!="circuit" and tuple(map(tuple,replay(data)))!=expected:
                    raise ValueError("independent optical replay failed")
                totals[device]+=len(expected)*len(expected[0])
                if name in {"information","gap","regret"} and device!="grating":
                    if device=="aperture":
                        file=ROOT/f"examples/optics/{name}-{side}.json"
                    else:
                        file=ROOT/f"examples/circuit/{name}.json"
                        data=family.as_dict()
                    if not file.exists() and export:
                        file.write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")
                    if json.loads(file.read_text())!=data:
                        raise ValueError(f"outdated example {file}")
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true",help="regenerate and compare all 2,048 masks")
    p.add_argument("--export",action="store_true",help="write missing fixtures")
    args=p.parse_args()
    book=json.loads(BOOK.read_text())
    print(json.dumps(check(book)),flush=True)
    print(json.dumps(examples(args.export)),flush=True)
    if args.rebuild:
        if book!=build():
            raise ValueError("mask library differs from construction")
        print("Rebuilt all 2048 masks exactly")


if __name__=="__main__":
    main()
