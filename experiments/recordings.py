"""Supplemental evaluation on archived wind-tunnel readings and astronomical spectra."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

from probefork import Family
from probefork.domains.recorded import airfoil, iras, records
from probefork.generate import _library, _panel, _candidates


def compact(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))


def fingerprint(tab):
    r=[int("".join(map(str,row)),2) for row in tab.rows()]
    ds=sorted(sorted((x^y).bit_count() for y in r) for x in r)
    return hashlib.sha256(compact([tab.m,ds]).encode()).hexdigest()


def load(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(s) for s in f]


def seal(path,data):
    if path.exists():
        if load(path)!=data:
            raise ValueError(f"mismatched saved run {path}")
        return
    temp=path.with_suffix(".pending")
    with temp.open("xb") as out,gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0) as f:
        for item in data:
            f.write((compact(item)+"\n").encode())
    if load(temp)!=data:
        raise ValueError("archive changed")
    temp.rename(path)


def menus(rng,bank,matched):
    old,extra=_library(bank)
    if not matched:
        if len(old)<6:
            return
        base=rng.sample(list(old),6)
        added=rng.choice([j for j in extra if j not in base])
        probes=[old[c][0] for c in base]+[extra[added][0]]
        rng.shuffle(probes)
        yield {"random":_panel(bank,[(q,rng.randrange(2)) for q in probes])},None
    else:
        for cols,x,y,ctrl in _candidates(rng,16,6,old,extra):
            if rng.randrange(2):
                x,y=y,x
            shared=[(old[c][0],rng.randrange(2)) for c in cols]
            slot=rng.randrange(7)
            flip=rng.randrange(2)
            def extra_arm(c):
                q,p=extra[c]
                return _panel(bank,shared[:slot]+[(q,p^flip)]+shared[slot:])
            fam=Family(_panel(bank,shared),extra_arm(x),extra_arm(y),extra_arm(ctrl),slot)
            fam.check()
            yield {k:getattr(fam,k) for k in ("left","right")},fam.as_dict()


def create(original,out):
    out.mkdir(parents=True,exist_ok=True)
    seen=set()
    for file in sorted(original.glob("*.jsonl.gz")):
        for item in load(file):
            seen.update(item["invariants"].values())
    receipt=[]
    for num,source in enumerate((airfoil,iras)):
        domain=source.domain
        idx=list(range(len(records(domain))))
        Random(472131+num).shuffle(idx)
        for kind in ("absolute","difference","paired"):
            catalog=f"{domain}-{kind}"
            rows=[]
            for group in range(len(idx)//16):
                ids=idx[16*group:16*group+16]
                key=f"{catalog}-{group:02d}"
                rng=Random(key)
                bank=source.panel_bank(ids,difference=kind!="absolute")
                kept=rejected=tried=0
                for trial in range(1,129):
                    for panels,fam in menus(rng,bank,kind=="paired"):
                        tried+=1
                        tabs={arm:p.compile() for arm,p in panels.items()}
                        if fam is not None:
                            f=Family.from_dict(fam)
                            tabs.update(base=f.base.compile(),control=f.control.compile())
                        inv={arm:fingerprint(t) for arm,t in tabs.items()}
                        if not seen.isdisjoint(inv.values()):
                            rejected+=1
                            continue
                        seen.update(inv.values())
                        entry=dict(id=f"{key}-{kept}",group=group,design=kept,archive_indices=ids,
                                   n=16,m=6,domain=domain,budget=3,kind=kind,invariants=inv,
                                   columns={arm:list(tabs[arm].columns) for arm in panels})
                        if fam is not None:
                            entry["family"]=fam
                        else:
                            entry["panel"]=panels["random"].as_dict()
                        rows.append(entry)
                        kept+=1
                        if kept==4:
                            break
                    if kept==4:
                        break
                receipt.append(dict(cohort=catalog,group=group,archive_indices=ids,
                                    passes=trial,proposed=tried,collisions=rejected,accepted=kept))
            seal(out/(catalog+".jsonl.gz"),rows)
            print(catalog,len(rows),"menus in",len(set(r["group"] for r in rows)),"groups",flush=True)
    path=out/"screen.json"
    text=json.dumps(receipt,indent=2)+"\n"
    if path.exists() and path.read_text()!=text:
        raise ValueError("inconsistent screening record")
    if not path.exists():
        path.write_text(text)


def evaluate(data,weights,out):
    import torch
    from .evaluate import load_agents, evaluate as evaluate_menu
    from . import stats

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    run=json.loads((stats.SPEC/"run.json").read_text())
    models=load_agents(weights,run["modes"],run["seeds"])
    for file in sorted(data.glob("*.jsonl.gz")):
        if load(file):
            for b in run["horizons"]:
                evaluate_menu(file,out,models,run["seeds"],b)

def summarize(folder,paths,out):
    import numpy as np
    from . import stats

    tab=defaultdict(list)
    for file in sorted(folder.glob("*.jsonl.gz")):
        name=file.name.split(".")[0]
        rows=load(file)
        if not rows:
            continue
        group=np.asarray([r["group"] for r in rows])
        blocks=np.unique(group)
        def aggregate(values):
            return {k:np.stack([v[:,group==g].mean(1) for g in blocks],axis=1) for k,v in values.items()}
        by_budget=[]
        for b in (3,4):
            parts=[]
            for arm in rows[0]["columns"]:
                result=stats.read(paths/f"{name}-{b}-{arm}.npz")
                names=result["names"]
                if (list(result["ids"])!=[r["id"] for r in rows] or
                    result["columns"].tolist()!=[r["columns"][arm] for r in rows]):
                    raise ValueError("misaligned groups")
                parts.append(stats.outcomes(result))
            metrics=aggregate(stats.avg(*parts))
            by_budget.append(metrics)
            stats.summarize(tab,name,b,"study",names,metrics)
        combined=stats.avg(*by_budget)
        stats.summarize(tab,name,"avg","study",names,combined)
        for mode,ix in stats.groups(names).items():
            for i,g in enumerate(blocks):
                tab["groups"].append(dict(cohort=name,group=g,designs=int((group==g).sum()),
                                        policy=mode,**{k:v[ix,i].mean() for k,v in combined.items()}))
        stats.contrasts(tab,name,"avg",names,combined,[
            ("smol",base) for base in ("smol_init","smol_standard","smol_ordinary","entropy","rollout")])
    for k,values in tab.items():
        stats.dump(out/(k+".csv"),values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("build","evaluate","tables"))
    p.add_argument("folder",type=Path)
    p.add_argument("--data",type=Path,default=Path("results/datasets"))
    p.add_argument("--weights",type=Path,default=Path("results/weights"))
    args=p.parse_args()
    root=args.folder
    if args.stage=="build":
        create(args.data,root/"data")
    else:
        if args.stage=="evaluate":
            evaluate(root/"data",args.weights,root/"paths")
        summarize(root/"data",root/"paths",root/"tables")


if __name__=="__main__":
    main()
