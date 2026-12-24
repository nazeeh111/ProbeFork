"""Learn a complete report from a public response table and acquired evidence.

This separate supervised experiment replaces the exact interpreter. No row
index, surviving mask, full-signature grouping, or oracle enters the network.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from .catalog import records, canonical
from .witness import WitnessReader

LABELS=("identified","ambiguous","unresolved")


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,12),nn.SiLU())
        self.vertex=nn.Sequential(nn.Linear(24,24),nn.SiLU())
        self.members=nn.Linear(24,1)
        self.verdict=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,3))

    def forward(self, x):
        z=self.edge(x)
        v=self.vertex(torch.cat((z.amax(2),z.mean(2)),dim=-1))
        r=self.verdict(torch.cat((v.amax(1),v.mean(1)),dim=-1))
        return self.members(v).squeeze(-1),r


def encode(cols,n,used,bits):
    """Discrepancies with measured bits and pairwise prediction distances."""
    p,m=cols.shape
    shifts=np.arange(n,dtype=np.uint32)
    words=(((cols[:,:,None]>>shifts)&1)<<np.arange(m,dtype=np.uint32)[None,:,None]).sum(1,dtype=np.uint32)
    err=np.bitwise_count((words^bits[:,None])&used[:,None])
    dist=np.bitwise_count(words[:,:,None]^words[:,None,:])
    x=np.empty((p,n,n,4),np.float32)
    x[:,:,:,0]=err[:,:,None]/m
    x[:,:,:,1]=err[:,None,:]/m
    x[:,:,:,2]=dist/m
    x[:,:,:,3]=np.eye(n,dtype=np.float32)
    return torch.from_numpy(x)


def targets(cols,n,used,bits):
    """Labels and auditing only. Compute consistency directly from columns."""
    live=np.full(len(cols),(1<<n)-1,np.uint32)
    for j,c in enumerate(cols.T):
        live &= np.where(used>>j&1,np.where(bits>>j&1,c,~c),(1<<n)-1).astype(np.uint32)
    if not live.all():
        raise ValueError("training labels require in-library evidence")
    yes=cols&live[:,None]
    split=((yes>0)&(yes!=live[:,None])).any(1)
    verdict=np.where(split,2,np.where(np.bitwise_count(live)==1,0,1))
    included=(live[:,None]>>np.arange(n,dtype=np.uint32))&1
    return torch.from_numpy(included.astype(np.float32)),torch.from_numpy(verdict)

def sample(rng,arrays,step,batch):
    # Include both refined menus, old menu and control. One in five batches
    # uses all readings to expose genuine equivalence classes.
    arm=("base","left","right","control")[step%4]
    n,data=arrays[arm]
    cols=data[rng.integers(len(data),size=batch)]
    m=cols.shape[1]
    lengths=np.full(batch,m) if step%5==0 else rng.integers(0,5,size=batch)
    used=((rng.random((batch,m)).argsort(1)<lengths[:,None])<<np.arange(m)).sum(axis=1,dtype=np.uint32)
    rows=rng.integers(n,size=batch,dtype=np.uint32)
    bits=(((cols>>rows[:,None])&1)<<np.arange(m)).sum(axis=1,dtype=np.uint32)&used
    return encode(cols,n,used,bits),targets(cols,n,used,bits)


def source(path):
    data=list(records(path))
    return {arm:(data[0]["n"],np.asarray([x["columns"][arm] for x in data],np.uint32))
            for arm in data[0]["columns"]}


@torch.no_grad()
def temperature(model,validation):
    rng=np.random.default_rng(39697)
    values=[]; labels=[]
    for step in range(80):
        x,(_,y)=sample(rng,validation,step,64)
        values.append(model(x)[1])
        labels.append(y)
    z,y=torch.cat(values),torch.cat(labels)
    grid=np.geomspace(.25,4.,81)
    scores=np.asarray([float(F.cross_entropy(z/float(t),y)) for t in grid])
    return float(grid[scores.argmin()]),float(scores.min())


def fit(seed,data,validation,steps=480,batch=64,*,factory=Reader):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+34419)
    model=factory()
    opt=torch.optim.Adam(model.parameters(),lr=.006)
    means=[]
    log=[]
    for j in range(steps):
        x,(live,y)=sample(rng,data,j,batch)
        member,verdict=model(x)
        ce=F.cross_entropy(verdict,y)
        bce=F.binary_cross_entropy_with_logits(member,live)
        loss=ce+bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        means.append([float(ce.detach()),float(bce.detach()),
                      float((verdict.argmax(1)==y).float().mean()),
                      float(((member>=0)==live.bool()).all(1).float().mean())])
        if (j+1)%40==0 or j==steps-1:
            values=np.mean(means,axis=0).tolist()
            log.append(dict(step=j+1,ce=values[0],bce=values[1],kind=values[2],members=values[3]))
            means=[]
    scale,nll=temperature(model.eval(),validation)
    return model,{"seed":seed,"steps":steps,"batch":batch,"temperature":scale,"validation_nll":nll,"log":log}

@torch.no_grad()
def predict(reader,cols,n,used,bits):
    votes,logits=[],[]
    for i in range(0,len(cols),512):
        part=slice(i,i+512)
        v,z=reader(encode(cols[part],n,used[part],bits[part]))
        votes.append((v.numpy()>=0).astype(np.uint32))
        logits.append(z.numpy())
    candidates=(np.concatenate(votes)<<np.arange(n,dtype=np.uint32)).sum(axis=1,dtype=np.uint32)
    return candidates,np.concatenate(logits)


def assess(reader,cols,paths):
    """Use the acquired bits only. Cache one report per distinct leaf."""
    p,n,b=paths.shape
    del b
    shown=np.where(paths<0,0,1<<paths.astype(np.int32)).sum(2,dtype=np.uint32)
    allbits=(((cols[:,None,:]>>np.arange(n,dtype=np.uint32)[None,:,None])&1)
             <<np.arange(cols.shape[1])).sum(2,dtype=np.uint32)
    histories=np.column_stack((np.repeat(np.arange(p),n),shown.ravel(),(allbits&shown).ravel()))
    rows,inv=np.unique(histories,axis=0,return_inverse=True)
    used=rows[:,1].astype(np.uint32)
    bits=rows[:,2].astype(np.uint32)
    pred,scores=predict(reader,cols[rows[:,0]],n,used,bits)
    return pred[inv].reshape(p,n),scores[inv].reshape(p,n,3)


def train(args):
    factory = WitnessReader if args.witness else Reader
    tr=source(args.corpus/"matched.jsonl.gz")
    val=source(args.corpus/"validation.jsonl.gz")
    args.out.mkdir(exist_ok=True,parents=True)
    for seed in args.seeds:
        name=args.out/f"reader-{seed}.safetensors"
        log=name.with_suffix(".json")
        if name.exists():
            copy=factory()
            copy.load_state_dict(load_file(str(name)))
            if not log.exists():
                raise ValueError("incomplete reader checkpoint")
            continue
        model,report=fit(seed,tr,val,factory=factory)
        if args.witness:
            report["certificate"]=model.certificate()
        log.write_text(canonical(report)+"\n")
        save_file(model.state_dict(),str(name))
        reloaded=factory()
        reloaded.load_state_dict(load_file(str(name)))
        if not all(torch.equal(p,q) for p,q in zip(model.parameters(),reloaded.parameters())):
            raise ValueError("checkpoint changed")
        print(seed,report["log"][-1],report["temperature"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--witness",action="store_true",help="learn four thresholds with witness pooling")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args)

if __name__=="__main__":
    main()
