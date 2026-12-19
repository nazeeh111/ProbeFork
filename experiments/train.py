"""On-policy experiment selection with a paired return baseline.

An actor sees one experiment menu at a time. At training time only, the
partner's return can be subtracted as a control variate. All training
methods sample both episodes and execute the same number of policy calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file,save_file
from torch import nn

from . import native
from .catalog import canonical,records
from .smol import Bank, SmolPolicy, random_bank, build_bank

SMOL = {"smol","random_bank","smol_standard","smol_summary","smol_ordinary","smol_shuffled","smol_frozen"}
MODES = SMOL | {"paired","standard","shuffled","ordinary","summary","grid"}


class GridPolicy(nn.Module):
    """Scratch scalar embeddings with the identical interpolation and readout."""
    def __init__(self):
        super().__init__()
        self.grid=nn.Parameter(torch.randn(17,4))
        self.scorer=nn.Sequential(nn.Linear(4*native.FEATURES,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x,mask):
        code=self.grid-self.grid.mean(0)
        code=code*torch.rsqrt(code.square().mean(0)+1e-6)
        pos=x*16
        lo=pos.long().clamp_max(15)
        embed=torch.lerp(code[lo],code[lo+1],(pos-lo).unsqueeze(-1))
        return self.scorer(embed.flatten(-2)).squeeze(-1).masked_fill(~mask,-1e9)



class Actor(nn.Module):
    """Shared test scorer, invariant to candidate order and detector polarity."""

    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(native.FEATURES,width),nn.SiLU(),
                               nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,x,mask):
        return self.net(x).squeeze(-1).masked_fill(~mask,-1e9)


def scoring(mode,seed,bank=None):
    torch.manual_seed(seed)
    if mode=="grid":
        return GridPolicy()
    if mode in SMOL:
        if bank is None:
            raise ValueError("pass a frozen activation bank or GGUF path")
        if mode=="random_bank":
            bank=random_bank(880000+seed,like=bank)
        agent=SmolPolicy(native.FEATURES,bank)
        if mode=="smol_frozen":
            agent.lora_a.requires_grad_(False)
            agent.lora_b.requires_grad_(False)
        return agent
    if mode not in MODES:
        raise ValueError("unknown RL method")
    return Actor()


def restore(path):
    from safetensors import safe_open
    with safe_open(str(path),framework="pt") as stream:
        meta=stream.metadata()
    weights=load_file(str(path))
    if "grid" in weights:
        agent=GridPolicy()
    elif "base" in weights:
        agent=SmolPolicy(native.FEATURES,Bank(*(weights[k] for k in Bank._fields)))
    else:
        agent=Actor()
    agent.load_state_dict(weights,strict=True)
    return agent.eval(),meta


def read_pairs(path):
    pairs=[]
    for r in records(path):
        if not pairs:
            n=r["n"]
        if n!=r["n"]:
            raise ValueError("training batch mixes candidate counts")
        if "random" in r["columns"]:
            pairs.append(r["columns"]["random"])
        else:
            pairs.extend([r["columns"]["left"],r["columns"]["right"]])
    if not pairs or len(pairs)%2:
        raise ValueError("need an even, positive episode count")
    return n,np.asarray(pairs,dtype=np.uint32).reshape(len(pairs)//2,2,-1)


def tip(x,mode):
    # Removing higher-order features keeps network size and MACs fixed.
    if mode in {"summary","smol_summary"}:
        x[:,:,20:32]=0
    return torch.from_numpy(x)


def journey(agent,mode,n,cols,rows,horizon,noise=None):
    """A batch of deterministic worlds. Gumbel noise gives independent actions.

    Only informative tests are proposed. Once no such test exists the episode
    is over. Padding to the fixed horizon has no effect on scores or gradients.
    """
    batch,width=cols.shape
    idx=np.arange(batch)
    full=(1<<n)-1
    live=np.full(batch,full,dtype=np.uint32)
    actions=np.full((batch,horizon),-1,dtype=np.int16)
    logp,entropy=0.,0.
    for step in range(horizon):
        x,mask=native.inputs(n,cols,horizon-step,live)
        active=mask.any(axis=1)
        mask[~active,0]=True
        logits=agent(tip(x,mode),torch.from_numpy(mask))
        if noise is not None:
            lp=torch.log_softmax(logits,dim=1)
            entropy=entropy-(lp.exp()*lp).sum(1)
            act=(logits.detach()+noise[step]).argmax(dim=1)
            logp=logp+lp.gather(1,act[:,None]).squeeze(1)
        else:
            act=logits.argmax(dim=1)
        a=act.numpy()
        actions[active,step]=a[active]
        col=cols[idx,a]
        bit=(col>>rows)&1
        live &= np.where(bit,col,full^col)
    # Reward requires *all* survivors to agree on *every* available test.
    yes=cols & live[:,None]
    reward=((yes==0)|(yes==live[:,None])).all(axis=1).astype(np.float32)
    return torch.from_numpy(reward),logp,entropy,actions,live


def schedule(seed,n,pairs,batch,steps,horizons):
    """All random draws precede use, including the shuffled control."""
    rng=np.random.default_rng(seed+934503)
    for t in range(steps):
        ix=rng.integers(len(pairs),size=batch)
        cols=pairs[ix].reshape(batch*2,-1)
        rows=np.repeat(rng.integers(n,size=batch,dtype=np.uint32),2)
        h=horizons[t%len(horizons)]
        noise=torch.from_numpy(rng.gumbel(size=(h,batch*2,cols.shape[1])).astype(np.float32))
        partner=np.arange(2*batch)^1
        off=int(rng.integers(1,batch))
        shuffled=(partner+2*off)%(batch*2)
        yield ix,cols,rows,h,noise,partner,shuffled

def train(mode,seed,n,pairs,out,*,bank=None,steps=512,batch=64,horizons=(3,4),
          lr=0.005,alpha=0.5,ent=0.005,log_interval=32):
    """Fit a stochastic policy. There is no optimal action label in this loop."""
    if steps<1 or batch<2 or not horizons or any(not 1<=h<=8 for h in horizons):
        raise ValueError("invalid training configuration")
    agent=scoring(mode,seed,bank)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    path=out/f"{mode}-{seed}"
    weight_path=path.with_suffix(".safetensors")
    log_path=path.with_suffix(".jsonl")
    coef=0. if mode in {"standard","ordinary","smol_standard","smol_ordinary"} else alpha
    config=dict(mode=mode,seed=seed,pairs=len(pairs),n=n,m=pairs.shape[-1],
                steps=steps,batch=batch,horizons=list(horizons),alpha=coef,
                lr=lr,entropy=ent,log_interval=log_interval,
                tables=hashlib.sha256(pairs.tobytes()).hexdigest(),
                params=sum(p.numel() for p in agent.parameters() if p.requires_grad))
    if mode in SMOL:
        config["bank"]=hashlib.sha256(b"".join(getattr(agent,k).numpy().tobytes() for k in Bank._fields)).hexdigest()
    meta={"mode":mode,"seed":str(seed),"config":canonical(config)}
    if weight_path.exists():
        model,saved=restore(weight_path)
        lines=log_path.read_text().splitlines()
        if saved!=meta or json.loads(lines[-1])["step"]!=steps:
            raise ValueError(f"mismatched or incomplete run at {path}")
        print(path,"already complete",flush=True)
        return model
    opt=torch.optim.Adam(agent.parameters(),lr=lr)
    baseline={h:0.5 for h in horizons}
    ledger=hashlib.sha256()
    traces=hashlib.sha256()
    start=time.perf_counter()
    cpu=time.process_time()
    totals=np.zeros(9)
    updates=0
    with log_path.open("x") as log:
        log.write(canonical({"config":config})+"\n")
        for t,(ix,cols,rows,h,z,partner,shuffle) in enumerate(schedule(seed,n,pairs,batch,steps,horizons),1):
            ledger.update(ix.tobytes()+rows.tobytes()+z.numpy().tobytes()+shuffle.tobytes())
            r,lp,entropy,actions,_=journey(agent,mode,n,cols,rows,h,z)
            traces.update(actions.tobytes()+r.numpy().tobytes())
            centered=r-baseline[h]
            # The twin acts with independent noise and cannot see this arm's
            # actions. Its terminal return is an action-independent baseline.
            other=shuffle if mode in {"shuffled","smol_shuffled"} else partner
            adv=centered-coef*centered[other]
            loss=-(lp*adv+ent*entropy).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn=nn.utils.clip_grad_norm_(agent.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            mean=r.mean().item()
            baseline[h]=0.95*baseline[h]+0.05*mean
            totals += [mean,float((actions>=0).sum())/len(cols),loss.item(),
                       entropy.mean().item(),float(gn),float(adv.square().mean()),
                       float((centered*centered[partner]).mean()),
                       float((centered*centered[shuffle]).mean()),float(h)]
            updates+=1
            if t==1 or t==steps or t%log_interval==0:
                metrics=dict(zip(("reward","tests","loss","entropy","grad_norm","adv_ms",
                                  "twin_product","shuffle_product","budget"),(totals/updates).tolist()))
                record=dict(step=t,episodes=2*batch*t,window=updates,
                            exposure=ledger.hexdigest(),trace=traces.hexdigest(),**metrics,
                            wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu)
                if t==1:
                    # Detect accidentally inert treatments on the same first batch.
                    record["grad"]=hashlib.sha256(b"".join(p.grad.numpy().tobytes() for p in agent.parameters() if p.grad is not None)).hexdigest()
                log.write(canonical(record)+"\n");log.flush()
                totals*=0;updates=0
    tmp=weight_path.with_suffix(".pending")
    save_file(agent.state_dict(),str(tmp),metadata=meta)
    tmp.replace(weight_path)
    fitted,readback=restore(weight_path)
    if readback!=meta or any(not torch.equal(v,fitted.state_dict()[k]) for k,v in agent.state_dict().items()):
        raise RuntimeError("checkpoint readback failed")
    print(path,"finished",round(record["reward"],4),round(record["wall_s"],1),
          "wall",round(record["cpu_s"],2),"cpu",flush=True)
    return agent.eval()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--ordinary",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--modes",nargs="+",choices=sorted(MODES),default=["standard","paired"])
    p.add_argument("--seeds",nargs="+",type=int,default=[13])
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--horizons",type=int,nargs="+",default=[3,4])
    p.add_argument("--lr",type=float,default=.005)
    p.add_argument("--alpha",type=float,default=.5)
    p.add_argument("--entropy",type=float,default=.005)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=read_pairs(args.data)
    ordinary=read_pairs(args.ordinary) if args.ordinary else None
    bank=None
    if args.bank:
        if args.bank.suffix==".npz":
            with np.load(args.bank,allow_pickle=False) as f:
                bank=Bank(*(torch.from_numpy(f[k]) for k in Bank._fields))
        else:
            bank=build_bank(args.bank)
    for seed in args.seeds:
        for mode in args.modes:
            if mode in {"ordinary","smol_ordinary"} and not ordinary:
                raise ValueError("--ordinary required for unconditioned training")
            n,pairs=ordinary if mode in {"ordinary","smol_ordinary"} else data
            train(mode,seed,n,pairs,args.out,bank=bank,steps=args.steps,batch=args.batch,
                  horizons=args.horizons,lr=args.lr,alpha=args.alpha,ent=args.entropy)


if __name__=="__main__":
    main()
