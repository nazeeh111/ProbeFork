"""Export the small inference function without PyTorch or a live transformer."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from .catalog import canonical
from .train import restore


@torch.no_grad()
def export(path):
    model,meta=restore(path)
    if meta["mode"]!="smol":
        raise ValueError("expected a paired numerical selector")
    code=model.readout(model.hidden_grid())
    center=code-code.mean(dim=0)
    grid=center*torch.rsqrt(center.square().mean(dim=0)+1e-6)
    return {
        "format":"probefork-scalar-v1",
        "mode":meta["mode"],"seed":int(meta["seed"]),
        "source":hashlib.sha256(path.read_bytes()).hexdigest(),
        "grid":grid.tolist(),
        "weight":model.scorer[0].weight.tolist(),"bias":model.scorer[0].bias.tolist(),
        "output":model.scorer[2].weight[0].tolist(),"offset":float(model.scorer[2].bias[0]),
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    data=canonical(export(args.checkpoint))+"\n"
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    if args.destination.exists():
        if args.destination.read_text()!=data:
            raise ValueError("different artifact already exists")
    else:
        args.destination.write_text(data)
    print(args.destination, len(data), "bytes")


if __name__=="__main__":
    main()
