"""Post hoc count of where the variable sensor is used and what it separates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.unknown.analyze import csv_content, save
from .tree import STUDY, require


def summarize(copies, path, inputs):
    with np.load(inputs, allow_pickle=False) as base:
        columns, ids = base["columns"], base["ids"]
    with np.load(path, allow_pickle=False) as f:
        actions, labels = f["actions"], f["roster"].tolist()
        require(np.array_equal(f["ids"], ids), "ordering")
        live, total = f["live"], int(f["wins"].sum())
    delta = columns[:, 0] != columns[:, 1]
    require(np.all(delta.sum(1) == 1), "unique uncertain test")
    slot = delta.argmax(1)
    width = len(labels)
    row = np.arange(len(columns))[:, None, None]
    policy = np.arange(width)[None, :, None]
    w = np.arange(32)[None, None, :]
    node = np.zeros(live.shape, dtype=np.uint8)
    used = np.zeros_like(node)
    for step in (1, 2, 3):
        current = actions[row, policy, node]
        seen = current == slot[:, None, None]
        require(not np.any(seen & (used > 0)), "repeated measurement")
        used[seen] = step
        answer = columns[row, w//16, current.clip(min=0)] >> (w % 16) & 1
        node = np.where(current < 0, node, 2*node+1+answer)
    split = (live[:, :, :16] != live[:, :, 16:]).sum(2)
    wins = np.bitwise_count((live & 65535) | (live >> 16)) == 1
    require(wins.sum() == total, "inconsistent outcome counts")
    for name in ("hand", "plan", "sample"):
        ids = [j for j, key in enumerate(labels) if key.partition("-")[0] == name]
        paths = live[:, ids].reshape(-1, 32)
        where = used[:, ids].flatten()
        cross = split[:, ids].flatten()
        leaves = (np.sort(paths, axis=1)[:, 1:] != np.sort(paths, axis=1)[:, :-1]).sum(1)+1
        require(len(leaves) == len(cross) and leaves.max() <= 8, "path inventory")
        yield dict(copies=copies, policy=name, trials=len(where), arrangements=len(leaves),
                   first=int((where == 1).sum()), second=int((where == 2).sum()),
                   third=int((where == 3).sum()), never=int((where == 0).sum()),
                   mean_leaves=float(leaves.mean()), mean_divided=float(cross.mean()),
                   full_intact=int(((leaves == 8) & (cross == 0)).sum()),
                   used=float((where != 0).mean()))


def run(folder, inputs, check=False):
    rows = []
    for d in (1, 2, 4, 16):
        rows.extend(summarize(d, folder/f"labels-{d}.npz", inputs))
    save(folder/"branches.csv", csv_content(rows), check)
    for row in rows:
        if row["policy"] == "plan":
            print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path, default=STUDY/"deployment/aperture.npz")
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    run(opt.folder, opt.source, opt.check)
