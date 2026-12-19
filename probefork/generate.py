"""Construct one-measurement interventions with matched outcome statistics.

A matched family is made *before* any hidden row is drawn. An agent sees
one isolated panel. Sibling panels, the changed slot and generator seed
are for analysis only.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .core import DOMAINS, Panel, Table, indices, partition
from .oracle import blind_regret, joint_histogram


@dataclass(frozen=True)
class Family:
    """A common base, two refinements, and a resolution-preserving control."""

    base: Panel
    left: Panel
    right: Panel
    control: Panel
    slot: int

    def check(self) -> None:
        """Re-execute and check every matching restriction after serialization."""
        base = self.base.as_dict()
        for arm in [self.left,self.right,self.control]:
            p = arm.as_dict()
            if type(self.slot) is not int or not 0 <= self.slot < len(p["probes"]):
                raise ValueError("bad intervention slot")
            p["probes"].pop(self.slot)
            p["invert"].pop(self.slot)
            if p != base:
                raise ValueError("common apparatus or measurements changed")
        old,a,b,c = [p.compile() for p in (self.base,self.left,self.right,self.control)]
        if a.blocks == old.blocks or a.blocks != b.blocks or old.blocks != c.blocks:
            raise ValueError("unmatched resolution")
        if joint_histogram(a)!=joint_histogram(b):
            raise ValueError("joint probe histograms changed")
        u,v,w = (t.columns[self.slot] for t in (a,b,c))
        if u.bit_count()!=w.bit_count() or u in (v,b.full^v):
            raise ValueError("marginal mismatch or redundant intervention")
        for table in (a,b,c):
            keys = {min(x, table.full ^ x) for x in table.columns}
            if 0 in keys or len(keys)!=table.m:
                raise ValueError("constant, duplicate or complementary probes")
        if not stratified(old.columns, a.blocks, u, v):
            raise ValueError("outcome marginals changed after grouping by class size")
        if all((u&s).bit_count()==(v&s).bit_count() for s in old.blocks):
            raise ValueError("arms exchangeable within old blocks")

    def as_dict(self) -> dict:
        """Store the common apparatus exactly once."""
        arms = {}
        for name in ("left","right","control"):
            p = getattr(self,name).as_dict()
            arms[name] = [p["probes"][self.slot],p["invert"][self.slot]]
        return {"base":self.base.as_dict(),"slot":self.slot,"arms":arms}

    @classmethod
    def from_dict(cls, obj: dict) -> Family:
        def arm(name):
            p = Panel.from_dict(obj["base"]).as_dict()
            probe, inv = obj["arms"][name]
            p["probes"].insert(obj["slot"],probe)
            p["invert"].insert(obj["slot"],inv)
            return Panel.from_dict(p)
        return cls(Panel.from_dict(obj["base"]),arm("left"),arm("right"),arm("control"),obj["slot"])


def _library(bank):
    """Index nonconstant experiments up to polarity, retaining a physical witness."""
    n = len(bank["hypotheses"])
    full = (1<<n)-1
    base,extra = {},{}
    for i,col in enumerate(bank["bits"]):
        if col in (0,full):
            continue
        bit = int(col.bit_count()*2>n or (col.bit_count()*2==n and col>full^col))
        key = col ^ (full if bit else 0)
        if i < len(bank["base"]):
            base.setdefault(key,(bank["base"][i],bit))
        else:
            extra.setdefault(key,(bank["extra"][i-len(bank["base"])],bit))
    return base,extra


def _panel(bank, defs):
    return Panel.from_dict({
        "domain":bank["domain"],"apparatus":bank["apparatus"],
        "hypotheses":bank["hypotheses"],"probes":[p for p,_ in defs],
        "invert":[bit for _,bit in defs]})


def _attributes(domain,mode,n,m):
    if domain not in DOMAINS or mode not in {"train","mechanism","structure"}:
        raise ValueError("unknown domain or mechanism mode")
    if type(n) is not int or type(m) is not int or not 8<=n<=24 or not 3<=m<=24:
        raise ValueError("use 8–24 candidates and 3–24 base measurements")


def draw(seed:int, *, domain:str="circuit", mode:str="train", n:int=12, m:int=8,
         extra:bool=False, attempts:int=128) -> Panel:
    """Random menus without requiring ambiguity, difficulty or pairability."""
    _attributes(domain,mode,n,m)
    rng = random.Random(seed)
    for _ in range(attempts):
        bank = DOMAINS[domain].bank(rng,n,mode)
        if bank is None:
            continue
        old,tools = _library(bank)
        if len(old)<m:
            continue
        chosen = rng.sample(list(old),m)
        probes = [old[c][0] for c in chosen]
        if extra:
            available = [c for c in tools if c not in chosen]
            if not available:
                continue
            probes.append(tools[rng.choice(available)][0])
        rng.shuffle(probes)
        return _panel(bank,[(probe,rng.randrange(2)) for probe in probes])
    raise LookupError("no qualifying menu within the attempt limit")

def stratified(cols, blocks, x:int, y:int) -> bool:
    """Match separately within each stratum of refined class multiplicity.

    This is stronger than matching once per row and once per class. Only the
    added column can differ, so it suffices to check its marginal and every
    intersection with one old column.
    """
    masks = defaultdict(int)
    for s in blocks:
        masks[s.bit_count()] |= s
    for mask in masks.values():
        a,b = mask & x, mask & y
        if a.bit_count()!=b.bit_count():
            return False
        if any((a & c).bit_count()!=(b & c).bit_count() for c in cols):
            return False
    return True

def _candidates(rng, n, m, base, extra):
    """Choose the extra columns first and construct the common menu around them."""
    full = (1<<n)-1
    groups = defaultdict(list)
    for c in extra:
        if c.bit_count()>=2:
            groups[c.bit_count()].append(c)
    # Randomize which physical setup and which polarity is visited first.
    pairs = [(a,b) for group in groups.values() for a,b in combinations(group,2)
             if min((a^b).bit_count(),n-(a^b).bit_count())>=4]
    rng.shuffle(pairs)
    for x,y in pairs[:256]:
        # Equal positive counts and intersections are equivalent to equality
        # of all four cells of every old-by-new contingency table.
        pool = [c for c in base if (c&x).bit_count() == (c&y).bit_count()]
        if len(pool)<m:
            continue
        first = partition(n,tuple(pool))
        if partition(n,(*pool,x))!=partition(n,(*pool,y)):
            continue
        if all((s&x).bit_count()==(s&y).bit_count() for s in first):
            continue
        # If no block is already split, plant a pair which both probes separate.
        if not any(0 < s&x < s for s in first):
            options = [(1<<i)|(1<<j)
                       for a,b in ((x&y, full^(x|y)),(x&~y,y&~x))
                       for i in indices(a) for j in indices(b)]
            rng.shuffle(options)
            for pair in options:
                possible = [c for c in pool if (c&pair) in (0,pair)]
                if len(possible)>=m:
                    pool = possible
                    break
            else:
                continue
        for _ in range(3):
            cols = rng.sample(pool,m)
            blocks = partition(n,tuple(cols))
            if not any(0<s&x<s for s in blocks):
                continue
            # Within each old block the two extra tests agree or are
            # complements. Equivalently they induce the same subpartition.
            if any(0<s&(x^y)<s for s in blocks):
                continue
            if all((s&x).bit_count()==(s&y).bit_count() for s in blocks):
                continue
            if all((s&x).bit_count()==(s&~y).bit_count() for s in blocks):
                continue
            if not stratified(cols,partition(n,(*cols,x)),x,y):
                continue
            control = [c for c in groups[x.bit_count()] if c not in cols
                       and all((s&c) in (0,s) for s in blocks)]
            if control:
                yield cols,x,y,rng.choice(control)


def generate(seed:int, *, domain:str="circuit", mode:str="train", n:int=12, m:int=8,
             disjoint_at:int|None=None, attempts:int=128, stats:dict|None=None,
             _gap=blind_regret) -> Family:
    """Generate a matched quartet. Optionally require disjoint optimal roots.

    With disjoint_at=None the generator never queries a planning oracle.
    Conditional search is available for stress tests. LookupError records
    failure within a bounded work allowance instead of silently relaxing a rule.
    """
    _attributes(domain,mode,n,m)
    if disjoint_at is not None and (type(disjoint_at) is not int or not 1<=disjoint_at<=m):
        raise ValueError("invalid stress-test budget")
    rng = random.Random(seed)
    if stats is None:
        stats = {}
    stats.update(banks=0,matched=0)
    for _ in range(attempts):
        stats["banks"] += 1
        bank = DOMAINS[domain].bank(rng,n,mode)
        if bank is None:
            continue
        base,extra = _library(bank)
        if len(base)<m:
            continue
        for k,(cols,x,y,control) in enumerate(_candidates(rng,n,m,base,extra)):
            if k>=48:
                break
            stats["matched"] += 1
            if disjoint_at is not None:
                a,b = (Table(n,(*cols,c)) for c in (x,y))
                if not _gap(a,b,disjoint_at):
                    continue
            if rng.randrange(2):
                x,y = y,x
            shared = [(base[c][0],rng.randrange(2)) for c in cols]
            slot = rng.randrange(m+1)
            flip = rng.randrange(2)
            def arm(c):
                probe,bit = extra[c]
                return _panel(bank,shared[:slot]+[(probe,bit^flip)]+shared[slot:])
            return Family(_panel(bank,shared),arm(x),arm(y),arm(control),slot)
    raise LookupError(f"no match after {attempts} banks and {stats['matched']} eligible pairs")

