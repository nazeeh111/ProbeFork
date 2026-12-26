"""Independent training reconstruction for seven ways to use follow-up scores."""

from tools.bindingfit import ROOT, require

DESIGN = ROOT / "experiments/pooling"
FOLDER = ROOT / "results/pooling"
PLAN = "4a1e79549099a7d2ad83119491a127f89e8447c53011e3abd48c14df5efc1d09"
SEEDS = tuple(range(24201, 24225))
POOLS = ("mean", "eligible", "next", "opposite", "max")
MODES = (*POOLS, "sampled", "partner")


def pool(method):
    require(method in MODES, "unknown method")
    return method if method in POOLS else "next"
