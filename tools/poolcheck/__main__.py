"""Check all local histograms, product bounds and serial and interleaved optima."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .finite import DESIGNS, moment, require, verify_pair
from .schedule import audit

DEST = Path(__file__).resolve().parents[2] / "results/audit/pooled.json"


def exponential_bounds(data):
    """Use only rational powers, floor rounding and finite histograms."""
    a = data["a"]["optimal"][0]
    z1 = Fraction(21, 20)
    z2 = Fraction(19, 20)
    ma = moment(a, z1)
    mb = max(moment(h, z2) for h in data["b"]["histograms"])
    bounds = []
    for n in (24, 240, 2400, 4800, 9600, 19200, 38400):
        b = 227 * n // 48
        # On failure a full A tree uses at least b+1. Any strategy on B
        # can be extended to a full one, discounted by each purchase.
        a_error = ma**n / z1 ** (b + 1)
        b_success = mb**n / z2**b
        scale = 10**12
        cert = lambda q: -((-q.numerator * scale) // q.denominator)
        u, v = cert(a_error), cert(b_success)
        bounds.append(
            dict(
                copies=n,
                budget=b,
                scale=scale,
                a_failure_upper=u,
                b_success_upper=v,
                gap_lower=max(0, scale - u - v),
            )
        )
    require(bounds[-1]["gap_lower"] > scale - 10**7, "exponential separation")
    return dict(
        z_left=str(z1), z_right=str(z2), moment_left=str(ma), moment_right=str(mb), deadlines=bounds
    )


def integrate(name, details, verilog):
    from probefork import Completion, Oracle, PooledOracle, Table
    from probefork.realize import construction, realize
    from tools import optical_replay, verilog_replay

    devices = ["grating", "aperture"]
    if verilog:
        devices.append("circuit")
    for d in range(3):
        combined = construction(name, 2 + d)
        n, cols = DESIGNS[name]
        base = cols[:-2]
        copies = 1 << d
        mask = (1 << n) - 1
        spread = sum(1 << (n * i) for i in range(copies))
        require(combined.n == n * copies, "wrong population")
        parity = sum(mask << (n * i) for i in range(copies) if i.bit_count() % 2)
        suffix = [sum(mask << (n * i) for i in range(copies) if i >> j & 1) for j in range(d)]
        prefix = (*(x * spread for x in base), *suffix)
        expected = (*prefix, *(c * spread ^ parity for c in cols[-2:]))
        require(combined.columns[:-1] == expected, "wrong masked panel")
        for j, l in enumerate("ab"):
            t = Table(n * copies, (*prefix, expected[-2 + j]))
            o = Oracle(t)
            for h in range(1, t.m + 1):
                ref = [0] * t.m
                if h > d:
                    old = details[l]["forced"][h - d - 1]
                    ref = old if d == 0 else old[:5] + [max(old)] * (1 + d)
                require(
                    [q.solved for q in o.q(h)] == [r * copies for r in ref], "prescribed openings"
                )
            a, b = [Completion(t, variance=v).law for v in ["low", "high"]]
            variances = sorted(Fraction(x) for x in details[l]["variances"])
            require(a.mean == b.mean == Fraction(details[l]["mean"]) + d, "expected cost")
            require(
                (a.variance, b.variance) == (variances[0], variances[-1]), "variance extremizers"
            )
            if not d:
                exact = PooledOracle(t)
                for h, count in enumerate(details[l]["two_devices"]):
                    require(exact.value(2, h) == Fraction(count, n * n), "full pair")
        rows = [list(r) for r in combined.rows()]
        for device in devices:
            family = realize(combined, device)
            if device == "circuit":
                matrices = verilog_replay.replay_family(family.as_dict())
            else:
                matrices = {
                    k: optical_replay.replay(getattr(family, k).as_dict())
                    for k in ("base", "left", "right", "control")
                }
            require(matrices["base"] == [r[:-3] for r in rows], "device base")
            for j, arm in enumerate(["left", "right", "control"], -3):
                require(matrices[arm] == [r[:-3] + [r[j]] for r in rows], "device response")
    print(name, "checked the simulator and policy API through order four on", *devices, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path, help="export to a new file instead of comparing")
    p.add_argument(
        "--devices",
        action="store_true",
        help="also check both optical implementations and the package",
    )
    p.add_argument(
        "--verilog", action="store_true", help="add package and optical checks and run Icarus"
    )
    args = p.parse_args()
    out = {}
    for k in DESIGNS:
        detail = verify_pair(k)
        print(k, "tree histograms", *(len(detail[arm]["histograms"]) for arm in "ab"), flush=True)
        if args.devices or args.verilog:
            integrate(k, detail, args.verilog)
        out[k] = detail
    out["deadline_bounds"] = exponential_bounds(out["pooled"])
    out["finite_schedules"] = audit(out["pooled"], stop=256)
    encoded = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if args.write:
        with args.write.open("x") as f:
            f.write(encoded)
    else:
        # Allow the final digit of floating-point illustrations to vary.
        actual = json.loads(encoded)
        original = json.loads(DEST.read_text())
        for key in ["serial", "interleaved"]:
            x, y = [d["pooled"]["critical"] for d in (actual, original)]
            require(abs(x.pop(key) - y.pop(key)) < 1e-14, "normal approximation")
        require(actual == original, "changed pooled results")
    print("All exact shared-budget checks passed.")


if __name__ == "__main__":
    main()
