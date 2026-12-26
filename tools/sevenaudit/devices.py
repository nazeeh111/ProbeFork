"""Execute the two public renderings for one shuffled presentation of each pair."""

from __future__ import annotations

from cmath import exp, pi
from collections import Counter
from pathlib import Path
from random import Random
import shutil
import subprocess

from . import check, digest, read


def plans():
    """First seed selecting each record. Regenerate the public layout."""
    selected = {}
    for seed in range(100_000):
        rng = Random(seed)
        index = rng.randrange(192)
        if index in selected:
            continue
        swap = rng.getrandbits(1)
        names, tests = list(range(34)), list(range(7))
        rng.shuffle(names)
        rng.shuffle(tests)
        flips = [rng.getrandbits(1) for _ in tests]
        selected[index] = seed, swap, names, tests, flips
        if len(selected) == 192:
            return selected
    raise ValueError("incomplete seed cover")


def predict(rec, plan):
    _, swap, names, tests, flips = plan
    ordinary = [(j, flips[j]) for j in tests if j != 6]
    layout = ordinary + [(j, flips[6]) for j in (6+swap, 7-swap, 8)]
    return tuple(tuple(((rec.columns[j] >> n) & 1) ^ bit for j, bit in layout)
                 for n in names)


def collect(family, position):
    """Retain ordinary probes once. Append left, right and control additions."""
    check(family.slot == position, "wrong detector slot")
    base = family.base.as_dict()
    probes = base.pop("probes")
    flips = base.pop("invert")
    check(len(probes) == len(flips) == 6, "ordinary layout")
    for arm in (family.left, family.right, family.control):
        data = arm.as_dict()
        p, bits = data.pop("probes"), data.pop("invert")
        probes.append(p.pop(position))
        flips.append(bits.pop(position))
        check(data == base and p == probes[:6] and bits == flips[:6], "changed ordinary device")
    return base, tuple(zip(probes, flips, strict=True))


def optical(data, tests, reference, counts):
    """Superpose the fields at the detector before comparing the intensity."""
    check(data["apparatus"] == {"radius": 2, "period": 4}, "aperture geometry")
    for mask, answers in zip(data["hypotheses"], reference, strict=True):
        sites = mask["sites"]
        check(len(set(map(tuple, sites))) == len(sites) and
              all(w == 1 and max(abs(x), abs(y)) <= 2 for x, y, w in sites), "invalid mask")
        counts[len(sites)] += 1
        for (probe, flip), bit in zip(tests, answers, strict=True):
            u, v = probe["u"], probe["v"]
            beam = complex(*probe["ref"])
            field = sum(exp(-0.5j*pi*(u*x + v*y)) for x, y, _ in sites) + beam
            power = abs(field)**2
            check(abs(power - round(power)) < 1e-8, "power off grid")
            check((int(power > probe["cut"] + 0.5) ^ flip) == bit, "aperture bit mismatch")


def bench(chip, fault_sites, vectors):
    """Single combinational netlist with a selectable stuck-low wire."""
    n = chip["inputs"]
    gates = chip["gates"]
    check(n == 36 and len(gates) == 68 and len(fault_sites) == 34, "circuit dimensions")
    lines = ["module audit;", "integer fault;", f"reg [{n-1}:0] stim;",
             f"wire [{n+len(gates)-1}:0] netlist;", f"assign netlist[{n-1}:0] = stim;"]
    for site, (kind, a, b) in enumerate(gates, n):
        check(0 <= a < site and 0 <= b < site, "acyclic inputs")
        op = {"and": "&", "xor": "^"}[kind]
        lines.append(f"assign netlist[{site}] = (fault == {site}) ? 1'b0 : "
                     f"(netlist[{a}] {op} netlist[{b}]);")
    check(fault_sites == tuple(range(36, 70)), "unexpected fault sites")
    lines += [f"reg [{n-1}:0] samples [0:{len(vectors)-1}];",
              "integer i;", "initial begin"]
    for i, signal in enumerate(vectors):
        check(0 <= signal < 1 << n, "pin assignment")
        lines.append(f"samples[{i}] = {n}'d{signal};")
    lines += [f"for (i = 0; i < {len(vectors)}; i = i + 1) begin",
              "  stim = samples[i];",
              "  for (fault = 36; fault < 70; fault = fault+1) begin",
              f'    #1 $write("%b", netlist[{chip["out"]}]);',
              '  end', '  $display("");', 'end', 'end', 'endmodule', '']
    return "\n".join(lines)


def icarus(scratch, chip, sites, vectors):
    source = bench(chip, sites, vectors)
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "faults.v").write_text(source, encoding="ascii")
    compiler = shutil.which("iverilog")
    runtime = shutil.which("vvp")
    check(compiler and runtime, "install Icarus Verilog with iverilog and vvp")
    exe = Path(compiler).absolute()
    flags = [str(exe)]
    # Some relocatable builds invoke their helper binaries via an unquoted path.
    helper = exe.parent.parent / "lib" / "ivl"
    if " " in str(helper) and (helper / "ivl").is_file():
        alias = scratch / "ivl"
        if not alias.is_symlink():
            alias.symlink_to(helper, target_is_directory=True)
        check(alias.resolve() == helper.resolve(), "different Icarus helper directory")
        flags.append("-Bivl")
    subprocess.run([*flags, "-g2005", "-s", "audit", "-o", "faults.out", "faults.v"],
                   cwd=scratch, check=True, timeout=180)
    raw = subprocess.check_output([str(Path(runtime).absolute()), "faults.out"],
                                  cwd=scratch, timeout=180)
    result = raw.decode("ascii").splitlines()
    check(len(result) == len(vectors) and all(len(line) == 34 and set(line) <= {"0", "1"}
                                             for line in result), "incomplete gate simulation")
    for vector, line in zip(vectors, result, strict=True):
        observed = tuple(map(int, line))
        check(observed == vectors[vector], "Icarus disagrees", vector)
    return digest(source.encode("ascii")), digest(("\n".join(result)+"\n").encode("ascii"))


def run(scratch):
    from probefork.profiles import seven_pair

    layouts = plans()
    masks, slots = Counter(), Counter()
    cases = read()
    chip = None
    vectors = {}
    fault_sites = None
    for i, rec in enumerate(cases):
        plan = layouts[i]
        expected = predict(rec, plan)
        seed, _, _, tests, _ = plan
        slots[tests.index(6)] += 1
        optics = seven_pair(seed, domain="optics")
        optical(*collect(optics, tests.index(6)), expected, masks)
        circuit = seven_pair(seed, domain="circuit")
        data, probes = collect(circuit, tests.index(6))
        if chip is None:
            chip = data["apparatus"]
        check(data["apparatus"] == chip, "different gate graph")
        points = tuple(f["site"] for f in data["hypotheses"])
        check(all(f["stuck"] == 0 for f in data["hypotheses"]), "invalid fault")
        if fault_sites is None:
            fault_sites = tuple(sorted(points))
        check(tuple(sorted(points)) == fault_sites, "different faults")
        for (probe, flip), answers in zip(probes, zip(*expected, strict=True), strict=True):
            check(probe["wire"] == chip["out"], "unexpected tap")
            bits = tuple(b ^ flip for _, b in sorted(zip(points, answers, strict=True)))
            check(vectors.setdefault(probe["vector"], bits) == bits, "vector conflict")
    code, result = icarus(scratch, chip, fault_sites, vectors)
    return dict(pairs=len(cases), highest_seed=max(plan[0] for plan in layouts.values()),
                public_slot_histogram=[slots[i] for i in range(7)],
                role_swaps=sum(plan[1] for plan in layouts.values()),
                response_positions_per_domain=len(cases)*34*9,
                aperture_sizes={str(k): v for k, v in sorted(masks.items())},
                distinct_pin_vectors=len(vectors), simulated_fault_cases=34*len(vectors),
                verilog_source=code, verilog_results=result)
