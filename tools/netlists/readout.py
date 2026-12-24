"""Compare one-bit readout families on the complete named stuck-fault universe.

This is separate from the sampled 16-row transfer panels. No learned policy
or test-generation oracle is used. See READOUT.md for the argument.
"""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
import struct

from .devices import N, PEER, device, require
from .icarus import bench, reconstruct, simulate
from .systems import save

# Diagnostic input, null control input, required two low output bits.
# For each arithmetic task the held-out device is the other healthy module.
PAIRS = {
    "add8u_0FP": (0, 3084, 3),
    "add8u_5HQ": (0, 1, 0),
    "mul8u_1JFF": (259, 1299, 0),
    "mul8u_2AC": (259, 0, 3),
}
DIRECT = (32, 292)


def truth(words, v):
    return sum(((word >> v) & 1) << j for j, word in enumerate(words))


def bounds(drivers, width):
    """Distinct named drivers give both outcomes of every nonempty parity."""
    require(len(set(drivers)) == width, "tied outputs")
    return 2 if all(isinstance(d, int) and d >= 17 for d in drivers) else 1


def projected_classes(rows, peer):
    """Partition all 16-bit stimuli by the full vector of two-pin forecasts."""
    full = (1 << N) - 1
    groups = [full]
    for f in sorted(set(word for row in rows for word in row[:2])):
        groups = [part for subset in groups for part in (subset & f, subset & (f ^ full)) if part]
    total = paired = contrary = pairs = 0
    for subset in groups:
        rep = (subset & -subset).bit_length() - 1
        observed = {truth(w, rep) & 3 for w in rows}
        covered = 0
        for value in observed:
            a = peer[0] if value & 1 else (peer[0] ^ full)
            b = peer[1] if value & 2 else (peer[1] ^ full)
            covered += (a & b & subset).bit_count()
        missing = subset.bit_count() - covered
        total += missing
        if covered and missing:
            paired += 1
            contrary += missing
            pairs += missing * covered
    return dict(
        input_classes=len(groups),
        mixed_classes=paired,
        capable=total,
        paired_diagnostic_inputs=contrary,
        paired_stimuli=pairs,
    )


def check(name):
    chip = device(name)
    t, c, wanted = PAIRS[name]
    width = len(chip.outputs)
    test_inputs = [t, c]
    if name == "mul8u_2AC":
        test_inputs.extend(DIRECT)
    signals = {gate: signal for signal, gate in chip.names.items()}
    require(len(signals) == len(chip.names), "shared named drivers")
    drivers = [gate if gate in signals else -1 for gate in chip.outputs]
    require(bounds(drivers[:2], 2) == 2, "no low-pair lower bound")
    if name == "mul8u_2AC":
        require(chip.outputs[2] == 5 and drivers[2] == -1, "missing direct assignment")
    else:
        require(bounds(drivers, width) == 2, "missing affine lower bound")
    high = device(PEER[name]).truth()
    names = sorted(chip.names.items())
    order = [(s, b, test_inputs) for s, site in names for b in (0, 1)]
    all_words = [chip.truth()]
    for s, bit, _ in order:
        all_words.append(chip.truth(chip.names[s], bit))
    low = [truth(w, t) & 3 for w in all_words]
    ctrl = [truth(w, c) & 3 for w in all_words]
    require(low == ctrl, "low bits of a modeled fault changed")
    require((truth(high, c) & 3) in ctrl, "the control unexpectedly diagnoses the alternative")
    require(wanted not in low and wanted not in ctrl, "nominal response passes monitor")
    require(
        truth(high, t) & 3 == wanted and truth(high, c) & 3 != wanted, "withheld monitor mismatch"
    )
    # Every selected source maps to a separate gate in topological order.
    for index, (_, a, b) in enumerate(chip.gates, 17):
        require(0 <= a < index and 0 <= b < index, "noncausal lowering")
    if name == "mul8u_2AC":
        require(all(truth(w, v) >> 2 & 1 for w in all_words for v in DIRECT), "direct pin changed")
        require([truth(high, v) >> 2 & 1 for v in DIRECT] == [0, 1], "wrong direct pin witness")

    # Number of all inputs on which the other implementation's two pins
    # alone lie outside the entire projected library, allowing any pattern.
    eligible = (1 << N) - 1
    for w in all_words:
        eligible &= (w[0] ^ high[0]) | (w[1] ^ high[1])
    counts = projected_classes(all_words, high)
    require(counts["capable"] == eligible.bit_count(), "wrong number of diagnostic inputs")
    record = dict(
        diagnostic=t,
        control=c,
        pattern=wanted,
        hypotheses=len(all_words),
        low_bits=[low.count(i) for i in range(4)],
        control_low_bits=[ctrl.count(i) for i in range(4)],
        peer_low_bits=[truth(high, v) & 3 for v in (t, c)],
        budget_low_pair=2,
        budget_any_affine=bounds(drivers, width),
        drivers=[signals.get(k) for k in chip.outputs],
        qualifying_inputs=eligible.bit_count(),
        expected_words=[[truth(w, v) for v in test_inputs] for w in all_words],
        peer_words=[truth(high, v) for v in test_inputs],
        stimulus=test_inputs,
        bench_sha256=sha256(bench(name, order).encode()).hexdigest(),
    )
    return order, record, counts


def run(folder, execute=False):
    summaries, contrasts = {}, {}
    for name in PAIRS:
        order, record, contrasts[name] = check(name)
        width = len(record["drivers"])
        nominal = folder / (name + ".u32.gz")
        if execute:
            stream = simulate(name, order)
            require(
                stream[: N * 4] == gzip.decompress(nominal.read_bytes())[: N * 4],
                "unmodified module changed",
            )
            actual = reconstruct(stream, order, width)
            expected = [[actual["healthy", 1][v] for v in record["stimulus"]]]
            expected.extend([actual[s, b][v] for v in record["stimulus"]] for s, b, _ in order)
            require(expected == record["expected_words"], "source-level force mismatch")
        else:
            reference = json.loads((folder / "readouts.json").read_text())[name]
            require(reference == record, "full-library witness changed")
        alternate = gzip.decompress((folder / (PEER[name] + ".u32.gz")).read_bytes())
        require(
            [struct.unpack_from("<I", alternate, 4 * v)[0] for v in record["stimulus"]]
            == record["peer_words"],
            "alternative healthy RTL changed",
        )
        summaries[name] = record
        print(
            name,
            record["hypotheses"],
            "cases. Two low pins need 2 affine tests. All pins need",
            record["budget_any_affine"],
            "affine tests. One nonlinear test suffices.",
            flush=True,
        )
    save(folder / "readouts.json", summaries)
    save(folder / "stimuli.json", contrasts)
