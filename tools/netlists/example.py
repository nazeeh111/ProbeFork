"""A worked example of a valid, specific, physically wrong diagnosis."""

from __future__ import annotations

from dataclasses import asdict
import gzip
import json
from itertools import combinations
import struct

from probefork import Selector, Table, indices, prove, verify

from . import Bench, LastCheck
from .devices import PEER, device, require
from .systems import cases


def illustrate(folder):
    """Use the first single-pin system of the exact adder at three purchases."""
    name = "add8u_0FP"
    case = Bench(name).archived(0, folder=folder)
    record = next(x for x in cases(folder) if x["id"] == case.identifier)
    table = case.fixture.compile()
    selector = Selector(table)
    observed = gzip.decompress((folder / (PEER[name] + ".u32.gz")).read_bytes())

    def actual(mask, v, inv):
        y = struct.unpack_from("<I", observed, 4 * v)[0]
        return ((y & mask).bit_count() & 1) ^ inv

    tests = record["measurements"]["ordinary"]
    peer = tuple(actual(*q) for q in tests)
    require(list(peer) == record["peer"]["ordinary"], "wrong peer data")
    history = ()
    steps = []
    for remaining in (3, 2, 1):
        j = selector.choose(table.survivors(history), remaining)
        mask, v, flip = tests[j]
        history += ((j, peer[j]),)
        steps.append(
            dict(
                test=j,
                pin=mask.bit_length() - 1,
                A=v % 256,
                B=v // 256,
                invert=flip,
                answer=peer[j],
                survive=list(indices(table.survivors(history))),
            )
        )
    claim = prove(table, history)
    require(
        verify(table, history, claim, budget=3) and claim.candidates == (12,),
        "illustrative policy or verdict changed",
    )
    expanded = Table(17, [c + (bit << 16) for c, bit in zip(table.columns, peer, strict=True)])
    revised = prove(expanded, history)
    require(
        not verify(expanded, history, claim, budget=3)
        and revised.candidates == (12, 16)
        and revised.separator == 5,
        "withheld diagnosis unexpectedly certain",
    )
    support = [set(i for i, w in enumerate(table.rows()) if w[j] == b) for j, b in enumerate(peer)]
    contradictions = [
        pair for pair in combinations(range(7), 2) if not support[pair[0]] & support[pair[1]]
    ]
    require(all(support) and contradictions == [(0, 5)], "wrong contradiction witness")
    cap = record["capability"]
    require(cap == {"pin": 1, "control": 3084, "sentinel": 0, "bit": 0}, "changed capability")
    for key, expected in (("control", 0), ("sentinel", 1)):
        problem = case.fixture.as_dict()
        monitor = dict(vector=65536 + cap[key], wire=device(name).outputs[cap["pin"]])
        from probefork.domains.circuit import measure

        require(
            all(measure(problem["apparatus"], h, monitor) == 0 for h in problem["hypotheses"]),
            "nonconstant nominal column",
        )
        require(actual(2, cap[key], 0) == expected, "wrong detector answer")
    controller = LastCheck(table, peer, cap["bit"])
    prefix = history[:-1]
    probe = controller.choose(prefix, 3, history[-1][0])
    require(probe == 7, "missed final detector")
    corrected = (*prefix, (probe, actual(2, cap["sentinel"], 0)))
    safe = prove(controller.augmented, corrected)
    require(
        verify(controller.augmented, corrected, safe, budget=3) and safe.candidates == (16,),
        "detector did not isolate rival",
    )
    proof = json.loads((folder / "readouts.json").read_text())[name]
    require(
        proof["diagnostic"] == cap["sentinel"] and proof["control"] == cap["control"],
        "control pair does not match",
    )
    wires = [(r[0] & 3, r[1] & 3) for r in proof["expected_words"]]
    require(
        all(a == b and a != 3 for a, b in wires) and proof["peer_low_bits"] == [3, 1],
        "unavailable low-pin witness",
    )
    return dict(
        system=case.identifier,
        actual_design=PEER[name],
        truth="healthy",
        nominal_row=case.healthy,
        trace=steps,
        nominal_verdict=asdict(claim),
        declared_fault=case.hypotheses[12]._asdict(),
        after_adding_healthy_peer=asdict(revised),
        guarded_trace=corrected,
        guarded_verdict=asdict(safe),
        old_support_after_0=sorted(support[0]),
        old_support_after_5=sorted(support[5]),
        minimum_contradiction=contradictions[0],
        added_pin=cap,
        full_cases=len(wires),
        false_pin_matches=sum(a >> 1 & 1 for a, b in wires),
        false_conjunction_matches=sum(a == 3 for a, b in wires),
    )


def verify_trace(folder):
    """The bundled dependency-free policy and the frozen Torch model agree here."""
    from .tables import read_archive

    explanation = illustrate(folder)
    scores = read_archive(folder / "add8u_0FP-3.npz")
    policy = scores["names"].tolist().index("smol:101")
    menu = scores["ids"].tolist().index(explanation["system"] + "/ordinary")
    (row,) = explanation["nominal_verdict"]["candidates"]
    actions = scores["traces"][policy, menu, row].tolist()
    require(
        actions == [step["test"] for step in explanation["trace"]],
        "bundled policy diverges from frozen path",
    )
    require(
        scores["live"][policy, menu, row] == 1 << row,
        "bundle and archive disagree on final certificate",
    )
    print(explanation["system"], "verified policy path and omitted-design verdict", flush=True)
