"""Check the stock Python interface outside the research stack.

Use "python -BS -m tools.check_portable" in a checkout. For a wheel in
an isolated environment use "python -IB tools/check_portable.py".
"""

from collections import Counter
from fractions import Fraction
import json
import sys

from probefork import (
    CalibrationEpisode,
    Episode,
    Handoff,
    Implicit,
    ImplicitEpisode,
    Mixture,
    MixtureSelector,
    Oracle,
    Panel,
    Report,
    Selector,
    Table,
    Witness,
    calibration_value,
    check_coverage,
    check_optimum,
    coverage_proof,
    generate,
    indices,
    optimal_calibration_policy,
    prove,
    training_credit,
)
from probefork.realize import seed


def check(ok, why):
    if not ok:
        raise ValueError(why)


def exercise(panel, h):
    table = panel.compile()
    restored = Panel.from_dict(json.loads(json.dumps(panel.as_dict())))
    check(restored.compile() == table, "panel round trip")
    records = Counter()
    agent = Selector(table)
    reader = Witness()
    planner = Oracle(table)
    check(check_optimum(table, h, planner.proof(h)), "bad certificate")
    for i in range(table.n):
        ep = Episode(panel, i, h)
        while True:
            obs = ep.observe()
            move = agent.choose(obs.live, obs.remaining)
            if move is None:
                break
            ep.measure(move)
        ans = reader(obs)
        check(ans.verdict == prove(table, obs.history).verdict, "reader discrepancy")
        result = ep.submit(ans)
        check(result.valid, "invalid report")
        credits = training_credit(table, obs.history, ans, budget=h)
        check(credits.reward == result.reward, "different public scores")
        records[ans.verdict] += 1
        records["purchases"] += result.spent
    check(records["identified"] + records["ambiguous"] <= planner.value(h).solved, "above optimum")
    rejected = Episode(panel, 0, h).submit(Report("identified", (0,)))
    check(rejected.reward == -1 and rejected.unjustified, "lucky prediction accepted")
    return dict(records)


def check_compressed():
    large = Implicit(18, "base")
    history = tuple((j, large.read(65, j)) for j in range(large.m))
    report = large.prove(history)
    check(report.witnesses == (65, 2097217) and report.verdict == "ambiguous", "named ambiguity")
    check(large.verify(history, report, budget=21), "compressed report")
    check(calibration_value(3, 5, 2).error == Fraction(361, 972), "calibration value")
    device = Implicit(3, "right")
    names = tuple(device.unrank(i) for i in (2, 6, 22))
    trial = CalibrationEpisode(device, names, 5, grating=True)
    while (result := trial.step(optimal_calibration_policy(trial.observe()))) is None:
        pass
    report, score = result
    check(
        score.valid and device.verify(trial.observe().histories[-1], report, budget=4),
        "preliminary measurements leaked into target",
    )
    mixture = Mixture(34, "left")
    check(mixture.n == 85_724_536_788, "threshold population")
    trial = ImplicitEpisode(mixture, mixture.sample(17), grating=True)
    actor = MixtureSelector(mixture)
    frame = trial.observe()
    while type(action := actor(frame)) is int:
        frame = trial.measure(action)
    check(mixture.verify(frame.history, action, budget=35), "threshold deployment")
    check(trial.submit(action).valid, "threshold report")
    tiny = Table(7, (1, 60))
    check(Handoff(tiny, 1).choose(tiny.full, 1) == 1, "last measurement on repeated classes")


def main():
    check_compressed()
    out = {}
    for domain in ("circuit", "optics", "airfoil", "iras"):
        family = generate(17, domain=domain, n=16, m=6)
        family.check()
        out[domain] = [exercise(panel, 3) for panel in (family.left, family.right)]
    a, b = seed("same-rows")
    explanation = coverage_proof(a, 3)
    check(
        check_coverage(a, 3, explanation) and not check_coverage(b, 3, explanation),
        "wrong proof binding",
    )
    check([Oracle(t).value(3).solved for t in (a, b)] == [4, 3], "case example")
    t = Table(3, (1,))
    remaining = t.survivors(((0, 0),))
    check(indices(remaining) == (1, 2), "index conversion")
    check(prove(t, ((0, 0),)).verdict == "ambiguous", "irreducible tie")
    print(json.dumps(dict(python=sys.version.split()[0], trials=128, reports=out), indent=2))


if __name__ == "__main__":
    main()
