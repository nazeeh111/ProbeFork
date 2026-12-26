"""Portable, dependency-free command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from random import SystemRandom

from .binding import BindingSelector
from .certificates import check_optimum
from .completions import EnumerationLimit
from .core import Episode, Panel, Report, prove
from .diagnostics import check_coverage, coverage, coverage_proof
from .fault import FaultEpisode, FaultPlanner
from .generate import Family, draw, generate
from .objectives import LeafOracle
from .oracle import Oracle, blind_regret, joint_histogram, upgrade
from .policies import Planner
from .protocol import _one_of_each, serve
from .reader import Witness
from .realize import SEEDS, construction, realize
from .retention import PreservingRollout, Retention, check_retention
from .robust import ErrorOracle, collision
from .selector import Selector
from .tolerance import laboratory


def _dump(data):
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


def _panel(path, arm):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "arms" in data:
        family = Family.from_dict(data)
        family.check()
        return getattr(family, arm)
    return Panel.from_dict(data)


def _solve(t, b):
    opt = Oracle(t)
    v = opt.value(b)
    fixed, subset = opt.fixed(b)
    q = [x.solved for x in opt.q(b)] if b else []
    return dict(
        candidates=t.n,
        measurements=t.m,
        budget=b,
        classes=len(t.blocks),
        certified=v.solved,
        total_cost=-v.neg_cost,
        root_counts=q,
        optimal_roots=[j for j, k in enumerate(q) if k == v.solved],
        fixed=fixed,
        fixed_subset=list(subset),
        best_guess_count=opt.best_guesses(b),
        unlimited=t.limits(),
    )


def play(panel, policy, budget, row, flip=None, reader="exact"):
    """Replay one world, using only public evidence for each action."""
    if reader not in ("witness", "exact"):
        raise ValueError("unknown report policy")
    interpreter = Witness() if reader == "witness" else None
    if policy == "robust":
        if interpreter:
            raise ValueError("the learned reader assumes noiseless measurements")
        ep = FaultEpisode(panel, row, budget, flip=flip)
        actor = FaultPlanner(ep.observe().table)
    else:
        if flip is not None:
            raise ValueError("--flip requires --policy robust")
        ep = Episode(panel, row, budget)
        if policy == "coded":
            from .batches import BatchMargins
            from .coding import Clarification

            table = ep.observe().table
            summary, _ = BatchMargins.collect(table, budget, resolution=0)
            code = Clarification(summary).solve()
            actor = code.read(code.send(table))
        elif policy == "batch":
            from .batches import BatchDecoder, BatchMargins

            summary, bits = BatchMargins.collect(ep.observe().table, budget, resolution=budget//2)
            actor = BatchDecoder(summary).policy(bits)
        elif policy == "binding":
            if budget != 3:
                raise ValueError("binding requires three purchases")
            actor = BindingSelector(ep.observe().table)
        else:
            actor = Planner(ep.observe().table, policy, budget)
    while True:
        obs = ep.observe()
        if policy == "robust":
            action = actor(obs)
        else:
            action = (actor.choose(obs.history) if policy in ("batch", "coded") else
                      actor.choose(obs.live, obs.remaining))
            if action is None:
                action = interpreter(obs) if interpreter else prove(obs.table, obs.history)
        if type(action) is Report:
            score = ep.submit(action)
            return {"history": obs.history, "report": asdict(action), "result": asdict(score)}
        ep.measure(action)


def _unknown(args):
    from .unknown import (TARGETS, UnknownEpisode, UnknownOracle, label_groups,
                          label_panels, label_tables)

    if args.input:
        family = Family.from_dict(json.loads(args.input.read_text(encoding="utf8"),
                                             object_pairs_hook=_one_of_each))
        family.check()
        panels = (family.left, family.right)
        tables = tuple(p.compile() for p in panels)
        if args.bits not in (0, 1):
            raise ValueError("one bit specifies either setting of a matched pair")
        groups = ((0,), (1,)) if args.bits else ((0, 1),)
    else:
        tables = label_tables(args.budget)
        groups = label_groups(args.bits)
        panels = label_panels(args.budget, device=args.device)
    if args.setting not in range(len(tables)):
        raise ValueError("setting outside menu")
    totals = {}
    solvers = {}
    for criterion in TARGETS:
        success = spent = 0
        for group in groups:
            oracle = UnknownOracle(tuple(tables[s] for s in group), target=criterion)
            v = oracle.value(args.budget)
            success += v.solved
            spent -= v.neg_cost
            if args.setting in group:
                solvers[criterion] = oracle
        totals[criterion] = dict(solved=success, cost=spent)
    possible = next(g for g in groups if args.setting in g)
    trial = UnknownEpisode(panels, args.setting, args.row, args.budget, allowed=possible,
                           target=args.target)
    obs = trial.observe()
    policy_info = {}
    if args.plan in ("learned", "verified"):
        from .acquisition import Utility

        model = Utility.shipped()
        failure = model.sign.counterexample(len(possible))
        if args.plan == "verified" and failure is not None:
            raise ValueError(
                f"unverified rule for {len(possible)} settings, failing (worlds, repeats) "
                f"cell {failure}. Use --plan specimen for the exact public rule."
            )
        policy_info["utility"] = dict(seed=26001, settings_limit=model.sign.limit(),
                                      sign_valid=failure is None,
                                      thresholded=args.plan == "verified")
        # Choose for a public reader, then grade the resulting report under
        # the requested objective, exactly as with the specimen baseline.
        public = replace(obs, target="specimen")
        planner = (model.planner(public) if args.plan == "learned"
                   else model.sign.planner(public))
    else:
        planner = solvers[args.plan]
    while (j := planner.choose(obs.remaining, obs.live)) is not None:
        obs = trial.measure(j)
    claim = obs.prove()
    return dict(worlds=len(tables)*tables[0].n, totals=totals, settings=possible,
                policy=args.plan, target=args.target, history=obs.history,
                compatible_worlds=obs.worlds(), possible_names=obs.specimens(),
                ever_identifiable=obs.identifiables(), report=asdict(claim),
                result=asdict(trial.submit(claim)), **policy_info)


def _cli():
    p = argparse.ArgumentParser(
        prog="probefork", description="Choose probes and certify the surviving mechanisms."
    )
    s = p.add_subparsers(dest="op", required=True)
    missing = s.add_parser("unknown", help="measure with the instrument setting hidden")
    missing.add_argument("input", type=Path, nargs="?", help="optional matched pair JSON")
    missing.add_argument("--budget", type=int, default=3,
                         help="nonnegative with an input pair, 3 to 7 for the built-in example")
    missing.add_argument("--bits", type=int, help="public calibration bits (default 0 for a pair,"
                                                  " 1 for the six-setting example)")
    missing.add_argument("--setting", type=int, default=0, help="private setting for replay")
    missing.add_argument("--row", type=int, default=0, help="private specimen for replay")
    missing.add_argument("--target", choices=("specimen", "joint", "assisted"), default="specimen")
    missing.add_argument("--plan", choices=("specimen", "joint", "assisted", "learned", "verified"),
                         help="policy to replay (default optimizes the specified target). "
                              "learned uses the circuit-trained public score. verified uses "
                              "its certified sign with at most two possible settings.")
    missing.add_argument("--device", choices=("circuit", "grating"), default="circuit",
                         help="physical device on the built-in six-setting example")
    again = s.add_parser("retest", help="diagnose the arrangement by resetting one sensor")
    again.add_argument("--design", choices=("depth", "flags"), default="depth")
    again.add_argument("--order", type=int, default=4, help="bits per address")
    again.add_argument("--budget", type=int, default=8)
    again.add_argument("--frozen", action="store_true", help="disable independent sensor resets")
    again.add_argument("--arrangement", choices=("A", "B"), default="B", help="private replay truth")
    again.add_argument("--row", type=int, default=0, help="private specimen held throughout")
    again.add_argument("--seed", type=int, default=4, help="referee's setting stream")
    again.add_argument("--device", choices=("circuit", "grating"), help="use a physical simulator")
    depth = s.add_parser("depth", help="vary how far instrument name counts agree")
    depth.add_argument("--order", type=int, default=2,
                       help="number of readings through which all counts agree")
    depth.add_argument("--device", choices=("circuit", "grating"), default="circuit")
    depth.add_argument("--arrangement", choices=("A", "B"),
                       help="export two-setting measurements for unknown")
    pair = s.add_parser("placement", help="generate two setups with identical reading laws")
    pair.add_argument("--domain", choices=("circuit", "optics"), default="optics")
    pair.add_argument("--mode", choices=("train", "mechanism", "structure"), default="train")
    pair.add_argument("--seed", type=int, help="start of the deterministic instrument stream")
    pair.add_argument("--arrangement", choices=("A", "B"), help="export one pair for unknown")
    s.add_parser("guide", help="read the offline quickstart included with the package")
    clarify = s.add_parser("clarify", help="choose a policy from aggregate batch counts")
    clarify.add_argument("--budget", type=int, choices=range(3, 7), default=3)
    clarify.add_argument("--resolution", type=int, default=0, help="readings grouping fixed wins")
    clarify.add_argument("--device", choices=("grating", "circuit"), default="circuit")
    clarify.add_argument("--compact", action="store_true", help="use just two spare tests")
    clarify.add_argument("--panel", type=int, help="emit setting 0,1,4,5 (compact 0,1,2)")
    calibrate = s.add_parser(
        "calibrate", help="price calibration readings on an unknown instrument"
    )
    calibrate.add_argument("--order", type=int, default=3)
    calibrate.add_argument("--budget", type=int, default=5, help="per preliminary specimen")
    calibrate.add_argument("--trials", type=int, default=2, help="number of preliminary specimens")
    calibrate.add_argument("--prior", type=int, nargs=2, default=(1, 1), metavar=("LEFT", "RIGHT"))
    signal = s.add_parser(
        "signal", help="compare an unreliable final bit with one that may be missing"
    )
    signal.add_argument("--order", type=int, default=5)
    signal.add_argument("--strength", type=Fraction, default=Fraction(1, 4))
    signal.add_argument("--core", action="store_true", help="remove the extra names")
    signal.add_argument("--arm", choices=("left", "right"), default="left")
    signal.add_argument("--seed", type=int, default=17, help="seed for the hidden name")
    signal.add_argument("--coin", type=int, default=213, help="independent seed for the message")
    signal.add_argument("--grating", action="store_true")
    feedback = s.add_parser(
        "feedback", help="compare raw readings, informative masks, counts and known settings"
    )
    feedback.add_argument("--order", type=int, default=6)
    shape = feedback.add_mutually_exclusive_group()
    shape.add_argument("--family", choices=("routing", "balance"), default="routing")
    shape.add_argument("--target", nargs=2, type=Fraction, metavar=("MASK", "COUNTS"),
                       help="nearest mixed design to two requested gains, e.g. 1/5 1/20")
    feedback.add_argument("--core", action="store_true", help="use a pure polarity reversal")
    feedback.add_argument("--arm", choices=("left", "right"), default="left", help="referee's arm")
    choice = feedback.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, default=17)
    choice.add_argument("--name", type=int, help="referee's mask, its complete word on A")
    feedback.add_argument("--grating", action="store_true", help="sum optical fields")
    symbolic = s.add_parser(
        "implicit", help="execute a high-order diagnosis without expanding the library"
    )
    symbolic.add_argument("--order", type=int, default=18)
    symbolic.add_argument("--arm", choices=("left", "right", "base"), default="left")
    choice = symbolic.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, default=17, help="draw a uniform mechanism")
    choice.add_argument("--name", type=int, help="replay a mechanism by its complete A word")
    symbolic.add_argument(
        "--grating", action="store_true", help="compute each reading by summing waves"
    )
    symbolic.add_argument(
        "--specimen", type=Path, help="write the selected optical geometry for replay"
    )
    mixture = s.add_parser(
        "mixture", help="diagnose a mechanism in an implicit threshold population"
    )
    mixture.add_argument("--order", type=int, default=8, help="matched order k, at least 3")
    mixture.add_argument("--threshold", type=int, help="weight cut, defaults to (k-2)//2")
    mixture.add_argument("--compact", action="store_true", help="use the smaller boundary")
    mixture.add_argument("--budget", type=int, help="measurement limit, defaults to k+1")
    mixture.add_argument("--arm", choices=("left", "right", "base"), default="left")
    mixture.add_argument(
        "--policy", choices=("prefix", "optimal", "entropy", "learned"), default="prefix",
        help="prefix maximizes count, optimal also minimizes total cost, learned uses budget k+1",
    )
    choice = mixture.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, default=17, help="draw a uniform mechanism")
    choice.add_argument("--name", type=int, help="replay a complete left-instrument word")
    mixture.add_argument("--grating", action="store_true", help="compute each reading optically")
    mixture.add_argument("--specimen", type=Path, help="write one optical geometry for replay")
    profiles = s.add_parser(
        "profiles", help="sample a five-test pair with every fixed profile matched"
    )
    profiles.add_argument("--seed", type=int, default=17)
    profiles.add_argument("--n", type=int, choices=(12, 14, 16, 18, 20), default=16)
    profiles.add_argument("--domain", choices=("circuit", "optics"), default="circuit")
    named = s.add_parser("named", help="sample a six-test pair with identical fixed diagnoses")
    named.add_argument("--seed", type=int, default=17)
    named.add_argument("--n", type=int, choices=(26, 28, 30, 32, 34), default=30)
    named.add_argument("--domain", choices=("circuit", "optics"), default="circuit")
    seven = s.add_parser("seven", help="sample one of 192 matched seven-test challenges")
    seven.add_argument("--seed", type=int, default=17)
    seven.add_argument("--subset", choices=("all", "equal", "different"), default="all")
    seven.add_argument("--domain", choices=("circuit", "optics"), default="circuit")
    quartet = s.add_parser("quartet", help="choose two of four matched settings")
    quartet.add_argument("left", type=int, choices=range(4))
    quartet.add_argument("right", type=int, choices=range(4))
    quartet.add_argument("--device", choices=("grating", "circuit"), default="grating")
    quartet.add_argument("--order", type=int, choices=range(2, 7), default=2)
    witness = s.add_parser(
        "construct", help="realize a mathematical pair with an executable apparatus"
    )
    witness.add_argument(
        "name",
        choices=(*SEEDS, "tolerance", "tolerance-max", "tolerance-zero"),
        nargs="?",
        default="information",
    )
    witness.add_argument("--device", choices=("aperture", "grating", "circuit"), default="aperture")
    witness.add_argument(
        "--cell-size", type=int, default=2, help="target leaf size for information or frontier"
    )
    witness.add_argument(
        "--order", type=int, help="degree of matching, starting at the seed's order"
    )
    g = s.add_parser("generate", help="write a matched family or a single public panel to stdout")
    g.add_argument("--domain", choices=("circuit", "optics", "airfoil", "iras"), default="circuit")
    g.add_argument("--mode", choices=("train", "mechanism", "structure"), default="train")
    g.add_argument("--seed", type=int, default=17)
    g.add_argument("--n", type=int, default=16, help="candidate mechanisms")
    g.add_argument("--m", type=int, default=6, help="base probes")
    g.add_argument("--ordinary", action="store_true", help="single unconditioned panel")
    g.add_argument("--disjoint-at", type=int, help="require disjoint optimal first actions")
    for name, help_text in [
        ("solve", "compute fixed and adaptive optima"),
        ("bits", "find a shortest local code for aggregate reports on small panels"),
        ("pooled", "bound success for independent devices under one shared budget"),
        ("explain", "price the cost of solving or missing each candidate"),
        (
            "retain",
            "plan with a set of priority cases, or protect the trained selector's successes",
        ),
        ("check-retention", "check both orders of optimization against a public set of cases"),
        ("check-explanation", "verify row-specific failure and opportunity claims"),
        ("check", "verify an optimality proof against its public panel"),
        ("objectives", "compare exact posterior costs and list guesses"),
        ("robust", "certification with one possibly wrong reading"),
        ("play", "run a reference policy"),
        ("interact", "serve one episode to a policy over JSON Lines"),
        ("compare", "measure the effect of adding one probe"),
    ]:
        parser = s.add_parser(name, help=help_text)
        parser.add_argument("input", type=Path, help="panel or matched family JSON")
        parser.add_argument("--budget", type=int, default=3)
        if name != "compare":
            menus = parser.add_mutually_exclusive_group() if name == "interact" else parser
            menus.add_argument(
                "--arm", choices=("base", "left", "right", "control"), default="left"
            )
            if name == "interact":
                menus.add_argument(
                    "--unknown", choices=("specimen", "joint", "assisted"),
                    help="hide the installed upgrade and grade this target (family input only)",
                )
        if name in ("explain", "check-explanation"):
            parser.add_argument(
                "--reading",
                action="append",
                metavar="INDEX=BIT",
                default=[],
                help="supply observed evidence in order, e.g. --reading 2=0",
            )
        if name in ("retain", "check-retention"):
            parser.add_argument(
                "--case",
                action="append",
                type=int,
                help="protect this row, repeat as needed. Default uses the learned selector",
            )
        if name in ("solve", "explain", "retain"):
            parser.add_argument("--proof", type=Path, help="create a checkable Bellman DAG")
        if name == "bits":
            parser.add_argument("--resolution", type=int, default=0)
            parser.add_argument("--limit", type=int, default=250000)
            parser.add_argument("--task", default="joint",
                                choices=("count", "value", "openings", "policy", "joint"))
            parser.add_argument("--supports", action="store_true", help="list response word sets")
        if name == "objectives":
            parser.add_argument("--guesses", type=int, default=1, help="maximum list length")
        if name == "pooled":
            parser.add_argument("--copies", type=int, default=2)
            parser.add_argument("--discount", type=Fraction, default=Fraction(19, 20))
            parser.add_argument(
                "--exact",
                action="store_true",
                help="compare serial and unrestricted optima (small jobs)",
            )
            parser.add_argument(
                "--serial-only", action="store_true", help="compute just the exact serial optimum"
            )
        if name in ("check", "check-explanation", "check-retention"):
            parser.add_argument("proof", type=Path)
        if name == "interact":
            parser.add_argument(
                "--one-error",
                action="store_true",
                help="allow one wrong bit, with a 90%% clean prior",
            )
        if name == "play":
            parser.add_argument("--reader", choices=("exact", "witness"), default="exact")
            parser.add_argument("--policy", choices=(*Planner.methods, "binding", "batch", "coded", "robust"),
                                default="rollout")
            parser.add_argument("--flip", type=int, help="single faulty test index for robust play")
            parser.add_argument("--row", type=int, default=0, help="hidden row for replay")
    a = p.parse_args()
    if a.op == "guide":
        from importlib.resources import files

        print(files("probefork").joinpath("USAGE.md").read_text(encoding="utf8"), end="")
        return
    if a.op == "unknown":
        if a.budget < 0:
            p.error("negative budget")
        if not a.input and not 3 <= a.budget <= 7:
            p.error("the built-in example requires a budget of 3 to 7")
        if a.bits is None:
            a.bits = 0 if a.input else 1
        if a.plan is None:
            a.plan = a.target
        _dump(_unknown(a))
        return
    if a.op == "retest":
        from random import Random
        from .retest import RetestEpisode

        rng = Random(a.seed)
        bits = tuple(rng.randrange(2) for _ in range(a.budget))
        episode = RetestEpisode(a.order, a.budget, a.arrangement, a.row, bits,
                                redraw=not a.frozen, device=a.device, design=a.design)
        obs = episode.observe()
        best, batches = obs.optima()

        def scores(value):
            return dict(identified=str(value.identified), guessing=str(value.guessing),
                        variation=str(value.variation))

        while (j := obs.choose()) is not None:
            obs = episode.measure(j)
        report = obs.prove()
        _dump(dict(order=a.order, budget=a.budget, design=obs.design, redraw=obs.redraw, sensor=obs.e,
                   adaptive=scores(best), fixed=[dict(tests=t, **scores(v)) for v, t in batches],
                   history=obs.history, report=asdict(report), result=asdict(episode.submit(report))))
        return
    if a.op == "depth":
        from .depth import DepthChallenge

        challenge = DepthChallenge(a.order)
        if a.arrangement:
            family = challenge.families(a.device)[int(a.arrangement == "B")]
            _dump(family.as_dict())
        else:
            _dump(challenge.prices())
        return
    if a.op == "placement":
        from .placement import generate_placement, regret

        seed = a.seed
        if seed is None:
            seed = 126000002 if a.domain == "optics" else 125000069
        p = generate_placement(seed, domain=a.domain, mode=a.mode)
        f = p.initial
        if a.arrangement:
            right = f.right if a.arrangement == "A" else p.alternate
            _dump(Family(f.base, f.left, right, f.control, f.slot).as_dict())
        else:
            forced = p.check()
            best = sum(map(max, forced))
            _dump(dict(start_seed=seed, domain=a.domain, mode=a.mode, worlds=64, budget=3,
                       changed=f.slot, forced=dict(zip("AB", forced, strict=True)),
                       shared=best-regret(*forced), separate=best))
        return
    if a.op == "clarify":
        from .batches import BatchDecoder, BatchMargins
        from .clarify import COMPACT_SETTINGS, SETTINGS, clarification_panels

        if not 0 <= a.resolution < a.budget:
            p.error("--resolution must be zero through budget minus one")
        settings = COMPACT_SETTINGS if a.compact else SETTINGS
        if a.panel is not None and a.panel not in settings:
            p.error(f"the available settings are {settings}")
        panels = clarification_panels(a.budget, device=a.device, compact=a.compact)
        if a.panel is not None:
            _dump(panels[settings.index(a.panel)].as_dict())
            return
        entries, reports = [], []
        for setting, panel in zip(settings, panels, strict=True):
            table = panel.compile()
            margins, bits = BatchMargins.collect(table, a.budget, resolution=a.resolution)
            reports.append(margins)
            decoder = BatchDecoder(margins)
            policy = decoder.policy(bits)
            forced = tuple(policy.q().values())
            if forced != Oracle(table).q(a.budget):
                raise RuntimeError("decoder failed to reproduce every forced action")
            result = policy.value()
            entries.append(dict(setting=setting, extra_bits=len(bits),
                                max_bits_per_batch=max(decoder.bit_widths, default=0),
                                certified=result.solved, total_cost=-result.neg_cost,
                                forced=[v.solved for v in forced], action=policy.choose()))
        _dump(dict(names=panels[0].compile().n, budget=a.budget, device=a.device,
                   resolution=a.resolution, changed_test=a.budget-1,
                   identical_summaries=all(r == reports[0] for r in reports), settings=entries))
        return
    if a.op == "calibrate":
        from .calibration import calibration_value
        from .implicit import start_counts

        result = dict(
            limits=start_counts(a.order), calibration_budget=a.budget, trials=a.trials, prior=a.prior
        )
        for mode in ("adaptive", "batch", "precommitted", "forecast"):
            value = calibration_value(
                a.order, a.budget, a.trials, mode=mode, prior=tuple(a.prior)
            )
            result[mode] = {k: str(v) for k, v in asdict(value).items()}
        _dump(result)
        return
    if a.op == "signal":
        from .feedback import ForecastInstrument
        from .signal import Signal, SignalEpisode, signal_action, signal_curve, signal_value

        marker = ForecastInstrument(a.order, a.arm, not a.core)
        name = marker.sample(a.seed)
        strength = Signal(a.strength).strength
        curve = [dict(start=str(s.start), stop=str(s.stop), raw=s.raw, gain=s.gain)
                 for s in signal_curve(a.order, guarded=marker.guarded)]
        result = dict(
            order=a.order, tests=marker.m, candidates=marker.n, guarded=marker.guarded,
            budget=a.order + 1, denominator=2 * marker.n, common_prefix=max(0, a.order - 6),
            replay_arm=a.arm, replay_name=name, strength=str(strength), curve=curve,
            mode="grating" if a.grating else "symbolic",
        )
        for channel in ("flip", "erase"):
            bit = Signal(strength, channel)
            trial = SignalEpisode(marker, name, signal=bit, seed=a.coin, grating=a.grating)
            v = signal_value(a.order, bit, guarded=marker.guarded)
            while True:
                obs = trial.observe()
                answer = trial.step(signal_action(obs))
                if answer is not None:
                    break
            report, score = answer
            if not score.valid:
                raise ValueError("invalid terminal certificate")
            result[channel] = dict(
                expected_successes=str(v.solved), expected_policy_purchases=str(v.purchases),
                history=trial.observe().history, question=obs.question, answer=obs.answer,
                report=asdict(report), result=asdict(score),
            )
        _dump(result)
        return
    if a.op == "feedback":
        from .feedback import VIEWS, FeedbackEpisode, ForecastInstrument, feedback_action, feedback_value

        design = None
        if a.target:
            from .disclosure import DisclosureDesign

            design = DisclosureDesign.nearest(a.order, *a.target, guarded=not a.core)
        marker = ForecastInstrument(a.order, a.arm, not a.core, design or a.family)
        name = marker.sample(a.seed) if a.name is None else a.name
        result = dict(
            order=a.order, tests=marker.m, guarded=marker.guarded,
            family="mixture" if design else marker.family,
            replay_arm=a.arm, replay_name=name, candidates=marker.n, budget=a.order + 1,
            denominator=2 * marker.n, common_prefix=max(0, a.order - 6),
            mode="grating" if a.grating else "symbolic",
        )
        if design:
            result.update(design=asdict(design), common_prefix=len(design.prefix),
                          requested_gains=list(map(str, a.target)),
                          attained_gains=list(map(str, design.gains)))
        for view in VIEWS:
            trial = FeedbackEpisode(marker, name, view=view, grating=a.grating)
            total = feedback_value(a.order, view, guarded=marker.guarded, family=marker.family)
            while (answer := trial.step(feedback_action(trial.observe()))) is None:
                pass
            report, score = answer
            if not score.valid:
                raise ValueError("invalid terminal certificate")
            result[view] = dict(
                optimal_count=total.solved, policy_purchases=-total.neg_cost,
                history=trial.observe().history, report=asdict(report), result=asdict(score),
            )
        _dump(result)
        return
    if a.op == "mixture":
        from .implicit import ImplicitEpisode
        from .mixture import Mixture, MixturePlanner, MixtureSelector

        device = Mixture(a.order, a.arm, a.threshold, a.compact)
        name = device.sample(a.seed) if a.name is None else a.name
        budget = device.order + 1 if a.budget is None else a.budget
        trial = ImplicitEpisode(device, name, budget, grating=a.grating)
        planner = MixturePlanner(device) if a.policy in ("prefix", "optimal") else None
        learned = MixtureSelector(device) if a.policy == "learned" else None
        summary = dict(
            order=device.order, candidates=device.n, arm=device.arm, tests=device.m,
            threshold=device.threshold, compact=device.compact, policy=a.policy,
            budget=budget, mode="grating" if a.grating else "symbolic",
        )
        if a.policy == "prefix":
            summary["optimal_count"] = planner.maximum(budget)
        elif planner is not None:
            top = planner.value(budget)
            summary.update(
                optimal_count=top.solved,
                total_purchases=-top.neg_cost,
                root_counts={j: v.solved for j, v in planner.q(budget).items()},
            )
        if learned is not None:
            summary.update(prefix=len(learned.prefix), selector_seed=101)
        obs = trial.observe()
        while True:
            if learned is not None:
                action = learned(obs)
            elif a.policy == "prefix":
                action = planner.prefix_action(obs)
            elif planner is not None:
                action = planner.act(obs)
            else:
                sizes = device.branches(obs.history) if obs.remaining else {}
                gain = {j: min(c) for j, c in sizes.items() if min(c)}
                action = max(gain, key=gain.get) if gain else device.prove(obs.history)
            if type(action) is not int:
                break
            obs = trial.measure(action)
        result = trial.submit(action)
        if not result.valid:
            raise ValueError("the trajectory produced an invalid certificate")
        if a.specimen is not None:
            with a.specimen.open("x", encoding="utf8") as f:
                json.dump(device.specimen(name).as_dict(), f, sort_keys=True)
                f.write("\n")
        summary.update(
            replay_name=name, history=obs.history, report=asdict(action), result=asdict(result)
        )
        _dump(summary)
        return
    if a.op == "implicit":
        from .implicit import (
            Implicit,
            ImplicitEpisode,
            optimal_start_policy,
            start_counts,
        )

        device = Implicit(a.order, a.arm)
        name = device.sample(a.seed) if a.name is None else a.name
        budget = device.m if a.arm == "base" else device.order + 1
        trial = ImplicitEpisode(device, name, budget, grating=a.grating)
        obs = trial.observe()
        while True:
            if a.arm == "base":
                action = obs.available[0] if obs.available else device.prove(obs.history)
            else:
                action = optimal_start_policy(obs)
            if type(action) is not int:
                break
            obs = trial.measure(action)
        result = trial.submit(action)
        if not result.valid:
            raise ValueError("the reference trajectory produced an invalid certificate")
        if a.specimen is not None:
            with a.specimen.open("x", encoding="utf8") as f:
                json.dump(device.specimen(name).as_dict(), f, sort_keys=True)
                f.write("\n")
        _dump(
            dict(
                arm=a.arm,
                mode="grating" if a.grating else "symbolic",
                budget=budget,
                upgrade_bounds=start_counts(a.order),
                history=obs.history,
                report=asdict(action),
                result=asdict(result),
                replay_name=name,
            )
        )
        return
    if a.op == "seven":
        from .profiles import seven_pair

        _dump(seven_pair(a.seed, subset=a.subset, domain=a.domain).as_dict())
        return
    if a.op in ("profiles", "named"):
        from .profiles import named_pair, profile_pair

        sampler = profile_pair if a.op == "profiles" else named_pair
        _dump(sampler(a.seed, n=a.n, domain=a.domain).as_dict())
        return
    if a.op == "quartet":
        from .quartet import family as quartet_family

        _dump(quartet_family(a.left, a.right, order=a.order, device=a.device).as_dict())
        return
    if a.op == "construct":
        if a.name.startswith("tolerance"):
            if a.cell_size != 2:
                p.error("--cell-size applies to information and frontier")
            joint = laboratory(
                3 if a.order is None else a.order,
                finite=a.name != "tolerance",
                blocked=a.name == "tolerance-zero",
            )
        else:
            joint = construction(a.name, a.order, cell_size=a.cell_size)
        _dump(realize(joint, a.device).as_dict())
        return
    if a.op == "generate":
        kwargs = dict(domain=a.domain, n=a.n, m=a.m, mode=a.mode)
        if a.ordinary:
            if a.disjoint_at is not None:
                p.error("--ordinary and --disjoint-at cannot be combined")
            _dump(draw(a.seed, extra=True, **kwargs).as_dict())
        else:
            _dump(generate(a.seed, disjoint_at=a.disjoint_at, **kwargs).as_dict())
        return
    if a.budget < 0:
        p.error("negative budget")
    if a.op == "compare":
        if not a.budget:
            p.error("comparing first actions requires a positive budget")
        f = Family.from_dict(json.loads(a.input.read_text()))
        f.check()
        left, right = f.left.compile(), f.right.compile()
        _dump(
            {
                "slot": f.slot,
                "pairwise_equal": joint_histogram(left) == joint_histogram(right),
                "shared_action_loss": str(blind_regret(left, right, a.budget)),
                "arms": {
                    k: upgrade(getattr(f, k).compile(), f.slot, a.budget)
                    for k in ("left", "right", "control")
                },
            }
        )
        return
    if a.op == "interact" and a.unknown is not None:
        from .unknown import UnknownEpisode

        if a.one_error:
            p.error("--one-error requires a known instrument")
        obj = json.loads(a.input.read_text(encoding="utf-8"), object_pairs_hook=_one_of_each)
        if type(obj) is not dict or "arms" not in obj:
            p.error("--unknown requires a family with two aligned upgrades")
        family = Family.from_dict(obj)
        family.check()
        rng = SystemRandom()
        run = UnknownEpisode((family.left, family.right), rng.randrange(2),
                             rng.randrange(family.left.compile().n), a.budget, target=a.unknown)
        serve(run, sys.stdin, sys.stdout)
        return
    panel = _panel(a.input, a.arm)
    t = panel.compile()
    if a.op == "bits":
        from .batches import BatchMargins
        from .coding import Clarification

        margins, direct = BatchMargins.collect(t, a.budget, resolution=a.resolution)
        problem = Clarification(margins, limit=a.limit)
        code = problem.solve(a.task, limit=a.limit)
        message = code.send(t)
        result = dict(
            task=a.task, budget=a.budget, resolution=a.resolution,
            compatible_supports=len(problem.family.supports),
            possible_counts=sorted({v.solved for v in problem.values}),
            possible_opening_vectors=len(set(problem.openings)),
            direct_bits=len(direct), minimum_bits=len(code.questions),
            questions=[asdict(q) for q in code.questions],
            answer_bits=message, decoded=asdict(code.read(message)),
        )
        if a.supports:
            result["supports_hex"] = [hex(x) for x in problem.family.supports]
            result["conflicts"] = code.conflicts
        _dump(result)
        return
    if a.op == "pooled":
        from .pooled import Completion, PooledOracle

        if a.copies < 1 or not 0 < a.discount < 1:
            p.error("use a positive number of devices and a discount strictly between zero and one")
        low, high = (Completion(t, variance=v).law for v in ("low", "high"))
        policy = Completion(t, a.discount)
        lower, upper = policy.bounds(a.copies, a.budget)
        lower = max(lower, low.through(a.copies, a.budget), high.through(a.copies, a.budget))
        report = {
            "copies": a.copies,
            "total_budget": a.budget,
            "minimum_mean": str(low.mean),
            "mean_optimal_variance_range": [str(low.variance), str(high.variance)],
            "low_variance_counts": low.counts,
            "high_variance_counts": high.counts,
            "discount": str(a.discount),
            "discount_optimal_counts": policy.law.counts,
            "discount_moment": str(policy.law.moment(a.discount)),
            "serial_lower_approx": float(lower),
            "interleaved_upper_approx": float(upper),
        }
        if a.exact or a.serial_only:
            serial = PooledOracle(t, serial=True)
            report["exact_serial"] = str(serial.value(a.copies, a.budget))
            report["budget_limits"] = serial.budget_limits(a.copies)
        if a.exact and not a.serial_only:
            report["exact"] = str(PooledOracle(t).value(a.copies, a.budget))
        _dump(report)
        return
    if a.op in ("retain", "check-retention"):
        cases = a.case
        if cases is None:
            cases = PreservingRollout(t, Selector(t).choose).incumbent(a.budget)
        orders = ("keep", "total")
        if a.op == "check-retention":
            proof = json.loads(a.proof.read_text(), object_pairs_hook=_one_of_each)
            if (
                type(proof) is not dict
                or set(proof) != set(orders)
                or any(not check_retention(t, a.budget, cases, proof[f], first=f) for f in orders)
            ):
                p.error("retention proof rejected")
            _dump({"valid": True})
        else:
            plans = {k: Retention(t, cases, first=k) for k in orders}
            scores = {k: plan.value(a.budget) for k, plan in plans.items()}
            if a.proof:
                result = {k: plan.proof(a.budget) for k, plan in plans.items()}
                with a.proof.open("x", encoding="utf-8") as f:
                    json.dump(result, f, sort_keys=True)
            _dump(
                {
                    "protected": sorted(cases),
                    "all_feasible": scores["keep"].kept == len(cases),
                    "loss_at_optimum": len(cases) - scores["total"].kept,
                    **{k + "_first": asdict(x) for k, x in scores.items()},
                }
            )
        return
    if a.op in ("explain", "check-explanation"):
        history = tuple(tuple(map(int, part.split("="))) for part in a.reading)
        if a.op == "check-explanation":
            proof = json.loads(a.proof.read_text(), object_pairs_hook=_one_of_each)
            if not check_coverage(t, a.budget, proof, history):
                p.error("coverage proof rejected")
            _dump({"valid": True})
        elif a.proof is not None:
            proof = coverage_proof(t, a.budget, history)
            with a.proof.open("x", encoding="utf8") as stream:
                json.dump(proof, stream, sort_keys=True)
            _dump(proof["result"])
        else:
            _dump(coverage(t, a.budget, history))
        return
    if a.op == "interact":
        rng = SystemRandom()
        row = rng.randrange(t.n)
        if a.one_error:
            candidate = rng.randrange(10 * t.m) if t.m else 0
            run = FaultEpisode(panel, row, a.budget, flip=candidate if candidate < t.m else None)
        else:
            run = Episode(panel, row, a.budget)
        serve(run, sys.stdin, sys.stdout)
    elif a.op == "solve":
        if a.proof:
            proof = Oracle(t).proof(a.budget)
            with a.proof.open("x", encoding="utf8") as stream:
                json.dump(proof, stream, sort_keys=True)
        _dump(_solve(t, a.budget))
    elif a.op == "objectives":
        results = {}
        for name in ("entropy", "size", "miss"):
            planner = LeafOracle(t, name, list_size=a.guesses)
            fixed, batch = planner.fixed(a.budget)
            adaptive, first = planner.solve(a.budget)
            results[name] = dict(
                fixed=planner.per_row(fixed),
                adaptive=planner.per_row(adaptive),
                first=first,
                batch=batch,
            )
        _dump(dict(guesses=a.guesses, losses=results))
    elif a.op == "robust":
        planner = ErrorOracle(t)
        value, choice = planner.solve(a.budget)
        witness = collision(t)
        _dump(
            dict(
                budget=a.budget,
                clean_weight=planner.clean,
                weight_per_error=1,
                first=choice,
                solved_mass=value.solved,
                total_mass=planner.total,
                mean_cost=-value.neg_cost / planner.total,
                optimal_probability=str(planner.probability(a.budget)),
                guaranteed_at_full_menu=witness is None,
                completion=asdict(witness) if witness else None,
            )
        )
    elif a.op == "check":
        if not check_optimum(
            t, a.budget, json.loads(a.proof.read_text(), object_pairs_hook=_one_of_each)
        ):
            p.error("proof rejected")
        _dump({"valid": True})
    else:
        _dump(play(panel, a.policy, a.budget, a.row, a.flip, a.reader))


def main():
    try:
        _cli()
    except (EnumerationLimit, ValueError, OSError, KeyError, TypeError, IndexError, LookupError) as exc:
        print(f"probefork: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
