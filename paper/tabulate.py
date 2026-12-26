"""Typeset measured results directly from the numerical evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from functools import cache
import json
from pathlib import Path

ARTICLE = Path(__file__).resolve().parent
ROOT = ARTICLE.parent
RESULTS = ROOT / "results"
PRIMARY = "tables"
STRESS = (("stress-circuit", "3"), ("stress-optics", "4"))
COHORTS = (
    ("optics", "Positive masks"),
    ("circuit", "New chips"),
    ("rewire", "Rewiring"),
    ("adder", "Adder"),
    ("phase", "Phase plates"),
    ("homometry", "Homometry"),
    ("wide", "Larger circuits"),
    ("raw-optics", "Ordinary optics"),
    ("raw-circuit", "Ordinary circuits"),
    ("stress-circuit", "Circuit stress"),
    ("stress-optics", "Optical stress"),
)
MODELS = (
    ("random", "Random informative"),
    ("fixed", "Best fixed subset"),
    ("entropy", "Row entropy"),
    ("classes", "Class balance"),
    ("ec2", r"EC$^2$"),
    ("rollout", "Entropy rollout"),
    ("oracle", "Exact adaptive"),
    ("smol_init", "Initial numerical"),
    ("smol_standard", "Conventional RL"),
    ("smol", "Paired RL"),
    ("smol_shuffled", "Shuffled partners"),
    ("smol_ordinary", "Ordinary menus"),
    ("smol_summary", "Restricted features"),
    ("smol_frozen", "Fixed adapter"),
    ("random_bank", "Random activations"),
    ("grid", "Learned grid"),
    ("init", "Initial direct MLP"),
    ("standard", "Direct MLP, standard"),
    ("paired", "Direct MLP, paired"),
)
PLANS = (
    ("smol", "Paired selector"),
    ("smol_summary", "Restricted selector"),
    ("step_entropy", "Entropy rollout"),
    ("step_last", "Last-step heuristic"),
    ("step_smol_init", "Initial rollout"),
    ("step_smol_standard", "Conventional rollout"),
    ("step_smol_summary", "Restricted rollout"),
    ("step_smol", "Paired rollout"),
    ("step_classical", "Classical portfolio"),
    ("step_hybrid", "Hybrid portfolio"),
)
RECORDED = (
    ("airfoil-absolute", "Airfoil, absolute"),
    ("airfoil-difference", "Airfoil, difference"),
    ("airfoil-paired", "Airfoil, matched"),
    ("iras-absolute", "IRAS, absolute"),
    ("iras-difference", "IRAS, difference"),
    ("iras-paired", "IRAS, matched"),
)


@cache
def read(name, folder=PRIMARY):
    with (RESULTS / folder / f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def get(name, folder=PRIMARY, **keys):
    rows = [row for row in read(name, folder) if all(row[k] == str(v) for k, v in keys.items())]
    if len(rows) != 1:
        raise ValueError(f"need one {folder}/{name} row for {keys}, found {len(rows)}")
    return rows[0]


def policy(cohort, mode, budget="avg", folder=PRIMARY):
    return get("policies", folder, cohort=cohort, policy=mode, budget=budget, panel="study")


def contrast(cohort, a, b, folder=PRIMARY, budget="avg"):
    return get("contrasts", folder, cohort=cohort, budget=budget, a=a, b=b)


def percentage(r, key="success", places=2):
    return f"{float(r[key]) * 100:.{places}f}"


def effect(r):
    return (
        "$"
        + f"{100 * float(r['diff']):+.2f}$ & $[{100 * float(r['lo']):.2f},{100 * float(r['hi']):.2f}]$"
    )


def row(*parts):
    return " & ".join(str(p) for p in parts) + r" \\"


def primary_tables():
    primary = [r for r in read("contrasts") if r["primary"] == "1"]
    if len(primary) != 2 or {r["b"] for r in primary} != {"smol_init", "smol_standard"}:
        raise ValueError("incorrect primary contrasts")
    if any(
        (r["cohort"], r["budget"], r["a"], r["seeds"], r["systems"], r["level"])
        != ("optics", "avg", "smol", "12", "320", "0.975")
        for r in primary
    ):
        raise ValueError("incomplete primary analysis")
    results = defaultdict(list)
    for name, label in MODELS:
        r = policy("optics", name)
        if name in ("smol_init", "smol_shuffled", "init"):
            results["primary"].append(r"\midrule")
        rate = percentage(r)
        if name == "smol":
            label = r"\hi{Paired RL}"
            rate = rf"\hi{{{rate}}}"
        results["primary"].append(
            row(
                label,
                percentage(policy("optics", name, 3)),
                percentage(policy("optics", name, 4)),
                percentage(r, "identified"),
                percentage(r, "ambiguous"),
                rate,
                f"{float(r['tests']):.3f}",
                f"{float(r['per_test']):.3f}",
            )
        )
    for co, label in COHORTS:
        if co in ("wide", "stress-circuit"):
            results["generalization"].append(r"\midrule")
        panels = [
            percentage(policy(co, m))
            for m in ("smol_init", "smol_standard", "smol", "grid", "rollout", "oracle")
        ]
        results["generalization"].append(row(label, *panels))
    for name, label in MODELS[10:16]:
        r = contrast("optics", "smol", name)
        results["controls"].append(
            row(label, percentage(policy("optics", name)), effect(r), r["favoring_a"])
        )
    for b in (3, 4):
        rows = [get("upgrade", cohort="optics", budget=b, arm=s) for s in ("left", "right")]
        for panel, source in (
            ("Refinement", rows),
            ("Control", [get("upgrade", cohort="optics", budget=b, arm="control")]),
        ):
            info = {
                key: sum(float(t[key]) for t in source) / len(source)
                for key in (
                    "before",
                    "after",
                    "burden",
                    "immediate",
                    "timing",
                    "decrease",
                    "positive_timing",
                )
            }
            if (
                abs(
                    info["after"]
                    - info["before"]
                    - info["timing"]
                    - info["immediate"]
                    + info["burden"]
                )
                > 1e-10
            ):
                raise ValueError("upgrade decomposition")
            results["upgrades"].append(row(panel, b, *(percentage(info, k) for k in info)))
    for source, model in (("training", "Numerical"), ("text_training", "Text")):
        entries = read(source)
        if len(entries) != (120 if source == "training" else 96):
            raise ValueError("missing training run")

        def total(k):
            return sum(float(r[k]) for r in entries)

        results["compute"].append(
            row(
                model,
                len(entries),
                *(f"{total(k):,.0f}" for k in ("episodes", "padded", "queries")),
                *(f"{total(k):,.1f}" for k in ("cpu_s", "wall_s")),
            )
        )
    return results


def supplement_tables(results):
    for name, label in RECORDED:
        folder = "recordings/tables"
        r = policy(name, "smol", folder=folder)
        population = [
            x for x in read("policies", folder) if x["cohort"] == name and x["budget"] == "avg"
        ]
        if len(population) != 19:
            raise ValueError("wrong comparator set")
        rank = 1 + sum(float(x["success"]) > float(r["success"]) for x in population)
        results["archive"].append(
            row(
                label,
                percentage(r, "identified"),
                percentage(r, "ambiguous"),
                percentage(r),
                rank,
                *(
                    percentage(policy(name, key, folder=folder))
                    for key in ("smol_standard", "rollout", "oracle")
                ),
            )
        )
    for key, name in (("smol", "SmolLM2"), ("qwen", "Qwen3")):
        for suffix, label in (("", "Basic"), ("-rich", "Extended")):
            family = key + suffix
            scores = [
                percentage(policy("optics", family + "_" + tag, folder="text/tables"))
                for tag in ("frozen", "standard", "paired")
            ]
            r = contrast("optics", family + "_paired", family + "_standard", "text/tables")
            results["text"].append(row(name, label, *scores, effect(r)))
    for co, label in COHORTS[:7]:
        score = get("reports", cohort=co, budget="avg", panel="study")
        raw = get("calibration", cohort=co, budget="avg", panel="study", temperature="raw")
        fit = get("calibration", cohort=co, budget="avg", panel="study", temperature="fitted")
        results["reporting"].append(
            row(
                label,
                percentage(score, "exact_set"),
                percentage(raw, "accuracy"),
                percentage(score, "accepted"),
                percentage(score, "verified_resolution"),
                f"{int(round(float(score['overclaim']) * int(score['n']))):,}",
                f"{float(raw['brier']):.3f}",
                f"{float(fit['brier']):.3f}",
            )
        )
    for item in read("reports", "witness-tables"):
        if float(item["accepted"]) != 1 or float(item["overclaim"]) != 0:
            raise ValueError("the witness example no longer matches the manuscript")
    for name, measure in (("optics", "Diffraction"), ("circuit", "Circuits")):
        for b in (3, 4):
            r = get("summary", "errors", cohort=name, budget=b)
            rates = [1 - float(r[k + "_unresolved"]) for k in ("first_flip", "omitted")]
            rates.extend(float(r[k]) for k in ("one_error_optimal", "full_one_error"))
            results["sensitivity"].append(
                row(measure if b == 3 else "", b, *(f"{100 * x:.2f}" for x in rates))
            )


def plan_tables(results):
    for name, label in PLANS:
        vals = []
        for cohort, budget in STRESS:
            d = get("margins", "lookahead/tables", cohort=cohort, budget=budget, policy=name)
            vals.extend([percentage(d), percentage(d, "switch"), percentage(d, "both_optimal")])
        results["planning"].append(row(label, *vals))
    for mode, title in (
        ("smol", "Paired"),
        ("step_smol", "Paired rollout"),
        ("step_smol_standard", "Conventional rollout"),
        ("step_entropy", "Entropy rollout"),
        ("step_classical", "Classical portfolio"),
        ("step_hybrid", "Hybrid portfolio"),
    ):
        vals = []
        for co in ("optics", "repoptics"):
            r = policy(co, mode, folder="lookahead/tables")
            vals.extend([percentage(r), f"{float(r['tests']):.3f}", percentage(r, "optimal_root")])
        results["planning_optics"].append(row(title, *vals))


def census_tables(results):
    items = (("entropy", "Row entropy"), ("last", "Last-step heuristic"),
             ("smol_init","Initial numerical"), ("smol_standard","Conventional RL"),
             ("smol","Paired RL"), ("smol_ordinary","Ordinary menus"),
             ("smol_summary","Restricted features"), ("grid","Learned grid"))
    for name, title in items:
        cells = []
        for prefix in ("", "step_"):
            d = get("policies","census",rows="all",policy=prefix+name)
            if int(d["runs"]) != (1 if name in ("entropy","last") else 12):
                raise ValueError("incomplete census")
            if prefix and name not in ("entropy","smol_init") and d["success"]!=d["opening"]:
                raise ValueError("last-purchase certificate mismatch")
            cells.extend(percentage(d,k) for k in ("opening","success","switch"))
        results["census"].append(row(title,*cells))


def diagnosis_table(results):
    rec=get("breakdown", "coverage", cohort="optics", arm="study", budget="both",policy="smol")
    cases=solved=0
    for key in ("impossible","costly","optional","mandatory"):
        x,y=int(rec["solved_"+key]),int(rec["missed_"+key])
        results["missed"].append(row(key.capitalize(), f"{x+y:,}", f"{x:,}", f"{y:,}"))
        cases+=x+y
        solved+=x
    if (cases,solved)!=(245760,173070):
        raise ValueError("different primary diagnoses")
    results["missed"].append(r"\midrule")
    results["missed"].append(row("Total", f"{cases:,}", f"{solved:,}", f"{cases-solved:,}"))


def variance_table(results):
    seeds = read("seeds", "variance")
    if len(seeds) != 72 or any(
        0.25 * float(r["c_pair"]) - float(r["b_pair"]) >=
        0.25 * float(r["c_shift"]) - float(r["b_shift"]) for r in seeds
    ):
        raise ValueError("unexpected paired versus shuffled estimate")

    def change(r):
        return (f"${100*float(r['relative_change']):+.2f}\\, "
                f"[{100*float(r['lo']):.2f},{100*float(r['hi']):.2f}]$")

    for name, model in (("smol_init", "Initial"), ("smol", "Paired RL"),
                        ("smol_standard", "Conventional RL")):
        for h in ("3", "4", "equal"):
            a, b = (get("variance", "variance", policy=name, horizon=h, partner=k)
                    for k in ("paired", "shuffled"))
            results["variance"].append(row(model if h=="3" else "", h if h!="equal" else "Pooled",
                                               change(a),change(b),f"{float(a['coefficient']):.3f}"))


def retention_table(results):
    for cohort, name in (("optics", "Primary"), ("repoptics", "Second sample")):
        r = get("outcomes", "retention/tables", cohort=cohort, budget="both", policy="smol")
        count = int(r["episodes"])
        if int(r["safe_lost"]) or int(r["keep_lost"]):
            raise ValueError("lost protected row")
        for i, (method, label) in enumerate((
            ("base", "Paired"),
            ("step", "Rollout"),
            ("safe", "Preserving rollout"),
            ("keep", "Best preserving all"),
            ("total", "Best count, then retain"),
        )):
            new, lost = int(r[method + "_added"]), int(r[method + "_lost"])
            if int(r[method]) != int(r["base"]) + new - lost:
                raise ValueError("inconsistent accounting")
            tests = r.get(method + "_tests")
            results["retention"].append(row(
                name if i == 0 else "", label, f'{100*int(r[method])/count:.2f}',
                f"{new:,}", f"{lost:,}", f"{100*lost/count:.2f}",
                f"{int(tests)/count:.3f}" if tests else "--",
            ))


def credit_table(results):
    folder = "incentives/tables"
    if sum(int(r["primary"]) for r in read("contrasts", folder)) != 2:
        raise ValueError("two focal comparisons required")
    for mode, name in (("signed","Signed"), ("peer","Partner bit"),
                       ("priority","Priority"), ("paired","Priority with baseline"),
                       ("evidence","Evidence alone")):
        parts = [name]
        for reporter in ("count", "basis"):
            variant = reporter + "-" + mode
            trial = get("rates", folder, cohort="fresh", mode=variant)
            if int(trial["trials"]) != 245760 or float(trial["exact_set"]) != 1.0:
                raise ValueError("unexpected acquisition and report sample")
            parts.extend(percentage(trial, k) for k in ("available","certified","unsupported"))
        results["credit"].append(row(*parts))


def correspondence_table(results):
    folder = "correspondence/tables"
    endpoint = [r for r in read("contrasts", folder) if r["primary"] == "1"]
    if (
        len(endpoint) != 2
        or {r["control"] for r in endpoint} != {"own", "shuffled"}
        or any(
            (r["policy"], r["cohort"], r["systems"], r["budget"], r["metric"], r["level"])
            != ("aligned", "aperture", "320", "both", "both", "0.975")
            for r in endpoint
        )
    ):
        raise ValueError("wrong joint-success contrasts")
    for method, label, runs in (
        ("initial", "Initial", 12),
        ("own", "Own", 12),
        ("shuffled", "Shuffled", 12),
        ("averaged", "Averaged", 12),
        ("aligned", "Aligned", 12),
        ("entropy", "Row entropy", 1),
        ("rollout", "Entropy rollout", 1),
        ("oracle", "Marginal oracle", 1),
        ("marginal_joint", "Best tie at both optima", 1),
        ("joint_oracle", "Joint optimum", 1),
    ):
        if method in ("entropy", "marginal_joint"):
            results["correspondence"].append(r"\midrule")
        parts = [label]
        for cohort, n in (("aperture", 320), ("signed", 128)):
            entry = get("policies", folder, cohort=cohort, budget="both", method=method)
            if (int(entry["systems"]), int(entry["replicates"])) != (n, runs):
                raise ValueError("wrong joint study denominator")
            if not float(entry["both"]) <= float(entry["marginal"]) <= float(entry["either"]):
                raise ValueError("invalid probability of joint success")
            parts.extend(percentage(entry, k) for k in ("marginal", "both", "independent"))
        results["correspondence"].append(row(*parts))


def strict_table(results):
    folder = "strict/tables"
    planned = [r for r in read("contrasts",folder) if r["primary"] == "1"]
    important = {("together","replaced"),("together","apart"),("paired","together")}
    info = get("information",folder,rows="heldout")
    if (
        int(info["ordered_pairs"]) != 195072
        or len(planned)!=3
        or {(r["a"],r["b"]) for r in planned}!=important
        or any(r["rows"]!="heldout" or r["metric"]!="success"
               or len(r["by_seed"].split())!=12 or float(r["level"])!=1-.05/3 for r in planned)
    ):
        raise ValueError("incorrect size transfer plan or held-out sizes")
    sizes = ("12","14","18","20","16")
    for method,label in (
        ("entropy","Row entropy"),("last","Exact last"),("initial","Initial"),
        ("together","Together"),("apart","Apart"),("paired","Paired"),
        ("restricted","Restricted"),("replaced","Replaced"),
    ):
        if method=="together":
            results["size-transfer"].append(r"\midrule")
        rows = [get("policies",folder,rows=n,policy=method) for n in sizes]
        direct=get("policies",folder,rows="heldout",policy=method)
        rollout=get("policies",folder,rows="heldout",policy="step_"+method)
        runs = 1 if method in ("entropy","last") else 12
        if any(int(r["runs"])!=runs for r in (*rows,direct,rollout)):
            raise ValueError("incomplete size transfer condition")
        results["size-transfer"].append(row(
            label,*(percentage(r) for r in rows),percentage(direct),
            percentage(direct,"opening"),percentage(rollout),
        ))
    results["size-transfer"].append(r"\midrule")
    for key,label in (("shared","Common first"),("oracle","Optimal")):
        values = [percentage(get("information",folder,rows=n),key) for n in sizes]
        results["size-transfer"].append(row(label,*values,percentage(info,key),"--","--"))


def confirmation_table(results):
    from tools.studychecks.confirmation import run

    summary = run(RESULTS / "confirmation")
    folder = "confirmation/tables"
    training = read("training", folder)
    for mode in ("together", "paired", "rotated"):
        data = [get("policies", folder, rows=s, policy=mode) for s in (12, 14, 18, 20)]
        direct = get("policies", folder, rows="heldout", policy=mode)
        plan = get("policies", folder, rows="heldout", policy="step_" + mode)
        if any(int(r["runs"]) != 64 for r in data + [direct, plan]):
            raise ValueError("expected all fresh fits")
        measurements = summary["methods"][mode]["tests"]
        cpu = sum(float(r["cpu"]) for r in training if r["method"] == mode)
        results["confirmation"].append(row(
            mode.capitalize(), *(percentage(r) for r in data),
            percentage(direct), percentage(direct, "opening"), percentage(plan),
            f"{measurements:,}", f"{cpu:.1f}",
        ))


def incidence_table(results):
    folder = "incidence/tables"
    for name, label in (
        ("initial", "Initial"), ("paired", "Paired"), ("own", "Own"), ("pooled", "Pooled"),
        ("entropy", "Entropy"), ("classes", "Class balance"),
        ("rollout", "Entropy rollout"), ("fixed", "Fixed subset"), ("oracle", "Exact"),
    ):
        r, s, t = (get("policies", folder, cohort=c, budget="avg", policy=name)
                   for c in ("aperture", "phase", "adder"))
        runs = 16 if name in ("initial", "paired", "own", "pooled") else 1
        for x in (r, s, t):
            trials = runs * int(x["systems"]) * 2 * 2 * 16
            totals = [float(x[k]) * trials for k in ("success", "identified", "ambiguous")]
            won, unique, ties = map(round, totals)
            if (int(x["models"]) != runs or any(abs(z - round(z)) > 1e-8 for z in totals)
                    or won != unique + ties or not 0 <= unique <= won <= trials):
                raise ValueError("inconsistent incidence decomposition")
        if name == "entropy":
            results["incidence"].append(r"\midrule")
        results["incidence"].append(row(
            label, *(percentage(r, k) for k in ("success", "identified", "ambiguous")),
            f'{float(r["tests"]):.3f}', percentage(r, "switch"),
            percentage(s), percentage(t), percentage(get("policies", folder, cohort="adder",
                                                       budget=3, policy=name)),
        ))


def acquisition_tables(results):
    """Recheck the exact seed means and typed denominators in the follow-up studies."""
    for series, complete in (("binding", 16), ("pooling", 24)):
        root = series + "/tables"
        input_field = "view" if series == "binding" else "pool"
        plans = (4, 80) if series == "binding" else (6, 168)
        fits = read("training", root)
        if len(fits) != plans[1] or any(int(t["presentations"]) != 32768 for t in fits):
            raise ValueError("missing exposure or fits")
        example = "named" if series == "binding" else "paired"
        for condition in read("policies", root):
            if condition["population"] != example or condition["native"] != "True":
                continue
            mode, view = condition["mode"], condition[input_field]
            agents = [r for r in read("per_seed", root)
                      if (r["population"], r["mode"], r[input_field]) == (example, mode, view)]
            count = complete if view else 1
            if len(agents) != count or len({r["seed"] for r in agents}) != count:
                raise ValueError("wrong optimization replicate count")
            for field in ("success", "opening", "purchases", "switch", "both"):
                key = field + "_exact"
                exact = sum(Fraction(x[key]) for x in agents)/count
                if exact != Fraction(condition[key]) or float(exact) != float(condition[field]):
                    raise ValueError("seed reduction failed", series, mode, view, field)
        comparisons = [r for r in read("contrasts", root) if r["primary"] == "True"]
        if len(comparisons) != plans[0]:
            raise ValueError("missing primary comparisons")
        for item in comparisons:
            x = [Fraction(v) for v in item["by_seed"].split()]
            if (len(x) != complete or sum(x)/complete != Fraction(item["exact"])
                    or sum(float(v) > 0 for v in x) != int(item["positive"])
                    or (float(item["lo"]) > 0) != (item["passed"] == "True")):
                raise ValueError("contrast does not match archived changes")
            if series == "pooling" and item is comparisons[0]:
                results["acquisition-gaps"].append(r"\midrule")
            a, b = (item[k].capitalize() for k in ("a", "b"))
            results["acquisition-gaps"].append(row(
                "Six" if series == "binding" else "Seven", a, b,
                f"${100*float(item['mean']):+.3f}$",
                f"$[{percentage(item, 'lo', 3)}, {percentage(item, 'hi', 3)}]$",
                f"{item['positive']}/{complete}",
            ))

    root = "binding/tables"
    for name, title in (
        ("initial", "Initial"), ("joint", "Joint"), ("marginal", "Marginal"),
        ("total", "Total"), ("sampled", "Sampled"), ("partner", "Partner"),
        ("random", "Random priority"), ("fixed", "Fixed"), ("witness", "Witness total"),
        ("entropy", "Entropy"), ("last", "Last exact"), ("rollout", "Rollout"),
        ("shared", "Shared"), ("analytic", "Exact"),
    ):
        five, train, six, seven = (get("policies", root, population=k, mode=name, native=True)
                                  for k in ("heldout", "train", "named", "figure"))
        if name in ("random", "shared"):
            results["binding"].append(r"\midrule")
        results["binding"].append(row(
            title, percentage(train), percentage(five), percentage(six), percentage(six, "opening"),
            percentage(six, "switch"), percentage(six, "both"), f"{float(six['purchases']):.4f}",
            percentage(seven),
        ))

    root = "pooling/tables"
    for name, title in (
        ("initial-next", "Initial Next"), ("initial-max", "Initial Max"),
        ("mean", "Mean"), ("eligible", "Eligible"), ("next", "Next"),
        ("opposite", "Opposite"), ("max", "Max"), ("sampled", "Sampled"),
        ("partner", "Partner"), ("random", "Random priority"), ("fixed", "Fixed"),
        ("witness", "Witness total"), ("entropy", "Entropy"), ("last", "Last exact"),
        ("rollout", "Rollout"), ("shared", "Shared"), ("changed", "Changed"),
        ("other", "Other"), ("analytic", "Exact"),
    ):
        def fetch(tag):
            if name.startswith("initial-"):
                return get("policies", root, population=tag, mode="initial", pool=name[8:])
            return get("policies", root, population=tag, mode=name, native=True)

        pairs = fetch("paired")
        ancillary = ["--"]*4
        if name not in ("shared", "changed", "other"):
            ancillary = [percentage(fetch(k)) for k in ("circuit", "optics", "single")]
            ancillary.append(f"{float(fetch('single')['purchases']):.3f}")
        if name in ("random", "shared", "analytic"):
            results["pooling"].append(r"\midrule")
        results["pooling"].append(row(
            title, percentage(fetch("equal")), percentage(fetch("different")),
            *(percentage(pairs, key) for key in ("success", "opening", "both")), *ancillary,
        ))


def disclosure_table(results):
    report = json.loads((RESULTS / "disclosure/summary.json").read_text(encoding="utf8"))
    entries = {(r["cohort"], r["budget"]): r for r in report["populations"]}
    cohorts = [(c, n) for c, n in COHORTS if not c.startswith("raw-")]
    cohorts.extend([
        ("new-aperture", "New positive masks"), ("new-phase", "New phase plates"),
        ("new-adder", "New adders"), ("five", "Five-test census"), ("six", "Six-test census"),
    ])
    for i, (key, title) in enumerate(cohorts):
        fields = [title, f"{entries[key, 3]['population']:,}"]
        for h in (3, 4):
            if key in ("five", "six") and h == 4:
                fields.extend(["--"] * 4)
                continue
            record = entries.pop((key, h))
            if key not in ("five", "six"):
                prior = (get("policies", "incidence/tables", cohort=key[4:],
                             policy="oracle", budget=h) if key.startswith("new-")
                         else policy(key, "oracle", str(h)))
                known = record["values"]["known"]
                for field, other in (("cost", "tests"), ("success", "success")):
                    if abs(float(Fraction(known[field])) - float(prior[other])) > 1e-12:
                        raise ValueError("earlier oracle disagrees", key, h, field)
            increments = [Fraction(record["differences"][s]["rate"]) for s in
                          ("mask-raw", "counts-mask", "known-counts")]
            parts = [Fraction(record["values"]["raw"]["success"]), *increments]
            if min(parts) < 0 or sum(parts) != Fraction(record["values"]["known"]["success"]):
                raise ValueError("invalid decomposition")
            fields.extend(f"{100*float(x):.3f}" for x in parts)
        if i in (7, 9, 12):
            results["disclosure"].append(r"\midrule")
        results["disclosure"].append(row(*fields))
    if entries or len(report["populations"]) != 26:
        raise ValueError("unexpected population")


def scale_table(results):
    folder = "scale/tables"
    for name, label in (
        ("random", "Uniform informative"), ("entropy", "Row entropy"),
        ("entropy_two", "Entropy, last two exact"), ("rollout:entropy", "Entropy rollout"),
        ("smol_init", "Numerical, initial"), ("smol_standard", "Conventional RL"),
        ("smol_ordinary", "Ordinary menus"), ("smol", "Paired RL"),
        ("smol_summary", "Restricted features"), ("grid", "Trainable grid"),
        ("rollout:smol", "Paired rollout"), ("oracle", "Exact after prefix"),
    ):
        if name in ("smol_init", "oracle"):
            results["scale"].append(r"\midrule")
        a, b = (get("policies", folder, boundary=k, arm="both", policy=name)
                for k in ("distance", "union"))
        runs = 1 if name in ("random", "entropy", "entropy_two", "rollout:entropy", "oracle") else 12
        if any(int(x["models"]) != runs or not 0 <= float(x["solved"]) <= float(x["first"]) <= 1
               for x in (a, b)):
            raise ValueError("bad conditional outcomes")
        results["scale"].append(row(
            label, percentage(a, "solved"), percentage(a, "first"),
            f'{float(a["purchases"]):.3f}', f'{float(a["ties"]):.2f}', percentage(b, "solved"),
        ))


def named_table(results):
    folder = "namedsix/tables"
    info = get("information",folder,rows="six")
    if (int(info["ordered_pairs"]),int(info["records"]),int(info["full_same"]))!=(1520640,150,1105920):
        raise ValueError("incomplete named challenge")
    for method,label in (
        ("entropy","Row entropy"), ("last","Exact last"),
        ("smol_init","Circuit, initial"),("smol_standard","Circuit, conventional"),
        ("smol_ordinary","Circuit, ordinary menus"),("smol","Circuit, paired"),
        ("smol_summary","Circuit, restricted"),("grid","Circuit, learned grid"),
        ("strict_initial","Five tests, initial"),("strict_together","Five tests, Together"),
        ("strict_apart","Five tests, Apart"),("strict_paired","Five tests, Paired"),
        ("strict_restricted","Five tests, Restricted"),("strict_replaced","Five tests, Replaced"),
    ):
        if method in ("smol_init","strict_initial"):
            results["named-transfer"].append(r"\midrule")
        direct=get("policies",folder,rows="six",policy=method)
        rollout=get("policies",folder,rows="six",policy="step_"+method)
        runs = 1 if method in ("entropy","last") else 12
        if any(int(r["runs"])!=runs or float(r["opening"])<float(r["success"]) for r in (direct,rollout)):
            raise ValueError("inconsistent six-test scores")
        results["named-transfer"].append(row(
            label, *(percentage(r,k) for r in (direct,rollout) for k in ("opening","success","both")),
        ))



def handoff_tables(results):
    rows = []
    for policy_id, label in [
        ("smol_init", "Initialization"),
        ("smol_standard", "Conventional RL"),
        ("smol_ordinary", "Ordinary menus"),
        ("entropy", "Entropy"),
        ("rollout", "Entropy rollout"),
    ]:
        def amount(stage):
            rec = get("contrasts", "prefix", cohort="optics", budget="avg",
                      a="smol", b=policy_id, stage=stage)
            value, lo, hi = (float(rec[k])*100 for k in ("diff", "lo", "hi"))
            return f"${value:+.2f}$" if stage == "total" else (
                f"${value:+.2f}\\,[{lo:.2f},{hi:.2f}]$"
            )

        rows.append(row(label, *(amount(key) for key in ("first", "middle", "last", "total"))))
    results["prefix"] = rows
    rows = []
    for code, label in [
        ("EEE", "Entropy"),
        ("EEX", "Entropy, exact last"),
        ("EIX", "Initial middle"),
        ("ECX", "Conventional middle"),
        ("EOX", "Ordinary middle"),
        ("ELX", "Paired middle"),
        ("LLL", "Paired throughout"),
        ("EED", "Entropy, exact last two"),
        ("ELD", "Paired, exact last two"),
        ("classes", "Class balance"),
        ("ec2", r"EC$^2$"),
        ("rollout", "Entropy rollout"),
        ("fixed", "Best fixed subset"),
        ("oracle", "Exact adaptive"),
    ]:
        def summary(cohort):
            return get("policies", "handoff/tables", cohort=cohort, budget="avg", policy=code)

        base = summary("aperture")
        rows.append(row(label, code if code.isupper() else "--",
                        percentage(base, "identified"), percentage(base, "ambiguous"),
                        percentage(base), f"{float(base['tests']):.3f}",
                        percentage(summary("phase")), percentage(summary("adder"))))
    results["handoff"] = rows


def calibration_tables(results):
    folder = "temperature/tables"
    methods = {"smol": "Learned", "random": "Random", "entropy": "Entropy",
               "rollout": "Rollout"}
    scales = {"unit": "Unscaled", "historical": "Historical", "fixed": "Fixed 1.5",
              "fixed_two": "Fixed 2"}
    scales.update({f"{s}_{p}": f"{t}, {v.lower()}"
                   for s, t in (("circuit", "Circuit"), ("optics", "Aperture"))
                   for p, v in methods.items()})
    scales.update({"standardized_"+p: "Weighted, "+methods[p].lower()
                   for p in ("smol", "random", "entropy")})
    rows = []
    for key, label in scales.items():
        a = get("standardized", folder, calibration=key)
        if (int(a["trials"]) != 245760 or int(a["confident_errors"]) != int(a["confident_missed"])
                or a["correct"] != a["accepted"] or a["exact_set"] != a["trials"]):
            raise ValueError("optical reader audit", key)
        brier = [f"{float(a['brier']):.4f}"]
        if key == "fixed_two" or key.startswith("standardized_"):
            brier.extend(["---"]*3)
        else:
            for p in methods:
                b = get("summary", folder, cohort="optics", calibration=key, policy=p)
                if p == "smol":
                    if any(b[k] != v for k, v in a.items()):
                        raise ValueError("reader deployment drift", key)
                else:
                    brier.append(f"{float(b['brier']):.4f}")
        rows.append(row(label, *brier, f"{float(a['ece']):.4f}",
                        f"{int(a['confident']):,}", f"{int(a['confident_errors']):,}"))
    results["temperature"] = rows
    labels = {"raw_minus_matched": r"Unit minus $C_S$",
              "circuit_random_minus_matched": r"$C_R$ minus $C_S$",
              "optical_random_minus_matched": r"$O_R$ minus $C_S$",
              "interaction": r"Source by deployment"}
    results["temperature-effects"] = []
    for key, label in labels.items():
        a = get("contrasts", folder, contrast=key)
        val, lo, hi = (float(a[x]) for x in ("effect", "low", "high"))
        results["temperature-effects"].append(
            row(label, f"$ {val:+.4f}$", f"$[{lo:.4f},{hi:.4f}]$", a["positive"], a["negative"])
        )


def build(check=False, include_plans=True):
    out = ARTICLE / "generated"
    results = primary_tables()
    supplement_tables(results)
    if include_plans:
        plan_tables(results)
        census_tables(results)
        variance_table(results)
        diagnosis_table(results)
        retention_table(results)
        credit_table(results)
        correspondence_table(results)
        strict_table(results)
        confirmation_table(results)
        named_table(results)
        incidence_table(results)
        scale_table(results)
        disclosure_table(results)
        acquisition_tables(results)
        handoff_tables(results)
        calibration_tables(results)
    if not check:
        out.mkdir(parents=True, exist_ok=True)
    for key, lines in results.items():
        dest = out / (key + ".tex")
        data = "\n".join(lines) + "\n"
        if check:
            if dest.read_text(encoding="utf-8") != data:
                raise ValueError(f"stale table {dest}")
        else:
            dest.write_text(data, encoding="utf-8")
    print(len(results), "tables verified" if check else "tables written")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--no-plans", action="store_true")
    args = p.parse_args()
    build(args.check, not args.no_plans)
