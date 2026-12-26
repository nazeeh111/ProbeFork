"""Build the focused article tables from the released experiment records."""

from __future__ import annotations

from collections import Counter
import csv
from functools import cache
import json
from pathlib import Path

from paper.tabulate import policy, row

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COHORTS = {"aperture": "Apertures", "phase": "Phase plates", "homometry": "Homometric",
           "rewire": "Rewirings", "adder": "Adders"}
OLD = {
    "initial": "Untrained", "specimen": "Public", "assisted": "Assisted", "joint": "Joint",
    "masked": "Masked", "own": "Own", "informed": "Informed", "partner": "Partner",
    "entropy": "Entropy", "fixed": "Fixed triple", "rollout": "Entropy rollout",
    "replan": "Split and replan", "dp": "Exact public",
}
NEW = {
    "last": "Optimal last step",
    "initial": "Untrained", "near": "One step", "next": "Two steps",
    "plan": "Plan", "sample": "Sample", "masked": "Masked", "assisted": "Assisted",
    "default": "Default scale", "net": "Network", "together": "Together",
    "apart": "Apart", "together_rl": "Together RL", "apart_rl": "Apart RL",
    "previous": "Earlier public", "entropy": "Entropy", "edge": "Edge cut",
    "fixed": "Fixed triple", "rollout": "Entropy rollout", "replan": "Split and replan",
    "ordinary_replan": "Replan, ordinary", "ordinary": "Ordinary optimum",
    "guess": "Optimal guessing", "potential": "Potential", "shared": "Common opening",
    "specimen": "Public optimum", "hand": "Hand score", "expert": "Assisted optimum",
    "joint": "Joint optimum", "initial_net": "Untrained network",
    "initial_default": "Untrained default", "priority": "Random priority",
}


@cache
def read(name):
    with (ROOT/"results"/name).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def value(study, name, cohort="aperture"):
    result, = [r for r in read(f"{study}/tables/summary.csv")
               if r["cohort"] == cohort and r["policy"] == name]
    return result


def pct(v):
    return f"{100*float(v):.2f}"


def ci(r, digits=2):
    x, lo, hi = (100*float(r[key]) for key in ("difference", "low", "high"))
    return f"${x:+.{digits}f}$", f"$[{lo:.{digits}f}, {hi:.{digits}f}]$"


def contrasts(study, labels, size):
    main = [r for r in read(f"{study}/tables/contrasts.csv") if r["primary"] == "True"]
    if len(main) != size or any(r["cohort"] != "aperture" for r in main):
        raise ValueError("primary contrast inventory")
    return [row(labels[r["left"]], labels[r["right"]], *ci(r, 4 if study == "placement" else 2),
                r["positive"]) for r in main]


def hidden():
    path = ROOT/"tools/unknownavoid"
    evidence = json.loads((path/"records/summary.json").read_bytes())["cohorts"]
    extra = json.loads((path/"unrestricted.json").read_bytes())
    refs = read("unknown/tables/optima.csv")
    output = {"prices": [], "uncertain": [], "native": [], "known": []}
    for cohort, title in COHORTS.items():
        r, = [v for v in refs if v["cohort"] == cohort]
        output["prices"].append(row(title, r["systems"],
                                    *(pct(r[k]) for k in ("specimen", "assisted", "low",
                                                          "high", "cheap_high")),
                                    r["incompatible"], r["cheap_incompatible"]))
        block = evidence[cohort]["paired_counts"]
        if extra[cohort]["replan"] != block["replan"]["wins"]:
            raise ValueError("inconsistent re-planning count")
        output["native"].append(row(title,
                                    *(pct(value("unknown", key, cohort)["specimen"]) for key in
                                      ("initial", "specimen", "assisted", "joint", "masked", "own")),
                                    pct(block["replan"]["wins"]/block["replan"]["worlds"])))
    claims = evidence["aperture"]["paired_counts"]
    for key, title in OLD.items():
        a = claims[key]
        total = a["worlds"]
        if key != "replan":
            r = value("unknown", "specimen_opt" if key == "dp" else key)
            if abs(a["wins"]/total-float(r["specimen"])) > 1e-12:
                raise ValueError("independent outcome conflict", key)
        output["uncertain"].append(row(title, pct(a["wins"]/total), pct(a["used"]/total),
                                       f"{a['charges']/total:.3f}",
                                       pct(a["ordinary_wins"]/total),
                                       f"{a['ordinary_charges']/total:.3f}"))
    for key, title in (("smol_init", "Initial projection"), ("smol_standard", "Own return"),
                       ("smol", "Paired return"), ("smol_ordinary", "Ordinary menus"),
                       ("grid", "Trainable grid"), ("rollout", "Entropy rollout"),
                       ("oracle", "Exact class planner")):
        r = policy("optics", key)
        output["known"].append(row(title, *(pct(r[k]) for k in ("success", "identified", "ambiguous")),
                                   f"{float(r['tests']):.3f}"))
    output["hidden-contrasts"] = contrasts("unknown", OLD, 4)
    return output


def write(tables, check=False):
    for name, rows in tables.items():
        path = HERE/"generated"/(name+".tex")
        expected = "\n".join(rows)+"\n"
        if check:
            if path.read_text(encoding="utf8") != expected:
                raise ValueError(f"stale table {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected, encoding="utf8")
    print(len(tables), "focused article tables checked" if check else "article tables built")


def placement():
    result = {"deployment": [], "generalization": [], "certificates": [], "openings": []}
    summary = read("placement/tables/summary.csv")
    aperture = [r for r in summary if r["cohort"] == "aperture"]
    if len(aperture) != len(NEW) or {r["policy"] for r in aperture} != set(NEW):
        raise ValueError("placement label mismatch")
    order = ("initial", "previous", "near", "next", "masked", "sample", "plan",
             "ordinary", "potential", "replan", "shared", "hand", "specimen")
    for key in order:
        a = value("placement", key)
        result["openings"].append(row(NEW[key],
                                      *(pct(a[k]) for k in ("specimen", "continuation", "switch",
                                                            "both_best", "both_solved")),
                                      f"{float(a['spent']):.3f}"))
    for a in aperture:
        key = a["policy"]
        if int(a["trials"]) != 64*320*max(1, int(a["seeds"])):
            raise ValueError("trial count", key)
        if abs(int(a["identities"])/int(a["trials"])-float(a["specimen"])) > 1e-12:
            raise ValueError("identification rate", key)
        result["deployment"].append(row(NEW[key], f"{int(a['identities']):,}",
                                        *(pct(a[k]) for k in ("specimen", "low", "high",
                                                              "uses_changed", "assisted", "joint")),
                                        f"{float(a['spent']):.3f}"))
    for key, title in COHORTS.items():
        methods = ("initial", "previous", "plan", "sample", "together", "replan",
                   "shared", "specimen")
        result["generalization"].append(row(title, *(
            pct(value("placement", name, key)["specimen"]) for name in methods)))
    signs = read("placement/tables/certificates.csv")
    for mode in dict.fromkeys(r["policy"] for r in signs):
        subset = [r for r in signs if r["policy"] == mode]
        if len(subset) != 24 or len({r["seed"] for r in subset}) != 24:
            raise ValueError("wrong certificate roster")
        bins = Counter(min(int(r["settings"]), 4) if r["settings"] != "unbounded" else 4
                       for r in subset)
        passes = sum(r["certified"] == "True" for r in subset)
        if passes != 24-bins[0]-bins[1]:
            raise ValueError("inconsistent certificate")
        result["certificates"].append(row(NEW[mode], *(str(bins[i]) for i in range(5)),
                                          str(passes),
                                          pct(value("placement", mode)["specimen"])))
    result["new-contrasts"] = contrasts("placement", NEW, 5)
    return result


def followups():
    sizes = read("refinement/depth.csv")
    depth = []
    for k in range(2, 6):
        part = [r for r in sizes if int(r["order"]) == k]
        values = []
        for d in (2, k, k+1):
            selection = [r for r in part if int(r["depth"]) == d]
            if len(selection) != 73:
                raise ValueError("missing depth fit")
            wins = [float(r["wins"]) for r in selection]
            if max(wins)-min(wins) > 1e-8 or any(
                    (d == k+1 and r["low"] != r["optimum"]) or
                    (d <= k and r["mask_a"] != r["mask_b"]) for r in selection):
                raise ValueError("depth control")
            values.append(f"{wins[0]:.2f}")
        r = part[0]
        depth.append(row(str(k), r["names"], r["worlds"], *values, r["shared"], r["optimum"]))
    archives = []
    for source, label in (("airfoil", "Airfoil"), ("iras", "Infrared")):
        for budget in ("3", "4"):
            groups = {v["policy"]: v for v in read("archival/summary.csv")
                      if v["domain"] == source and v["budget"] == budget}
            methods = ("initial", "replan", "sample", "plan", "hand", "public")
            archives.append(row(label, budget, *(f"{100*int(groups[m]['wins'])/int(groups[m]['trials']):.3f}"
                                                 for m in methods)))
    return {"depth": depth, "recordings": archives}


def inputs_study():
    rows = read("structure/tables/summary.csv")
    effects = read("structure/tables/contrasts.csv")
    headers = (("circuit", "Circuit"), ("shuffle", "Shuffle"), ("iid", "IID"),
               ("fixed", "Fixed"))
    results = []
    for m, name in (("plan", "Plan"), ("sample", "Sample")):
        for g, label in headers:
            first, second = sorted((r for r in rows if r["method"] == m and r["pool"] == g),
                                   key=lambda r: int(r["copies"]))
            if [v["copies"] for v in (first, second)] != ["1", "2"]:
                raise ValueError("training source labels")
            for v in (first, second):
                if (int(v["runs"]) != 24 or int(v["worlds"]) != 491520
                        or int(v["wins"])/491520 != float(v["rate"])):
                    raise ValueError("invalid source comparison", m, g)
            effect = ("---", "---")
            if g != "circuit":
                contrast, = [r for r in effects if (r["method"], r["control"]) == (m, g)]
                effect = ci(contrast, 4)
            results.append(row(name, label, *(f"{100*float(v['rate']):.3f}"
                                              for v in (first, second)),
                               first["signed"], *effect))
    return {"training-inputs": results}


def extension():
    """Recover all six proposed comparisons and check their direction against the counts."""
    summary = read("extension/tables/summary.csv")
    scores = {(r["method"], r["pool"]): r for r in summary}
    gains = read("extension/tables/gains.csv")
    effects = read("extension/tables/contrasts.csv")
    labels = {"fixed": "Fixed", "circuit": "Circuit", "projected": "Extended start"}
    expected = [(m, c) for m in ("plan", "sample") for c in labels]
    if len(scores) != len(summary) or len(scores) != 10:
        raise ValueError("follow-up roster")
    for data in [effects, gains]:
        if [(r["method"], r["control"]) for r in data] != expected:
            raise ValueError("follow-up comparisons")
    output = []
    for (method, control), effect, gain in zip(expected, effects, gains, strict=True):
        new = scores[method, "extended"]
        base = scores["projected", ""] if control == "projected" else scores[method, control]
        for r in (new, base):
            if (int(r["runs"]) != 24 or int(r["worlds"]) != 491520
                    or int(r["wins"])/491520 != float(r["rate"])):
                raise ValueError("wrong number of trials", r)
        diff = int(new["wins"])-int(base["wins"])
        if (int(gain["gained"])-int(gain["lost"]) != diff
                or abs(diff/491520-float(effect["difference"])) > 1e-15):
            raise ValueError("contrast inconsistent with paired counts", effect)
        output.append(row(method.title(), labels[control], f"{100*float(base['rate']):.3f}",
                          *ci(effect, 4), f"{int(gain['gained']):,}", f"{int(gain['lost']):,}"))
    return {"extension": output}


def build(check=False):
    write({**hidden(), **placement(), **followups(), **inputs_study(), **extension()}, check)
