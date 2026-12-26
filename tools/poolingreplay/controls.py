"""Challenge the actual comparisons using altered in-memory archive copies."""

from io import StringIO, BytesIO
import csv
import numpy as np

from tools.bindingreplay.controls import Document, Trial

from . import require
from .compare import group
from .tables import contrasts


def negative_controls(folder, target, header):
    key = "pilot" if header["pilot"] else "named-34"
    fname = f"deploy/{key}.npz"
    with np.load(folder / fname, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    trial = Trial()
    rejected = []

    def evaluate(field, edit, expected=None):
        changed = raw[field].copy()
        edit(changed)
        require(not np.array_equal(changed, raw[field]), "ineffective challenge", field)
        payload = BytesIO()
        np.savez(payload, **{**raw, field: changed})
        trial[fname] = payload
        try:
            group(trial, target, key)
        except ValueError as error:
            require(error.args[0] == (expected or field), "unexpected failure", error)
            rejected.append(field)
        else:
            raise ValueError("accepted corrupt deployment", field)

    def flip(a):
        a.flat[0] ^= 1

    def reorder(a):
        a[[0, 1]] = a[[1, 0]]

    at = raw["names"].tolist().index("random")

    def ranks(a):
        # This simultaneous permutation leaves mean rates unchanged.
        a[at, :2] = a[at, :2, ::-1]

    for field in (
        "ids",
        "weights",
        "bits",
        "q",
        "tests",
        "batch",
        "optional",
        "first",
        "fmax",
        "smax",
        "emax",
    ):
        evaluate(field, flip)
    evaluate("names", reorder)
    evaluate("actions", ranks, f"priorities[{at}]")
    if header["pilot"]:
        return rejected

    for stem, ref in (("contrasts", "primary"), ("crossed", "crossed")):
        name = f"tables/{stem}.csv"
        row = header["statistics"][ref][0]
        fields = ("population", "a", "b")
        with (folder / name).open(encoding="utf8", newline="") as source:
            clean = next(
                test for test in csv.DictReader(source) if all(test[k] == row[k] for k in fields)
            )
        attacks = [("lo", lambda v: str(float(v) + 0.000001), "incorrect interval")]
        if stem == "contrasts":
            attacks.extend(
                [
                    ("passed", lambda v: str(v != "True"), "directional test"),
                    ("by_seed", lambda v: " ".join(v.split()[1:]), "wrong paired differences"),
                ]
            )
        for col, mutate, expected in attacks:
            stream = StringIO()
            writer = csv.DictWriter(stream, fieldnames=tuple(clean))
            writer.writeheader()
            writer.writerow({**clean, col: mutate(clean[col])})
            trial[name] = Document(stream.getvalue().encode())
            try:
                contrasts(trial, [row], crossed=stem == "crossed")
            except ValueError as exc:
                require(exc.args[0] == expected, "wrong statistical rejection", exc)
                rejected.append(stem + "/" + col)
            else:
                raise ValueError("accepted corrupted report", stem, col)
    return rejected
