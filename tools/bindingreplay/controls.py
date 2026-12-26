"""Challenge comparisons on edited copies of the actual tiny deployment archives."""

import csv
from io import BytesIO, StringIO

import numpy as np

from . import require
from .comparison import compare_group
from .tables import intervals


class Trial(dict):
    """Serve seekable archive streams without touching the source files."""

    def __truediv__(self, key):
        result = self[key]
        if isinstance(result, BytesIO):
            result.seek(0)
        return result


class Document(bytes):
    def read_bytes(self):
        return self

    def open(self, mode, encoding, newline):
        require(mode == "r", "read-only")
        return StringIO(self.decode(encoding), newline=newline)


def alternate(h):
    """Transfer one winning ticket to the opposite diagonal, preserving both margins."""
    d, m = h.shape[:2]
    for i in range(d):
        for j in range(m):
            for a in range(j + 1, m):
                cell = h[i, j, :, a]
                for sign in (1, -1):
                    new = cell + sign * np.array([[1, -1], [-1, 1]])
                    if new.min() >= 0:
                        h[i, j, :, a] = new
                        h[i, a, :, j] = new.T
                        return
    raise ValueError("no editable ticket grid")


def corruptions(folder, source, header):
    n = 16 if header["pilot"] else 38
    raw = {}
    for group in ("deploy", "scores"):
        with np.load(folder / f"{group}/{n}.npz", allow_pickle=False) as f:
            raw[group] = {k: f[k] for k in f.files}
    accepted = []
    trial = Trial()

    def exercise(key, field, adjust, expected=None):
        target = "deploy" if field in raw["deploy"] else "scores"
        damaged = raw[target][field].copy()
        adjust(damaged)
        require(not np.array_equal(damaged, raw[target][field]), "ineffective mutation", key)
        for group, clean in raw.items():
            record = dict(clean)
            if group == target:
                record[field] = damaged
            payload = BytesIO()
            np.savez(payload, **record)
            trial[f"{group}/{n}.npz"] = payload
        try:
            compare_group(trial, source, n)
        except ValueError as failure:
            require(failure.args[0] == (expected or field), "wrong rejection", key, failure)
            accepted.append(key)
            return
        raise ValueError("accepted corrupted data", key)

    def increment(a):
        a.flat[0] += 1

    def toggle(a):
        a.flat[0] ^= 1

    def dropped(a):
        a.flat[0] = 0

    def swap(a):
        a[[0, 1]] = a[[1, 0]]

    def shuffle(a):
        # Simultaneously swap two priorities on both settings of one
        # system. All five published summary statistics are invariant.
        q = raw["deploy"]["names"].tolist().index("random")
        a[q, :2] = a[q, :2, ::-1]

    def wrong_cell(a):
        alternate(a)
        for axis in (2, 4):
            require(
                np.array_equal(a.sum(axis=axis), raw["deploy"]["h"].sum(axis=axis)),
                "mutation did not preserve margins",
            )

    exercise("wrong multiplicity", "weights", increment)
    exercise("changed response", "bits", toggle)
    exercise("interchanged policy labels", "names", swap)
    exercise("shifted certificates with both margins fixed", "h", wrong_cell)
    exercise("wrong optimal continuation", "q", increment)
    exercise("wrong cost at the optimum", "tests", increment)
    exercise(
        "priority permutation preserving every reported mean",
        "actions",
        shuffle,
        f"priorities[{raw['deploy']['names'].tolist().index('random')}]",
    )
    exercise("one micro-unit of logit", "first", increment)
    exercise("missing maximizing set", "fmax", dropped)
    exercise("changed later action", "smax", toggle)
    exercise("changed last action", "emax", toggle)
    if not header["pilot"]:
        ref = folder / "tables"
        trial["tables/decision.json"] = Document((ref / "decision.json").read_bytes())
        with (ref / "contrasts.csv").open(encoding="utf8", newline="") as stream:
            table = list(csv.DictReader(stream))
        for field, change, why in (
            ("lo", lambda x: str(float(x) + 0.000001), "incorrect interval or central estimate"),
            ("passed", lambda x: str(x != "True"), "directional decision"),
            ("by_seed", lambda x: " ".join(x.split()[1:]), "per-seed differences"),
        ):
            changed = [r.copy() for r in table]
            changed[0][field] = change(changed[0][field])
            with StringIO() as f:
                writer = csv.DictWriter(f, fieldnames=list(changed[0]))
                writer.writeheader()
                writer.writerows(changed)
                trial["tables/contrasts.csv"] = Document(f.getvalue().encode("utf8"))
            try:
                intervals(trial, header["planned"])
            except ValueError as error:
                require(error.args[0] == why, "incorrect statistical failure", field)
                accepted.append("altered " + field)
            else:
                raise ValueError("accepted altered statistics", field)
    return accepted
