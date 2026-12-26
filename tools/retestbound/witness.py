"""Build the four-purchase pair and verify its serialized physical realizations."""

from collections import Counter
import json

from probefork import Family, Panel, Table
from probefork.realize import circuit, grating


def require(ok, *problem):
    if not ok:
        raise ValueError(*problem)


def rows(aligned=False):
    """Five ordinary bits, optional neutral indicator, then control, X, Y and Z."""
    extra = (0,) if aligned else ()
    for ordinary, copies, sign in (("0100", 3, 0), ("1010", 3, 1), ("0001", 2, 0)):
        for _ in range(copies):
            for i in (0, 1):
                y = i if aligned else i ^ sign
                yield (*map(int, ordinary), 0, *extra, int(copies == 3), i, y, 1-y)
    for abc in ("000", "110", "001", "100"):
        for t in (0, 1):
            x = t ^ int(abc[0])
            yield (*map(int, abc), 0, t, *extra, 0, x, 1-x, 1-x)
    if aligned:
        # Preserve nonredundancy of both versions even if all targets favor B.
        for t in range(2):
            for i in range(2):
                yield (0, 0, 0, 0, t, 1, t, i, i, i)


def devices(compile_device, aligned=False, replay=None):
    """Give repeated rows distinct unoffered physical patterns."""
    data = tuple(rows(aligned))
    width = len(data[0])-4
    require(len(data) == 24+4*aligned, "population")
    # Two unmeasured tag bits suffice for up to three copies per full word.
    occurrence = Counter()
    tagged = []
    for word in data:
        index = occurrence[word]
        require(index < 4, "unmeasured tag overflow")
        occurrence[word] += 1
        tagged.append((index & 1, index >> 1, *word))
    columns = tuple(sum(bit << i for i, bit in enumerate(col)) for col in zip(*tagged, strict=True))
    setup, probes = compile_device(Table(len(data), columns))
    require(len({json.dumps(h, sort_keys=True) for h in setup["hypotheses"]}) == len(data),
            "indistinct physical names")
    common = probes[2:-4]

    def panel(extra):
        tests = common + extra
        return Panel.from_dict(dict(**setup, probes=tests, invert=[0]*len(tests)))

    if replay is not None:
        require(replay(panel(probes[-4:]).as_dict()) == [list(row) for row in data],
                "independent simulation")
    base = panel([])
    control, x, y, z = (panel([test]) for test in probes[-4:])
    arms = []
    for second in (y, z):
        source = Family(base, x, second, control, len(common))
        restored = Family.from_dict(json.loads(json.dumps(source.as_dict())))
        restored.check()
        arms.append((restored.left, restored.right))
    require(arms[0][0] == arms[1][0], "common setting")
    observations = tuple(tuple(panel.compile().rows() for panel in arm) for arm in arms)
    for s, arm in enumerate(observations):
        for j, words in enumerate(arm):
            require(words == tuple((*r[:width], r[width+1+(s+1)*j]) for r in data), "physical read", s, j)
    for j in (0, 1):
        require(Counter(observations[0][j]) == Counter(observations[1][j]),
                "frozen setting changes law", j)
    return observations


if __name__ == "__main__":
    require(devices(circuit) == devices(grating), "device mismatch")
    print("Physical and serialization checks passed.")
