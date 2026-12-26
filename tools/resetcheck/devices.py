"""Link the independent reconstruction to simulated gates and diffraction."""

from probefork.core import Panel, Table
from probefork.generate import Family
from probefork.realize import circuit, grating
from tools import optical_replay, verilog_replay
from tools.depthcheck.__main__ import device

from .__main__ import digest, predictions, require, specimens
from .controls import conflict


def control():
    bits = [[(word >> j) & 1 for j in (3, 2, 1, 0)] + [int(i < 8), x, y, z]
            for i, (word, x, y, z) in enumerate(conflict())]
    columns = tuple(sum(row[j] << i for i, row in enumerate(bits)) for j in range(8))
    # An unoffered tag makes all masks distinct, including identical blockers.
    for make, replay in ((circuit, verilog_replay.replay), (grating, optical_replay.replay)):
        spec, probes = make(Table(16, (0xAAAA, *columns)))
        require(len(set(map(str, spec["hypotheses"]))) == 16, "coincident specimens")

        def panel(extra, spec=spec, ordinary=probes[1:5]):
            return Panel.from_dict(dict(**spec, probes=ordinary+extra,
                                        invert=[0]*(4+len(extra))))

        base = panel([])
        old, x, y, z = (panel([p]) for p in probes[5:])
        for alt in (y, z):
            Family(base, x, alt, old, 4).check()
        actual = replay(panel(probes[5:]).as_dict())
        require(actual == bits, "16-name control", make.__name__)
        print("Control", make.__name__, len(bits)*len(bits[0]), digest(bits), flush=True)


def check():
    control()
    for k in range(2, 6):
        expected = digest(predictions(k, list(specimens(k))))
        # The standalone Icarus fixture is limited to 128 fault sites.
        for kind in (("circuit", "grating") if k <= 4 else ("grating",)):
            result = device(k, kind)
            require(result["sha256"] == expected, "measurement disagreement", k, kind)
            print(k, kind, result["readings"], expected, flush=True)


if __name__ == "__main__":
    check()
