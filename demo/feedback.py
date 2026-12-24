"""Check the standalone forecast game, risk curves and cost comparison."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess

from probefork import ForecastInstrument, Signal, SignalOracle, signal_curve, signal_value
from probefork.realize import seed


def reference():
    history = ((0, 0), (1, 0), (4, 0))
    cases = []
    for side, arm in enumerate(("left", "right")):
        device = ForecastInstrument(3, arm, False)
        for j in range(device.count(history)):
            name = device.unrank(j, history)
            row = device.specimen(name).compile().rows()[0]
            if any(row[idx] != bit for idx, bit in history) or any(
                device.read(name, k) != bit for k, bit in enumerate(row)
            ):
                raise ValueError("forecast example differs from grating model")
            cases.append(dict(arm=side, name=name, x=row[2], y=row[3]))
    costs = []
    planner = SignalOracle(*seed("different-starts"), 3)
    for tick in range(61):
        pair = []
        for channel in ("flip", "erase"):
            result = planner.value(Signal(Fraction(tick, 60), channel))
            if result.solved != 6 or (result.purchases * 60).denominator != 1:
                raise ValueError("unexpected 38-mask score")
            pair.append(int(60 * result.purchases))
        costs.append(pair)
    curves = {}
    for order in (3, 4, 5, 6, 12, 34):
        menu = ForecastInstrument(order)
        segments = signal_curve(order)
        values = [
            max(60 * s.raw + tick * s.gain for s in segments)
            for tick in range(61)
        ]
        sample = signal_value(order, Signal(Fraction(1, 4)))
        if 60 * sample.solved != values[15]:
            raise ValueError("independent policy value disagrees with curve")
        labels = []
        denom = 120 * menu.n
        for v in values:
            hundredths = (20000 * v + denom) // (2 * denom)
            label = f"{hundredths // 100}.{hundredths % 100:02d}%"
            labels.append(">99.99%" if hundredths == 10000 and v < denom else label)
        curves[order] = dict(n=menu.n, rows=[[s.raw, s.gain] for s in segments],
                             values=values, labels=labels)
    return dict(cases=cases, costs=costs, curves=curves)


if __name__ == "__main__":
    checker = Path(__file__).with_suffix(".mjs")
    subprocess.run(["node", str(checker)], input=json.dumps(reference()), text=True, check=True)
