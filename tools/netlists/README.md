# Diagnosis on five open hardware designs

A policy trained on generated circuits examines seven possible measurements of a real Verilog implementation. It can afford three or four. Can it diagnose a stuck signal? What if the circuit on the bench is a **different healthy design**?

This exploratory ProbeFork extension adds five [MIT-licensed modules](SOURCES.md), a procedural fault-library generator, an executable replay of every scored decision, and exact comparisons of different ways to check a competing implementation. All results come from digital simulations. There was no physical fabrication or measurement.

[Identification boundary](COVERAGE.md) · [Results](RESULTS.md) · [Study plan](PROTOCOL.md) · [Ground truth](EQUIVALENCE.md) · [Exact detector bounds](DEFER.md) · [Raw evidence](evidence/)

**Two detectors agree on every declared mechanism.** In 67 of 509 tested menus, an omitted fault can still imitate the designated rival on every installed test with one detector. The other detector separates the rival in one bit. The [worked example and proof](COVERAGE.md) show why more nominal episodes cannot reveal the difference to a controller seeing only the response table.

## Try the two detectors

The terminal experiment needs only the Python standard library. Run both commands from the repository root and buy measurement 7 in each.

```sh
python -m tools.netlists.lab --play --seed 101
python -m tools.netlists.lab --play --seed 101 --detector comparator
```

With the pin, the evidence supports `tie`. Three distinct faults and the healthy rival agree on the entire installed menu. With the comparator the same hidden fault supports `nominal`, meaning the original implementation, possibly faulty. A guessed label without enough evidence earns zero. The teaching round samples a rival or one of its impersonating faults if available. Reports are checked against every full-function class. This teaching distribution is separate from all reported scores.

Run `python -m tools.netlists.lab` to see the collision witnesses and the exact worst-case budget. A null budget means guaranteed identification is impossible. [`DetectorPair.archived()`](pair.py) exposes the common `declared` table and the expanded `single` and `nonlinear` tables. Its `planner` optimizes the binary implementation decision.

## A wrong verdict in three purchases

Run this from the repository root with Python 3.11 or later. The standard library suffices.

```sh
python -m tools.netlists example
```

The public library contains a healthy exact adder and fifteen possible faults. The apparatus answering the tests is actually a healthy approximate adder. The bundled seed-101 policy selects tests 6, 0 and 4. Answers 0, 1 and 0 leave just **`n_33` stuck low**. The certificate passes the library's verifier. The hardware has no such fault.

- Including the other implementation in the reader changes that same transcript to unresolved. Rows 12 and 16 survive. Test 5 separates them.
- A different strategy could have exposed the omission using only two purchases. Test 0 alone admits rows 3 and 12. Test 5 alone admits only row 7. The two readings together contradict all sixteen rows.
- A [last-purchase check](GUARD.md) replaces test 4 with a reading of pin 1 at input `(0,0)`. This isolates the healthy rival at the same budget. Three other named stuck cases would also trip that one-pin detector. A [two-pin check](READOUT.md) rejects every such confusion in the complete named fault model.

The inspector uses NumPy 2 and the saved Icarus streams. It selects actions from histories, then reveals the actual mechanism for audit.

```sh
python -m tools.netlists.trace
python -m tools.netlists.trace --guard
python -m tools.netlists.trace --truth 12
python -m tools.netlists.trace --id priority_encoder-parity-009 --role right \
  --truth 3 --policy oracle --budget 4
```

## Use the circuits in a new experiment

```python
from probefork import Oracle, Selector
from tools.netlists import Bench

bench = Bench("add8u_0FP")
case = bench.archived(0)
table = case.fixture.compile()
print(Selector(table).choose(table.full, 3))
print(Oracle(table).value(3).solved)

new_case = bench.draw(1007, matched=True)
family = new_case.fixture
family.check()
print(family.slot, family.left.compile().limits())
```

`Bench.draw(seed)` constructs a single-pin panel. Pass `matched=True` for a matched family with one parity-reading slot changed. The sampler builds the full external response library on first use. Keep a bench for multiple draws. It uses bounded rejection and raises `LookupError` if no valid menu is found. New draws have no split exclusions. The frozen study applies the [additional exclusion checks](PROTOCOL.md).

A `Case` provides the mechanism list for the experimenter. To run an agent use the ordinary [ProbeFork API](../../docs/api.md) and expose only the policy observation. The `LastCheck` [controller](controller.py) accepts a nominal table, a rival response vector and the constant nominal detector bit. Its `choose` method can replace an ordinary proposal with a last check at index `table.m`. Use it only with a validated detector.

To get a portable panel or family in JSON, run

```sh
python -m tools.netlists export --id add8u_5HQ-parity-023
```

### Gymnasium

After installing `.[gym]`, pass ordinary or matched panels directly to `ProbeEnv`. This example reconstructs the selector's table solely from the Gymnasium observation. It uses fresh draws, separate from the benchmark.

```python
from probefork import Selector, Table
from probefork.gym import ProbeEnv
from tools.netlists import Bench

bench = Bench("add8u_0FP")
pool = [bench.draw(seed).fixture for seed in (8801, 8802)]
env = ProbeEnv(track="select", pool=pool, budget=3)
obs, _ = env.reset(seed=41)
cols = tuple(sum(int(bit) << i for i, bit in enumerate(c)) for c in obs["predictions"].T)
table = Table(16, cols)
policy = Selector(table)
done = False
while not done:
    history = tuple((i, int(y)) for i, y in enumerate(obs["readings"]) if y >= 0)
    test = policy.choose(table.survivors(history), int(obs["remaining"][0]))
    obs, reward, done, truncated, info = env.step(test)
print(reward, info)
env.close()
```

The reference episode ends with an unresolved verdict and reward zero. For a matched sample pass `case.fixture.left` or `case.fixture.right` as a pool entry. The `base` panel has six measurements and needs `arm="base"`.

## Reproduce

The supplementary code and evidence live in the source checkout. They are independent of the installable core's runtime dependencies. The [frozen models](../../results/weights/) and [original dataset exclusions](../../results/datasets/) must remain present for full verification.

```sh
python -m tools.netlists hashes
python -m pip install -e '.[test,gym]' 'numpy>=2,<3'
python -m pytest -q tools/netlists
python -m tools.netlists check
python -m tools.netlists.portable
python tools/netlists/validate_transfer.py
```

`hashes` needs only the standard library. `check` validates the system, model, evidence and protocol digests. It checks the saved source simulations, rebuilds response classes and panels, recomputes exact optima and witnesses, then replays the policy decisions and statistical summaries. It uses the archived solver logs and paths. The optional `portable` replay resamples all accepted systems via the public API and compares the bundled Python selector with the saved seed-101 decisions. The standalone transfer validator uses direct response histograms to regrade every nominal path without importing ProbeFork. Re-running the solvers and inference requires the following complete rebuild.

For a fresh run install Icarus Verilog (`iverilog` and `vvp`), Yosys and a C++17 compiler. All five HDL sources are vendored, and all inference uses local checkpoints. Use an empty directory for the new evidence. A completed stage refuses to silently overwrite a result that disagrees.

```sh
python -m pip install -e '.[train,test]'
python -m experiments.native
(
set -e
out=work/netlists/recreated
for stage in pilot generate simulate equations readout instruments sweep reference \
             defer score layout tables risk guard expanded shift coverage compare
do
  python -m tools.netlists "$stage" --folder "$out"
done
)
```

The final `compare` checks content against the release, accounting for container metadata and platform-specific solver logs. The rerun must still produce all expected solver diagnoses. Equal controller decisions across other hardware or floating-point libraries are not guaranteed. A mismatch is reported.

The original run used Python 3.12.13, NumPy 2.5.5, Torch 2.15.0, safetensors 0.8.0, Icarus Verilog 14.0 development build `s20260301-1604-g5cbbda7f6-dirty` and Yosys 0.72+2 `3b0ab073e`. The inference job set one Torch thread and deterministic algorithms. The [archive guide](EVIDENCE.md) maps every saved result to its producer and explains the comparison checks.

## Scope and prior work

Adaptive hardware diagnosis has a long history, including [Gong & Chakravarty](https://doi.org/10.1109/ICCAD.1995.480010). Comparing fault functions and finding distinguishing test vectors are established tasks, for example [Veneris et al.](https://www.eecg.toronto.edu/~veneris/iscas4.pdf). Approximate circuits also have a distinct test-generation literature, including [Gebregiorgis & Tahoori](https://past.date-conference.com/proceedings-archive/2019/pdf/1018.pdf). [Gupta, Nagarajan & Ravi](https://www.contrib.andrew.cmu.edu/~ravi/adaptive-icalp10.pdf) study decision trees under expected test costs.

[Liu et al.](https://citeseerx.ist.psu.edu/document?doi=158933eaa36e589dffebf78fec3a9e022f23dfae&repid=rep1&type=pdf) explicitly address faults outside a dictionary in scan-based testing. [Naghshvar & Javidi](https://doi.org/10.1214/13-AOS1144) study the cost of active sequential hypothesis testing. These precedents matter when interpreting the scope of this contribution.

Here we fix a hard purchase budget, require sound positive certificates and expose exactly when a missing implementation can masquerade as a fault. The [timing argument](DEFER.md) and the [instrument substitution](SHIFT.md) concern one specified alternative and an explicit finite library. The five modules come from two sources. This experiment cannot estimate performance on arbitrary hardware, unidentified systematic errors or human laboratory practice.
