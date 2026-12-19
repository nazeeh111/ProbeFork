# Circuit diagnosis

**Which input should you try first if the repair bench can read one more wire?** In the [four-to-one multiplexer](../examples/circuit/mux.json), changing the input for the extra reading switches the unique best first experiment. Both options read the same internal wire. Both separate exactly the same faults, and every pair of readings has the same joint distribution.

## Reproduce the example

Put Icarus Verilog (`iverilog` and `vvp`) on `PATH`. From the repository root, run the [standalone checker](../tools/verilog_replay.py) with Python 3.11 or newer.

```sh
python -I -S tools/verilog_replay.py examples/circuit/mux.json
python -I -S tools/verilog_replay.py --verilog examples/circuit/mux.json > mux.v
iverilog -g2005 -s replay -o mux.vvp mux.v
vvp mux.vvp
python -m pytest -q tests/test_verilog.py
```

The first command returns four matrices. A row is a candidate fault and a column is one measurement. The next three commands expose the testbench and run it directly. Each printed line is one column with fault 0 on the left. The first eight lines are shared. The last three give the additional measurements in left, right and control order. All indices start at zero.

The design uses three two-to-one selectors. For inputs $a,b$ and select bit $s$, each cell computes

$$
a \oplus \big(s \land (a \oplus b)\big).
$$

Inputs 0–3 hold the data. Bit 4 selects within each pair, and bit 5 selects between pairs. A healthy circuit returns the selected bit on wire 14. For example, input 21 is `010101` in binary. The address `01` selects data bit 1, which is zero. Fault 2 reconnects the second input of gate 6 to data bit 2. The same input now returns one. The tests exercise all 64 inputs on the healthy selector and its twelve distinct faulty variants.

## A change of stimulus

The bench has eight output tests. In each upgraded panel there is one additional test, probe 8, reading wire 12. Choose up to three tests adaptively. A run succeeds when the observations establish the entire set of faults that agree on **all** available tests. A correct certificate may name several faults. Under a uniform prior the optimum is the number of successful fault rows divided by twelve.

| Panel | Input for wire 12 | Response classes | Best first probes | Success |
| --- | ---: | ---: | --- | ---: |
| Base | — | 9 | 4, 6 | 10/12 |
| Left | 59 | 10 | 2 | 8/12 |
| Right | 26 | 10 | 4 | 8/12 |
| Control | 21 | 9 | 2, 4, 6, 7, 8 | 10/12 |

Faults 0, 3, 7 and 11 share the base signature `00010110`. Either refinement splits them into the pairs {0, 3} and {7, 11}. An observation sequence that previously certified all four can now be insufficient. The control preserves that class. Holding the original nine classes as the target would always allow an investigator to ignore the added instrument.

The [tests](../tests/test_verilog.py) enumerate decision trees over the response rows and compare against the exact planner. For each forced first measurement, the number of certified faults with optimal continuation is

```text
probe     0 1 2 3 4 5 6 7 8
left      6 5 8 4 7 5 7 7 6
right     6 5 7 4 8 5 7 7 6
```

If an investigator must choose the same distribution over first probes on both arms, the largest possible sum is 15. Even with optimal continuation, the mean success on equiprobable arms is at most 15/24, a shortfall of 1/24. The restriction applies to strategies using only the shared one- and two-test distributions and resolution partition. The full matrices distinguish the arms. For example, probes (2, 4, 8) all return zero on four left rows and three right rows.

This small selector was designed separately from the generated circuits. We searched its single-pin faults and input settings for a matched example with disjoint optimal first choices. It establishes existence. It cannot estimate the frequency of such cases in a sampled population.

## Read the netlist

The public panel contains an apparatus, candidate list, measurements and bit polarities. The apparatus numbers primary wires from zero, then assigns consecutive wire numbers to the gate outputs. A gate `["xor", a, b]` reads two earlier wires. The other supported gates are `and` and `or`. The designated external output is `out`.

* A stuck fault forces wire `site` to the integer bit `stuck` at every fan-out.
* A wiring fault changes only input `pin` of the gate producing `site`. Pin 0 is the first operand. The replacement `source` must be an earlier wire.
* A measurement drives the primary inputs from `vector`, with wire 0 as the least significant bit, and reads `wire` after settling. The public `invert` bit complements that reading when set.

| Generated mode | Circuit | Fault library |
| --- | --- | --- |
| `train` | Eight inputs feeding shared logic, ten two-gate cells and a parity tree | Single gate output stuck at 0 or 1 |
| `mechanism` | Same circuit construction | One gate input reconnected to another earlier wire |
| `structure` | Five-bit ripple-carry addition with permuted input pins, then parity over the sum and carry | Single gate output stuck at 0 or 1 |

The [generator](../probefork/domains/circuit.py) compares complete external truth functions, excluding healthy behavior, repeats and functions with fewer than 1/16 of either output bit. It draws base tests from the output and candidate upgrades from internal wires. A restricted menu can still leave faults indistinguishable. A certificate applies to its finite menu and listed faults. The model assumes noiseless combinational logic and makes no claims about clock timing, transient hazards or measured hardware.

## Audit an archived cohort

```sh
python -I -S tools/verilog_replay.py --check path/to/circuit.jsonl.gz
```

The checker accepts single JSON objects and streams of `.jsonl` or `.jsonl.gz` records. Use `--jsonl` for another filename. A bare panel returns `rows`. A compact family returns `base`, `left`, `right` and `control`, with each extra measurement inserted at the stored `slot`. [Catalog](../experiments/catalog.py) records wrap their mechanisms in `family` or `panel`. The latter uses the output key `random`.

With `--check`, each archived column is a packed integer whose bit $i$ predicts fault $i$. The checker compares every bit, exits nonzero on disagreement and reports the failing line, arm, fault and probe. A successful summary counts all panel entries, including shared measurements each time they appear. A family requires just one simulation of the base plus its three additions. The mode checks responses only. Use the catalog verifier for the matching and cohort constraints.

The checker imports only the Python standard library. It emits fixed Verilog primitives, instantiating a separate circuit for each fault. It checks gate and wire indices, vector widths, fault sites, polarities and insertion slots before simulation. It rejects missing or nonbinary readings. The standalone limits are 32 primary inputs, 256 gates, 64 hypotheses and 2,048 measurements per simulation. The [tests](../tests/test_verilog.py) compare complete candidate measurement banks with both the generator's packed truth tables and scalar execution, and verify sum parity on all 1,024 possible inputs to a generated adder. Simulator-dependent tests skip when Icarus is unavailable.
