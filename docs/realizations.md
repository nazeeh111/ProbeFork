# Build an instrument from a decision problem

Two tasks can be matched more tightly than the randomly generated training families. The constructions below preserve the entire distribution of surviving counts for **every indexed batch**. They also agree on the individual outcome frequencies of all tests through a specified order. At order two, even the full two-test contingency tables agree. Test choices and their observed bits are still visible to the planner.

## Change a single capability

```sh
python -m probefork construct regret --device circuit > parity.json
python -m probefork compare parity.json --budget 3
python -m probefork solve parity.json --budget 3 --arm left
python -m probefork solve parity.json --budget 3 --arm right
```

Either upgrade makes every complete response distinct. The two best openings are different. With one opening rule that cannot tell which device is in use, even perfect adaptive continuation loses 1/14 of the possible resolutions on average. Either version can first be tried on a circuit, then rebuilt as a diffraction experiment. Omit `--device` to obtain a small aperture apparatus.

### All seed examples

These are measured outputs of the portable solver with default sizes. The last three integer columns count certified rows. Loss is the mean regret of always using a common opening with optimal continuation, with equal probability on both arms. Zero says that at least one first measurement is optimal for both. Subsequent choices can still differ.

| `construct` name | Rows | Tests | Budget | Best fixed | Left | Right | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `information` | 16 | 5 | 3 | 3 | 4 | 3 | 0 |
| `frontier` | 16 | 5 | 3 | 3 | 4 | 3 | 0 |
| `opening` | 12 | 5 | 3 | 5 | 6 | 6 | 1/24 |
| `switch` | 16 | 5 | 3 | 3 | 5 | 4 | 1/32 |
| `spectrum` | 10 | 5 | 3 | 6 | 7 | 6 | 0 |
| `feature-tie` | 12 | 5 | 3 | 3 | 6 | 6 | 1/24 |
| `regret` | 14 | 5 | 3 | 3 | 5 | 5 | 1/14 |
| `gap` | 16 | 5 | 3 | 3 | 5 | 3 | 0 |
| `joint` | 14 | 5 | 3 | 3 | 5 | 4 | 1/28 |
| `roots` | 12 | 5 | 3 | 5 | 6 | 6 | 1/24 |
| `six` | 16 | 6 | 4 | 10 | 13 | 12 | 0 |
| `benefit` | 18 | 6 | 4 | 14 | 15 | 14 | 0 |
| `six-roots` | 18 | 6 | 4 | 10 | 15 | 15 | 1/36 |

For the variant allowing one incorrect reading, see the three additional [error-tolerant families](tolerance.md#small-exact-maxima). The loss above concerns only noiseless certification. `objectives` compares optimal entropy, size and list guess costs on the same inputs.

### Larger orders

```sh
python -m probefork construct frontier --order 3 --cell-size 6 > packed.json
python -m probefork objectives packed.json --budget 4 --guesses 6
python -m probefork construct opening --order 4 --device grating > extended.json
python -m probefork compare extended.json --budget 5
```

- [Information](information.md) gives a simultaneous gap in posterior size, entropy and singleton certification. A single tree need not optimize all three.
- [Frontier](width.md) packs the [convex-cost witnesses](convex.md) into the smallest possible number of binary probes. At the minimum width for a list of six guesses, a gain of 1/24 in optimal list success is attainable.
- [Opening](../tools/openings/README.md) forces different literal first tests at every order. The avoidable loss has order $1/k$. It uses a separate construction.
- For the other seeds, [parity lifting](hierarchy.md) raises the matching order by one per additional share. This preserves the adaptive success fraction at the lifted budget. At higher orders a common auxiliary purchase can be optimal in both arms. The [restricted policy theorem](../paper/theory.tex) concerns the first test that consumes an original decision, which can be later.

The explicit constructions grow exponentially in order. A proof for arbitrary order does not imply that large expansions fit in memory. Use the analytical formulas or small examples first. The small aperture dictionary covers eight ordinary tests plus three alternative settings. For wider problems choose `--device grating`.

## Why the devices are executable

The [compiler](../probefork/realize.py) accepts a bit table whose final three columns represent the two possible last readings and the control. `realize` returns four panels. For each one it reruns the forward model and compares every prediction. The experimental agent sees one panel only.

**Parity circuit.** One gate per candidate buffers its input through a shared enable. The fault is a specific buffer stuck at zero. Drive the desired bit column onto the inputs, set enable to one, and include the parity of the healthy inputs in the XOR tree. With a single missing signal, the output equals the bit at that position. Reading a different input vector changes exactly one experimental action.

**Aperture array.** All masks use eleven open sites on a 5 × 5 grid. At a common detector, changing the reference beam exposes different phase information. The [dictionary](../probefork/data/apertures.json) stores an actual mask for all 2,048 joint patterns of eight ordinary detectors and three reference choices. The [independent interpreter](../tools/optical_replay.py) expands all ray pairs and their displacements to compute the power.

**Grating.** For each measurement set aside four nonoverlapping stripes. Integer quarter-period translations select the phase of each stripe. Orthogonality of the finite Fourier sum cancels the other measurement stripes. The three reference settings on the last channel share one set of stripes. [The derivation](../paper/proofs.tex) shows why the construction scales beyond the small dictionary.

These are deliberately engineered realizations. They establish that the tables are attainable under the ideal equations. They do not establish how often the effects occur in manufactured chips or optical equipment. The main training systems use [random gate logic](circuit.md) and the held-out optical evaluation uses [independently sampled mask geometries](optics.md).

## Check both forward models

```sh
python -B -S -m tools.check_feature_tie
python -B -S -m tools.check_instruments
python -B -S -m tools.check_instruments --verilog
python -B -S -m tools.check_feature_tie --verilog
```

The last two commands require `iverilog` and `vvp` on the search path. The [saved comparisons](../results/audit/instruments.jsonl) and [feature example](../results/audit/census/feature-tie.json) were run with the external logic simulator.
