# How the hardware ground truth is checked

## Scope of a fault

Use the five [pinned modules and licenses](SOURCES.md). Inject one permanent zero or one at a named signal driver's output. This models all uses of that signal together. A stuck signal on one fanout branch, simultaneous faults, timing errors and unknown logic states lie outside this model.

| Implementation | Injectable drivers | Stuck cases | External functions including healthy | Ineffective stuck cases |
|---|---:|---:|---:|---:|
| Priority encoder, 16 inputs | 41 | 82 | 76 | 0 |
| `add8u_0FP` | 43 | 86 | 66 | 0 |
| `add8u_5HQ` | 19 | 38 | 29 | 4 |
| `mul8u_1JFF` | 176 | 352 | 353 | 0 |
| `mul8u_2AC` | 244 | 488 | 414 | 0 |

The [lowering](devices.py) admits the encoder's live `stage_valid` and `stage_enc` bits, computed scalar assignments in the arithmetic modules, and the outputs of their library cells. Pure input or output aliases and lowering-only intermediate gates are excluded. In the encoder the index into `stage_enc` is the physical bus bit within a stage. The physical encoder uses MSB priority. Its valid bit, encoded index and one-hot result are concatenated starting at bit zero. For arithmetic the input vector is `A + 256 * B` and the response is `O`.

The portable panel ties a seventeenth input high. Gate 17 copies it, so forcing this gate high represents health without changing a response. Parity measurements append ideal XOR gates outside the injected fault sites. All original hypotheses execute through ProbeFork's ordinary gate interpreter. The [enumerator](library.py) also evaluates all 65,536 inputs in parallel as the bits of large integers. It groups rows by the actual bytes of every output response. A digest summarizes a group after this exact comparison. The classes count externally distinguishable response functions before limiting the available measurements to a menu.

The unmodified `add8u_5HQ` and `mul8u_2AC` deviate from ideal arithmetic at 56,192 and 64,306 inputs. Their mean absolute integer errors are 3.548828125 and 24.53125. The original healthy functions remain the reference for those modules.

## Exhaustive local equation check

A whole-circuit comparison on healthy inputs might miss a wrong fault site or fanout. Instead [the Yosys fixture](equations.py) breaks the wires at every modeled driver. It gives the original RTL and the gate expansion the same input $x$ and the same freely chosen internal bit vector $c$. Each original computation still produces its driver value. All downstream loads receive the corresponding bit of $c$.

Write $f(x,c)$ for the vector of pre-intervention driver values and $g(x,c)$ for the primary outputs. A combinational miter asks whether any binary $x,c$ produce a disagreement between the RTL and the expansion on **either** $f$ **or** $g$. There are as many as 260 independent binary inputs in the largest miter. Yosys found no counterexample for any of the five modules. Replacing the first driver's equation in each expansion with constant zero yielded a counterexample on every module.

**Why this covers all input vectors and stuck polarities.** The expansion is acyclic. At each named driver in topological order, a forced site gets its prescribed value and every other site computes the corresponding entry of $f$. Equality of the local equations on arbitrary $c$ implies the same values in the source. Equality of $g$ then gives the complete output word. This induction depends on correct routing of the cuts. The simulator check below exercises the original unedited signal names and an independent elaborator.

The [miter records](evidence/equations.json) include the ordered cuts, fixture digests, exact solver commands and digest of each compressed log's uncompressed bytes. `python -BS -m tools.netlists equations` runs [Yosys SAT](https://yosyshq.readthedocs.io/projects/yosys/en/latest/cmd/index_formal.html) again on every positive and negative control. `-set-def-inputs` requires binary inputs. The counterexample logs intentionally record a failed equality proof. `-falsify` requires this outcome. These are rerunnable solver results. They require trusting Yosys and the fixture generator.

An initial compiler pass also elaborated the unused default four-input encoder before parameter substitution and warned about out-of-range indices in that unused instance. The released command defers elaboration until the 16-input parameters are known and rejects compiler warnings. All ten checks ran again with no warnings.

## Original-source replay

The [Icarus test bench](icarus.py) compiles an unmodified copy of each pinned RTL file. It first drives every input with no fault. It then uses `force` and `release` on the actual named signals. The stored stream contains 327,680 healthy words and 121,184 injected words across the five modules. These include a set of witnesses separating every pair of distinct full functions and every force required by the sampled panels. Any disagreement in an output word fails the check. An independent extractor verifies 104,960 declared bits, 5,248 alternate-implementation bits and all 382 detector/control comparisons.

Each `<module>.u32.gz` stores unsigned little-endian 32-bit words after decompression. First come the 65,536 healthy outputs in input order. Then come the forced responses in the exact order returned by `trace_order`. Each `<module>.rtl.json` gives the witnesses, counts and stream digest. The [two-pin study](READOUT.md) has its own all-signal force pass. The [additional sweep](sweep.py) also runs every named stuck case against every distinct installed menu stimulus in its module. Its separate `.sweep.gz` stream omits the repeated healthy prefix. The order is signal name, polarity, then integer stimulus, all ascending.

The solver comparison is exhaustive for the cut equations. Direct original-source simulation is exhaustive for healthy inputs and restricted to the disclosed vectors for stuck faults. These tests use independent simulators and separate mathematical checks in one workspace. They do not establish third-party replication or physical fabrication results.
