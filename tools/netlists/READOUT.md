# The same two wires can hide or expose a missing implementation

A test bench is configured for an unsigned byte adder. It considers a healthy implementation and every named stuck signal in that adder. At input $(0,0)$ it predicts four possible observations of the two least significant output pins with the following counts, using least-significant bit first in the integer value.

| Observed integer | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Healthy exact adder and all 86 stuck cases | 83 | 1 | 3 | 0 |
| Healthy approximate adder | 0 | 0 | 0 | 1 |

An observation of 3 therefore excludes every candidate on the first row. But either output bit alone can give the apparent fault a familiar explanation. **One AND of the pins detects the alternative. No single parity reading can do so, even with arbitrary output pins and input stimulus.** The claim is limited to the stated stuck-signal library.

Now change only the input to $(12,12)$. Every one of the 87 modeled mechanisms gives the **same two bits as before, row by row**. The approximate adder gives 1, which now admits a modeled explanation. No function of those two pins at this input can always distinguish the alternate circuit. Without considering this rival, even a designer with the full nominal response table cannot see the difference in the two stimuli's usefulness for testing the model.

## Four finite cases

Use the complete [source library](SOURCES.md) of each declared design, before subsampling, including all aliases. Withhold the *other* healthy implementation of the same arithmetic operation. The decision problem is to distinguish that one alternative from membership in the declared library. It is a binary question, independent of whether a specific stuck signal can be isolated. A pin query or an XOR of output pins at one stimulus costs one bit. For the nonlinear extension allow one fixed comparison of the low two pins at that same stimulus.

| Declared module | Cases | Diagnostic input $(A,B)$ | Control input $(A,B)$ | Low-pin counts 0, 1, 2, 3 on both inputs | Withheld low value, diagnostic / control |
|---|---:|---|---|---|---|
| `add8u_0FP` | 87 | (0, 0) | (12, 12) | 83, 1, 3, 0 | 3 / 1 |
| `add8u_5HQ` | 39 | (0, 0) | (1, 0) | 0, 3, 2, 34 | 0 / 1 |
| `mul8u_1JFF` | 353 | (3, 1) | (19, 5) | 0, 3, 1, 349 | 0 / 1 |
| `mul8u_2AC` | 489 | (3, 1) | (0, 0) | 487, 1, 1, 0 | 3 / 0 |

In each case the diagnostic observation is absent from the modeled support. The control observation is present. The full vector of nominal two-pin predictions is unchanged between stimuli. The separating one-bit function is AND when the missing value is 3, NOR when it is zero. Reading the two pins separately succeeds in two purchases. Even if a controller can choose any input vector, it needs two purchases if confined to affine functions of these two output pins.

## Why one affine reading fails

The property used here is elementary. Take a deterministic combinational network and a set of output bits driven by distinct signal sites. Include the healthy design and both polarities of a stuck fault at each of these drivers. Given any stimulus and a nonempty XOR of the selected bits, choose its topologically last selected driver. Forcing its value to the complement of the healthy value flips that bit. Causality leaves all the earlier selected bits unchanged. The XOR now attains both binary values among the declared hypotheses. Complementing the result changes nothing. A constant function cannot distinguish anything. Thus **every single affine readout** admits the withheld implementation's result under some declared hypothesis. A randomized one-test strategy cannot guarantee success either.

[The checker](readout.py) verifies the order of the lowered gates, the distinct driver sites and the inclusion of each fault in the [original modules](rtl/). The property applies to the two low pins in all four cases and to the *entire* output vector in the first three. In the fourth, `mul8u_2AC` directly connects `O[2]` to input `A[5]`. No injected internal fault alters it. At $(32,0)$ that single pin returns one on every declared row and zero on the exact multiplier. At $(36,1)$ it remains one throughout the declared library but the exact multiplier now also returns one. The unrestricted affine minimum is one in this case. This exception illustrates the dependence of a lower bound on precisely which sites can fail.

The argument applies to affine functions of one response word. It does not preclude processing multiple stimuli with a stateful or nonlinear tester, using other signals or declaring a different class of possible faults.

## How frequent is the paired stimulus pattern?

This is a post hoc finite calculation prompted by the [sampled-library experiment](PROTOCOL.md). For each of the 65,536 stimuli, form the vector of predicted low two-bit responses across every declared row. Partition stimuli by equality of this entire vector. Within each group count how many times the held-out healthy implementation gives a response absent from the vector (diagnostic) and how many times it gives one present (control). A group containing both supplies an ordered pair for each choice of a diagnostic input and a control. The two-bit counts above were checked separately against Icarus. Exhaustive counts below use the bit-parallel evaluator.

| Module | Input groups | Mixed groups | Diagnostic inputs | Ordered diagnostic/control pairs |
|---|---:|---:|---:|---:|
| `add8u_0FP` | 6 | 4 | 16,384 | 4,128,768 |
| `add8u_5HQ` | 5 | 5 | 16,384 | 274,071,552 |
| `mul8u_1JFF` | 7 | 7 | 10,752 | 64,618,496 |
| `mul8u_2AC` | 70 | 66 | 10,752 | 100,743,168 |

Every diagnostic stimulus in these four cases has at least one matching control. These are exact counts on four selected circuits with one specific omitted design each. The large number of pairs does not create independent evidence about other hardware. The construction knows the rival's response function. It tests a specified failure of the candidate library.

## Evidence and replay

The [source force records](evidence/readouts.json) contain every observed complete output word at the listed stimuli, with the healthy response first and then each named signal in lexicographic order, stuck low then high. A stimulus integer is `A + 256*B`. The [census](evidence/stimuli.json) records the membership counts. From the source checkout, with Icarus Verilog installed, run

```sh
python -BS -m tools.netlists readout
```

The simulator compiles the unmodified modules and forces named nets through the test bench. It compares every output word with an independently evaluated gate expansion. The [archived check](README.md#reproduce) also works without a compiler.
