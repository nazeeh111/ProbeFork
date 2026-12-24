# The additive gap at the first unmatched order

The [proof](../../paper/deadline-tight.tex) gives a sequence with uniform rows, one changed test, equal named successes and cell-size profiles on every fixed batch, and equal labeled counts through order $k$. With $k+1$ purchases the optimal certification rates tend to $1/2$ and $1/3$. Combined with the [strict finite upper bound](../../paper/first-horizon.tex), this gives a supremum of $1/6$. The proof also gives $N\ge 8g-2^k$ for a positive optimal count difference $g$.

## Reproduce the finite checks

Use Python 3.11 or later from the project root. All dependencies are in the standard library.

~~~sh
python -BS -m tools.tightdeadline
python -BS -m tools.tightdeadline --raw
~~~

The first command recomputes and compares [checks.json](checks.json). The second adds direct projection onto all 65,536 batches containing the changed test on the small example. Add `--print` to emit the recomputed JSON in place of the comparison.

## What is verified

- [labels.py](labels.py) evaluates the explicit majority and residue map at primes 3, 5 and 7, trying every majority vector on constant blocks. For prime 7 it counts the preimages of every residue for all 16,806 nonzero coefficient vectors and compares three conditional character products by exact integer convolution. It checks all 512 majority vectors for $Z$ at $d=q=81$.
- [local.py](local.py) checks the single-site argument in the finite refinement on four ordinary bits. It generates the 16 local words and tests every permitted projection. It checks 22 possible ordered certification paths outside the separately bounded pair and 12 potential collisions between assignments. It compares the exact probability weights for 632 fixed collections of tests at the third charge. Of these, 255 read both copies of a control index. Each needs the factor $1/2$.
- [example.py](example.py) contains a 17-test example with $d=2$, $q=3$, and order 5. It prescribes one matched edge between 0 and 1. Addresses 2 and 3 use groups 0 and 1 respectively. The single auxiliary bit $y$ supplies the low bit of both the other address and the payload prefix. This small choice exercises the construction with affordable exhaustive projections. The explicit asymptotic majority maps are checked separately.

The base policy on this 96-row example certifies 48 names in A. The marker doubletons and parity completion enlarge the table to 184 rows. Each ordinary batch induces a partition of row names. Two distinct sites are separated exactly when the batch intersects their bitwise XOR. The default check encodes this relation for each distinct XOR and carries the multiplicity and a minimum-size batch for each partition. There are 35,136 partitions. The smallest batch determines whether to check labeled counts through order 5. Named singleton sets and profiles are checked on every partition with $e$ included. All 65,536 batches omitting $e$ agree by row.

## Negative controls

These run with the default check. Bit zero is least significant. The example packs $a,b,p,h$, then marker and auxiliary groups in order, and finally $e$. A mask selects the indicated test bits.

| Change to the small table | Batch mask | Failure detected |
| --- | ---: | --- |
| Omit the parity completion of the D sites | 65651 | Profile |
| Omit the unchanged marker doubletons | 129535 | Named successes |
| Change a P reading back to the opposite menu's value | 65536 | Labeled counts |

The verifier also checks that a constant polynomial can exceed the five-preimage bound and that one bit flip can change $Z$ at majority margin one. The proof excludes constant characters from the estimate and uses one-flip stability only on regular inputs.

## Scope

The small table checks the fixed matches and the stated strategy. No table at asymptotic size is enumerated. The uniform estimates for adaptive exposures, the accounting on all decision trees, and the limit in $k$ use the mathematical argument. The width consequence allows any additive width allowance tending to infinity. A fixed allowance is outside that conclusion.

## A larger population can hide a larger count difference

An [intermediate construction](intermediate.tex) reaches a difference approaching two thirds of $2^k$ diagnoses. Its population approaches $(14/3)2^k$, so the rate gap there is only one seventh. The [stronger sequence](../../paper/dense.tex) reaches the same count limit at density $9/2$, giving a rate difference tending to $4/27$. The [population comparison](../../paper/density.tex) bounds all intermediate sizes.

~~~sh
python -BS -m tools.tightdeadline.large
~~~

The [additional checks](large.py) verify the assignment of successful paths under both orientations on each menu. They check that any three selected linear forms still look like independent fair bits given any one majority. At 7, 8, 10, 15, 16 and 17 output bits the check runs over every majority word.

The [finite record](large.json) includes a reduced example with order five, 17 tests and 320 names after correction. The two address classes have prescribed edges and a two-bit auxiliary word replaces the full signal construction. In addition to checking all 65,536 subsets containing the changed test, the script computes exact six-purchase scores. The prescribed policy gets 32 and 24 diagnoses. **Both optima are 56** and all 17 forced-opening scores agree. This control is a reason to distinguish a policy comparison from a proof about optimal trees. See also the [three-class and padding checks](padding.md) and the [odd-size controls](../oddprofile/README.md).
