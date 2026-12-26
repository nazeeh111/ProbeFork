# Fewer spare tests change what must be disclosed

Suppose there are $m$ tests and $h\ge3$ purchases. We want the optimal count, the least cost at that count and a policy attaining both, using only the [reported statistics](THRESHOLD.md), additional bits fixed before the first purchase and raw answers. A separate reader names the target.

The table gives the sharp worst-case number of additional bits per batch under a local code. Bits on batch $J$ use the counts on that batch and the common initial reports. Their locations and widths can be computed from the reports before transmission. Addresses or silence cannot transmit uncharged information. The reports give labeled counts through $h-1$ and each $h$-batch's winners grouped by every $r$-subset of its tests.

| Available tests | $0\le r<\lfloor h/2\rfloor$ | $\lfloor h/2\rfloor\le r\le h-2$ | $r=h-1$ |
|---|---:|---:|---:|
| $m=h$ | 0 | 0 | 0 |
| $m=h+1$ | 1 | 1 | 0 |
| $m\ge h+2$ | 2 | 1 | 0 |

All examples at the stated minimal widths use nonconstant tests, uniform names and distinct full words. At greater widths constant tests can be added. No assumption is made that named diagnoses or profiles on larger batches agree. [The checker](width.py) computes exact values and tests the obstructions for every split size through $h=8$. Run `python -BS -m tools.batchcheck.width --check` to compare against [the receipt](width.json).

## Why the distinction matters

With one spare test the best **count and cost** for every first action follow from the initial labeled counts alone. The controller can nevertheless need information to choose a last test. In the example two instruments each permit perfect diagnosis. Even with a separate informed reader a single common policy gets exactly half the cases at best. Complementing one detector, while preserving every fixed diagnosis by name, suffices for this gap.

With two spare positions even the [optimal count alone](SCALAR.md) can require two bits. Three instruments with the same reports have success probabilities of 1/4, 3/16 and 1/8. Giving all other full-length batch counts still leaves this uncertainty. In [another example](SPARE.md) two instruments with equal optimal counts require different first tests to minimize expenditure.

Run both the bit-mask recursion and the separate ternary-state solver from the repository root.

~~~sh
python -BS -m tools.batchcheck.width --check
python -BS -m tools.batchcheck.scalar --check
python -BS -m tools.batchcheck.offsets --check
python -BS -m tools.batchcheck.spare --scratch work/native --check
~~~

The [second receipt](spare.json) includes 225 evaluations and every ordered split into two parity groups through budget ten. The one-spare bit-mask calculation uses the two supports in ordinary word order. Aligning names by complementing a single parity input, as in the proof, preserves all counts and gives the stated one-change version.
