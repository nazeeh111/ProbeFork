# Unequal values and disjoint openings at minimum width

For every order $k\ge3$, both discrepancies can occur together with $k+4$ binary tests and $k+1$ purchases. The arms differ in one column, each has a uniform prior on distinct words, and labeled response counts match through order $k$. **Every fixed batch** has the same cell-size profile and identifies the same named rows. The best fixed count is two in both arms.

The [proof](../../paper/highstarts.tex) also gives a family in which both adaptive-to-fixed ratios approach the universal binomial upper bound in relative terms.

## Reproduction

Use Python 3.11+ from the repository root. No dependencies or solver are required.

~~~sh
python -BS -m tools.highstarts
python -BS -m unittest tools.highstarts.test_highstarts
~~~

The first command recomputes [checks.json](checks.json). Add `--print` to emit the recomputed data. The second command exercises the seed, the special one-bit extension and negative controls. For example, swapping two B readings within a doubleton preserves both supports but can break the agreement on which names a batch identifies.

## What is checked

- **Finite instances.** [construction.py](construction.py) generates the tables for $k=3,\ldots,8$. [check.py](check.py) partitions the actual row names for every fixed batch and compares the three conditions directly. Starting with singleton indicators, it maximizes the sum of child scores over every remaining test. It also checks the seed's prescribed second tests used in the proof.
- **Large orders.** [structure.py](structure.py) checks the local bounds on a nonzero slice, allowing either parity phase and either possible deletion on each side. It verifies the triples, marker parity, coverage, distinctness, capacity and exact deletion counts at $d=k-3$ equal to 6, 7, 14, 15, 16, 21, 32 and 48. It stores the formula predictions separately from the finite tree computations. The argument for arbitrary orders is mathematical.
- **Scope of the gain.** For $d\ge15$, write $p,s$ for the two block lengths and $T=\binom{p}{3}+\binom{s}{3}$. Every payload triple receives its own odd-parity marker on its side. An adaptive policy can collect all $2T$ retained rows in addition to its seed successes. A fixed batch omitting any extra bit can collect at most one pair, since its omitted triple determines the face. Thus the adaptive counts are $6+2T$ and $5+2T$. The gain over fixed testing grows cubically, while the arms themselves differ by one success. The population grows exponentially.

## Explore a case

~~~python
from tools.highstarts.check import inspect
from tools.highstarts.construction import rows
from tools.highstarts.structure import layout

print(inspect(3, list(rows(3))))  # All 128 batches on the 54-row seed
print(layout(15))  # 91 faces without building the 3,930,820 rows
~~~

Test bits are numbered from zero, least significant first. Each tuple yielded by `rows(k)` contains the complete A and B words on the same named row. Tests 0 through 5 are the seed's ordinary bits, the extra bits come next, and the replacement is last. The `different_budget_laws` field lists bit masks of fixed batches whose labeled counts first differ. The entries in `A` and `B` are certified counts for each prescribed opening. Use `layout(d)` for large orders since the full row list has exponential size.
