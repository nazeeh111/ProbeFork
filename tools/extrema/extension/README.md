# How many hypotheses are needed at minimum width?

Fix an integer $k\ge2$. Give the two arms the same number $N$ of equally likely hypotheses with distinct complete binary response words. The menus agree on all but one test after aligning rows. The old tests leave at least one unresolved pair, and either version of the changed test resolves every such pair. Labeled joint laws agree on each set of at most $k$ tests. On **every** indexed subset the two arms have the same multiset of cell sizes.

Use the [minimum width](../../../docs/minimum.md) of $k+3$ tests and allow $k+1$ unit-cost purchases per path. A policy certifies a row exactly when its terminal cell is a singleton. Let $n_k$ be the smallest $N$ for which the optimal adaptive counts differ. Let $b_k$ be the smallest $N$ for which adaptivity beats the best fixed subset in just one arm. The fixed optima agree by profile matching, so $n_k\le b_k$.

## Results

| Order $k$ | Value gap $n_k$ | Adaptivity helps in one arm only $b_k$ |
| ---: | ---: | ---: |
| 2 | 10 | 10 |
| 3 | 16 | 18 |
| 4 | 26 | 26 |
| 5 | 42–44 | 42–46 |
| 6 | 74–78 | 74–80 |
| 7 | 140–144 | 140–146 |
| 8 | 268–274 | 268–276 |

Only even counts are possible. The first three lines are exact by the [five- and six-test certificates](../README.md) and the [order-four exclusion and witness](fourth.md). Each interval gives lower and upper bounds. In particular, the constructions at order five leave open whether 42 rows suffice.

For $k\to\infty$, the [bounds](asymptotic.md) and [explicit families](construction.md) give

$$
n_k=2^k+2k-2\sqrt{2k}+O(1),\qquad
b_k=2^k+2k+O(\sqrt{k}).
$$

The bounds on $n_k$ differ by at most eight rows for $k\ge54$. The coefficient of any square-root correction for $b_k$ remains undetermined. The two families separate the adaptive counts by one, a probability gap of $1/N$. These statements concern binary response tables under the conditions above. They give no physical realization or lower bound on the probability gap independent of $k$.

The [basic proof](scaling.md) classifies small signed changes and shows why adding two auxiliary bits erases a minimum-volume gap when the common rows occupy one auxiliary word. [Sparse replication](sparse.md) gives a finite cutoff for a fixed seed and examples where larger changes preserve or create a gap.

## Reproduction

Run from the repository root with Python 3.11 or later and `c++` pointing to GCC or Clang. The C++17 programs use `__builtin_popcount` and `__builtin_ctz`. The Python code uses the standard library, [the local package](../../../probefork/oracle.py) and the [earlier finite tables](../README.md). No package installation is needed.

```sh
python3 -I -S -B tools/extrema/extension/reproduce.py
```

The [runner](reproduce.py) rebuilds six C++ programs, runs eleven Python checks and compares each complete output with its saved reference. It also compares the two enumerations layout by layout, checks the sparse counts by volume and compares the small-dimensional tree costs. Build products and new outputs go under `work/row-release/reproduction/`. For a single suite append `fourth`, `bounds` or `sparse` to the command. The latter two suites share a direct solver, which runs once in a full replay. Its largest table has $3^{16}$ partial assignments and uses about 164 MiB for the count pairs. For a quick witness-only check, see [the order-four instructions](fourth.md).

| Suite | Main checks | Separate implementations in this project |
| --- | --- | --- |
| `fourth` | [26-row witness](fourth.txt) and [24-row exclusion](twentyfour.txt) | [Explicit supports and live row sets](audit/recount.cpp) give [the same counts](audit/recount.txt) on all 21 layouts. |
| `bounds` | [Basic family](star.txt), [policy replay](verified.txt), [value family](clique.txt), [benefit family](strong.txt), [tree cost](lower_check.txt) and [threshold](threshold.txt) | [Integer arithmetic](audit/arithmetic.py) checks [the bounds](audit/arithmetic.txt). [Exhaustive tree costs](audit/cost.cpp) cover [dimensions 1–3](audit/cost.txt). [Symbolic recursion](audit/large.py) covers [six larger cases and 400 controls](audit/large.txt). |
| `sparse` | [Earlier witnesses](sampled.txt), [materialized tables](sparse_verified.txt) and [all matched five-test seeds](sparse_seeds.txt) | [An excess-loss recursion](audit/sparse_tally.cpp) checks [all volumes through seven auxiliary bits](audit/sparse_tally.txt). |
| `bounds` and `sparse` | The [direct solver](audit/direct.cpp) fills the lattice of partial assignments independently of the package Oracle. | Its [output](audit/direct.txt) covers all three families through $k=13$ and five sparse seeds through seven auxiliary bits. |

The independent programs use the same mathematical reductions. The asymptotic proofs are analytic. The exclusion at order four and the initial values in the sparse examples are computer-assisted. [Formal coverage](../../../formal/README.md) is documented separately.
