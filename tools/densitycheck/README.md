# Finite checks for the count difference at budget k + 1

The [density proof](../../paper/dense.tex) constructs a sequence with
$(N,V_A,V_B)/2^k$ tending to $(9/2,4/3,2/3)$. The [first-horizon bound](../../paper/first-horizon.tex)
makes $2/3$ the supremum of the count difference divided by $2^k$.
The difference in certification probabilities along this sequence tends to $4/27$.

These checks exercise the finite identities, including the [interpolation lemma](../../paper/mixture.tex).
The growing-order probability bounds and the argument covering all adaptive policies
use the proofs in the paper.

## Run

Use Python 3.11 or later from the repository root. The checks use the standard
library and run without a network connection or generated data.

~~~sh
python3 -BS -m tools.densitycheck
python3 -BS -m tools.densitycheck --print
python3 -BS -m tools.densitycheck --only mixture
~~~

The first command regenerates all six sections in memory and compares them
with [checks.json](checks.json). The second prints those results as JSON.
Use `--only` with `population`, `local`, `address`, `labels`, `explicit` or `mixture`.
A failed identity or reference comparison gives a nonzero exit status.

## One population, all three fixed matches

[population.py](population.py) uses seven address bits, a two-bit payload
$(z,v)$ and order nine. The first six address indices carry the fixed lists
$B=(0,1)$, $I=(3,4)$, $j_G=2$ and $j_L=5$. Index 6 selects L on zero
and H on one. Inside H, parity on B gives G or W. The syndrome is address
bit 1 and $g_0(z)=z$. The shift flips the indicated B bit of the own copy.

This reduction sets $n=2$ and uses a single marker bit. All addresses are
kept. There is no change in selected positions across the cube, so the
extra boundary sites for changing address majorities are absent. The two
other repairs complete the W pairs and add the flag doubletons. Unused
constant columns are omitted.

| Bit indices, starting at zero | Reading |
| --- | --- |
| 0–6 and 7–13 | Address copies a and b |
| 14, 15 | Raw bits z and v |
| 16–18 | Flags in displayed order |
| 19–22 | h, t, indicator and marker in the G group |
| 23, 24, 25 | h in the two I groups and the L group |
| 26 | Replaced test e |

The base population has 2,432 names and the completed population has 3,136.
Reading $e=i$, the own address for $i$, then $(z,v)$ on L or $(t,Y)$ on H
scores 576 in A and 320 in B before the repairs. Afterward the same policy
scores 512 and 256. **These are scores of a prescribed policy.** The finite
optima of this 27-test example have not been computed here.

The check covers every fixed batch by partitioning the masks into four disjoint
cases. A mask selects a test when its bit is one.

| Masks | Coverage argument |
| ---: | --- |
| 67,108,864 | Omit e. The complete ordinary readings agree by row. |
| 64,869,376 | Include e and miss a raw position. The verifier checks all 2,304 P parity pairs. This covers every remaining batch of size at most nine. |
| 2,177,280 | Read e and every raw position, but a flag, indicator, side bits or doubled address readings separate P and R. In each ordinary cell the two e counts agree or swap. |
| 62,208 | Compare profiles directly on 3,456 representative masks for the 2,112 H rows. Each represents 18 masks. |

For the last two cases the measured selector already separates the classes.
Only H can have a cell meeting both kinds of singleton. Every R differs
between copies at $j_G$ and one index in B, has all flags and the indicator
set, and has complementary $h,t$. These facts restrict the masks where a
P and an R can meet. On H, indices 5 and 6 have identical copies and the
L group is zero. Their three copy choices apiece and two choices for the L
group yield the factor $3\cdot3\cdot2$. The code verifies the identities
used in this grouping.

For **named** successes the [mixed-cell criterion](../../paper/named-proof.tex)
applies to every mask. A doubleton supplies its own color. For each singleton
and each opposite site the verifier intersects sets of doubletons agreeing
on all common bits. It checks 630,784 such requirements.

Each negative control projects the altered and repaired populations directly
at the same mask.

| Removed or altered evidence | Mask | Detected failure |
| --- | ---: | --- |
| W completion | 67158143 | Cell-size profile |
| Unchanged flag doubletons | 131727231 | Named successes |
| One P reading restored to the opposite menu's value | 67108864 | Labeled count |

## Local paths, projections and labels

[local.py](local.py) projects the six bits $a_j,b_j,h,t,v,e$ in each class.
There are 34 singleton projections per parity phase with a primary reading.
Allowing a missing exterior bit introduces both phases. None of the 57
subsets of at most four readings isolates a raw row in any class.
The check also compares 216 ordered path pairs in L and 432 in W which
would compete for the same projected input. In each case the doubleton
path forces a purchase of e on the other row too. Removing E at no cost
creates 28 spurious G projections with e and a primary reading.

[address.py](address.py) separately enumerates 16,384 U rows with $n=4$,
ten address positions, $B=(0,1,2,3)$, $j_G=4$ and offset 1. The two
one-bit majority blocks give $g_0(z)=z$. The marker uses a transposition
at odd weight. Each marker pair occurs once per label and own address.
In W the raw multiplicity per label, address and payload is **zero in
6,144 cases and four in 2,048 cases**. This checks the distinction between
the two payload orders. The script verifies 64 identical groups indexed by
the exterior bits and $v$, then tests 32 fixed and 32 adaptive copy rules
on their common projection. The adaptive rules flip the next copy choice
when the parity of earlier replies is odd.

[labels.py](labels.py) uses prime 47, $n=4$, 42 modular power sums and
12 specified majority vectors. It exercises all four offsets, the repeated
position fallback and 12,288 assignments of selected bits. A separate
small exposure experiment uses seven three-bit blocks. Starting at a guess
for the first residue, each answer advances one or two blocks. The script
compares direct majority enumeration with convolution for all 224 guessed
transcripts. The correct guesses partition the address space. Missing
the block two positions ahead has probability $247/1024$ with actual advice
and $1/4$ with an independent residue. The verifier checks the absolute
error bound using joint probabilities.

## Permutations and interpolation

[explicit.py](explicit.py) checks fields of sizes 4, 8 and 16. For affordable
enumeration the auxiliary field for the powering list is also of size $Q$.
The verifier compares every nonconstant binary character sum with $Q$
times its polynomial root count. For the two uniform shears it checks the
first-shear orbits and the bilinear identity on **every ordered pair** of
a basis of the mean-zero image. This includes cross terms and verifies the
squared contraction bound $1/Q$ at these sizes.

[mixture.py](mixture.py) uses two 24-row seeds. Four sites are changed
doubletons in one seed and unchanged singletons in the other. The smaller
boundary construction gives 28 rows. The verifier projects every batch of
the seeds, boundary and 104-row mixture. Replacing the boundary by an
abrupt switch changes named successes at mask 767. A separate path on the
[six-test seed](../../paper/named-proof.tex) shows why the tape simulation
must truncate a branch that would spend four old tests with a budget of three.

An exact decision-tree recursion gives optima $(4,4)$ at order two for
each seed and $(20,20)$ at order four for the mixture. The normalized counts
are therefore 1 and $5/4$ respectively. The interpolation result concerns
the limit as the number of additional bits grows.
