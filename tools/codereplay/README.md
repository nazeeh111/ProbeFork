# Independent check of communication costs

Can a batch report less information while leaving the optimal experiment unchanged? This implementation starts from the released binary response supports and a measurement budget of three. It reconstructs **every compatible support** for each public report, then finds shortest local messages. It uses a column-extension search and enumerates partitions of the possible local states. It imports neither the [original solver](../../probefork/coding.py) nor the simulator.

[Reconstruction receipt](evidence.json) · [Original records](../codecheck/results/) · [A case that defeats pairwise checks](POLICY.md) · [Local information theorem](../batchcheck/THRESHOLD.md)

## What was checked

The public report contains labeled counts of every pair of tests and the number of singleton names on every triple. At resolution $r$, the latter counts are grouped by all patterns on each $r$-subset within that triple. A local encoder may see only this report and the counts on its own triple. All positions and lengths are fixed by the report before measurements. The cost is the **sum** of the further message lengths. All possible hidden names within an instrument have distinct complete words and equal weight. The controller maximizes the number identified, then minimizes total purchases including misses. A separate reader knows the instrument.

| Example at $r=0$ | Compatible supports | Distinct vectors of triple tables | Distinct forced opening vectors | Initial decoder bits | Minimum for count alone | Minimum for all outputs together |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five tests, 16 names | 8 | 7 | 7 | 9 | 4 | 4 |
| Six tests, 24 names | 699 | 633 | 4 | 16 | 5 | 5 |

The initial [decoder](../../probefork/batches.py) treats each triple separately. The minimum instead accounts for the requirement that all triples describe the same full instrument. The compatible supports include possibilities outside the example families. Even the scalar price here can exceed the two bits needed if only one triple varies.

| Population | $r$ | Initial decoder | Count | Count and cost | Forced openings | Policy | All together |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Five-test census](../../probefork/data/strict.tsv.gz) | 0 | 2509/464 | 195/464 | 231/464 | 311/232 | 5/4 | 159/116 |
| Five-test census | 1 | 27/232 | 0 | 0 | 7/464 | 7/464 | 7/464 |
| [Six-test census](../../probefork/data/named.tsv.gz) | 0 | 1489/198 | 5/99 | 73/198 | 35/33 | 19/18 | 35/33 |
| Six-test census | 1 | 14/99 | 0 | 0 | 1/33 | 1/33 | 1/33 |
| [Seven-test challenge](../../probefork/data/seven.tsv.gz) | 0 | 971/96 | 145/192 | 61/64 | 19/12 | 263/192 | 19/12 |
| Seven-test challenge | 1 | 13/8 | 11/32 | 17/48 | 127/192 | 125/192 | 127/192 |

These are exact mean bit counts over both arms, using the census multiplicities or one per seven-test pair. Each report is priced against **all** supports consistent with that report, regardless of how the examples were selected. Forced openings includes the price of a prescribed first measurement. Policy requires a single tree attaining both the optimum and least expenditure. All together requires all numerical answers and such a tree. At resolution two, no extra bits are required on any of these reports. None of these comparisons charges for publishing the report or computing the code.

The checks cover 22,101 records across four groups and three resolutions. Including repeated reports, there are 42,300 compatible support occurrences, 41,822 distinct triple-table vectors counted within records and 836,020 candidate positions on those supports. Repeated records are computational coverage. They do not supply independent statistical replicates.


## Short certificates for the two examples

Index tests from zero. Write $a_{ijk}$ for the number of names giving three positive readings on the indicated triple. This number and the public pair counts fix the triple. Here are two valid local codes, with all possible messages and their common policy indices recorded under `examples` in the receipt.

* **Five tests.** Send $a_{012}-1$ in two bits. Send one bit each for $a_{024}=2$ and $a_{124}=2$.
* **Six tests.** Send the index of $a_{012}$ in $(0,1,4,5)$ in two bits, indexing from zero. Send one bit for $a_{015}=4$ and one parity bit each for $a_{235}$ and $a_{245}$. In the receipt the first parity bit is one on even values, the second one on odd values.

Each listed field must contribute. For each triple the receipt gives pairs of supports matching **every other triple** with divergent scalar answers. Bit $x$ of the hexadecimal support code records the presence of response word $x$, with test zero least significant. For example, on five tests the codes `69699e07`, `96699e07` and `96969e07` require different count responses, with just triple 012 varying. For six tests, the local states $0,1,4$ at 012 are pairwise incompatible, each edge witnessed separately. At least three symbols are needed on 012 in each example. Each other listed field has an incompatible pair and needs at least one bit. The two displayed codes attain the respective sums and also transmit enough for an optimal policy and the forced values.

The `local_witnesses` entries list the two different $a_{ijk}$ states and the pair of support codes as separate unordered pairs. The proofs remain valid if the assignment of the two states to the two supports is reversed. An optimal code need not be unique.

## Why the independent searches are exact

1. [Read the public inputs](tables.py). The enumerator receives only the labeled pair counts and projected winner totals. It preserves test labels and polarities. Rows are treated as an unordered set of distinct response words.
2. [Extend the columns](fill.cpp). Start with the first pair table. When adding test $k$, a cell of mass $n$ on the first $k$ tests can give $u$ positives and $n-u$ negatives. Each child is capped at $2^{m-k-1}$ by distinctness of full words. Enforce each new pair sum. For each earlier pair, its four split totals have known one-bit margins. Trying all possible values of the total at 11 fixes all four. Keep totals compatible with the required triple winner summaries. In particular, at any complete split the 11 total determines the selected triple table by the common margins.
3. [Prune only impossible values](fill.cpp). In any sum constraint, intersect the possible total set with the sum of the current integer intervals. Use its smallest and largest feasible totals to bound each variable after subtracting the extrema of the others. An assignment surviving these steps may still be impossible, so branch exhaustively until every interval is a singleton. A complete assignment then meets every constraint. Every full support induces a unique sequence of splits. At the last column the bound of one gives distinct words. [Recompute](extend.py) all public reports on the returned supports and check the original support is among them.
4. [Retain all optimal control trees](trees.py). Enumerate the last-test rewards for each outcome of each ordered pair of distinct measurements, allowing a stop. For each possible second choice use its two best suffixes, retaining all ties. At the root use exactly the same principle, recording the value of each forced first choice. The mixed-radix tree code assigns one bit to each ordered policy, including stops. An empty branch is represented by a stop, since occupancy before the final purchase is known from the public report. A zero intersection means no common optimal policy. A nonzero intersection supplies a common tree. The [counterexample](POLICY.md) shows why testing only pairs would miss some failures.

5. [Price whole partitions](partitions.py). A field with $k$ local states and $b$ bits may partition the states into at most $2^b$ blocks. It suffices to try partitions with exactly $\min(k,2^b)$ blocks. Refinement cannot remove a correct answer. Reject partitions identifying two incompatible states that can appear with identical other fields. Enumerate products of the remaining partitions in order of total bits. For each transcript, check equality of every requested number and, where required, simultaneous tree availability. Run the first accepted code on every support. This gives the exact optimum without specifying a tie rule in advance.
6. [Check the published certificates](compare.py). For an archived example, decode each supplied question using the all-zero answer count and test its entire numerical and decision output. On the census and selected challenge, validate the archived joint questions by reconstructing a common policy for every message and executing it. Independently check that each listed obstruction really is infeasible, then search for any less expensive choice of local partitions separating all listed obstructions. A cheaper choice would invalidate the lower-bound certificate even if the reported optimum happened to be correct.
7. [Reconstruct the distributions](audit.py). The independent counts, support lists, costs and resolutions must match every released row and aggregate. The reconstruction checks 44,705 recorded obstruction groups. [Controls](controls.py) cover all 255 nonempty three-test supports at each resolution and all 12,870 eight-word subsets of the four-bit cube at resolution zero. They also test 84,179 tree and support combinations by explicit enumeration and reject nine changes to copies of actual stored results.

## Reproduce

Run at the repository root with Python 3.11 or later and a C++17 compiler supporting the GCC or Clang bit-count intrinsics. No Python packages are required.

~~~sh
python -BS -m tools.codereplay
python -BS -m tools.codereplay --only examples
python -BS -m tools.codereplay --only seven --independent
python -BS -m tools.codereplay --policy
python -BS -m tools.codereplay --controls
~~~

The first command runs the entire comparison and can take several minutes on one thread. Select `--only five` or `--only six` to check the other catalogs individually. Set `CXX` to choose the compiler, or `--scratch` to place the temporary executable in a different directory. By default it uses `work/codereplay`. The commands leave the evidence files unchanged.

`--independent` skips reading the original solver’s records, including the corruption controls that use them. This permits reconstruction using the raw catalogs, seed definitions and the separate checker alone. Add `--print` to emit JSON without consulting this checker’s saved receipts. Each digest covers the ordered records of index, arm, weight, sorted support codes and reconstructed metrics for one resolution. Digest comparison is a reproducibility check and assumes the local reference file is trusted.

This is a second implementation within the project. It covers the recorded finite populations, with the same public specification and release inputs. The [policy example](POLICY.md) also has a mathematical proof at arbitrary budget. No cross-project replication is claimed. The enumeration cost can grow quickly with width and per-field alphabet size.
