# A change that should leave every plan's count alone

The [census collision](../../docs/census.md) uses the same feature vectors for two instances with different optimal openings. Here the reverse diagnostic is possible. **Every fixed decision tree up to the budget has the same certification count on both arms.** Some trained policies nevertheless select different trees and lose certificates.

All examples use a uniform prior. Each changes one instrument on the same physical system. Both upgrades separate the sole pair of candidates previously indistinguishable. An equally prevalent control leaves the old tie intact. [The verifier](twins.py) reconstructs all three families as parity circuits and equal-area apertures, checks every subset, solves the exact planning problem twice and replays each policy. These are retrospectively selected witnesses.

## Unforced decisions

| Pair | Rows | Tests | Budget | Best batch | Optimal adaptive | Checkpoint | Left → right |
|---|---:|---:|---:|---:|---:|---|---:|
| [Three](evidence/twins-three.json) | 16 | 7 | 3 | 3 | 5 | `smol_ordinary:251` | 3 → 5 |
| [Three with a copy](evidence/twins-three_clone.json) | 16 | 7 | 3 | 4 | 5 | `smol:239` | 5 → 4 |
| [Four with a copy](evidence/twins-four_clone.json) | 24 | 8 | 4 | 12 | 13 | `smol:191` | 13 → 11 |

The count differences persist under any column priority and any individual logit perturbation up to 0.001 in absolute value. For each state the verifier allows every score within 0.002 of the maximum, then propagates both worst and best possible counts. It also checks a separate binary64 forward pass on each named checkpoint when run with `--double`.

[The actual greedy paths](evidence/decisions.csv) show where the losses enter. The last policy chooses test 4 in both arms. After answer 1 it chooses test 0 on the left and 5 on the right. The latter loses two possible IDs immediately. On the seven-test copy pair, the policy starts with two different optimal openings. Its loss comes on the second purchase. The path field stores query and answer as successive digit pairs. A local loss is the best attainable count at that node minus the count conditional on the chosen action with optimal continuation.

## A controlled last choice

Buy the first $d=B-1$ tests. With optimal final decisions this attains the maximal **count** on every pair. Early stopping can lower the cost of an equally successful strategy. At all-zero readings five candidates remain and the five action gains are $(0,0,0,1,0)$ in order on **both** arms. In the copy examples the last instrument reproduces one of the other active splits on these survivors. Which split it repeats changes. All tests are globally nonconstant and pairwise distinct up to polarity.

| Pair | Checkpoint | Optimal minus best inferior logit, left → right |
|---|---|---:|
| Three | `smol:179` | +3.280 → −1.843 |
| Three with a copy | `grid:179` | +3.537 → −0.739 |
| Four with a copy | `smol:179` | +1.931 → −0.351 |

These are **different checkpoints** from the first table. Each has the same unforced total on both arms despite the conditional reversal. [All checkpoints](evidence/twins.csv) are included. The number with different direct counts was 1, 4 and 5 out of 60 respectively at lowest-index priority.

## Construction and proof

Write each old row as a $d$-bit prefix $p$ and a four-bit word $y$. Choose five words and label two of them positive under each upgrade, using labels that disagree at exactly two words. For an agreement word, include $p=0,1$ with the common label. For a disagreement word, include every prefix and XOR its parity into each upgrade label. Add an old row twice at a separate location with $p\ge2$, once with both labels zero and once with both labels one. [The three specifications](twins.py) give the words, positive sets and doubled location.

Every subset of at most $B$ columns has identical frequencies of **labelled** answers. With the upgrade absent this follows by construction. With it present and a prefix bit omitted, flip that omitted bit on disagreement rows. This pairs every measured tuple across arms. If all prefix bits and the upgrade are present, no further test fits. At each prefix the two disagreement rows contribute opposite upgrade labels in both arms.

Even larger subsets have identical histograms of cell sizes. When all prefix bits are included, swap prefixes 0 and 1. At all other prefixes invert the upgrade label. This maps answer counts between arms for every projection of $y$, including the two opposite readings of the doubled row.

Each path in a fixed adaptive tree reads a particular labelled subset of size at most $B$. Hence the path probabilities coincide. A leaf certifies precisely when its size is one because the upgraded words are distinct. This proves equality of counts, action values and expected costs for each fixed tree. Candidate identities inside a leaf can differ. A policy that reads the whole public table can respond to higher-order differences and select different trees.

For selection, we screened small five-word survivor sets, alternative final labels and extra old rows for a strict reversal and a count-optimal common prefix. We then examined direct decisions on the retained pairs. These examples establish possibility and provide regression tests. They give no estimate of population frequency.
