# Can a policy make these choices using only what it was told?

An experimenter knows two possible instruments. The instrument and the true
name are hidden. A separate reader knows the instrument and checks the
conclusion when measurement stops. This [study](../../experiments/disclosure/PROTOCOL.md)
compares four interfaces for **choosing tests**. There is no hint from the
reader during the episode, even when the evidence already permits a decision.

* **Raw** sees purchased test indices and answers.
* **Mask** also sees which unused tests can still give both answers.
  Every unused test remains legal.
* **Counts** also sees the number of surviving names on each side of every
  unused test under the actual instrument.
* **Known** receives the instrument identity before the first decision.

The comparison assumes a fair instrument choice, then a uniform name on
that instrument. The observation restrictions are counterfactual. In the
original runs the agent received the actual response table.

## Run the check

Use Python 3.11 or later from the repository root. These commands use the
standard library. None writes into the release.

~~~sh
python -BS -m tools.disclosurecheck --only optics
python -BS -m tools.disclosurecheck
python -BS -m tools.disclosurecheck --print
~~~

The first command emits an independent result for one cohort. The second
checks the [archived paths](../../results/disclosure/paths), every field of
the [exact report](../../results/disclosure/summary.json), the displayed
[table](../../results/disclosure/summary.tsv) and the [verification receipt](evidence.json).
The last command performs the same work except for comparing with the
receipt and instead emits a new one. A positional argument selects the
directory holding the paths and report. The receipts pin the released
files byte for byte. Generating new gzip headers can change file digests
even when the decoded records agree.

This is a second implementation within the project. It uses the published
mechanisms and census inputs. It imports no simulator, experimental
planner or analysis code from the study.

The 1,296 original paired or stress systems and 640 additional systems
appear at two budgets. The 3,488 census representatives each appear at
one. In total the check covers 7,360 system and budget combinations,
371,010 public decision nodes, 991,024 paths and 2,984,411 purchases.
It confirms 332,376 individual identifications and 131,405 certified
ambiguities. These are coverage counts over stored paths, before census
weighting. Scientific comparisons use the separate population estimates
below.

## An aperture decision where the mask cannot help

Start with the first stored aperture system, `optics-00000`. Use zero-based
indices throughout. Suppose tests 4 and 1 both return one. Five names
survive in each setting. Every remaining test splits the survivors on both
instruments. Test 5 would put two names on its zero branch and three on
its one branch in the left setting. The numbers reverse in the right
setting. The forecast reveals the instrument even though the mask agrees.

The entries below give the number of surviving names that can be certified
after each possible final purchase.

| Setting | Test 0 | Test 2 | Test 3 | Test 5 | Test 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left | 1 | 1 | 0 | 2 | 1 |
| Right | 1 | 1 | 0 | 0 | 1 |

On the left, test 5 certifies the ambiguity consisting of names 9 and 11.
On the right, test 0 identifies name 5. These choices certify three of the
ten possibilities. A common action can certify at most two. On this whole
system, optimizing from the first purchase gives 16 successes out of 32
for Raw and Mask, and 17 for Counts and Known. [The example](controls.py)
is checked against the reconstructed optical predictions.

## What is independently reconstructed?

[Input checks](menus.py) read the original candidate descriptions in
[the test catalogs](../../results/datasets) and
[the three additional catalogs](../../results/incidence/data). For the
circuits, simulate each input vector gate by gate with the stated stuck or
rewired pin. For an aperture, sum the signed fourth roots of unity and the
reference field at each detector. Compare squared magnitude with the cut.
The small integer components are exact. At each name the common base
tests run once, followed by both possible extra tests. The receipt's
`physical_readings` counts 456,960 matrix cells checked across both
instruments. Reuse of the base requires 260,032 individual simulator
evaluations. Check the polarity, replacement
slot, both complete matrices, row identities, repeated response classes,
and all labeled two-test counts stratified by complete class size.

For the [five-test](../../results/census/population.tsv) and
[six-test](../../results/namedsix/population.tsv) censuses, check the
installed projections against the full support records. Compute the orbit
of each remaining ordered support pair under adjacent permutations of
ordinary coordinates, simultaneous sign flips and exchange of instruments.
Remove all catalog records in that orbit and check their combined weight
against the number of distinct ordered pairs. A common relabeling carries
any feasible policy to one with the same successes and cost. The
representatives need not be unique up to these symmetries. Recompute
every forced-opening value and check that the two instruments have no
common optimal start at three purchases. The population definition comes
from the separate [five-test](../check_census.py) and
[six-test](../namedpopulation/README.md) enumerations.

### Optimizing without the experimental planner

[The optimizer](tree.py) represents each instrument by a sorted tuple
of literal answer strings. Keep one occurrence for every name, even when
responses coincide. Delete the purchased character from the strings on
each branch. Names on a branch agree on every previously deleted
character, so a nonempty arm is certifiable precisely when the remaining
strings are all equal. The same test can certify different names on
different arms.

For a menu of $N$ names per arm and largest tested budget $H$, maximize

$$
(1+2NH)\,\text{successes} - \text{purchases}.
$$

The multiplier exceeds the total price of any tree. One more success
therefore beats every possible cost saving, and an equal number of
successes favors the cheaper tree. Stopping is always available. Each
purchase charges one unit for every name at the node, including eventual
failures, and adds the two optimal branch values. A globally constant test
can be omitted because it costs a turn and reveals nothing. A test
constant on each arm separately can still reveal the instrument.

At a common history compute the two mask messages and the two ordered
branch counts. If the messages for an interface differ, the actual
instrument is known permanently on that interface and the value is the
sum of the two separate optima. Otherwise a common next action is
required. An answer may itself rule out an arm. This recursion also covers
decisions after the first possible disclosure at budget four.

[The path checker](replay.py) separately walks every saved tree from
the root. It splits worlds by their present public message, checks for
one common choice including stopping, then branches on the observed
answer. Previously separated worlds stay separated. The receipt counts each
public decision once, including voluntary stops. The mandatory stop at
the deadline releases no further disclosure. At each terminal
node it recalculates the exact live name set within each arm, whether
the reader can certify a class, and whether that class is a singleton.
It checks both the per-arm attained totals and the pooled optimum.
Under Known each arm must attain its own optimum. Under the other
interfaces only the pooled objective is optimized. Different trees can
tie on this objective.

At three purchases only, let $R,M,C$ be total successes under Raw, Mask
and Counts, and $W$ the largest complete class size. For every menu the
checker requires $W(M-R)+(W+3)(C-M)\le WN$. With
$z=\lceil (C-M)/W\rceil$ it also requires $C-R+3z\le N$ and
$C-R+Wz\le 8W$. The measured two-test agreement licenses these
comparisons at the first additional purchase.

### Weights, intervals and controls

[Aggregation](report.py) divides by $2N$ within a system, then applies the
ordered-pair frequencies. This matters when the number of names varies.
Identify a strict improvement by comparing exact success totals, and a
cost-only improvement by the same success total with fewer measurements.
The frequency of a certified ambiguity describes the selected tree. The
tie-breaking objective places no further priority on singleton outcomes.

[The interval check](intervals.py) recreates the fixed PCG64 stream from
the state of NumPy 2.5.5 after initialization and compares a digest of all
6,400,000 indices. It uses the same whole-system resamples for all six
statistics. Integer sums and rational linear interpolation precede the
final rounding. To reproduce the two constants and stream digest with
NumPy, run the following from a research installation.

~~~python
from hashlib import sha256
import numpy as np

rng = np.random.default_rng(141120)
print(rng.bit_generator.state["state"])
indices = rng.integers(0, 320, (20000, 320))
print(sha256(indices.astype("<u2").tobytes()).hexdigest())
~~~

[Controls](controls.py) compare the solver with explicit unpruned public
trees for all ordered pairs of two-name, two-test multisets at both
deadlines and in all four views. Nine mutations of the first archived
aperture must be rejected. In one, reversing two tests for just one
hidden name keeps every terminal set, success and cost unchanged. The
common-action check catches this. Another adds one legal measurement
at each early stop after complete certification. The secondary cost
objective catches that tree even though every diagnosis is still correct.

## Checking the paper

~~~sh
python -BS -m tools.disclosurecheck.article
~~~

This [check](article.py) compares the 104 rate and gain cells of the
[manuscript table](../../paper/generated/disclosure.tex) with exact
fractions in the report. It also recomputes all informed opening scores
on the stress instruments. The 128 circuit pairs at budget three and
80 optical pairs at budget four have disjoint sets of optimal starts.

Here are the observed gains on the 320 original positive apertures at
three purchases. The pointwise 95% intervals refer to percentage points
of certification. The two right columns compare the very same setting
and name before and after a change in access, out of 10,240.

| Change | Gain in points | Interval | Systems improved | Newly certified | No longer certified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw to Mask | 0.596 | 0.332 to 0.898 | 23 | 186 | 125 |
| Mask to Counts | 0.127 | 0.059 to 0.215 | 11 | 73 | 60 |
| Counts to Known | 0.039 | 0.010 to 0.078 | 4 | 81 | 77 |

The direct move from Raw to Known gains 285 certificates and loses 207
on the archived trees. The net improvement is 78. Information can only
improve the **best total** or leave it unchanged. The set of individually
certified outcomes need not grow by inclusion. The turnover counts are
a descriptive check of the archived choices among ties.

## When does learning the instrument matter?

A deterministic check on the two censuses separates the cost in successes
of sharing the first choice from that of sharing both of the first two.
This calculation concerns the three-purchase deadline. Let $Q_{sj}$ count
the names certifiable on setting $s$ after a forced first choice $j$ and
optimal informed continuation. Learning the setting after one purchase
gives $J=\max_j(Q_{0j}+Q_{1j})$. Learning it in advance gives
$K=\max_j Q_{0j}+\max_j Q_{1j}$. Every census pair has $K>J$ by selection.

On these censuses, disclosure after two purchases attains exactly the
Counts optimum, including cost. Before the second purchase the counts
agree. At the last choice, a difference in counts reveals the setting.
Otherwise both settings give the same value to every last action. The
censuses have distinct complete words, so only the number of branches of
size one matters for success. A separate recursion that suppresses all
messages and gives the setting at this final choice checks the equality.

| Census | Ordered pairs | Signed orbits | Known minus informed after one | Informed after one minus Counts |
| --- | ---: | ---: | ---: | ---: |
| Five tests | 356,352 | 290 | 3.32690 pp | 0.12448 pp |
| Six tests | 1,520,640 | 150 | 1.72578 pp | 0 pp |

The differences are percentage points averaged over ordered pairs. In
the five-test census, keeping the second decision common costs one
additional success on 15,360 ordered pairs. In the six-test census a
common opening accounts for the entire difference in certification
between Counts and Known. These are finite, deliberately selected
populations.

## Could tie-breaking change the identification result?

This is a **post hoc sensitivity check**, separate from the prespecified
effects. Run it on all 320 original aperture systems, at each deadline.

~~~sh
python -BS -m tools.disclosurecheck.ties
~~~

[The calculation](ties.py) retains two additional integers at each node.
For each action, add the smallest attainable number of identifications
on its children. Do the same with the largest numbers. Among actions
tied for both maximum certifications and minimum cost, retain the least
of the lower endpoints and greatest of the upper endpoints. Each endpoint
is attained by a policy. No assumption about intermediate values is needed.

The [sensitivity receipt](ties.json) counts identifications out of 10,240
setting and name pairs for each column. Each system contributes its own
two endpoint policies. The intervals below describe alternative optima.
They have no sampling interpretation.

| Interface | Three, archived | Three, minimum to maximum | Four, every optimum |
| --- | ---: | ---: | ---: |
| Raw | 2,559 | 2,445 to 2,675 | 5,527 |
| Mask | 2,566 | 2,458 to 2,676 | 5,591 |
| Counts | 2,553 | 2,465 to 2,652 | 5,595 |
| Known | 2,524 | 2,430 to 2,654 | 5,596 |

At three purchases the archived Known tree identifies 35 fewer names
than Raw. Alternative equally optimal trees allow either direction. At
four purchases every optimum has exactly 69 more identifications under
Known than under Raw. All statements condition on the archived libraries
and on optimizing certification first and measurement cost second.
