# A policy for each pair can fail on a third instrument

How many bits are needed to execute an optimal tree if all the values are already known? Under the [public reports](../batchcheck/THRESHOLD.md), two instruments can share a policy without sharing that policy with a third. This happens even when the family includes **every** response support compatible with the public report.

For each budget $h\ge3$, the example below has $h+3$ binary tests and $2^h$ distinct equally weighted names. It permits changing only a single test by name. Take any resolution $0\le r\le h-2$. Every feasible setting has the same optimal count and cost and the same count and cost for every prescribed opening. A common measurement policy already exists for every pair within a certain message class. Nevertheless, it takes one more bit to choose a single policy valid throughout that class.

| Information before the first measurement | Optimal certification probability under a fair setting |
| --- | ---: |
| Initial report only | $1/2$ |
| One extra bit on a single batch | $5/6$ |
| One extra bit chosen centrally with all batch tables | $5/6$ |
| Two extra bits, each on a different batch | $1$ |

The setting here is uniform over the six feasible supports. Cost breaks ties after maximizing certification. An informed reader at the end supplies the name if the individual setting permits it. There are no free signals while measuring.

## Six possible settings

Use $h-1$ context tests $x$ and four indicator tests. Each name has exactly one positive indicator, its label $j\in\{0,1,2,3\}$. Choose a set $S$ of two labels. At each even-parity context put one name for each label in $S$. At each odd-parity context put one for each label outside $S$. A common name is specified by the label and the first $h-2$ context bits. Only the last context bit depends on $S$.

All projections omitting a context bit agree. Indeed each label occurs exactly once for each assignment of the other $h-2$ context bits. The projection onto the entire context has two names per cell. Hence all labeled counts through $h-1$ agree. Of the full $h$-batches, only those buying all contexts and one indicator can differ. At such a batch both names win at every context where the chosen label is present, and neither wins elsewhere. Grouping winners by $r\le h-2$ readings leaves at least one unobserved context bit. The resulting winner counts agree, including when one of the reported readings is the indicator itself.

Conversely the ordinary counts alone force exactly these six supports.

* Every pair of indicators has zero joint positives, and the four positive totals sum to $2^h$. Thus every name has exactly one positive indicator.
* Every full context has two names. For each label its two presence indicators at adjacent contexts must sum to one by the labeled counts on that label and the $h-2$ shared context bits.
* The context cube is connected. Consequently every label is present at exactly one parity. Exactly two labels are present at even parity.

The six supports are related by label permutations. We allow signed relabelings here. We do not assume agreement of the identities that every fixed batch certifies.

## Why the opening values agree

All contexts followed by an appropriate indicator isolate every name. A perfect policy must use all $h$ purchases on every name and split each cell equally at every internal node, since there are only $2^h$ possible leaves. Until all context tests are bought, any remaining context bit splits evenly and each indicator is positive on only one quarter of the names. Thus every perfect policy begins with all the context tests.

Any two settings are related by a permutation of the indicator tests, keeping context tests fixed. For a prescribed indicator opening, this permutation can keep that indicator fixed after first complementing a context test if its membership in $S$ changes. These transformations preserve both count and total purchases under every prescribed opening. At $h=3$ either context opening certifies 8 names at total cost 24. Each indicator opening certifies 4 names at total cost 18.

## The missing three-way constraint

Two settings have a common perfect policy exactly when they are not complementary. To choose the last indicator a common policy needs a label in both even sets and a label outside their union. Distinct noncomplementary pairs have exactly one of each. Thus a single bit telling the controller whether label zero belongs to $S$ separates every incompatible pair.

Suppose this bit says zero belongs to $S$. The remaining choices are $\{0,1\},\{0,2\},\{0,3\}$. Each pair admits a common perfect policy, yet no label works on odd contexts for the whole class. The other bit value gives the same obstruction on even contexts. This rules out **every** single local bit, since a nonconstant local bit depends only on membership of one specified label. Two bits for two specified labels suffice. Opposite membership provides one known label for each parity. If the memberships agree they determine the whole setting.

The problem persists for a bit designed by a central encoder. A single perfect policy prescribes a particular indicator at one even context and a different one at one odd context. At most two settings meet those requirements. Two messages can therefore serve at most four settings perfectly.

A criterion that only distinguishes the incompatible **pairs** would charge one bit for executing a perfect policy over the six settings. The true minimum is two. For any one of the three-setting classes, that pair criterion would charge zero and the true minimum is one. This is why the [independent verifier](partitions.py) intersects the sets of optimal trees over entire classes of instrument settings.

## Counting the cost of not knowing

Let $G$ be a nonempty collection of the six settings and let $f_j$ count how many of its members contain label $j$. Under the uniform prior on $G$ the best common policy certifies a fraction

$$
 \frac12+\frac{\max_j f_j-\min_j f_j}{2|G|}.
$$

Buy all context tests first. At an even context choose a label of maximum frequency. At an odd one choose a label of minimum frequency. This attains the formula.

For the upper bound consider a first indicator purchase made when $d\ge1$ context tests are unread. The remaining population within any one setting has $2^{d+1}$ names. Each of the four labels occurs $2^{d-1}$ times. The positive branch can contribute at most $2^{d-1}$ successes. The negative branch retains three labels and $d$ purchases. For a success there it must acquire at least $d-1$ further context readings. Otherwise two unmeasured context bits could be flipped together preserving the label.

* Completing the context on the negative branch without another indicator solves just one name for each context containing the first label.
* With $d-1$ remaining context readings and one further indicator, only a positive answer on that indicator can succeed. The two remaining labels on a negative answer would each have one compatible completion.
* These routes cannot be counted twice. Stop just before the second indicator, or when the context is complete if it comes first. A branch about to buy a second indicator with $e\ge1$ context tests unread covers $2^e$ contexts, exactly $2^{e-1}$ of them containing the first label. It can solve at most $2^{e-1}$ names. If it has no unread context bits, the second indicator is already unaffordable. The disjoint branches therefore contribute at most $2^{d-1}$ successes together on the negative side.

Thus the early switch can achieve at most half the available cases even averaged over $G$. Early stops can be padded. Until that switch only context readings are observed, and the settings remain equally likely. Every incomplete context contains equally many completions of each parity. Continuing with the context rule achieves the displayed fraction there. Replacing every early switch therefore proves the bound.

The six settings together give $1/2$. For any binary partition of them the frequency ranges in the two classes coincide. A range is at most two, since there are only two settings containing a specified label and omitting another. Consequently one bit can give at most $1/2+2/6=5/6$, attained by the single-label split.

## Check

Run `python -BS -m tools.codereplay --policy`. The [checker](policy.py) enumerates all six supports compatible with each report at budget three. It tests the complete optimal tree intersections, the forced costs, the 189 nonempty sets of settings across the three budgets and the disclosure values. See the [receipt](policy.json).


From the repository root try this with the public package.

~~~python
from probefork import BatchMargins, Clarification, Table
from tools.codereplay.policy import panel

h = 3
words = panel(h, (0, 1))
columns = tuple(sum(((word >> j) & 1) << i for i, word in enumerate(words)) for j in range(h + 3))
instrument = Table(len(words), columns)
report, _ = BatchMargins.collect(instrument, h, resolution=1)
problem = Clarification(report)
print(len(problem.family.supports))
print([len(problem.solve(task).questions) for task in ("openings", "policy", "joint")])
code = problem.solve("joint")
answer = code.read(code.send(instrument))
history = ()
while (j := answer.choose(history)) is not None:
    history += ((j, instrument.read(0, j)),)
print(history, instrument.survivors(history).bit_count())
~~~

There are six compatible supports. The three prices are zero, two and two bits. The demonstration replays row zero with the resulting policy. One candidate survives. The policy only sees its decoded message and previous purchases and answers.

## Replay the circuit version

The [optional integration check](circuits.py) compiles these six supports into settings of one common circuit at each of $h=3,4,5$. The same stuck-low faults, gates and output wire are used throughout each order. Only the input vector of the final context test changes. The program runs every fault and every resolution from zero through $h-2$. Its controller sees only the decoded answer and previous measurements. The referee supplies and checks the identification separately.

~~~sh
python -BS -m tools.codereplay.circuits
python -BS -m tools.codereplay.circuits --verilog
~~~

The second command additionally compares all 2,496 fault-by-input responses with Icarus Verilog. Across 1,152 independent episode resets every fault is identified with the two-bit message. The resets reuse the same finite supports and are not statistical replicates.

The forced prices in this check also follow by counting. Write $N=2^h$. Every context opening permits the perfect score $N$ at total cost $hN$. Each indicator opening permits at most $N/2$ successes by the early-switch argument. To attain it, use the positive answer to fix the label, then read $h-2$ context bits. After a negative answer ask a different indicator. If positive, finish in the same way. Otherwise stop.

The first positive branch must solve all $N/4$ names to attain the bound, each requiring $h-2$ more purchases to distinguish the contexts. The negative branch must then solve $N/4$ names. Each such success requires $h-1$ more purchases, since the path needs either every remaining context or a second indicator and all but one context. The other $N/2$ names also require at least one more purchase, since that branch cannot stop immediately. Including the opening, this gives the sharp minimum cost $(2h+3)N/4$.
