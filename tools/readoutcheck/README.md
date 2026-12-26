# What can an observer prove without the setting?

[Six compatible instruments](../codereplay/POLICY.md) · [Exact scores and costs](evidence.json) · [Finite search](literal.py) · [All-budget formulas](theory.py) · [Transfer check](transfer.py)

One bit is enough to raise optimal measurement success from $1/2$ to $5/6$ if the reader knows how the instrument was set. Remove that reader's private information. The **same measurement policies** now establish a conclusion on exactly $5/12$ of trials. With the same bit, another policy can reach $1/2$.

These are exact conditional statements about a finite model. The policy comparisons use optimal trees. They make no assumption about whether training finds those trees.

## Experiment

The setting $S$ is a uniformly chosen two-element subset of the labels $0,1,2,3$. A specimen is a label $j$ and an ordinary binary string $u$ of length $h-2$, all $2^h$ possibilities equally likely in every setting. The budget is $h\ge3$. The tests are

* the $h-2$ ordinary bits,
* one changed bit $c$, equal to the parity of $u$ if $j\in S$ and its complement otherwise,
* four indicators $I_k$ for $j=k$.

The $h-1$ context bits $x=(u,c)$ have even parity exactly when $j\in S$. Label and specimen indices are shared across settings. Only $c$ changes by name.

Before any purchase a message narrows the possible settings to a known set $G$. Local bits report the memberships of preselected labels in $S$. By the [six-setting calculation](../codereplay/POLICY.md), these include every informative one-batch question up to bit reversal when the public report gives labeled counts through $h-1$ and each $h$-batch's winner counts through $r\le h-2$. A central encoder may consult the entire setting and send any $b$-bit message. Neither encoder sees the specimen. The policy then sees only the tests and answers it purchases. Each policy optimizes one of three scores.

| Score | When does the transcript earn a success? |
| --- | --- |
| Assisted | A reader who knows the true $S$ can identify a unique specimen. |
| Specimen | Every compatible setting and specimen pair implies the same $(j,u)$. |
| Complete | Every compatible pair has the same full response word $(x,j)$. The reader certifies the entire set of such pairs. |

For the complete score a singleton identifies the setting and specimen. Multiple surviving pairs with identical words form an exact ambiguity class. They agree on the specimen, but even buying every remaining reading could not separate their settings. A strict subset of the class is never a valid certificate. All three scores here test the **availability** of the required proof. An actual reporter would still need to issue a valid certificate.

## Frontiers

Maximize the probability of success. At that probability minimize mean purchases, charging unsuccessful paths as well. Let

$$
 B=(2h+3)/4,\qquad D=(h+2)/2,\qquad E=(h+3)/4 .
$$

Each cell gives the success probability followed by its price in mean purchases. The premeasurement bits have their own budget. Optimize the code separately for each column.

| Bits | Assisted, either encoder | Specimen, local | Specimen, central | Complete, local | Complete, central |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | $1/2,\ B$ | $1/2,\ B$ | $1/2,\ B$ | $1/4,\ E$ | $1/4,\ E$ |
| 1 | $5/6,\ h$ | $1/2,\ B$ | $7/12,\ (h+5B)/6$ | $1/2,\ D$ | $1/2,\ D$ |
| 2 | $1,\ h$ | $2/3,\ (h+2B)/3$ | $3/4,\ (h+B)/2$ | $2/3,\ (h+2B)/3$ | $3/4,\ (h+D)/2$ |
| 3 | $1,\ h$ | $1,\ h$ | $1,\ h$ | $1,\ h$ | $1,\ h$ |

For instance at budget three, one local bit gives the three scores $5/6,1/2,1/2$ at mean expenditures $3,9/4,5/2$. The last two probabilities coincide but the minimum costs differ.

## Conditional values

Write $g$ for the number of settings in a message group $G$, $f_j$ for how many include label $j$, and $\Delta=\max_j f_j-\min_j f_j$. A label is fixed if its membership is constant over $G$. Let $q$ count those labels. The frequencies describe the degrees of a graph with four vertices and edge set $G$.

With one setting every objective can solve every case by reading $x$ and then an indicator present at its parity. A perfect binary tree for $2^h$ distinct names must use all $h$ purchases on every case.

For $g>1$ the optimum probabilities and prices are

| Objective and condition | Success | Price |
| --- | ---: | ---: |
| Assisted, $\Delta>0$ | $1/2+\Delta/(2g)$ | $h$ |
| Assisted, $\Delta=0$ | $1/2$ | $B$ |
| Specimen | $1/2$ | $B$ |
| Complete, $q=2$ | $1/2$ | $B$ |
| Complete, $q=1$ | $1/2$ | $D$ |
| Complete, $q=0,\Delta>0$ | $1/4+\Delta/(4g)$ | $h$ |
| Complete, $q=0,\Delta=0$ | $1/4$ | $E$ |

Distinct two-element settings differ on at least two labels, so $q\le2$.

### Reducing an adaptive prefix

Given any proper subset of the context, the settings remain uniform and every label still has probability $1/4$ in each setting. This holds at an adaptive history of context purchases because its answers specify one such subcube. In that subcube half of the remaining full contexts have each parity. The same law holds for any number $d\ge1$ of context bits still unread. Thus the following comparison at the **first indicator** applies at all budgets.

If all context bits have been purchased, two labels remain in each setting. At even parity, testing $I_j$ solves both labels in exactly $f_j$ settings for the assisted reader. At odd parity the number of these settings is $g-f_j$. Without the setting at least three labels are possible at either parity because $g>1$. Only the positive answer can establish a unique specimen. It also establishes the full word. The best context-first scores are therefore
$$
 A=\frac12+\frac{\Delta}{2g},\qquad
 U=\frac14+\frac{\Delta}{4g}
$$
for the assisted and either unassisted reader respectively. Every optimal last choice has a positive chance of success at either parity.

Now take a first indicator with $d\ge1$ context bits unread. One quarter of the mass tests positive. The negative branch has three labels and $d$ purchases left.

1. A successful path needs all but at most one context bit. Flipping any two unread context bits keeps the same label and parity in the same setting and changes at least one ordinary bit, giving another possible specimen.
2. If the negative branch buys all $d$ context bits, the informed reader can solve just the residual label on the parity where the first indicator was present. Without the setting at least two labels remain on each parity and there is no success.
3. If a second indicator is bought, a success needs $d-1$ more context readings in total. Only a positive second answer can help. On a negative second answer each remaining label still has a compatible completion. To prove the full word on a positive answer, the label's membership must be fixed, since the missing context bit can take either value otherwise.

These alternatives may depend on earlier answers. Partition the negative branch just *before* the second indicator or the last context purchase, whichever comes first. On each resulting history the first indicator has been excluded and the context is incomplete. The other three labels are uniform in every setting. The second indicator can solve at most its own label. Completing the context can solve at most the one label sharing the first indicator's membership in a given setting. Thus at most $1/3$ of the negative branch can succeed. A stop before either event earns zero there.

Together the two branches can solve at most $1/4+(3/4)(1/3)=1/2$. For the complete score with no fixed label the second branch earns zero, so the cap drops to $1/4$. A policy stopping before any indicator also earns zero. Each first-switch subtree can be compared with completing the context, which would attain $A$ or $U$ there. This proves the count upper bounds without assuming any particular prefix.

### The price of success

If $\Delta>0$ for the assisted reader, or if $q=0$ and $\Delta>0$ for the complete score, completing the context strictly beats every early switch. This forces a last indicator after every context, costing $h$ on every trial.

For a full score of $1/2$ following an early switch, the first positive branch must succeed everywhere and the negative branch must earn exactly another quarter of the original trials. Every first positive success needs at least $h-1$ purchases. Every negative-branch success needs $h$ by the preceding argument. Every failure in that subtree costs at least two purchases, since stopping immediately on a negative first indicator would forfeit the negative branch. This proves the lower bound
$$
 (h-1)/4 + h/4 + 2/2=B .
$$
The context-first alternative, if tied in score, costs $h$. The bound applies to prefixes mixing both alternatives, since each must match the optimal conditional score.

For the specimen score and for assisted control with $\Delta=0$, test one label and on a negative answer a second distinct label. Stop on two negatives. On a positive answer, buy the ordinary bits $u$ and stop. This attains $B$. For complete control with two fixed labels, take those two indicators and infer $c$ using the known membership of the positive label. This again attains $B$.

With just one fixed label, complete control must save it for the negative branch in order to reach $1/2$. The first indicator therefore has variable membership and all first positives need the full $h$ purchases. This raises the price to $D$. Use a variable label first, completing $x$ on a positive. On a negative use the fixed label and complete just $u$ if it tests positive. Stop on two negatives.

Finally if $q=\Delta=0$, complete control needs $h$ purchases on every success, since leaving any context bit unread would leave its value uncertain. Each failure costs at least one purchase for a policy with a positive score. Testing one indicator first, stopping on a negative and completing the context on a positive attains $E$.

## Optimizing the messages

One local membership gives two groups of three. In each group one label is fixed and $\Delta=2$. Two different memberships give two single settings and two pairs sharing one present and one absent label. Three suffice to recover $S$. Together with the unsplit group this gives the local columns of the table. Uninformative or repeated questions can be omitted.

For assisted control the two parts of a central binary partition have the same degree range, since every label belongs to three of the six possible settings. No range exceeds two. For any two labels there are only two settings containing the first and omitting the second. Weighting each group's score by its mass gives $1/2+\Delta/6$, at most $5/6$. One local bit attains this bound. Two local bits already achieve perfect assisted control.

For the specimen criterion, a group can beat $1/2$ exactly when it is a singleton. A binary partition can have at most one singleton, and a four-part partition at most three. Both limits are attainable. The conditional prices give the central frontier by averaging over all six equally probable settings.

For the complete criterion, a binary partition with a singleton leaves five settings with $q=0,\Delta=1$. Their success rate is $3/10$, giving an overall score of $5/12$. To reach $1/2$, both groups need a fixed label. Neither group can then exceed three settings, so both have size three and each is a star or its complement. Both cost $D$. With four messages a central encoder can isolate three settings and leave a star of three together. This attains the upper bound $3/4$. Every optimum with four messages must have those same group sizes and a fixed label on the triple.

### What the complete certificates say

At the optimal score and least expenditure the following fractions are over **all trials**. Each successful certificate names exactly the indicated number of setting and specimen pairs.

| Bits and encoder | One | Two | Three |
| --- | ---: | ---: | ---: |
| 0 | 0 | 0 | $1/4$ |
| 1, either | $1/12$ | $1/6$ | $1/4$ |
| 2, local | $1/3$ | $1/3$ | 0 |
| 2, central | $13/24$ | $1/12$ | $1/8$ |
| 3, either | 1 | 0 | 0 |

For zero bits every complete response has three possible settings. With one bit, in a size-three group every minimum-cost policy must switch before completing the context. Its first indicator has variable membership. Conditional on that first indicator being positive, one third of the trials have a unique compatible setting and two thirds have two. The second indicator has fixed membership and its successes have three possible settings. This gives the one-bit row. In a noncomplementary pair, minimum cost $B$ requires saving a purchase on every first positive, so the first label must be fixed. The second also needs fixed membership. Both give two settings on success. The two-bit rows follow by averaging and adding singleton messages.

## What if the policy was optimized with a privileged reader?

For $g>1$ and $\Delta>0$, **every** assisted count maximizer must complete the context first. The only unassisted successes on those same paths are positive last answers. For each active setting with two assisted successes, exactly one remains valid without that information. This halves the score for either unassisted objective. No expenditure tie break is needed.

Every optimal one-bit assisted code, local or central, has $\Delta=2$ in both groups and neither is a singleton. Consequently transferring any assisted-optimal policy without its reader gives $5/12$ for both unassisted criteria. For the specimen criterion this is even lower than the $1/2$ available with no message. The one-bit complete optimum is $1/2$ and the central one-bit specimen optimum is $7/12$.

This is a change of task. A sound reader on the new task withholds a certificate whenever the old conclusion cannot be proved. The lower score does not assume that a controller fabricates any claims.

## Reproduce

Use Python 3.11 or newer in the project root. No network, simulator, learning software or optimization package is required.

~~~sh
python -BS -m tools.readoutcheck --small
python -BS -m tools.readoutcheck
~~~

The quick check uses budgets three and four. The full check includes five and six. Add `--print` to send the newly computed JSON to standard output. The default compares with [the stored receipt](evidence.json).

* [Literal recursion](literal.py) starts with the complete set of possible trials, then tries every test that splits the survivors, as well as stopping. A constant query can always be skipped. The recursion retains the exact solved mass and total purchases for each objective. It checks that all complete-score optima at minimum expenditure have the same counts of the three class sizes.
* [Policy replay](audit.py) takes a separate route through the [explicit attaining policies](theory.py), grouping literal observations into terminal cells. Over four budgets the recursion checks 407,752 states and the replay executes 69,120 trials. The three reference leaves in `controls` separate the objectives on actual transcripts.
* [Encoding](messages.py) checks all 203 set partitions and all fixed choices of local indicator bits. The receipt includes an optimal partition, the number tied, and the class composition of every optimal complete code.
* [Transfer](transfer.py) independently expands the names and computes the best and worst unassisted scores among all assisted count maximizers at budgets three to five. All 16 assisted-optimal central binary partitions and all four assisted-optimal local partitions give the same transfer scores at each budget.

In the JSON, a group is a six-bit mask. Index `i` of `membership_masks` gives the indicator bits of the setting at group bit `i`. In each group row the three score pairs are in `modes` order, each as `[solved, spent]`. The final triple counts successful complete trials by class size. Divide by $g2^h$ for conditional means or by $6\cdot2^h$ for code means. Each transfer record contains the maximum assisted count followed by the minimum and maximum specimen counts and the minimum and maximum complete counts among assisted maximizers. These checks are separate within-project calculations on a mathematical family.

### Optional integration with a simulated chip

The [wire replay](wires.py) also imports the packaged verifier and the [six physical settings](../codereplay/circuits.py) at budgets three through five. Only the input for the last context measurement changes on a given chip. Run the second command with `iverilog` and `vvp` on the executable path.

~~~sh
python -BS -m tools.readoutcheck.wires
python -BS -m tools.readoutcheck.wires --verilog
~~~

Every wire response is simulated once. Each controller consumes only the responses it buys. To certify the complete explanation, join the setting-specific response tables for its public message group. Each row of the joint table represents a possible setting and stuck-low fault. Apply the regular verifier to the joint table and the actual transcript. For the specimen criterion the checker projects the verified surviving rows onto their shared fault indices. Only the assisted reader uses the hidden setting.

The [chip receipt](wires.json) covers 2,496 wire responses and 32,256 trials across all nonempty groups and three objectives. Of 4,200 complete successes, 3,668 proved ties. On each such trial the verifier rejected a replacement report naming only the first surviving row. In 4,704 trials assessing the specimen criterion the surviving rows agreed on the fault even though multiple full words remained. These totals count repeated observations in several overlapping groups. They are coverage checks, without any interpretation as frequencies on a random chip.
