# Can retesting a specimen prove which sensor is installed?

[Try it offline](../demo/retest.html) · [Python interface](api.md#retest-one-specimen) · [Exact ratios](../tools/resetlp/README.md) · [Proof](../article/reset-proof.tex) · [First measurements](placement.md)

Keep one specimen. The lab contains either setup A or setup B, chosen with equal probability. One test `e` has two possible settings. In the frozen experiment one setting applies throughout. In the reset experiment the instrument privately chooses a fresh, independent fair setting each time you buy `e`. It may choose the same one again. All other tests, the specimen, the two candidate setups and the costs stay fixed.

The [placement experiment](placement.md) tells you the setup and asks for a specimen. This experiment reverses the question. **A diagnosis of A or B is justified only when the other setup could never have produced the record.** A better guess is a separate measurement of progress.

## Run a paired trial

Run from the repository root. Each command uses the same private specimen and arrangement. The default setting tape begins with zero and one. Try changing the seed to obtain other histories.

~~~sh
python -m probefork retest --design flags --order 3 --budget 6 --frozen
python -m probefork retest --design flags --order 3 --budget 4
python -m probefork retest --design flags --order 3 --budget 5
python -m probefork retest --design flags --order 3 --budget 6
python -m probefork retest --design flags --order 3 --budget 6 --device grating
~~~

The default arrangement is B and the specimen is 0, a selected example. The simulator has eight addresses. A proof on this example requires seeing both sensor outcomes, determining the address from three bits, and checking the corresponding flag. With five measurements the controller has seen both readings at address 000. A distractor remains possible. With six, the zero flag eliminates that explanation. Using `--device circuit` or `--device grating` executes the physical model. Without the option, the simulator computes a single row directly.

| Setting rule and budget | Best guess accuracy | Best fixed proof rate | Best adaptive proof rate | What can be concluded |
| --- | ---: | ---: | ---: | --- |
| Frozen, any budget | 1/2 | 0 | 0 | Every policy sees the same law under A and B. |
| Reset, through four | 1/2 | 0 | 0 | The laws agree at this deadline. |
| Reset, five | 5/8 | 0 | 0 | Odds can change. Every possible record still has a rival. |
| Reset, six | 11/16 | 1/64 | 1/8 | Some records exclude one arrangement. |

Each entry is an exact optimum over the uniform population and independent setting draws. At six purchases the fixed design that maximizes guessing buys three sensor readings and all three address bits. It proves nothing. A fixed list that maximizes proof buys two sensor readings, all three address bits and one flag. It proves 1/64 and guesses correctly with probability 5/8. The adaptive strategy attains both 1/8 and 11/16.

## How the instrument works

Take `k` address bits with `k` at least two. Each address has four candidate specimens. There is one auxiliary bit and one flag per address, plus sensor `e`. Setup A chooses between versions X and Y. Setup B chooses between X and Z. Write `p` for the parity of the address.

| Two specimens per row | Ordinary measurements | X | Y | Z |
| --- | --- | --- | --- | --- |
| Targets indexed by bit `i` | Address, auxiliary zero, no flags | `i` | `i XOR p` | `1 − Y` |
| Distractors indexed by bit `g` | Address, auxiliary `g`, own flag set | `g XOR p` | `1 − X` | `1 − X` |

The [compiler](../probefork/flags.py) also supplies a comparison sensor returning address parity. It preserves the old resolution. Installing X, Y or Z splits the same pairs. All three versions preserve single-test counts and two-test histograms. Distractors balance X even within a flag or an auxiliary value. The two alternatives Y and Z produce the same set of complete words with multiplicities. A fixed setting therefore gives indistinguishable record laws. This is a simulated reassignment of an instrument setting. We do not assume that a physical switch redraws uniformly in a real lab.

For target specimens, readings of `e` are constant on one arrangement and independent fair bits on the other. A constant string of any finite length remains possible on both. A nonconstant string eliminates the constant explanation. Without a full address each matching even address has an odd partner. Their signed differences in probability cancel. And without the correct flag a distractor with the same address and zero auxiliary bit can mimic the change under both arrangements.

Let $L=2^k$, $b$ denote the budget and $f(t)$ be the probability that $t$ independent fair bits include both values, equal to $1-2^{1-t}$ for $t\ge 2$ and zero otherwise. The optimal probabilities are

$$
 A_b=\frac{f(b-k-1)}4,\qquad
 F_b=\max_{q\in\{0,\ldots,L\}}\frac{qf(b-k-q)}{4L},\qquad
 G_b=\frac12+\frac{f(b-k)}4.
$$

Here $A_b,F_b$ mean adaptive and fixed proof, respectively. $G_b$ is the best accuracy of a mandatory guess for either strategy class. A list can reach only the $q$ addresses whose flags it buys. A controller can read `e` until the first change or until only $k$ purchases remain, then read the address and, when useful and affordable, its flag. The [proof](../article/reset.tex) shows why the same policy achieves both scores. At $b=k+3$ adaptation multiplies proof probability by $2^k$. The number of offered tests and the size of the specimen library also grow exponentially in $k$.

## How extreme can the gap be?

The reset law imposes a limit even if the number of ordinary tests is unlimited. With one resettable binary sensor and identical frozen word distributions, take the largest ratio $R_b$ of adaptive to fixed proof at budget $b$ across finite instruments with a positive fixed score. For $b\ge 3$,

$$
R_b\le \frac76\,2^{b-3},\qquad R_4=\frac73,\qquad
\lim_{b\to\infty} R_b/2^{b-3}=1.15137396128\ldots
$$

A [linear program](../tools/resetlp/README.md) gives the exact optimum at any finite budget, with [checkable primal and dual solutions](../tools/resetlp/certificates.json) through twelve. A [second set](../tools/resetlp/extended.json) extends the check to budgets 13 through 20 and six larger budgets up to 128. The [independent verifier](../tools/packcheck/README.md) uses depth and cost to price every list. A [28-name example](../tools/retestbound/README.md) attains the uniform constant with four purchases. The proof counts only justified A or B claims. Recognizing that proof is impossible earns credit separately in the environment.

For a second family use `python -m probefork retest --order 4 --budget 8`. This keeps the [earlier address instrument](../tools/depthcheck/README.md). Here the fixed proof rate is 7/104 and the adaptive rate is 11/104. The [independent optimizer](../tools/resetcheck/README.md) verifies both frontiers and a case where optimizing coverage does cost guessing accuracy.

## How large must the experiment be?

The [compact design](../tools/compactreset/README.md) gives each ordinary measurement two possible successors. At budget six, seven ordinary tests and one uncertain sensor suffice for a proof on 16% of trials adaptively and 2% with a fixed list. Both classes can guess with 81% accuracy. The earlier flag design also delays any improvement in guessing. These two effects can be studied separately.

To approach the largest proof advantage as the budget grows, the number of available ordinary tests can grow linearly. The [sharp leading coefficient](../article/width.tex) is about 1.294 tests per unit of budget in the limit. The number of possible specimens must grow exponentially. For the exact optimum, [a counting bound](../article/saturation.tex) and [a finite construction](../article/specimens.tex) determine the order of growth of the logarithm of that number.

## Read a verdict

For any realized path, count the compatible pairs of specimen and sensor tape under A and B. Divide each count by the number of names times the number of possible tapes. For a frozen setting there is only one random bit when `e` was purchased. A reset tape has one random bit per sensor purchase. When `e` was never used there is one empty tape. The verifier rejects a report that changes either integer numerator or the denominator, even if the resulting fractions are equal.

| Verdict | Required evidence | Reward |
| --- | --- | ---: |
| `A` or `B` | The opposite arrangement has zero mass. | +1 |
| `equivalent` | The two laws agree under every policy at the original budget. | +1 |
| `no-proof` | The laws differ but every attainable transcript has positive mass on both sides at that budget. | +1 |
| `unresolved` | Some policy could obtain a proof on this instrument, but both sides survive this record. | 0 |
| Invalid | Incorrect verdict, count or witness | −1 |

Equal laws and impossibility concern the entire design and original budget. They are checked using the structural formulas, independently of the particular path. Neither follows from equal counts on a single visit. The controller cannot earn impossibility credit by spending its budget badly. No information about a missed opportunity on a particular hidden specimen enters these labels.

A forced change of version is a different model. For example, two consecutive ones can then eliminate a varying target. The independent-reset formulas would be wrong if applied to that experiment.
