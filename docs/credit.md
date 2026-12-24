# How a correct verifier can favor a weaker experiment

Consider two sensor strategies. The first produces a conclusive tie, but the learned reporter always mistakes a tie for an identification. The second leaves several distinguishable candidates. The reporter submits a valid unresolved report.

The verifier gets both decisions right. The second strategy earns 0, beating the first at −1. **Training to maximize that score can reward collecting less evidence.** This is a property of the objective in combination with a fallible reader. It does not show intentional evasion by a model.

## A reproducible case

For the frozen count reporter trained with seed 101, three measurements on a constructed 39-fault circuit give the following totals. Each candidate is tested exactly once under each schedule.

| Buy these tests | Conclusive observations | Verified diagnoses | Invalid submissions | Signed total | Training utility |
|---|---:|---:|---:|---:|---:|
| 0, 1, 2 | 8 | 0 | 8 | −8 | −2,426 |
| 3, 4, 5 | 7 | 7 | 0 | +7 | −2,489 |

The first schedule isolates a whole class of eight faults. The reader gets every one of those reports wrong. The second isolates seven singleton faults. These two schedules attain the maximum evidence and the maximum signed score respectively. No tree can do both. The [enumerator](../experiments/incentives/threshold.py) computes the best signed return at each reachable level of evidence. The [record](../results/incentives/threshold.json) also checks the actual reporter, the simulator and the Verilog device at two, three and four purchases.

~~~sh
python -m experiments.incentives.threshold
python -m experiments.incentives.threshold --verilog
~~~

Use the second command for source-level simulation with Icarus. For the related case where a single detector changes the incentive while preserving every batch profile, see [the matched construction](../tools/joint/MATCHING.md).

## Two scores, two questions

The public benchmark score `reward` is always the signed verdict score. A separate training option credits the record. Let $A$ equal 1 if an exact reader could certify a whole class from this transcript, and 0 otherwise. This needs only the acquired bits and the public predictions. It does not require computing an optimal tree. For $N$ uniformly likely rows, use

$$
U = R + 2N (A-1).
$$

| Terminal outcome | Public reward $R$ | Training utility $U$ |
|---|---:|---:|
| Valid identification or ambiguity | 1 | 1 |
| Invalid claim on conclusive evidence | −1 | −1 |
| Valid unresolved report | 0 | $-2N$ |
| Invalid claim on inconclusive evidence | −1 | $-2N-1$ |

For a fixed transcript, reporting accurately is always better. Across different transcripts, this utility deliberately prefers conclusive evidence even at the expense of correct reporting. It can penalize an honest unresolved report more than an invalid submission on a conclusive record. **Never quote the training utility as a certificate rate.** Report availability, valid certificates, unsupported claims and the signed score separately.

The [proof](../paper/incentives-proof.tex) gives a sharp universal threshold. On a fixed finite uniform panel with $N\ge2$, no discounting, an arbitrary deterministic reporter and utility $R+\lambda(A-1)$, any $\lambda>2N-3$ prioritizes conclusive records and breaks ties by signed return. At equality an inferior record count can tie. If the reporter fails on every conclusive tie and is otherwise correct, a sufficient strict threshold is the smaller of $N$ and $2^{b+1}-1$ for budget $b\ge2$. The budget term is sharp even for this restricted reader. These are statements about exact optima. They do not promise that an optimizer will find them, that two stochastic policies will be ranked consistently or that the same bound holds under a nonuniform prior.

## What can changing one detector do?

Take a different [16-case family](../tools/creditcheck/THRESHOLDS.md). At three purchases both settings agree on every labeled two-reading distribution, even within class-size strata. They have identical best fixed utility at **every** nonnegative weight. Their adaptive maxima are eight conclusive records and a signed total of seven, considered separately.

The smallest weight above which the adaptive optimizer must prioritize evidence is **15 on A and 7 on B**. On A every evidence maximizer resolves eight tied cases. The reporter loses all eight. On B an adaptive policy resolves four ties and four singletons, leaving four correct diagnoses. Maximizing signed score instead gives seven valid diagnoses on either instrument. The larger batch profiles here can differ.

~~~sh
python -BS -m tools.creditcheck.paired
python -BS -m tools.creditcheck.devices --example optics > incentive.json
python -BS -m probefork solve incentive.json --budget 3
python -BS -m probefork solve incentive.json --arm right --budget 3
~~~

The first command checks the signed and weighted objectives with the fallible reader. The last two solve for evidence with a perfect reader.

## Try it in Python

~~~python
from probefork import Report, Table, training_credit

t = Table(3, (4,))  # rows 0 and 1 read zero, row 2 reads one
bad = Report("identified", (0,))
tie = Report("ambiguous", (0, 1))
record = ((0, 0),)
assert training_credit(t, record, bad, budget=1).reward == -1
assert training_credit(t, record, tie, budget=1).utility == 1
open_case = Report("unresolved", (0, 1, 2), 0)
before = training_credit(t, (), open_case, budget=1)
assert (before.conclusive, before.reward, before.utility) == (False, 0, -6)
~~~

The caller is responsible for the authenticity of the observations. In the [Gymnasium wrapper](../probefork/gym.py) the environment owns the transcript.

~~~python
import gymnasium as gym
from probefork.gym import EvidencePriority

env = EvidencePriority(gym.make("ProbeFork-v0", budget=3))
observation, _ = env.reset(seed=17)
unresolved = env.unwrapped.m + 2
_, utility, done, _, info = env.step(unresolved)
assert done and utility == -32
assert info["verified_reward"] == 0 and not info["conclusive"]
env.close()
~~~

Apply the wrapper directly to a noiseless ProbeFork environment. Use undiscounted returns. Illegal actions get the lowest training utility. The public [one-error task](robust.md) has a different information model. The wrapper rejects it.

## Did the intervention improve learning?

The [joint study](../tools/joint/README.md) trains both the experimenter and reporter from the signed terminal reward alone. The [credit study](../experiments/incentives/PROTOCOL.md) supplies the extra bit only at training time, after the last purchase. It also tests a control receiving the other arm's evidence, subtraction of partner evidence as a baseline and dropping the signed term from the acquisition update. In this study the gradient of each policy component is scaled separately. The generic wrapper returns a single scalar. These can lead to different clipped updates. See the [claim ledger](claims.md) for results and limitations.


### Fresh circuit-to-optics transfer

![Changes in evidence and verification by optimization seed. Seed 239 gains 27.57 points in conclusive records and loses 4.43 points in verified diagnoses.](images/credit.png)

We retrained a 22-parameter joint actor with five acquisition signals, two parameterizations of its report head and twelve optimization seeds. Each run used 36,864 circuit episodes. The deployment metric is the ordinary signed reward, with conclusive observations and valid certificates recorded separately.

| Fresh optical systems | Conclusive record | Verified diagnosis | Unsupported claim |
|---|---:|---:|---:|
| Original signed objective | 37.91% | 34.68% | 2.51% |
| Priority for own record | 66.67% | 62.41% | 1.48% |
| Counterpart's record instead | 27.63% | 21.71% | 4.92% |
| Entropy-greedy with exact reader | 66.58% | 66.58% | 0% |
| Exact planning and reading | 76.21% | 76.21% | 0% |

The two planned comparisons on 320 new systems gave **+28.75 percentage points** in conclusive evidence [19.88, 36.86] and **+27.74 points** in verified diagnoses [16.37, 38.37]. The 97.5% intervals resample whole seeds and systems within the frozen design. Results average over both report heads. On 128 held-out homometric systems the verified improvement was 27.88 points [17.94, 37.53] at a descriptive 95% level.

The extra terminal evidence bit helped here. Simply training measurement choices with that bit alone worked about as well. Adding the counterpart as a baseline changed verification by −0.029 points [−0.143, 0.076]. The training intervention recovered roughly the evidence available with entropy-greedy. It did not establish either a benefit beyond that baseline or a decrease in unjustified certainty. One seed gained 27.57 points in evidence and lost 4.43 points in verification.

[Recorded plan](../experiments/incentives/PROTOCOL.md) · [All controls and rates](../results/incentives/tables/rates.csv) · [Paired differences](../results/incentives/tables/contrasts.csv) · [Training histories](../results/incentives/training/) · [Independent audit](../tools/creditcheck/RESULTS.md)

The [full-profile variant](../tools/creditcheck/PROFILED.md) strengthens the theoretical comparison. A five-test instance has identical profiles for every fixed subset, including full-class sizes within cells. Yet the critical weights are 3 and 7. A second case with the seven-test training dimensions has thresholds 11 and 7.

### Wrapper ordering

Put `EvidencePriority` next to the environment, inside any optional reward transformations. It checks the returned grade and terminal fields against the original referee record. During review, changing the sign of every reward before computing priority credit could flip an incorrect conclusive report from −1 to +1. The [regression test](../tests/test_credit.py) now requires that composition to fail. None of the published training runs used that wrapper stack. Arbitrary code inside the referee process remains trusted.
