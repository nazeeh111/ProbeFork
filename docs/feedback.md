# What does an informative mask tell an agent?

[Try the last decision](../demo/feedback.html) · [Open the planner](../probefork/feedback.py) · [Read the proof](../paper/masks.tex) · [Inspect every comparison](../results/disclosure/summary.tsv)

Imagine an optical bench with two possible settings. You know how both instruments work. The operator has chosen one setting by a fair coin and drawn a specimen uniformly from its candidate library. You choose the measurements. When you stop, the operator interprets the evidence using the correct setting. Until then you receive no score or hint that the problem has already been solved.

**Every unused test is legal in every view.** Even if you could predict its result, you can buy it. An interface that marks potentially useful measurements can tell you more than which actions are available.

| View | Information at a decision |
|---|---|
| `raw` | Only purchased indices and readings |
| `mask` | Raw plus a mark on each unused test with both outcomes possible in the actual setting |
| `counts` | Raw plus the actual number of candidates predicting zero and one on each unused test |
| `known` | The setting before the first purchase, then the readings |

The experiment awards one point for resolving a full response class. Multiple indistinguishable names require a certificate that the entire class remains possible and all its predictions agree. If further tests could still help but the budget is exhausted, the correct verdict is unresolved. The controller is scored on measurement choice. The final proof concerns the actual instrument.

## Change one thing at a time

~~~sh
python -m probefork feedback --order 6 --family routing --grating
python -m probefork feedback --order 6 --family balance --grating
python -m probefork feedback --order 4 --core --target 1/12 1/24 --grating
~~~

Each command replays one hidden drawing in every view. With `--grating`, each purchase also sums the field of a physical mask in the ideal diffraction model. The aggregate optimum printed next to each replay covers **every** candidate in both settings.

| Pair | Raw | Mask | Counts | Known | Cases |
|---|---:|---:|---:|---:|---:|
| Routing at order 6 | 144 | 250 | 250 | 250 | 272 |
| Balance at order 6 | 80 | 80 | 130 | 130 | 528 |
| Specified gains at order 4 | 36 | 44 | 48 | 48 | 96 |

The first two pairs have the same deadline of seven readings. Every fixed subset identifies the same names on its two settings. All labeled laws through six readings and all fixed cell-size profiles agree. In routing the mask reveals enough to choose the final measurement. In balance the mask never differs. A test splitting four survivors 2 against 2 identifies nobody, while a split of 1 against 3 identifies one.

The guarded settings cannot be made identical by permuting tests and reversing their polarities. The third command deliberately removes the guard names and allows a polarity reversal.

## Ask for a pair with specified difficulty

For a two-setting comparison let $x$ be the optimal probability gain of Mask over Raw, and $y$ the *additional* gain of Counts over Mask. With distinct full responses, labeled reading distributions matched through $k$ and a budget of $k+1$, the sharp joint bound is

$$
x \ge 0,\qquad y\ge 0,\qquad x + 4 y \le 1/2.
$$

Every point in this triangle can be approached by growing the matching order, with only one test changed and only $k+4$ tests in total. At one fixed order the attainable values are discrete. `nearest` enumerates the two integer thresholds in this family and minimizes squared error. Specify probabilities as strings or fractions to make ties reproducible.

~~~python
from probefork import DisclosureDesign

design = DisclosureDesign.nearest(34, "0.20", "0.05")
print(design.balance, design.routing, design.n)
print(design.successes)
print([round(100 * float(gain), 3) for gain in design.gains])
~~~

The thresholds are 15 and 22. The library contains 46,571,042,748 names per setting. The achieved increments are **20.102 and 5.502 percentage points**. The code counts by context weight, without constructing billions of rows. Use `design.instrument("left")` to draw and measure a single actual specimen. A small design has `tables()` for a full expansion and `panels("grating")` or `panels("circuit")` for executable simulators. These are controlled embeddings of a response table. The circuit and positive-aperture training generators have separate physical constraints.

![Order-34 instruments approach the triangle of possible gains. In the original apertures the mask accounts for most of the observed gain. On the five- and six-test censuses the timing of the setting announcement matters more.](images/disclosure.png)

With repeated responses, let $W$ bound the largest class on at least one instrument. The joint inequality becomes $x+(1+3/W)y\le1/2$. The largest possible $y$ is $W/[2(W+3)]$. A further bound $x+2y\le W 2^k/N$ depends on the number $N$ of names on each instrument. The [proof](../paper/masks.tex) and [Lean development](../tools/feedbackbound/README.md) give integer refinements. Try `tables = alias_pair(k, W)` with `FeedbackOracle(*tables, classes=True)`. The [width calculation](../tools/maskcheck/WIDTH.md) shows what is lost with one fewer test.

## Run an actual experiment

~~~python
from probefork import BlindEpisode, DisclosureDesign, FeedbackOracle, blind_action

pair = DisclosureDesign(order=4, balance=1, routing=3, guarded=False)
left, right = pair.panels("circuit")
solver = FeedbackOracle(left.compile(), right.compile(), classes=True)
trial = BlindEpisode(left, right, arm=1, row=11, budget=5, view="counts")
while True:
    observation = trial.observe()
    outcome = trial.step(blind_action(observation, solver))
    if outcome is not None:
        proof, score = outcome
        print(proof.verdict, proof.candidates, score.spent)
        break
~~~

Use `BlindEpisode` with any two equally sized binary tables or two panels of the same shape. Only the referee receives the arm and name. A policy sees both public prediction matrices, the purchases and readings, every message supplied so far, and the remaining budget. An empty survivor mask in `observation.live` excludes that setting. Keep earlier messages, since later signals can agree after an earlier one has disclosed the setting. A purchase is a zero-based index, and `None` submits early. The oracle optimizes total certificates first and minimizes expected tests among ties. Its count and negative cost are summed over the $2N$ equally likely arm and name pairs.

For the exponentially sized instruments, use `FeedbackEpisode` and `feedback_action`. The policy first buys a prescribed prefix of exchangeable context bits, then solves the small residual table. `feedback_value` gives the optimal success count and the minimum purchases **subject to that prefix**. At high orders, buying the prefix first can cost extra. See [unrestricted routing costs](../tools/forecastcheck/COSTS.md) and [balance costs](../tools/maskcheck/TAIL.md). For arbitrary finite tables `FeedbackOracle` has no such restriction. Finite search can be exponential.

### Gymnasium

~~~python
import gymnasium as gym
import probefork.gym
from probefork.feedback_gym import optimal_action

env = gym.make("ProbeFork-Feedback-v0", order=4, view="mask", family="balance")
obs, _ = env.reset(seed=17)
while True:
    legal = env.unwrapped.action_masks()
    helpful = obs["informative"]
    action = optimal_action(obs, family="balance")
    assert legal[action]
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(reward, info)
        break
env.close()
~~~

Use the same seed across views for paired experiments. Keep the seed private in evaluations. The last action is submit. `history` pads unused rows with −1, `remaining` is a one-element array, `arm` uses 0 for hidden and 1 or 2 for the two settings. `counts` stores branch sizes in binary, least significant digit first, and is zero outside the counts view. `informative` appears only in the mask view. To run a mixture use `family=design` in both calls and set `order=design.order, guarded=design.guarded` in `gym.make`.

## One bit, two kinds of noise

~~~sh
python -m probefork signal --order 6 --strength 1/4 --grating
~~~

When full words are distinct, one yes-or-no answer before the final purchase suffices to recover the benefit of counts at the first unmatched deadline. The question asks if a particular publicly chosen test can isolate at least one name. No hint is drawn if one choice is optimal, including cost, on both settings. A signal of strength $\lambda$ either flips the answer with probability $(1-\lambda)/2$ or withholds it with probability $1-\lambda$. These two channels have the same optimal certification rate. They can differ in minimum cost. A missing reply and a reply that could be wrong can support different decisions about giving up.

At order six the optimal count is 165 of 272 at strength one quarter, below 170.5 from interpolating between the endpoints. The opening plan changes with reliability. On the 38-mask example the count stays at 6 of 76. At strength one half, flips require 228 purchases across those cases while erasures require 219.5 in expectation. A perfect answer reduces both totals to 188.

Use `Signal(Fraction(1, 4), "erase")` or `"flip"` with `SignalEpisode`. The Gymnasium view `"signal"` takes the same specification through `signal=`, and `optimal_action` needs it too. A question and reply of −1 mean no question was required. A nonnegative question with reply −1 denotes an erasure. Re-reading the observation never redraws the reply. The channel is for the routing family. See the [general cost calculation](../tools/signalcheck/COSTS.md), [independent checks](../tools/signalcheck/README.md) and [exact curves](../paper/feedback.tex).

## What happened on the benchmark tasks?

We hid the instrument in 1,296 original paired and stress systems and 640 later systems, then repeated the comparison on both disjoint-opening censuses. The [plan](../experiments/disclosure/PROTOCOL.md) was fixed locally after inspecting the earlier studies. The comparison uses exact planning, with no new training. In the original learning tasks the controller was already shown the instrument's response table. There it could compute both masks and branch sizes on its own.

For the original **320 positive-aperture systems**, each setting has 16 possible names. All 10,240 setting and name pairs count. The following descriptive intervals are pointwise 95% percentiles over 20,000 whole-system resamples at three purchases.

| Added information | Optimal total | Net gain in percentage points | Systems with strict improvement |
|---|---:|---:|---:|
| Raw readings | 5,707 | — | — |
| Informative mask | 5,768 | +0.596 [0.332, 0.898] | 23 of 320 |
| Exact counts | 5,781 | +0.127 [0.059, 0.215] | 11 of 320 |
| Setting from the start | 5,785 | +0.039 [0.010, 0.078] | 4 of 320 |

The mask closed 61 of the 78 cases in the *net* gap. It did not preserve every raw success. The selected mask trees gained 186 and lost 125 relative to the raw trees. A separate [tie sensitivity analysis](../tools/disclosurecheck/ties.json) holds maximum certification and minimum cost fixed. At three tests, the raw trees can identify between 2,445 and 2,675 individual names, and the known-setting trees between 2,430 and 2,654. Either ordering is possible. At four tests every such optimum identifies 5,527 with raw readings and 5,596 with advance knowledge.

On the six-test census all three hidden-setting policies achieve **9.128%**. The known-setting optimum reaches **10.854%**. The full increase is forced by the first decision. Waiting for final forecasts is too late. These pairs were selected for incompatible optimal openings. Their frequency is not a population estimate for ordinary instruments.

[All 26 comparisons](../results/disclosure/summary.tsv) · [Exact rates, costs and confidence intervals](../results/disclosure/summary.json) · [Every path](../results/disclosure/paths) · [Independent replay and corruption tests](../tools/disclosurecheck/README.md) · [Paper](../paper/catalog.tex)
