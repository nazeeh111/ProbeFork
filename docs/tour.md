# ProbeFork with a known instrument

[Overview](../README.md) · [When the setting is hidden](unknown.md) · [Selected experiments](placement.md)

**Choose an experiment. Diagnose the mechanism. Prove when no measurement can settle the question.**

ProbeFork is a reinforcement learning environment for adaptive experimental design. Each episode hides a fault, a mask geometry or a recorded specimen among competing explanations. An agent can inspect all their predictions but has only a few measurements to find out which explanations survive. A lucky guess earns no credit. For the known-instrument class objective, a proof that all remaining candidates agree on every test earns full credit.

[Edit the decision tree](../demo/starts.html) · [Try the offline lab](../demo/README.md) · [Calibrate an instrument](../demo/calibration.html) · [Try a noisy forecast](../demo/feedback.html) · [Share a deadline](../demo/deadline.html) · [Read the paper](../output/pdf/fixed-batches.pdf) · [Use the API](../docs/api.md) · [Reproduce the experiments](../docs/reproduce.md) · [Inspect the claims](../docs/claims.md)

![Two optimal three-reading trees. With a positive imaginary reference, starting at detector 4 identifies three masks. Switching the reference of detector 6 makes it the best start and identifies four masks.](../docs/images/starts.png)

Choose any three tests in advance and you can identify at most one of 38 masks. Change the reference wave on detector 6. **Every one of the 128 fixed subsets still identifies exactly the same masks.** The distribution of surviving set sizes and every pair of readings also agree. Yet the best first measurement changes from 4 to 6 and the optimal adaptive count rises from three to four. [Edit either strategy](../demo/starts.html) or [check all 157,500 trees](../tools/sixcheck/README.md).

**Why might a policy miss the better opening?** When a rule scores each test using a list of agreement counts for each candidate, the records of 4 and 6 stay fixed across these instruments. One bit computed from detector 3’s records lets a controller reverse their ranking and recover both optima. [Switch on the bit](../demo/starts.html#context) or [check exactly which rules the proof covers](../tools/incidencescope/README.md).

**How large can this hidden difference be?** Keep all those fixed diagnoses, all batch size distributions and joint readings through any prescribed finite order. Changing one binary test can still shift optimal adaptive certification by almost **50 percentage points**. This is the sharp supremum over growing libraries and budgets, under noiseless uniform distinct responses. The [proof](../paper/halfgap.tex) and [construction](../paper/halfgap-proof.tex) allow long experiments.

At the first budget beyond the matched orders the sharp supremum is **one sixth** across orders. No finite pair attains it. The [proof](../paper/deadline-tight.tex) constructs instruments whose optimal success rates approach one half and one third. [Execute the construction](../tools/limitfamily/README.md) or [compare the two limits](../docs/diagnosis.md).

**Why 38 masks?** With an odd number of equally likely candidates, even the *mean* number left by every fixed subset, together with the individual test frequencies, determines the full response distribution. Those adaptive optima would have to agree. [Try the reconstruction](../tools/oddprofile/README.md).

## Try it in a minute

Download the repository and open [demo/index.html](../demo/index.html) locally. The file includes the simulator, trained actions, optimal planner and verifier. In **Guided → Fork → Prove a tie**, measure detector 8. The two surviving masks agree on every test. Submit **Ambiguous**, then examine the effect of allowing one faulty reading.

From the repository root with Python 3.11 or newer, the simulator, planner and shipped policy need only the standard library. After installation, `python -m probefork guide` opens the [bundled quickstart](../probefork/USAGE.md) offline.

```sh
python -m probefork construct different-starts > twins.json
python -m probefork solve twins.json --budget 3 --proof optimum.json
python -m probefork check twins.json optimum.json --budget 3
python -m probefork solve twins.json --budget 3 --arm right
```

The left optimum is **3 of 38**, with root counts `[2, 2, 2, 2, 3, 2, 2]`. The right optimum is **4 of 38**, with `[2, 2, 2, 2, 3, 2, 4]`. The checker verifies the competing action values as well as the selected tree. Allow a lucky guess instead of requiring proof and both instruments score 8 of 38.

For a learned diagnosis on an actual gate network, run

```sh
python -m probefork play examples/circuit/mux.json --policy learned --reader witness --row 0
```

The three purchases leave rows 0, 2, 3, 7 and 11. Test 0 could separate them. The learned reader submits **unresolved** for a reward of zero. The replay row is set by the experimenter and never enters the policy observation. For an external agent with private random truth, try `python examples/pipe_agent.py examples/circuit/mux.json`.

### Millions of candidates, no expanded table

~~~sh
python -m probefork implicit --order 18 --arm base --name 65 --grating
python -m probefork implicit --order 18 --arm left --name 65 --grating
python -m probefork calibrate --order 3 --trials 2 --budget 5
~~~

Of 3,930,820 candidate masks, **65 and 2,097,217 agree on all 21 original readings**. The first command proves their ambiguity by summing the optical field. The second identifies mask 65 with the upgraded instrument in 19 readings. Success remains rare across the population, with an optimum of 188 cases. [Explore the compressed model](../docs/implicit.md).

The last command asks how to select tests on an unknown instrument. With order $k$, even unlimited independent specimens reveal nothing if each gets at most $k$ raw measurements. Give the agent exact next-answer counts at its actual histories and $k$ readings suffice for perfect calibration. [Compare the views interactively](../demo/calibration.html), [check the exact values](../docs/calibration.md) or run `ProbeFork-Calibrate-v0`.

### What can a measurement mask reveal?

[Try the last decision yourself](../demo/feedback.html). You have one target, two possible instruments and no advance knowledge of the setting. Every unused test is legal. A mask that marks which tests have both outcomes possible can still give away the best action.

~~~sh
python -m probefork feedback --order 4 --core --target 1/12 1/24 --grating
python -m probefork signal --order 6 --strength 1/4 --grating
~~~

The first command designs two instruments and replays the same draw under four ways of seeing the experiment. With 48 possible masks on each instrument, raw readings suffice in **36 of 96** cases. An informative mask raises that to **44**, and exact counts to **48**. The second command compares an unreliable bit with one that may be missing. [Design a pair with specified gains](../docs/feedback.md) or test it in `ProbeFork-Feedback-v0`.

### Billions of candidates, six learned decisions

~~~sh
python -m probefork mixture --order 34 --name 137438953447 --grating
python -m probefork mixture --order 34 --seed 17 --policy learned --grating
~~~

In this [second compressed library](../docs/mixture.md) there are 85,724,536,788 names. Symmetry permits 29 prescribed measurements before choosing the remaining six. The first command uses exact planning and identifies its mask. The second uses the circuit-trained selector on the remaining table and leaves four candidates unresolved. Across all names, both upgrades and twelve seeds, [paired RL certified 15.89%](../docs/mixture.md#size-transfer), initialization 12.89%, entropy rollout 16.82% and the optimum 19.95%. The reduction to six residual tables per arm is supplied to every policy.

## What counts as evidence?

This table applies to the known-instrument class objective. The [public specimen task](unknown.md) can award a point when the setting is unresolved but the name is proved.

| Verdict | Required evidence | Reward |
|---|---|---:|
| Identified | All readings admit exactly the named row | +1 |
| Ambiguous | The named set contains every surviving row, at least two survive, and all agree on the entire menu | +1 |
| Unresolved | Every survivor is named, and a supplied test separates two of them | 0 |
| Invalid | Any incomplete set, unjustified conclusion or invalid witness | −1 |

There is one submission. The referee reconstructs the evidence from its own history. A separate [one-error environment](../docs/robust.md) requires the conclusion to survive any one wrong reading. A proof is only as sound as the candidate library, physics and error assumptions. A missing mechanism can invalidate a formally correct diagnosis.

## Use it for RL

```sh
python -m pip install '.[gym]'
```

```python
import gymnasium as gym
import probefork.gym

env = gym.make("ProbeFork-Select-v0", domain="optics", budget=3)
obs, _ = env.reset(seed=17)
env.action_space.seed(101)
while True:
    mask = env.unwrapped.action_masks().astype("int8")
    action = env.action_space.sample(mask=mask)
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(reward, info)
        break
env.close()
```

Choose measurements alone, also predict a verdict, or submit an entire certificate. See the [eleven Gymnasium interfaces and JSON Lines protocol](../docs/api.md), [Stable-Baselines3 example](../examples/maskable_ppo.py), [policy training](../experiments/train.py) and [experiment guide](../docs/reproduce.md). Running a policy in-process assumes trusted code. The wire protocol keeps truth out of the messages. Neither is an operating-system sandbox.

To train both paired and conventional policies on fresh circuits, run the following in a new checkout with a C++17 compiler.

~~~sh
python -m pip install '.[train]'
python -m experiments.native
python -m examples.train_transfer work/first-run
~~~

The example scores every candidate on eight held-out optical systems. The [full study](../docs/reproduce.md) uses a separate, fixed sample. For a training loop in which an agent proposes its own evidence, start with the [joint actor](../tools/joint/README.md).

## What changed after training?

The primary test uses **320 diffraction systems**, each with 16 possible masks, two matched instrument configurations and budgets of three and four. Twelve training seeds saw only circuit faults. All methods below receive a deterministic reader. The numerical policies adapt an open-weight model to encode measurement statistics. They never read a natural-language lab notebook.

| Measurement rule | Certified | Mean tests |
|---|---:|---:|
| Untrained numerical selector | 43.72% | 3.250 |
| Best fixed batch | 53.87% | 3.190 |
| Conventional RL on matched menus | 69.66% | 3.332 |
| Conventional RL on ordinary menus | 71.10% | 3.324 |
| Paired RL | 70.42% | 3.328 |
| Trainable grid from scratch | 71.21% | 3.323 |
| Entropy rollout | 73.28% | 3.296 |
| Rollout with paired selector | 75.52% | 3.298 |
| Exact adaptive planner | 75.96% | 3.274 |

**The measurement rule transferred. The added value of paired training is uncertain.** The gain over initialization was 26.70 percentage points with a 97.5% crossed bootstrap interval of [22.10, 31.30]. Paired minus conventional training gave +0.76 [−0.37, 2.14]. A [second implementation with six fresh seeds and new data](../docs/learning-replication.md) gave +30.42 and +0.66 points, with the latter interval again including zero. Both studies were conducted within this project.

**What if we give the network the prediction matrix?** A [1,645-parameter selector](../docs/incidence.md) trained from scratch on circuit responses went from 44.46% to 65.60% on 320 new optical systems. It learned from counts of overlapping predictions, with a supplied consistency filter. Neither partner credit nor keeping individual second moments showed a clear advantage. Three-reading adder performance fell from 23.56% to 16.77%. Greedy entropy led the trained network on the optical average.

**A positive result on a different task failed to replicate.** In a [five-test size-transfer study](../docs/strict.md#the-64-seed-follow-up), paired credit gained 0.84 points over the conventional update in 12 seeds. On 64 new seeds with the same 195,072 held-out instrument pairs the difference was −0.15 [−0.44, +0.16]. Rotating the partner assignments also left the evidence for correct alignment inconclusive. [Every seed](../results/confirmation/tables/contrasts.csv) · [Decision rules](../experiments/confirmation/PROTOCOL.md)

**Ordinary training remained competitive.** With conventional RL held fixed, training on the matched menus trailed ordinary menus by 1.44 points, with a descriptive 95% interval of [−2.45, −0.51] for matched minus ordinary. Ordinary training used twice as many independently drawn systems and different screening. The experiment cannot isolate a pure effect of matching.

The primary generators match one- and two-test counts by class size. [An independent check](../tools/studychecks/README.md) found that none of the 320 primary optical pairs or 1,536 training pairs matched every batch profile. The [five-test census](../docs/census.md) tests that stronger condition across 356,352 ordered pairs. On these difficult cases the trained selector's opening scored 19.94% with an ideal continuation, below a random opening at 20.40%. Replanning using the same selector achieved 22.71% in complete experiments.

**Where does a learned rule help?** On 512 fresh optical systems we gave the opening to entropy and the final decision to an exact one-test rule. The trained selector in between gained 2.27 points over using entropy there [1.77, 2.77]. All twelve seeds improved. The hybrid still trailed entropy rollout by 1.63 points. With two optimized final tests the gain from the learned interior decision was inconclusive. [Compare the three interventions](../docs/handoff.md).

![The learned middle beats entropy at both budgets. The hybrid loses at three tests and gains at four against a fully learned policy.](../docs/images/handoff.png)

[Protocol](../experiments/PROTOCOL.md) · [Primary scores](../results/tables/policies.csv) · [Contrasts by seed](../results/tables/contrasts.csv) · [Planning scores](../results/lookahead/tables/policies.csv) · [Replay of 29,203,456 numerical trajectories](../docs/provenance.md)

**The gain from planning has limits.** On the [six-test challenge](../docs/named-transfer.md), 1,520,640 ordered pairs agree even on the names identified by every fixed batch. The paired policy certified 5.49% directly and 8.60% with replanning. Replanning with entropy and an exact final step reached 10.00%. With distinct full responses, [three input coordinates suffice](../tools/twoleft/README.md) to optimize the last two purchases. One-step rollout with this rule attains the 10.85% optimum.

The primary average hides a harder decision. On just 3 of the 640 primary system–budget combinations, the two instruments **required different first tests** for optimal certification. On two selected circuit and diffraction stress sets where this matters, the direct selector did worse than the best shared opening. Planning with that same selector beat the shared opening even when the agent had to finish the entire experiment itself.

![Gain over the best shared first measurement on two selected stress sets. A paired selector alone falls short. With simulated continuation it gains 1.38 percentage points on circuits and 3.26 on diffraction.](../docs/images/planning.png)

The [planning analysis](../experiments/LOOKAHEAD.md) is exploratory. Simulated measurements cost computation. The reference at zero uses the best common first move for each pair and **optimal continuations**. [Opening values](../results/lookahead/tables/margins.csv) and [actual gains](../results/lookahead/tables/realized.csv) are measured separately.

### A selector can succeed while its reader fails

A general learned reader predicted every surviving set correctly on 245,760 optical traces. It still missed 66,517 warranted resolutions and made 30 unsupported positive claims. A [structured reader](../probefork/reader.py) has a checkable guarantee through 13 tests and a [measured counterexample at 14](../results/audit/reader-boundary.json). The [MaskablePPO verdict example](../results/sb3/rollouts.json) returned unresolved on all 192 post-training trials. Mean reward alone would hide that collapse.

A separate [experiment with a 22-parameter joint actor](../docs/credit.md) gave one extra training signal for collecting conclusive evidence. On a fresh optical sample the verified fraction rose from 34.68% to 62.41%, a 27.74-point gain [16.37, 38.37]. The specific weighting rule performed similarly to using only that evidence signal for selection. Greedy entropy acquired roughly as much conclusive evidence.

## Whose diagnosis would an upgrade lose?

In the [second instrument pair](../docs/diagnosis.md), both versions resolve the very same named cases for every one of 64 fixed subsets. With three adaptive purchases, one version has a single optimal set of four cases. The other has sixteen different optimal sets of three. A change in the total can conceal a change in which diagnoses are possible together.

![Twenty fixed triples, identical on both instruments, alongside the distinct sets of cases that optimal adaptive strategies can resolve.](../docs/images/cases.png)

Try giving one fault priority. The following commands use a nine-mask example. They check the best achievable result while protecting case 0 and the cost of doing so.

~~~sh
python -m probefork retain examples/optics/priority-a.json --case 0 --proof keep.json
python -m probefork check-retention examples/optics/priority-a.json keep.json --case 0
python -m probefork retain examples/optics/priority-b.json --case 0
~~~

The maximum is six on both instruments. Keeping case 0 lowers it to five on A. Every optimum on B already keeps that case. Even the distribution of complete response words is identical. These two panels differ by a within-class swap, deliberately excluded from the main training generator.

Even on an unchanged instrument, improving the average can lose diagnoses. Ordinary replanning added 27,503 and lost 14,986 on the primary optical trials. [Preserving rollout](../docs/retention.md) added 6,686 with no losses. It checks a proposed test against the incumbent's entire set of successes before buying it.

## Share a deadline

[Open the two-device bench](../demo/deadline.html). Each device hides one of 24 optical masks. You have nine readings for the pair. Choosing which device to measure next makes a difference even though the instruments' best single-device scores agree at every budget.

~~~sh
python -m probefork construct pooled > devices.json
python -m probefork pooled devices.json --arm right --copies 2 --budget 9 --exact
~~~

Instrument B permits **384 of 576** pairs with switching and **360** if one device must be finished first. Instrument A permits 390 and 364. The [certified bounds](../docs/shared-budget.md) for larger jobs compare the two instruments under the same rule. The [Gymnasium example](../examples/POOLED.md) includes six actual PPO fits. All fell short of greedy entropy.

![The two instruments have the same optimal one-device scores. Their minimum mean completion times differ. With many devices the difference in their best success rates exceeds 98.15 percentage points.](../docs/images/deadline.png)

## Research map

| Start here | What to inspect |
|---|---|
| [Circuits](../docs/circuit.md) and [diffraction](../docs/optics.md) | Mechanisms, independent evaluation, held-out faults and geometry |
| [Matched constructions](../docs/realizations.md) | Physical realizations of the finite examples, indexed batch profiles and parity lifts |
| [What a mask reveals](../docs/feedback.md) | Compare legal actions, informative tests and conditional counts while keeping the physical problem fixed |
| [Sharp width](../docs/width.md) and [first actions](../tools/openings/README.md) | When a convex objective can separate matched instruments, and the price of a common opening |
| [Individual cases](../docs/diagnosis.md) and [preserving rollout](../docs/retention.md) | Price a required diagnosis, check the proof and improve a policy while keeping its original successes |
| [One faulty test](../docs/tolerance.md) | How requiring an error-tolerant proof changes identifiability |
| [Evidence on the same case](../docs/correspondence.md) | When paired observations can reveal a hidden correspondence between two instruments |
| [Exact challenge](../docs/census.md) | Sample instruments with the same fixed profiles and disjoint optimal starts using `python -m probefork profiles` |
| [Same fixed diagnoses](../docs/named-transfer.md) | Sample a six-test challenge with `python -m probefork named` and audit every first choice against a certified limit |
| [Learning from rows](../docs/incidence.md) | Compare learned summaries of possible answers with a control that cannot distinguish the initial instruments |
| [Size transfer](../docs/strict.md) | Compare credit, update order and measurement selection at four unseen population sizes |
| [Gymnasium replay](../tools/gymcheck/README.md) | Repeat all seven PPO fits and test the evaluator against malformed actions and claims |
| [Portable checks](../docs/replication.md) and [Lean](../formal/README.md) | Independent solvers and the exact scope of formal verification |
| [Numerical](../docs/smol.md) and [text](../docs/text-policy.md) policies | Adapted SmolLM2 and Qwen3, frozen caches and native comparisons |
| [Training incentives](../docs/credit.md) and [partners](../docs/pairing.md) | When a correct verifier favors an inconclusive experiment, and why pairing can raise gradient variance |
| [Existing circuit designs](../tools/netlists/README.md) | Simulated diagnoses on real RTL and a missing-implementation challenge |
| [Measured archives](../experiments/RECORDINGS.md) | Replay of airfoil noise and IRAS spectra with known recorded candidates |
| [Prior art](../docs/research/novelty.md) | Primary literature, code comparisons and competing explanations for the results |

ProbeFork measures adaptive decisions within a finite, known model class. It does not estimate skill at inventing a new physical law, working with unknown systematics, or conducting a live experiment. The digital and optical simulators generate distinct mechanisms. The archive tasks reuse existing measurements.

## Distribution

Code is under [Apache-2.0](../LICENSE). See the [notice](../NOTICE) for model derivatives and the [CC BY 4.0 data attribution](../probefork/data/recordings/CREDITS.md). The installable package includes a small trained selector, a structured reader and the recording tables. Training scripts, complete checkpoints, paper and raw evidence are in the full repository. The [five external circuit designs](../tools/netlists/SOURCES.md) retain their MIT notices.

[Contributing](../CONTRIBUTING.md) · [How to cite](../CITATION.cff) · [LaTeX](../paper/main.tex) · [arXiv source bundle](../output/fixed-batches-source.tar.gz)
