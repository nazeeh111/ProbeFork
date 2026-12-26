# Which conclusion survives when the setting is unknown?

[Run the simulator](../probefork/unknown.py) · [Gymnasium](../probefork/unknown_gym.py) · [Exact example](../tools/readoutcheck/README.md) · [Training protocol](../experiments/unknown/PROTOCOL.md)

A fault is fixed, but a technician may have connected one probe in either of two ways. An expert can inspect the connection **after** your last reading. Would you choose the same tests if you had to prove the fault to someone without that access?

ProbeFork names a possible setting and specimen together a *world*. Both are fixed for the episode. A controller sees all predicted answers, the possible settings and the readings it buys. It has no privileged access to the sampled world. A row index refers to the same specimen across settings.

## Reproduce a disagreement

Run these in the repository root with Python 3.11 or later. The example uses one bit of calibration and **three** purchases. Both runs use the same hidden mask and instrument.

~~~sh
python -BS -m probefork unknown --device grating --bits 1 --setting 0 --row 2 --plan assisted --target specimen
python -BS -m probefork unknown --device grating --bits 1 --setting 0 --row 2 --plan specimen --target specimen
~~~

| What the controller optimized | Measurements in order | Surviving (setting, mask) pairs | Can we name the mask? |
| --- | --- | --- | --- |
| Expert receives the setting | 0 → 0, 1 → 0, 2 → 0 | (0, 2), (1, 4), (3, 6) | No. Test 3 could still help. |
| Public proof of the mask | 2 → 0, 3 → 1, 0 → 0 | (0, 2), (1, 2), (3, 2) | Yes. All three imply mask 2. |

The second report is `unresolved` as a *world* diagnosis. Test 1 can distinguish two possible settings. You can still certify mask 2 and earn a specimen reward of one. In the first run an assertion of mask 2 would happen to be right, yet the transcript cannot justify it.

Try a small digital device or pass another generated [matched family](../examples/).

~~~sh
python -BS -m probefork unknown examples/circuit/mux.json --bits 0 --target joint --row 2
~~~

`--setting` and `--row` fix the simulated truth for replay. `--plan` tells the controller which objective to optimize. `--target` determines how a valid terminal report is scored. If no plan is specified the controller uses the target. The totals are **separate optima** for each objective over the whole experiment, including all message groups. Divide the solved and cost columns by `worlds` for probabilities and mean purchases. The single replay's result is reported separately.

## Three questions a valid report can answer

All tracks require exactly the worlds consistent with the transcript. A single world is `identified`. A complete set of multiple worlds with identical full test responses is `ambiguous`. Otherwise `unresolved` must include a test separating at least two survivors, even when the purchase budget is exhausted. Invalid submissions receive −1. An honest report receives one when the requested condition holds and zero otherwise.

| Target | Condition |
| --- | --- |
| `specimen` | Every surviving world gives the same specimen. |
| `joint` | Every surviving world gives the same complete word of readings. This includes a proved tie between different specimens. |
| `assisted` | Exactly one specimen remains **in the actual setting**. Only the terminal evaluator can use that setting. |

A complete and valid report is always required, even on the assisted task. The assisted reward can teach reliance on a capability the public reader lacks. A terminal reward of one on this task alone does not establish that a public identification was warranted.

## A local calibration bit

The built-in example has six settings. A setting chooses which two of four labels give an even parity when the context tests are read. Only one test changes. Each calibration bit discloses membership of a preselected label in that pair. Every budget $h\ge3$ has $2^h$ names. Calibration bits are free of specimen purchases and reveal nothing about which name was drawn. The prior is uniform on settings and independently uniform on names.

| Local bits | Assisted | Specimen | Joint |
| ---: | ---: | ---: | ---: |
| 0 | 1/2 | 1/2 | 1/4 |
| 1 | 5/6 | 1/2 | 1/2 |
| 2 | 1 | 2/3 | 2/3 |
| 3 | 1 | 1 | 1 |

Each column is optimized separately. At one bit every assisted-optimal tree proves a specimen identity on **5/12** of the same trials. The specimen-optimal tree reaches **1/2** even with zero calibration bits. At $h=3$, these are 20 versus 24 public identities out of 48. If the sender can encode an arbitrary function of the whole setting in one bit, the optimum rises to 7/12. [The derivation](../tools/readoutcheck/README.md) covers all budgets, minimum costs, repeated labels, unrestricted codes and exhaustive checks at small sizes.

## Control it in Python

The simulator uses only the standard library. Pass just the observation to the policy. The example below asks for an entire diagnosis of the world, including an exact certificate if several worlds can never be separated.

~~~python
from probefork import UnknownEpisode, UnknownOracle, label_groups, label_panels

allowed = next(g for g in label_groups(1) if 0 in g)
env = UnknownEpisode(label_panels(3), setting=0, row=2, budget=3,
                     allowed=allowed, target="joint")
obs = env.observe()
policy = UnknownOracle.from_observation(obs)
while (test := policy.choose(obs.remaining, obs.live)) is not None:
    obs = env.measure(test)
proof = obs.prove()
print(obs.worlds(), proof, env.submit(proof))
~~~

A report indexes the stacked table of **allowed** settings in order, with all names contiguous within a setting. `obs.worlds()` gives actual setting indices. `obs.identifiables()` lists names with *some* surviving world that a full set of tests could prove. The oracle optimizes the number solved and then the total spent, counting failures. It is exponential in the worst case.

## Use a Gymnasium agent

Install the [Gymnasium extra](../pyproject.toml) and import `probefork.gym` for registration. Use `track="select"` to let the verifier construct an honest report, or `track="submit"` to require an explicit one. Here the policy computes a certificate from the observation alone.

~~~python
import gymnasium as gym
import probefork.gym
from probefork import UnknownOracle
from probefork.unknown_gym import action, observation

env = gym.make("ProbeFork-Unknown-v0", problem="generated", domain="optics",
               bits=0, budget=3, target="specimen", track="submit")
data, _ = env.reset(seed=17)
policy = UnknownOracle.from_observation(observation(data))
while True:
    obs = observation(data)
    test = policy.choose(obs.remaining, obs.live)
    data, reward, done, truncated, info = env.step(action(data, test))
    if done or truncated:
        print(reward, info)
        break
env.close()
~~~

On the selection track actions `0` through `m-1` purchase unused tests and `m` submits early. The last purchase submits automatically. On the submission track a purchase never submits. The first entry of the action vector selects a test or one of three verdicts, the following entries mark the candidate worlds across *all* settings, and the final entry gives the separator or `m` for none. Marking any impossible setting fails verification. The helper `action(data)` encodes the honest report. The controller may always buy an unused constant test if it still has budget.

The default `problem="labels"` supplies the six settings. On `problem="generated"` there are two settings, and one calibration bit determines the setting. On the command line, supplying a family file defaults to zero bits. The six-setting CLI illustration defaults to one bit. Both Gymnasium variants expose the same dictionary of predictions, possible settings, readings (−1 for unmeasured), budget remaining and target. Never give reset seeds, simulator internals or raw artifacts to a contestant. This package is a research environment with a defined observation interface, without process isolation.

## What changes when the reader changes?

![The loss in conclusive identifications under three assisted tie choices, and learned accuracy when the changing test is removed](images/reader-loss.png)

The first study uses the earliest eligible systems in each generator stream. It makes no selection on optimal scores or conflicts. In the 320 positive-aperture systems, a planner has three purchases from seven binary measurements. For each system we enumerate the same 16 specimen names in both settings. Counts below include all 10,240 trials, with one point per supported identity.

| Choice of measurements | Reader at submission | Conclusive trials |
| --- | --- | ---: |
| Best with assistance | Informed | 3,655 |
| Best without assistance | Public | 3,367 |
| Most favorable public outcome among all assisted optima | Public | 3,159 |
| Most favorable among the cheapest assisted optima | Public | 3,081 |

Access to the setting is worth 288 wins when each policy is optimized separately. Transferring the measurements of an assisted optimizer instead costs at least 208 public wins. Requiring the assisted optimizer to use the fewest purchases costs at least 286. A conflict is unavoidable on 75 systems, rising to 91 under the extra cost requirement. On 278 systems the answer depends on *which* assisted optimum is used.

The [proof and examples](../tools/readergap/CAPACITY.md) give the tight worst-case loss at this size. A particular seven-test library allows 13 assisted wins out of 32 trials and 12 public wins when optimized separately. Both assisted-optimal trees score zero publicly. Another library has two equally cheap assisted optima with public counts 14 and zero. Choosing just one maximizer could create a large spurious loss.

[Exact ranges by population](../results/unknown/tables/optima.csv) · [Minimum library size](../tools/readergap/SCREEN.md) · [Perfect assistance at larger budgets](../tools/screencheck/README.md)

## Does changing the training reward help?

We trained 168 policies on 1,024 digital circuits. Each network has 720 trainable parameters. It ranks measurements from the predicted numbers of survivors, names, full words and the balance of future readings. During fitting some conditions integrate terminal rewards over all possible trajectories. Others use sampled policy gradients. All policies use a deterministic program to make the final evidence report. No labels identify the best next purchase.

The table shows the four planned comparisons on the 320 aperture systems. All are percentage points of public identification. The 98.75% intervals resample training seeds and instruments, keeping the same trials together. They account for the four primary contrasts.

| Comparison | Difference | Interval |
| --- | ---: | ---: |
| Public minus assisted reward, integrated | +0.29 | [−0.06, 0.67] |
| Public minus informed reward, sampled | +1.25 | [−0.56, 3.19] |
| Public minus joint reward, integrated | +14.66 | [13.48, 15.85] |
| Public minus masked correspondence, integrated | +5.64 | [4.55, 6.74] |

The direct Public policy reaches **28.24%**, compared with 10.96% before training. Its advantage over the assisted reward remains uncertain. A controller maximizing joint classes can certify genuine ambiguities and receive full credit for them. Such certificates need not identify a specimen. On Public's trajectories, assuming one setting would make 9,487 of 138,290 hypothetical name claims unsupported. The supplied reader rules them out.

### The strongest inexpensive baseline changes the interpretation

Public beats entropy rollout by 1.75 points. A stronger control tries each opening and the best *fixed pair* of follow-ups on each possible answer. It takes the first follow-up from the chosen pair, then reselects its final test. This split-and-replan rule scores **29.49%** and uses 2.964 readings on average. Public uses 2.996. The exact optimum reaches 32.88% with 2.758 readings.

We also barred the test whose response changes between settings. We kept all seven columns in the input. The Public advantage over the masked controller fell from 5.64 to 1.24 points. Even split and replan using just ordinary tests achieves 29.18%. These follow-ups used the known outcomes to design a stronger control. They show why avoiding an uncertain test may look like learning how to interpret it.

[Planned comparisons](../results/unknown/tables/contrasts.csv) · [All seeds](../results/unknown/tables/per_seed.csv) · [Held-out replay](../tools/unknownreplay/README.md) · [Training reconstruction](../tools/unknownfit/README.md) · [Action restriction and re-planning](../tools/unknownavoid/README.md)

The [next study](placement.md) changes which names align while holding every reading law fixed. It deliberately selects systems where a common opening always costs identifications.
