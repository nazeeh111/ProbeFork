# Run a diagnostic experiment

Python 3.11+ suffices for the public package. Work from the project root. Use `python -m pip install .` for a standalone install, or `python -m pip install -e '.[gym]'` to develop an agent. The optional training and analysis modules run from a source checkout.

## The referee owns the transcript

```python
from probefork import Episode, generate, prove

family = generate(17, domain="circuit", n=16, m=6)
family.check()
episode = Episode(family.left, row=5, budget=3)

def policy(obs):
    # Greedy entropy with a uniform prior. Only the observation enters this function.
    possible = obs.live
    def balance(j):
        one = possible & obs.table.columns[j]
        return min(one.bit_count(), (possible ^ one).bit_count())
    legal = obs.table.splitters(possible) if obs.remaining else ()
    return max(legal, key=balance) if legal else prove(obs.table, obs.history)

while True:
    action = policy(episode.observe())
    if type(action) is int:
        episode.measure(action)
    else:
        print(action, episode.submit(action))
        break
```

The experimenter chooses the row only in local replays like this one. For evaluation, fix the policy and the public task **before** drawing the truth. Use the uniform prior or report a different prior and adapt the reference method. Pass only `Observation` to an agent. Pass neither the family nor the experiment object. For untrusted submissions isolate the agent from the referee, its files, process state and random generator.

- `Table(n, columns)` is immutable. Column `j` is an integer whose bit `i` is candidate `i`'s answer. Indices start at zero. `rows()` expands this matrix. `blocks` partitions the rows by identical complete words.
- `Panel` is an executable candidate library. `compile()` evaluates every response. `read(row, j)` independently calls the domain simulator for that candidate and test. An episode compares each simulator answer with the compiled table before applying any error.
- `history` is the ordered sequence of purchased index and observed bit pairs. `live` is a bit mask of possible rows. `available` includes every unused test when the budget is positive, including a redundant test.
- `measure(j)` consumes one unit and returns the new observation. It rejects duplicates, invalid indices and exhausted budgets. `submit(Report(...))` consumes the only submission. `Result` records `valid`, `reward`, `spent` and `unjustified`. The latter marks invalid positive claims. A bad refusal is invalid, too.
- `prove(table, history)` constructs an exact report. `verify(table, history, report, budget=b)` checks a logical implication. It cannot authenticate the supplied history. The referee uses its own private history. A valid report names every survivor exactly once, with no extra rows.
- `Witness()` is a trained alternative to `prove`. It evaluates four learned coefficients as rational numbers. The bundled weights cover at least two candidates and 1–13 tests on realizable noiseless transcripts. The reader refuses wider inputs unless explicitly asked to extrapolate. See the [failing width-14 case](../examples/recorded/airfoil-width14.json).

A test is single-use. In the noiseless task a column splitting the surviving set is automatically unused. A separator for a valid unresolved answer can cost more than the **remaining** budget. In the [one-error task](robust.md) a separator can even be an already purchased measurement because it only witnesses a difference between two clean predictions.

## Use the same system under different capabilities

```python
from probefork import Oracle, blind_regret, generate, upgrade, check_optimum

family = generate(41, domain="optics", n=16, m=6)
left, right = (panel.compile() for panel in (family.left, family.right))
solver = Oracle(left)
print(solver.value(3), solver.fixed(3), solver.q(3))
print(blind_regret(left, right, 3))
print(upgrade(left, family.slot, 3))
assert check_optimum(left, 3, solver.proof(3))
```

`family.base` contains `m` tests. The same hidden row is meaningful in every arm. The left and right inserts at `family.slot` both refine the original partition to the same new partition. The control leaves the old partition intact. The generator checks a nontrivial change, single and pair counts and additional summaries. See [what is matched](../paper/design.tex). The stronger [analytic constructions](realizations.md) additionally match all indexed batch profiles. A generated pair need not satisfy that stronger condition.

`generate` searches a bounded number of candidate libraries. `draw` gives an ordinary menu with no matching requirement. The Python generator defaults to `n=12, m=8`. The CLI, gym interface and main study use `n=16, m=6`. Requested sizes must have 8–24 rows and 3–24 base tests. A feasible match may not exist in a given search. Catch `LookupError`, keep the failure in any sampling log, and choose a different seed or explicit search allowance. `disjoint_at=b` conditions on disagreement between optimal first tests at budget `b`. Use this for a stated stress test, never to estimate the prevalence of disagreement.

| Domain | `train` | `mechanism` | `structure` |
|---|---|---|---|
| `circuit` | Stuck signal | Miswired input | Carry and parity circuit |
| `optics` | Positive masks | Signed amplitudes | Homometric constructions |
| `airfoil` and `iras` | [Recorded readings](../experiments/RECORDINGS.md) | Unsupported | Unsupported |

`Oracle` recursively considers all informative actions with optional stopping. It maximizes certified row count, then minimizes total cost summed over all truths. `value` returns solved count and negated cost. `q` forces each first action. `fixed` returns the best nonadaptive count and a subset. `best_guesses` optimizes correct guesses, which can include unsupported ones. `LeafOracle` compares entropy, posterior size and list miss costs. `ErrorOracle` treats at most one faulty reading. Complexity grows rapidly with width, budget and support. Start with the small examples.


## Price a case or plan for two instruments

~~~python
from probefork import JointOracle, Oracle, Retention, Table, check_optimum

a = Table(8, (63, 64, 3, 243, 234))
b = Table(8, (63, 64, 3, 243, 233))
weights = (4, 1, 1, 1, 1, 1, 1, 1)
solver = Oracle(a, weights=weights)
result = solver.value(3)
assert (result.solved, result.neg_cost) == (9, -29)
assert check_optimum(a, 3, solver.proof(3), weights=weights)
assert Retention(a, cases=[0]).value(3).kept == 1
joint = JointOracle(a, b)
assert joint.value(3).both == 6
left_policy, right_policy = joint.policies(3)
~~~

Positive integer weights implement an exact rational prior. Here the success probability is 9/11 and expected cost is 29/11. Supply the weights independently to the checker. Weighting changes the planning objective. Every consistent row still has to appear in a valid report. The JSON certificates encode very large integers in canonical hexadecimal for portability.

- `Retention(table, cases, first="keep")` maximizes protected successes, then total successes. Compare `kept` to the list size before assuming the constraint is feasible. `first="total"` reverses priorities. [Protect an existing diagnosis](retention.md) shows how to verify both.
- `SuccessSets(table).frontier(b)` returns all inclusion-maximal success sets as row masks. `JointOracle` designs two separate trees for the **same** hidden row. The public tables must be in matching physical row order. The returned policies run independently with their own budgets. The number of undominated sets can grow exponentially. [When the correspondence matters](correspondence.md) gives the limits of unpaired training.
- `PooledEpisode` gives independent devices **one shared budget**. `PooledOracle` maximizes the probability of certifying every device. Equal probabilities can yield different measurement orders and mean costs. `budget_limits(copies)` gives the smallest budget allowing any success and the smallest guaranteeing it. [Shared deadline](shared-budget.md) gives a complete replay and certified bounds for larger jobs.

## Draw a pair with matching profiles for all 32 fixed batches

~~~python
from probefork import Oracle, profile_pair

family = profile_pair(17, n=16, domain="optics")
family.check()
a, b = (p.compile() for p in (family.left, family.right))
best = []
for panel in (a, b):
    qa = [v.solved for v in Oracle(panel).q(3)]
    best.append({j for j, v in enumerate(qa) if v == max(qa)})
assert best[0].isdisjoint(best[1])
~~~

`python -m probefork profiles --seed 17 --n 16 --domain optics` emits the compact family. Use `domain="circuit"` for a stuck-signal realization. The same seed produces the same response tables in the two domains. Use `generate` for the independent physical proposals used in the main study.

`profile_pair` draws a representative with the [census weights](census.md), randomizes its presentation and re-executes both arms and the control. The package ships the supports without oracle scores. Sizes are 12, 14, 16, 18 and 20. In Python, `n=None` mixes all sizes with their census multiplicities. Each pair has distinct complete signatures and disjoint optimal first-action sets at budget three. It can assign different identities to the cases a fixed batch solves. This is a selected challenge with repeated representatives across seeds. Do not split it into training and testing by seed alone.

## Keep even the fixed diagnoses identical

`named_pair` draws a six-test problem with matching labeled counts through pairs, matching profiles on all 64 fixed batches and identical sets of named diagnoses on every batch. No test is an optimal first purchase on both instruments at budget three, even though both optimal counts agree. The [six-test population](named-transfer.md) has 150 distinct representatives. Choose 26, 28, 30, 32 or 34 rows, or `None` to mix those sizes. This changes the size of the compact panel. The standard generator's search limits are unchanged.

~~~python
import gymnasium as gym
import probefork.gym
from probefork import named_pair

pair = named_pair(17, n=30, domain="optics")
env = gym.make("ProbeFork-Select-v0", n=30, m=5, pool=[pair.left, pair.right], budget=3)
observation, info = env.reset(seed=41)
assert observation["predictions"].shape == (30, 6)
env.close()
~~~

Here `m=5` is the number of base tests. Adding the selected detector gives six actions. Use `python -m probefork named --n 28 --domain optics` for a JSON export or `python -m probefork construct different-starts` for the seven-test example in which the optimal counts also differ.

## Combine a learned selector with an exact ending

A hybrid policy maximizes binary reading entropy at the opening, calls its middle selector only on interior measurements and optimizes either the last one or the last two tests. It can count the mass of a repeated class. An exact suffix takes precedence if the total budget is short.

~~~python
from probefork import Handoff, Selector, generate

table = generate(211, domain="optics", n=16, m=6).left.compile()
actor = Handoff(table, 4, Selector(table).choose, suffix=2)
assert actor.choose(table.full, 4) in table.splitters(table.full)
~~~

Use `--policy hybrid` or `--policy hybrid-two` with `probefork play`. The corresponding controls `entropy-last` and `entropy-two` use entropy for interior purchases as well. The portable scorer uses seed 101 and Python floating-point arithmetic. Use the [experiment code](../experiments/handoff/PROTOCOL.md) to reproduce all twelve seeds and the float32 tie behavior.

## Unknown settings and a public diagnosis

Use `UnknownEpisode` when one hidden setting and one hidden specimen are fixed for the trial. Supply aligned panels or response tables in setting order. `observation.worlds()` gives all compatible (setting, row) pairs, while `observation.specimens()` gives distinct names across settings. `observation.prove()` builds the complete **world** report. The verifier checks that report before computing reward.

| Target | A valid report earns one when |
| --- | --- |
| `"specimen"` | All surviving worlds name one specimen |
| `"assisted"` | There is exactly one surviving name in the privately known true setting |
| `"joint"` | All surviving worlds have the same full vector of readings |

The assisted reward does not reveal the setting during measurement. A correct public name can coexist with unresolved worlds. For the semantics, examples and independent checks see [the three reader rules](unknown.md) and [matched placements](placement.md).

~~~python
from probefork import DepthChallenge, UnknownEpisode, UnknownOracle, Utility

task = DepthChallenge(order=3)
tables = task.tables("B")
exact = UnknownOracle(tables, target="specimen")
assert tuple(q.solved for q in exact.q(task.budget)) == task.openings("B")

referee = UnknownEpisode(tables, setting=1, row=0, budget=task.budget,
                         target="specimen")
view = referee.observe()
policy = Utility.shipped().sign.planner(view)
while (j := policy.choose(view.remaining, view.live)) is not None:
    view = referee.measure(j)
evidence = view.prove()
print(view.history, view.specimens(), evidence, referee.submit(evidence))
~~~

`DepthChallenge(order=k).prices()` computes total optimal public identifications across A and B without enumerating an exponential library. At order three, the two arrangements together offer 48 successes among 176 worlds. Sharing the opening reduces that to 32. `tables` builds explicit models for small instances, and `episode("B", 1, 0, device="grating")` runs the same case through physical diffraction. The other executable device is `"circuit"`. See [size limits and exact prices](../tools/depthcheck/README.md).

`Utility.shipped().planner(view)` runs the **smooth** lookahead used by the first prespecified Plan seed. The verified planner above uses its thresholded rule after checking the setting cap. This certificate applies to any aligned model with up to two possible settings. A third setting can break it. `Utility.shipped().sign.counterexample(3)` returns a failing (worlds, repeated names) cell. `CanonicalPlanner(view, verified=True)` first removes a common factor from the multiplicities of identical setting tables. It preserves their relative frequencies and still consumes the original survivor masks. These policies receive neither the episode object nor the hidden setting. [Try the label stress test](../experiments/refinement/README.md)

## Gymnasium

Import `probefork.gym` before `gymnasium.make`. For the four table-based tasks below, options include `domain`, `mode`, `n`, `m`, `budget`, `arm`, `pool`, `render_mode="ansi"` and `one_error=True`. The default `arm="random"` samples uniformly from left, right and control. Use `"base"` for the original menu, `"ordinary"` for an unconditioned one, or `"left"`, `"right"` or `"control"`. If a nonempty `pool` of panels is supplied, the environment draws from it uniformly instead of generating. All panels must have the same shapes. Let `w=m` on the base and `w=m+1` otherwise.

Each observation has `predictions` (binary matrix of shape `[n,w]`), `readings` (length `w`, with −1 for an unmeasured coordinate) and `remaining` (one-element integer array). Each episode samples a truth uniformly. Nonterminal rewards are zero. A terminal response returns `terminated=True`, `truncated=False` and the grading information. Call `reset` before starting again. The horizon is part of the task and does not trigger an external time-limit truncation.

| Registered ID | Actions | Who constructs the evidence? |
|---|---|---|
| `ProbeFork-Select-v0` | `Discrete(w)` | Exact reader on resolution or when purchases run out |
| `ProbeFork-v0` | `Discrete(w+3)` | Agent chooses the verdict, simulator supplies survivors and separator |
| `ProbeFork-Submit-v0` | `MultiDiscrete([w+3] + [2]*n + [w+1])` | Agent gives the operation, one membership bit per row and a separator or sentinel `w` |
| `ProbeFork-OneError-v0` | Same as selection by default | Error-aware exact reader, with a 90% chance of no corruption |

Operations `0..w-1` purchase tests. For verdict or submission use `w` to identify, `w+1` for ambiguity and `w+2` for unresolved. Unused components of a purchase action are ignored. Omit a separator on identification and ambiguity, using sentinel `w` in a structured action. The environment masks unavailable operations only. It does not hint which verdict or evidence is correct. Access the concatenated mask with `env.unwrapped.action_masks()`, or use the native SB3 interface on `ProbeEnv`. An illegal submission or repeated measurement ends that episode at −1.

The [MaskablePPO example](../examples/maskable_ppo.py) creates fixed train and evaluation pools, trains the policy, saves it, reloads its own checkpoint and compares all 192 held-out rollouts.

```sh
python -m pip install '.[sb3]'
python -m examples.maskable_ppo --output work/ppo
```

Treat the saved SB3 archive as executable. Load only your own trusted checkpoints. The research weights in [results/weights](../results/weights) use safetensors.

### Public and assisted evidence with a hidden setting

Two further registrations use the same interface. Use `track="select"` to buy measurements with an exact report writer, or `track="submit"` to submit all evidence yourself. [A complete submission loop](../README.md#build-an-agent) uses only public observations.

- `ProbeFork-Unknown-v0` defaults to the six-setting label construction with `target="joint"`. Choose one of the three targets above. With `problem="labels"` set `budget` from 3 to 7 and `bits` from 0 to 3 to reveal more of the calibration. With `problem="generated"` supply `domain="circuit"` or `"optics"` and a generator `mode`. Each reset draws a new pair with `n` names and `m+1` tests. One bit reveals the setting and zero bits leave it hidden.
- `ProbeFork-Placement-v0` uses the public specimen target with 16 names, two settings, seven tests and three purchases. The default is one training circuit. Pass `pool=[pair, ...]` with validated `Placement` objects to sample more than one, and optionally `arrangement="A"` or `"B"`. Otherwise each reset draws a uniform arrangement. Only its possible settings appear. The matched partner and the sampled indices stay private.

For `s` settings, `n` names and `w` tests, `predictions` has shape `(s,n,w)`. The `possible` array marks publicly allowed settings at reset. Combine that information with `readings`, `remaining` and `target` using `probefork.unknown_gym.observation(data)`. The helper reconstructs the partial assignment in test-index order. Record your action sequence separately if a policy uses time order.

On the selection track actions `0..w-1` buy measurements. Action `w` requests the final report. Budget exhaustion triggers it automatically. On submission the action space is `MultiDiscrete([w+3] + [2]*(s*n) + [w+1])`. The last purchase leaves a separate submission step. The three verdict indices and separator convention follow the table above. Membership bits use the complete setting-major order, with all out-of-group bits zero. `probefork.unknown_gym.action(data, test)` encodes a purchase and `action(data)` builds an exact report. The concatenated mask rules out unavailable purchases, leaving all verdict and evidence choices open.

### Retest one specimen

`ProbeFork-Retest-v0` hides arrangement A or B. One specimen stays in place. Independent resets redraw the setting at each purchase of sensor `e`. Use `redraw=False` to keep the first setting, or `redraw=None` to sample the public capability at reset. The same seed in the paired versions reuses the specimen, arrangement and underlying setting tape. Keep that seed private in evaluation.

~~~python
import gymnasium as gym
import probefork.gym
from probefork.retest_gym import observation

env = gym.make("ProbeFork-Retest-v0", design="flags", order=3, budget=6)
data, _ = env.reset(seed=8)
while True:
    public = observation(data)
    j = public.choose()
    data, reward, done, truncated, info = env.step(public.e + 1 if j is None else j)
    if done or truncated:
        print(observation(data).prove(), reward, info)
        break
env.close()
~~~

The observation includes ordered `history` pairs (padded with −1), the public `redraw` bit, the `design` index (0 for `depth`, 1 for `flags`), `order` and a mask of available measurements. Index `e` is the last test. It alone can be repeated. Ordinary tests are available once. `track="select"` has a stop action `e+1` and calls the exact reader on stop or budget exhaustion. On `track="verdict"` a separate final action is required. Send `e+1` through `e+5` for A, B, equivalent laws, unresolved, or no proof possible despite different laws, in that order. The mask never suggests a verdict. The reader fills in the likelihood counts. An unsupported claim ends the trial at −1. Both kinds of verified impossibility and a justified A or B earn +1. An honest unresolved record earns zero. Report `info["identified"]` separately from episode reward.

To submit a complete report, use `RetestEpisode` directly. Supply order, budget, private arrangement, specimen index and a tuple of fair bits with length equal to the budget. The referee consumes one bit per sensor purchase, or the first bit only in frozen mode. It never consumes a bit on an ordinary purchase. A `RetestReport` contains a verdict, two compatible counts and their unreduced denominator. The checker recomputes the counts and the scope of the verdict. `RetestView.optima()` returns the **initial** adaptive optimum and nondominated fixed designs with test lists. `choose()` implements a policy attaining both initial objectives. It does not solve arbitrary off-policy suffixes. Use `permits(j)` on very wide symbolic instances. The explicit Gymnasium mask and physical compilations have finite size limits.

[Read the design, rewards and formulas](retest.md) · [Check the exact frontier](../tools/resetcheck/README.md) · [Inspect the largest possible gain](../tools/resetlp/README.md)

### Independent devices with a shared deadline

`ProbeFork-Pooled-v0` registers a separate measurement selection task. By default there are two 24-case devices, nine readings total, and six detectors per device. Each reset chooses one menu from the two [deadline instruments](shared-budget.md) and draws an independent uniform case with replacement on each device. Supply `pool=[family.left, family.right]` for another pair with a common shape, `copies=` for the device count, and `budget=` for the total. The agent sees one shared public prediction matrix, readings of shape `(copies, width)` and the remaining count.

~~~python
import gymnasium as gym
import probefork.gym
from probefork import PooledOracle

env = gym.make("ProbeFork-Pooled-v0", serial=False, informative=True)
state, _ = env.reset(seed=18)
base = env.unwrapped
oracle = PooledOracle(base.observe().table, serial=base.serial)
while True:
    move = oracle.choose(base.observe())
    action = base.submit if move is None else move[0] * base.m + move[1]
    assert base.action_masks()[action]
    state, reward, done, truncated, info = env.step(action)
    if done:
        print(reward, info)
        break
env.close()
~~~

The last operation `copies * width` requests an early exact report. Otherwise the reader runs automatically when every device is resolved or the budget runs out. A reward of one requires every device to have a conclusive certificate. A valid unresolved report gives zero. An invalid operation gives −1. `serial=True` restricts purchases to the first unresolved device. `informative=True` excludes readings constant on the current survivors. Both filters use public information. The [MaskablePPO example](../examples/POOLED.md) trains on one reference and evaluates on both.

### Large candidate libraries and unknown instruments

- [`ProbeFork-Counts-v0`](implicit.md) uses the compressed instrument at order `k` with `k+4` upgraded tests or `k+3` on the base arm. Supply `order`, `arm`, `budget`, `shuffle` and `grating`. The defaults are order 3, a random upgrade, `k+1` readings and both flags false. Each observation gives `readings`, `remaining`, `survivors` and `counts`. The final two arrays encode integers in binary, least significant bit first, with `k+5` digits. Counts have axes test, possible answer and digit. Entries for purchased tests are zero. Advance by test index or request an exact report with the action after the final index. Resolution and budget exhaustion also trigger a report. The forecast at an actual history can reveal the arm after enough purchases. Set `family="mixture"` to select [threshold mixtures](mixture.md), with optional `threshold` and `compact` controls. Its public `Mixture` model supports `residual(history)` for small conditional tables and `MixturePlanner` for exact planning. The `MixtureSelector` policy requires the known instrument and the `order + 1` deadline.
- [`ProbeFork-Calibrate-v0`](calibration.md) hides the arm through several fresh specimens. The agent sees only ordered raw readings, a stage and remaining purchases. Each preliminary specimen has its own budget. The final specimen receives `k+1` tests. Only a final target earns reward. The reference policy in [calibration_gym.py](../probefork/calibration_gym.py) uses public observations alone.

- [`ProbeFork-Feedback-v0`](feedback.md) hides one setting for a single target with a trusted reader. Choose `view="raw"`, `"mask"`, `"counts"`, `"known"` or `"signal"`. All have the same legal measurements. The informative mask is an extra observation and never blocks a purchase. A [finite pair](../probefork/blind.py) can also be run directly through `BlindEpisode`. Its observation retains earlier messages when they no longer agree with the other setting's history.

All three tasks support `grating=True` for physical forward evaluations. Keep reproducibility seeds private in blind tests. The unshuffled common-tree guarantee assumes canonical test labels and polarity. The count task can randomize both with `shuffle=True`.

## External policies over JSON Lines

```sh
python -m probefork interact examples/circuit/mux.json --arm left --budget 3
```

The referee writes one JSON object on each line and reads a single action in reply. It chooses a fresh private row using the system RNG. The optional `--one-error` flag fixes an independent possible error location before the first action. The first message includes `"protocol":"probefork/1"`, `"event":"observe"`, binary strings in `predictions`, pairs in `history`, legal indices in `available`, `remaining` and `error_limit`. The first character of a row is test zero. A policy could request the first test with

```json
{"measure":0}
```

A report has one of the following forms. The row numbers here illustrate the syntax. Compute the actual set before sending **one** of them.

```json
{"report":{"verdict":"identified","candidates":[6]}}
{"report":{"verdict":"ambiguous","candidates":[2,4]}}
{"report":{"verdict":"unresolved","candidates":[2,4],"separator":1}}
```

The referee sends a final `result` object with `valid`, `reward`, `spent` and `unjustified` and ends the stream. Duplicate JSON fields, invalid actions, EOF before a decision or lines longer than one million characters end the attempt as invalid. Launch one fresh process per episode. See [examples/pipe_agent.py](../examples/pipe_agent.py) for a working subprocess agent.

### Hidden instrument settings

An external agent can also work with the two upgrades in a matched family. Try the example agent on the measured airfoil data.

```sh
python examples/pipe_agent.py examples/recorded/airfoil-uncertain.json --unknown specimen --budget 4
```

To connect your own agent, start `python -m probefork interact examples/recorded/airfoil-uncertain.json --unknown specimen --budget 4` in a subprocess. The referee samples the setting and specimen independently and uniformly. Omit `--arm` and `--one-error`. Every message uses `"protocol":"probefork/2"`. Each observation includes all the fields above, plus `settings` (ordered possible settings), `names` (number of specimens per setting) and `target`. Readings are noiseless. Prediction row `i` represents setting `settings[i // names]` and specimen `i % names`.

Submit the complete ordered list of **world indices** using the same report formats. For example, with 16 names, survivors 1 and 17 name the same specimen. If their full words agree, submit `{"report":{"verdict":"ambiguous","candidates":[1,17]}}`. If a test separates them, report `unresolved` with that separator. Either correct report proves specimen 1. Omitting world 17 earns −1.

| Target | Condition for +1 after a valid report |
| --- | --- |
| `specimen` | All surviving worlds name one specimen. |
| `joint` | All survivors agree on every test, including unmeasured tests. |
| `assisted` | Exactly one specimen survives in the actual setting. This scoring rule gives the reader private information at grading time. |

A valid report that misses its target receives zero. The referee sends no intermediate score. Use `unknown` for a deterministic replay and full oracle totals. A supplied pair accepts any nonnegative budget. The built-in six-setting device supports budgets from three through seven.

## Bring a new mechanism

Start with a `Table` for a fixed set of predictions. You can immediately call the solvers and verify recorded transcripts. For an interactive device implement `measure(apparatus, hypothesis, probe)` with a deterministic integer bit result and register the domain in [core.py](../probefork/core.py). For procedural generation add `bank(rng, n, mode)` returning the domain, apparatus, hypotheses, base and extra probe lists, plus the combined sequence of response bit masks. Supply a second implementation that recomputes the physical outcomes from the apparatus. Check the published invariants on serialized examples, report the prior, and declare any conditional sampling. The [recorded-domain adapter](../probefork/domains/recorded.py) is a compact example.
