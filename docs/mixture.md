# Six decisions after 29 shared measurements

Which of **85,724,536,788** candidate masks is in the optical instrument? You may buy 35 of its 38 readings. At this deadline a particular sequence of 29 readings can always be taken first without reducing the number of diagnoses. What matters is how the remaining six are used.

[Proof](../paper/mixture.tex) · [Public API](../probefork/mixture.py) · [Optical replays](../results/mixture/) · [Learned policies](#size-transfer) · [Independent count calculation](../tools/mixture/crosscheck.md)

## Try all three verdicts

The following commands run offline with stock Python. They replay specified masks so the results are repeatable. Only the referee receives the name of the actual specimen.

~~~sh
python -m probefork mixture --order 34 --name 137438953447 --grating
python -m probefork mixture --order 34 --arm base --budget 37 --policy entropy --name 2 --grating
python -m probefork mixture --order 34 --arm right --seed 17 --grating
~~~

| Example | Purchases | What the readings prove |
| --- | ---: | --- |
| [Identified](../results/mixture/identification.json) | 35 | Only mask 137,438,953,447 survives. |
| [Ambiguous](../results/mixture/ambiguity.json) | 36 | Masks 2 and 137,438,953,474 agree on every base measurement. The remaining test cannot separate them. |
| [Unresolved](../results/mixture/unresolved.json) | 33 | The 22 survivors include two that disagree on an unmeasured test. The planner has no way to certify a name in the last two purchases. |

`--grating` sums the waves from the chosen mask at the purchased detector settings. This is a simulated optical realization of a constructed mathematical family. Omit the flag to compute the equivalent binary readings directly. Use `--specimen one-mask.json` for a referee-side export to a new file.

The default `--policy prefix` maximizes successful certifications. `--policy optimal` also minimizes the total number of measurements over all names among optimal policies, including the cost of unsuccessful branches. It computes every forced first choice and can take considerably longer. `--policy entropy` buys the most balanced split. `--policy learned` buys the shared tag prefix, then hands off to the portable circuit-trained selector. It uses the default budget of `order + 1`.

## Use the remaining menu in your own agent

~~~python
from probefork import ImplicitEpisode, Mixture, MixturePlanner, MixtureSelector

device = Mixture(34, "left")
assert device.n == 85_724_536_788
planner = MixturePlanner(device)
assert planner.maximum(35) == 17_664_611_434

trial = ImplicitEpisode(device, device.sample(17), grating=True)
policy = MixtureSelector(device)
obs = trial.observe()
while type(choice := policy(obs)) is int:
    obs = trial.measure(choice)
assert device.verify(obs.history, choice, budget=35)
print(choice, trial.submit(choice))
~~~

For a custom policy, read tests 5 through 33 first. Keep the resulting table for the rest of the episode so the original size and width used for feature normalization stay fixed.

~~~python
from probefork import ImplicitEpisode, Mixture, Selector

device = Mixture(34, "right")
trial = ImplicitEpisode(device, device.sample(477))
for j in range(5, 34):
    obs = trial.measure(j)

local = device.residual(obs.history)
selector = Selector(local.table)
while obs.remaining:
    live = local.live(obs.history[29:])
    j = selector.choose(live, obs.remaining)
    if j is None:
        break
    obs = trial.measure(local.tests[j])
print(trial.submit(device.prove(obs.history)))
~~~

Each `local.names[r]` is a candidate's original label. Test `j` in the reduced table corresponds to `local.tests[j]` in the original instrument. The local response is the original bit XOR `local.flips[j]`. The `live` method translates an additional history on the original device to a bit mask of local rows. The default expansion limit of 512 rows prevents accidental expansion at the root. The constructor checks the count before allocating the table.

The symbolic episode exposes the known instrument. The separate Gymnasium registration `ProbeFork-Counts-v0` with `family="mixture"` exposes conditional branch counts, readings and remaining budget. It withholds the name and arm. Set `order=34`, `threshold=16`, `compact=False` for the example above. The [API guide](api.md) explains the bit order and action mask.

## Why only six decisions remain

There are five ordinary bits, 32 interchangeable tags and one distinguished test. The distinguished reading is masked by the parity of the tag answers. The number of possible mechanisms depends on the weight of the tag word, the number of its ones. Below threshold 16 there are 30 names per tag word, at equality 32 and above it six. The `compact=True` alternative uses a smaller boundary with 22 names.

Every complete path of 35 distinct purchases must use at least 29 tags. Extend shorter paths if necessary. By symmetry we may ask for tags in order of first use and move the common 29 to the front. This preserves the number certified, although it can increase measurement cost. The known prefix parity can be removed from the distinguished reading. Three tags remain. Only six different tables can occur on either instrument, indexed by the threshold minus the number of prefix ones.

| Relative threshold | Rows | Optimal A | Optimal B |
| ---: | ---: | ---: | ---: |
| ≤ −1 | 48 | 48 | 48 |
| 0 | 74 | 50 | 50 |
| 1 | 150 | 40 | 40 |
| 2 | 222 | 25 | 25 |
| 3 | 242 | 20 | 18 |
| ≥ 4 | 240 | 16 | 8 |

A prefix with $q$ ones contributes its row and success counts $\binom{29}{q}$ times. Equal weighting of these six regimes would give the wrong answer. The fully adaptive optima are 17,664,611,434 (20.61%) and 16,544,781,356 (19.30%). Buying all 32 tags first reduces them to 14,775,547,624 and 12,928,604,171. The [other boundary](../tools/mixture/crosscheck.md) gives a different table and a simple closed formula for the gap.

The instruments preserve every labeled distribution through order 34, and the distribution of survivor sizes and the names certified by **every** fixed subset. The intervening boundary matters. Directly switching between the two populations fails the name requirement on ten fixed batches in the [two-tag negative control](../tools/mixture/checked.json).

## Size transfer

We used the [frozen circuit policies](../experiments/scale/PROTOCOL.md) from the 16-row, seven-test study. No weights were adapted on the new library. After the analytical prefix they get a known table of up to 242 names, nine remaining tests and budget six. The exact reader handles filtering. The [graph records](../results/scale/graphs/) retain all possible actions on every reachable residual state. Ties in rounded logits are averaged uniformly at each decision. This differs from the packaged single-seed policy, which uses Python floats and the lowest-index maximizer.

| Selection after the prefix | Certified | Mean total purchases | With perfect continuation after its first choice |
| --- | ---: | ---: | ---: |
| Uniform informative | 13.09% | 34.962 | 19.30% |
| Row entropy | 12.24% | 34.967 | 19.95% |
| Numerical initialization | 12.89% | 34.954 | 19.39% |
| Conventional RL | 15.77% | 34.968 | 19.35% |
| Paired RL | 15.89% | 34.967 | 19.24% |
| Restricted features | 16.44% | 34.968 | 19.33% |
| Entropy with two exact final steps | 16.55% | 34.967 | 19.95% |
| Entropy rollout | 16.82% | 34.969 | 19.32% |
| Paired rollout | 18.87% | 34.969 | 19.42% |
| Exact after prefix | 19.95% | 32.771 | 19.95% |

The unrestricted optimum has the same certification rate and needs only 32.152 purchases on average. Entropy's first free choice permits optimal continuation, yet repeating the heuristic loses almost eight percentage points. Training also improved later decisions enough to overcome a slightly weaker first free choice than initialization.

Across twelve optimization seeds the direct paired gain over initialization was **3.00 percentage points [2.15, 3.98]**. All twelve improved. The difference against conventional training was **+0.13 [−0.56, +0.86]**, seven positive and five negative. The intervals use 50,000 paired seed draws at 97.5% coverage for each of two planned contrasts. They are conditional on a single constructed family and the original training pool. The union boundary gives a descriptive check with 17.13% for paired and 17.25% for conventional training. The many possible masks do not provide billions of independent experimental units. The agent controls a small residual experiment after a supplied reduction.

[All methods](../results/scale/tables/policies.csv) · [Every seed](../results/scale/tables/per_seed.csv) · [All conditional tables](../results/scale/tables/regimes.csv) · [Planned differences](../results/scale/tables/contrasts.csv) · [Independent implementation](../tools/scalecheck/README.md)

## Which forecasts could change this score?

Repeat the threshold comparison without telling the controller the instrument. The terminal reader still knows it. At 35 purchases a last forecast can change the count predictions for at most one remaining test. Any other productive choice will work in both settings. If none will, buying the one potentially different test is optimal for the number of successes. In this family Raw, Mask and Counts therefore tie on primary success in the [hidden-setting experiment](feedback.md).

With the distance-one boundary all three get **34,073,664,960** certificates across both settings. Exact forecasts can still save 6,888,715,736 measurements in total. Revealing the setting at the beginning permits 34,209,392,790 certificates. The difference is exactly twice the number of 13-element subsets of 29 tags. With the union boundary all four views get 34,606,881,435 certificates. The [separate calculation](../tools/mixturecheck/README.md) compares unrestricted and prescribed-prefix costs and proves how the difference depends on the threshold.
