# Same evidence, different decisions

[Plan before these scores](PROTOCOL.md) · [Instrument sizes](../../probefork/depth.py) · [Duplicate-safe policy](../../probefork/repeated.py) · [Raw evidence](../../results/refinement/) · [Independent check](../../tools/refinecheck/README.md)

An investigator can face two very different errors. Failing to change the experiment can cost identifications when a hidden correspondence changes. Changing it can also cost identifications when someone merely adds redundant labels. Here the very same circuit-trained weights encounter both tests.

## An unchanged sensor

Suppose a supplier gives each of two possible sensor settings two inventory labels. The instrument, prior probabilities, name associated with each response and objective stay fixed. No purchase can reveal which synonymous label was used. Every physical history is possible with the same probability and has exactly the same compatible specimen names. A complete world report lists the extra labels. The public identity judgment ignores this redundancy.

We used all 320 earlier aperture pairs. All settings have the same number of copies. World counts below always refer to the original 32 trials per arrangement. Each trained condition has 24 seeds, so there are 491,520 trials per row. The fixed hand control has 20,480. No new training or added observations are involved.

| Copies of each setting | Plan | Sample | Hand score | Exact public | Changes in Plan's opening |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.86% | 35.74% | 35.87% | 35.87% | 0 / 15,360 |
| 2 | 26.50% | 28.21% | 35.68% | 35.87% | 10,837 / 15,360 |
| 4 | 26.60% | 29.10% | 35.37% | 35.87% | 10,747 / 15,360 |
| 16 | 35.64% | 35.59% | 34.97% | 35.87% | 1,403 / 15,360 |

The prespecified diagnostic comparison, 16 copies minus one for Plan, is −0.223 percentage points. Its descriptive 95% crossed interval is [−0.317, −0.139]. The **intermediate** two-copy result is much larger, −9.36 [−10.13, −8.54] points. It hides 22,602 new wins and 68,601 losses. There is no monotone relationship between the number of copies and performance. The controls condition on the populations, priorities and training pools from the preceding study. These exploratory comparisons have no familywise correction.

### Terminal rankings are exactly preserved

Let $s$ be the original number of worlds in a nonempty final cell and $n$ the number of distinct names. Put $\eta=2b+c$. Before the gain and tanh, the head under $d$ copies computes

$$
 z_d=\eta+\frac{a-2bn}{ds}
     =\eta+\frac{z_1-\eta}{d}.
$$

This is a strictly increasing transformation of $z_1$ for every fixed head and every finite $d$. Consequently the **per-world utilities order all terminal cells exactly as before** in real arithmetic. The threshold equivalent to $z_1>0$ now sits at $\eta(1-1/d)$. The unadjusted zero threshold can be misleading. At 16 copies Plan's sign rejects every one of the 175,166 public wins on the records it actually collects. The trusted evidence reader still recognizes them.

Why can the policy change if the ordering is unchanged? It compares *expected utilities* across branches. Tanh acts after the shift. The sums can therefore change order. Multiplying every leaf by the same positive copy factor cannot by itself change real-valued maximizers. The protocol rounds scores for deployment, a separate numerical effect.

As $d$ grows, the sum of $3ds\tanh(4z_d)$ over any fixed tree is
$$
 3dW\tanh(4\eta)+12\operatorname{sech}^2(4\eta)
  \left(a\,l-2b\sum_C n_C\right)+O(d^{-1}),
$$
where $W$ is total original mass, $l$ counts nonempty leaves, and $n_C$ counts names at leaf $C$. This follows from Taylor expansion with bounded second derivative for the finite collection of cells. For positive $a,b$ the leading decision-dependent term favors more leaves and fewer names scattered over multiple leaves. It leaves some trees tied. This limit alone cannot predict the size of the measured dip or order trees whose leading terms agree.

### Correction

Normalize counts of **identical complete prediction tables**, using the full public rows including their name correspondence. Divide every frequency by the same greatest common divisor. Keep the remaining multiplicities. For example (6,3) becomes (2,1). Replacing both by a single setting each would change the prior. The two distinct original tables each occur equally often here. Normalization therefore restores the original model exactly, including all action rankings and tie probabilities. Only the planner uses it. Submission still accounts for every original label. The public verifier can reject an incomplete certificate even if all omitted labels duplicate retained ones.

~~~python
from probefork import CanonicalPlanner, DepthChallenge, UnknownEpisode

tables = DepthChallenge().tables("A") * 4
trial = UnknownEpisode(tables, setting=6, row=0, budget=3, target="specimen")
view = trial.observe()
policy = CanonicalPlanner(view, verified=True)
assert (policy.factor, policy.setting_count) == (4, 2)
while (j := policy.choose(view.remaining, view.live)) is not None:
    view = trial.measure(j)
assert len(view.worlds()) == 8
assert trial.submit(view.prove()).reward == 1
~~~

Uniform duplication is a diagnostic about a known representation. Changing the sensor response of a single specimen, the weight of one setting alone, or the number of genuinely distinct configurations is a different experiment. The example certifies a name with the thresholded score. With `verified=False` the same normalization restores the original smooth policy, including its original errors.

### Where the losses arise

With two copies the Plan heads change more than their first test. An [independent calculation](../../tools/refinecheck/where.json) prices each chosen split by the decrease in optimal public wins across its children. The loss telescopes exactly over the tree. Compared with one copy, the additional 45,999 lost identifications comprise 28,190 at the opening, 14,959 on the second purchase and 2,850 on the third. In a separate [tree census](../../results/refinement/branches.csv) the mean number of names split between different terminal cells rises from 0.172 to 1.564. At sixteen copies that number drops to 0.049.

Choose the [interactive examples](../../demo/copies.html) to replay two unusually large reversals found after the main run. For `aperture-00298` the first Plan seed identifies 26 of 64 cases, then 10 with two copies and again 26 with eleven. These counts hold under every greedy tie choice, even if the smooth optimization allows early stopping. [Bounds for the two selected pairs](../../tools/labelwitness/README.md) verify the reversals at integer factors through sixteen and the lasting recovery of the analytic optimum for every real factor of at least eleven. This last proof concerns exact arithmetic. Fixed rounding precision can change the result at very large factors.

## A changed sensor with matching forecasts

Now keep two labels and actually change one detector. At order $k$, both setups give the same probability for every common sequence of readings. Even the number of surviving names agrees for **each** feasible history of up to $k$ purchases. The budget is $k+1$. The strategy must select the first detector before seeing any purchases. Restricting both setups to the same distribution for this choice costs a third of all attainable diagnoses. The [construction and proof](../../tools/depthcheck/README.md) hold at arbitrary order $k\ge 2$. The measured policy results below cover four orders only.

| Order | Names | Combined trials | Two simulated steps | $k$ steps | Best shared opening | Full search |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 18 | 72 | 14.40 | 14.40 | 16 | 24 |
| 3 | 44 | 176 | 16.00 | 29.71 | 32 | 48 |
| 4 | 104 | 416 | 32.00 | 60.44 | 64 | 96 |
| 5 | 240 | 960 | 64.00 | 122.18 | 128 | 192 |

Values are expected identifications **summed** over both arrangements and all worlds. For the truncated policies each reached history breaks ties independently and uniformly. The shared benchmark optimizes everything after the opening. The other columns replan at the indicated depth. All 73 tested heads give these same counts, including the hand score and all 24 seeds each of Plan, Sample and Next. Full search reaches the optimum under every greedy tie choice. Increasing lookahead, even without changing the weights, can matter more than changing how the score was trained. The exact results on these four constructed cases provide no population estimate. [Prices using rational tie probabilities](../../tools/refinecheck/depth.json) · [Every fitted head](../../results/refinement/depth.csv)

## Replay the evidence

From the repository root with NumPy 2, first verify the source fingerprints. The four replay commands recompute the results without replacing the original files. Omit `--check` and use a fresh destination throughout to write a separate run. The final two analyses were added after seeing the results. `costs` checks how breaking ties between equally successful common openings affects the earlier placement comparison.

~~~sh
python -BS -m experiments.refinement.manifest
python -B -m experiments.refinement.depth results/refinement --check
python -B -m experiments.refinement.copies results/refinement --check
python -B -m experiments.refinement.branches results/refinement --check
python -B -m experiments.refinement.costs results/refinement --check
python -B -m tools.refinecheck.compare
python -B -m tools.refinecheck.invariance
python -BS -m tools.labelwitness
python -BS -m tools.labelwitness.tail
~~~

The [manifest](../../results/refinement/manifest.json) binds 72 trained heads, five original deployment files, the protocol, the depth generator and fourteen products by SHA-256. It checks exact file bytes. The numerical replays compare decompressed arrays, including dtypes, so a different ZIP compressor need not produce identical bytes.

In `labels-d.npz`, `actions` uses setup, policy and binary tree node, with root zero and children $2i+1,2i+2$. A negative index means no further purchase. `live` uses original 32-world masks so copies never inflate the trial count. `depth-k.npz` stores one bit per maximizing action at every reached or counterfactual cell of each search depth. [The independent implementation](../../tools/refinecheck/README.md) checked 4,014,080 trial-policy outcomes and 10,891,308 maximizing-action masks.
