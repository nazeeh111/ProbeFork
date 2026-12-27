# ProbeFork

**Which measurement should an agent buy, and what can it prove from the result?**

ProbeFork is a reinforcement learning environment for adaptive experiments. A trial hides a circuit fault, an optical mask or a record from a measurement archive. Your agent sees predictions for competing explanations and a small test budget. It can establish an identity, certify an unavoidable ambiguity or show exactly which unmade measurement could still help.

[Run the experiment](https://nazeeh111.github.io/ProbeFork/evidence.html) · [Read the paper](https://nazeeh111.github.io/ProbeFork/probefork.pdf) · [Get v0.1.0](https://github.com/nazeeh111/ProbeFork/releases/tag/v0.1.0) · [Use the API](docs/api.md) · [Train a policy](docs/reproduce.md) · [Inspect the evidence](results/README.md)

![Two candidate masks agree on the first two readings. A zero from detector 2 identifies mask 1 in setup A. In setup B it leaves a permanent tie with mask 4. The best first detectors change too.](docs/images/evidence.png)

Two optical setups differ in one detector configuration. **Any strategy that chooses tests from the readings alone produces the same distribution of observations in both setups.** Yet the same readings can prove an identity in one setup and leave a permanent tie in the other. A shared first measurement solves at most 20 of 64 trials. Choosing the opening for each setup separately solves 22. [See the proof](docs/placement.md) or [explore all nine labs](demo/README.md).

## Try it now

Open the [optical experiment](https://nazeeh111.github.io/ProbeFork/evidence.html). Press **Measure test 2** and submit **Only mask 1 is possible**. Switch to **Setup B** and try the same answer. Which report will the verifier accept now? The simulator runs in your browser. For offline use, open [demo/evidence.html](demo/evidence.html) from the downloaded repository.

With Python 3.11 or newer, install the 582 kB wheel to compute the optimal opening counts. The core package uses only the standard library.

~~~sh
python -m pip install "https://raw.githubusercontent.com/nazeeh111/ProbeFork/291420337236fdf243334d395687b7f345255316/releases/v0.1.0/probefork-0.1.0-py3-none-any.whl#sha256=e98942da1b542b367acc75fb6cb384cbd35c2dff5d50888b328c0e399467fb80"
python -m probefork placement
~~~

To run the wind-tunnel example below and all nine offline labs in a few megabytes, start a new sparse checkout. If you have a full checkout, skip these commands.

~~~sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/nazeeh111/ProbeFork.git
cd ProbeFork
git sparse-checkout set probefork examples demo
~~~

The [full source archive](https://github.com/nazeeh111/ProbeFork/archive/refs/tags/v0.1.0.zip) adds the training code and raw evidence. You can [verify the ZIP without extracting it](docs/reproduce.md#check-a-download-without-extracting-it).

From either checkout, compare two planners on a wind-tunnel record.

~~~sh
python -m probefork unknown examples/recorded/airfoil-uncertain.json --budget 4 --row 1 --plan learned
python -m probefork unknown examples/recorded/airfoil-uncertain.json --budget 4 --row 1 --plan verified
~~~

Both planners use the same trained parameters and recorded measurements. The smooth score leaves five possible records. Planning with its verified sign isolates record 1. Both settings still fit, so the *world* is unresolved even though the *record* is proved. [Follow the readings](experiments/archival/README.md) · [See why the sign test works](tools/leafproof/README.md)

### When a better guess still proves nothing

[Reset the sensor](https://nazeeh111.github.io/ProbeFork/retest.html) while keeping the same specimen. With five measurements on the eight-address device a policy can guess the installed setup correctly **62.5%** of the time, yet no possible record proves which setup it is. With six, adaptive experiments can prove **1 in 8** cases. A fixed list can prove at most **1 in 64**. If optimized only for guessing, both can reach 68.75%. The proof-optimal fixed list guesses at 62.5%. The adaptive policy achieves both optima. [Run the paired trials](docs/retest.md) · [Check the sharp general bound](tools/resetlp/README.md) · [Try the smaller instrument](tools/compactreset/README.md)

The [independent checker](tools/packcheck/README.md) verifies exact bounds at 24 specified budgets up to 128. A [seven-test example](tools/compactreset/README.md) plus one resettable sensor lets a branching policy prove the setup eight times as often as a fixed list. A linear number of available tests suffices in the large-budget limit. The required specimen population still grows exponentially.

## Build an agent

~~~sh
python -m pip install '.[gym]'
~~~

~~~python
import gymnasium as gym
import probefork.gym
from probefork import Utility
from probefork.unknown_gym import action, observation

env = gym.make("ProbeFork-Placement-v0", track="submit")
data, _ = env.reset(seed=27)
policy = Utility.shipped().planner(observation(data))
while True:
    state = observation(data)
    test = policy.choose(state.remaining, state.live)
    data, reward, done, truncated, info = env.step(action(data, test))
    if done or truncated:
        print(reward, info)
        break
env.close()
~~~

The helper constructs the final world report. Replace it to learn reporting too. The verifier rejects missing candidates, unsupported claims and false witnesses, even when a guess gets lucky. In the public task a point requires a single supported name. In the known-instrument class task a complete ambiguity certificate also earns a point.

[Eleven Gymnasium environments](docs/api.md#gymnasium) · [MaskablePPO](examples/maskable_ppo.py) · [Fit a hidden-setting policy](docs/reproduce.md#fit-a-small-pilot) · [Paired and conventional RL](examples/train_transfer.py) · [External policies over JSON Lines](docs/api.md#external-policies-over-json-lines) · [Hidden settings](docs/api.md#hidden-instrument-settings) · [More experiments](docs/tour.md)

## What transferred?

On 320 simulated aperture pairs deliberately selected for conflicting openings, a three-parameter utility trained on circuits selected different first tests on 99.91% of pairs across 24 seeds. All methods receive the relevant prediction model and an exact interpreter.

| Strategy | Public identities | Purchases per trial |
| --- | ---: | ---: |
| Untrained score with full search | 13.03% | 2.930 |
| Best shared opening, optimal continuation | 32.68% | 2.816 |
| [Two-step rule, exploratory](tools/shallowcheck/README.md) | 33.66% | 2.660 |
| Sampled policy gradient with search | 35.74% | 2.999 |
| Integrated policy gradient with search | 35.86% | 2.999 |
| Hand-written score with search | 35.87% | 2.998 |
| Exact public planner | 35.87% | 2.806 |

The two-step rule uses full-word information and no fitted weights. Clearing the shared-opening limit shows sensitivity to the arrangement. It does not establish that training or full-depth planning is necessary.

The shared policy breaks ties between equally successful openings by a fixed priority per pair. Selecting the least costly tie instead gives 2.684 purchases with the same success rate. [Audit the costs](results/refinement/shared-costs.csv)

The integrated policy exceeded the common-opening bound by **3.18 percentage points** with a 99% interval of [3.09, 3.28]. All three planned training-pair comparisons included zero. Adding a second identical label to each setting dropped the learned score to **26.50%**, with no change in the evidence. [Results and controls](docs/placement.md) · [Change the labels](https://nazeeh111.github.io/ProbeFork/copies.html) · [Population results](experiments/refinement/README.md) · [Independent replay](tools/placementreplay/README.md)

**How much came from the circuits?** On [320 fresh pairs](experiments/structure/README.md), training the same planner on random binary tables reached 35.726%, compared with 35.737% using simulated circuits. Repeating one setting throughout training dropped the score to 13.570%. The random tables still supply matched names and one variable column. The evidence supports transfer of a learned preference with explicit search. It gives little reason to credit the high score to learned gate physics.

A [follow-up on another 320 pairs](experiments/extension/README.md) tested what the fixed-setting learner got right. A specimen that survives under just one setting received roughly a quarter of the weight of a specimen that survives under both. Counting them equally raised identification from **13.71% to 35.57%**, while preserving every possible fixed-setting training score in exact arithmetic. The analyst supplied this rule after seeing the earlier result. The follow-up used fresh instruments and no new optimizer steps.

The separate [open-weight study](docs/smol.md) adapted SmolLM2 on known instruments. It improved over initialization but trailed entropy rollout. An earlier paired-credit advantage on another task [failed to replicate](docs/strict.md#the-64-seed-follow-up). The agents choose measurements within supplied finite libraries. These results do not establish discovery of new physical laws or performance in a live laboratory.

## Explore the release

| Question | Starting point |
| --- | --- |
| Can two setups stay statistically indistinguishable forever? | [Retest one specimen](docs/retest.md), [integer optimizers](tools/resetcheck/README.md) and [exact worst cases](tools/retestbound/README.md) |
| Can a better-informed reader collect worse public evidence? | [Unknown settings](docs/unknown.md) and [sharp bounds](tools/readergap/README.md) |
| How much lookahead can be necessary? | [Matched forecasts](tools/depthcheck/README.md) and [a deeper challenge](experiments/refinement/README.md) |
| What if every fixed batch identifies the same names? | [Decision-tree editor](https://nazeeh111.github.io/ProbeFork/starts.html) and [technical companion](https://nazeeh111.github.io/ProbeFork/fixed-batches.pdf) |
| How can reporting or model assumptions fail? | [Calibration and unjustified claims](docs/claims.md#reporting-and-misplaced-confidence) and [omitted faults](tools/netlists/RESULTS.md) |
| What was already known? | [Primary literature and code](docs/research/novelty.md) and [repository audit](docs/research/own.md) |
| How can I reproduce or extend this? | [Reproduction guide](docs/reproduce.md), [proofs](formal/README.md), [source archive](output/probefork-arxiv.tar.gz) and [contributing](CONTRIBUTING.md) |

Software is licensed under [Apache 2.0](LICENSE). [NOTICE](NOTICE) lists model credits, [recorded data under CC BY 4.0](probefork/data/recordings/CREDITS.md) and other terms. The [installable package](probefork/USAGE.md) includes portable policies. The full source release adds training code, experiment records, open adapters, both manuscripts and offline demos. [Cite the project](CITATION.cff)
