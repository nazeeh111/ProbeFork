# What is a calibration reading worth?

An instrument has one of two possible reference fields. An agent sees preliminary specimens, then has to choose the measurements for a new target. The instrument stays the same. The specimens are fresh uniform draws with replacement from the [same library](implicit.md). The referee privately grades the target with an exact reader. The score measures the agent’s experiment design.

**The interface changes what the agent can learn.** In this family, unlimited specimens with $k$ raw readings each reveal nothing about the instrument. If the simulator also returns counts for both possible answers to every next test, $k$ readings on just one specimen always reveal the instrument. This includes the forecasts at the final purchased history. Neither observation model exposes hypothetical branches or the specimen identity.

## Run an exact comparison

~~~sh
python -m probefork calibrate --order 3 --trials 2 --budget 5
~~~

Here $k=3$. Each preliminary specimen has five readings, and the target has four. Start with equal probabilities for the two arms. The first table compares the minimum possible probability of mistaking the arm and the resulting probability of certifying the target.

| Observation and control | Arm error | Target success |
|---|---:|---:|
| Raw, choose both batches before any reading | 1105/2916 | 14933/157464 |
| Raw, choose the second batch after seeing the first | 1102/2916 | 1867/19683 |
| Raw, also adapt within each specimen | 1083/2916 | 4985/52488 |
| Forecasts at actual histories | 0 | 11/108 |

The three raw strategies tie at arm error 23/54 with a single preliminary specimen. With two, the last improvement in the raw setting reduces arm error by $19/2916$. The final diagnosis rate changes by only $19/54^3$, approximately 0.012 percentage points. These are exact decision values under the model. No training run is involved.

`--prior 3 1` gives the left arm three times the weight of the right. `--budget` is per preliminary specimen. The separate target budget is always $k+1$. The reported `regret` is a probability difference relative to knowing which instrument is in use.

## How the decision works

The final target has $N$ possible names. Its two optimal first-test sets are disjoint. An agent with the wrong opening loses at least one potential diagnosis even if told the arm immediately afterward. Two complete [shared strategies](../results/calibration/trees.csv) attain this one-row penalty, in opposite directions. Play the strategy corresponding to the more likely instrument. The optimal drop in certification probability equals the minimum probability of a wrong arm decision divided by $N$.

For raw calibration the result comes from the complete response words. Only words with all three low bits equal to one can have different frequencies. On that slice the difference alternates with the parity of the $k+1$ remaining bits, including the optional detector. A transcript missing even one of these high bits sums equal masses. One conditional forecast after reading $k$ high bits exposes the imbalance directly.

To extract as much information as possible without forecasts, measure the high bits. Use any extra purchases to choose the low bits that eliminate the most competing common words if they all read one. If a low bit reads zero, both arms can produce that transcript with equal probability. The resulting [observation channel](../results/calibration/channels.json) can simulate any other allowed experiment by random postprocessing. The simulation never needs the instrument identity.

With equal priors the ability to adapt within each specimen adds value over feedback between batches **exactly** at budgets $k+2,k+3$ and with at least two preliminary specimens. At $k\ge7$ and two specimens, let $K=2^k$. The reduction in arm error is $(6K-29)/N^2$ and $(4K-28)/N^2$, respectively. The [proof](../paper/calibration.tex) also separates the value of changing a later batch. The result concerns successive specimens with hard per-specimen caps, raw answers, conditional independence and no interruptions. Sharing a specimen, labeling it, revealing a calibration reward or making a joint spending allowance changes the experiment.

## Train or evaluate a controller

The optional Gymnasium interface `ProbeFork-Calibrate-v0` returns only a public transcript, stage and remaining count. There is no intermediate grade. Each observation retains completed specimens so a feed-forward agent can use them. Keep the reset seed, private object and solver inputs out of an evaluated policy.


~~~python
import gymnasium as gym
import probefork.gym
from probefork.calibration_gym import optimal_action

env = gym.make("ProbeFork-Calibrate-v0", order=3, budget=5, trials=2)
obs, _ = env.reset(seed=17)
while True:
    action = optimal_action(obs, budget=5)
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(reward, info)
        break
env.close()
~~~

The action space contains $m=k+4$ tests and action $m$ to finish the current specimen. A purchase uses one unit. A repeated test is illegal. The budget reaching zero advances the stage automatically after a purchase. With a zero calibration budget choose $m$ to advance without taking a reading. The exact reader returns +1 if the final target is certified, zero if unresolved and −1 for an illegal action. Use `grating=True` to calculate the bits from the individual optical geometries. Resolution never advances a preliminary stage on its own. That would disclose extra information.

`histories` has shape `(trials + 1, m, 2)`. Each entry gives a test index and reading, padded with −1. `stage` is the current zero-based specimen number. `remaining` is a one-element array for that specimen. The target is stage `trials`. For a dependency-free implementation see [CalibrationEpisode and the reference policy](../probefork/calibration.py). The exact value recursion enumerates posterior odds. Its memory and time can grow quickly with the number of specimens, especially for committed batches.

[Check the calculation](../tools/calibrate/README.md) · [Exact tables](../results/calibration/values.csv) · [Independent audit](../tools/calibrationcheck/README.md)

## What breaks the tie after one specimen?

The balanced-prior qualification matters. At order 3 with five readings on one specimen, use `--prior 2 3`. The adaptive arm error becomes $97/270$, below the best fixed $10/27$. The lower prior on one arm makes a weak signal in its favor insufficient to change a decision. Choosing the flag after observing the high bits can instead expose an answer unique to that arm.

[The exact comparison](../tools/calibrationcheck/README.md) covers these probabilities, the stopping option and every small-order test tree. With balanced probabilities and $k\ge7$, the most useful final single flag changes when the posterior odds cross $9:5$. Feedback between batches can exploit that threshold. The [feedback calculation](../tools/calibrationcheck/between.md) gives its separate value at two, three and more specimens.

With fixed order and growing numbers of specimens, feedback between batches leaves the best exponential decay rate of arm error unchanged. Allowing changes within a specimen improves that rate at the two intermediate budgets. The [proof](../paper/channel-rates.tex) accounts for answers exclusive to one arm. These are distinct comparisons because changing which tests can depend on the current specimen changes the set of available experiments.
