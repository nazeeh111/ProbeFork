# Diagnose a specimen without listing every candidate

**Which of 3,930,820 masks is in the instrument?** At order 18 the old detector bank contains 21 tests. Among these masks, names 65 and 2,097,217 give exactly the same 21 answers. A single additional detector distinguishes them. The two possible versions of that detector give different optimal openings across the population.

Use Python 3.11 or newer. The simulator, compressed verifier and command line need no installed dependencies. Run from the project root.

~~~sh
python -m probefork implicit --order 18 --arm base --name 65 --grating
python -m probefork implicit --order 18 --arm left --name 65 --grating
python -m probefork implicit --order 18 --arm right --name 65 --grating
~~~

The base command spends all 21 readings. The upgrades have 19 each. With `--grating` the simulator sums the optical field for the chosen mask before thresholding. Omit this option for equivalent symbolic readings. Use `--specimen mask.json` to create a new file containing one realized mask and the detector geometry. The export, seed and `replay_name` are for the referee. Keep them private in an evaluation.

For a second large family with a higher certification rate and a trained selector, try [threshold mixtures](mixture.md). Both families use the same transcript and certificate API.

## Names, counts and evidence

A name is the complete response word on the left instrument, encoded as an integer with the lowest-index test at bit zero. It is a stable label across all three instruments. Some integers correspond to holes in the library. Use `unrank(i)` for the candidate at zero-based position `i`, optionally within the survivors of a partial history.

~~~python
from probefork import Implicit, ImplicitEpisode, optimal_start_policy, start_counts

device = Implicit(18, "left")
assert device.n == 3_930_820
assert device.contains(65)
assert device.read(65, 0) == 1

trial = ImplicitEpisode(device, 65)
obs = trial.observe()
while type(choice := optimal_start_policy(obs)) is int:
    obs = trial.measure(choice)
assert device.verify(obs.history, choice, budget=19)
assert choice.witnesses == (65,)
assert trial.submit(choice).reward == 1
print(start_counts(18))
~~~

`count(history)` gives the number of compatible candidates. `branches(history)` returns the counts for both possible answers to each unused test. `sample(seed, history)` draws a uniform conditional rank. `prove(history)` describes the exact surviving set by the mask of acquired tests, the observed bits and an integer count. A positive report must give the entire surviving class. An unresolved report gives two possible names and an unused test on which they differ. The referee reconstructs the set from its own transcript and checks the witnesses independently of the submitted count.

The [implementation](../probefork/implicit.py) represents the common background of a binary grid by a formula. It stores the seed and exceptional sites, including deliberately deleted neighbors. Conditioning on a measurement fixes one coordinate. Counting reduces to counting completions, checking the parity constraint on one slice and correcting for those exceptions. At large orders the number of exceptional sites grows cubically while the population grows exponentially. `start_counts` only evaluates the size and value formulas.

## What is known exactly

Both upgraded instruments have distinct complete words under a uniform prior. At order $k\ge3$ there are $k+4$ tests and $k+1$ purchases. Every set of at most $k$ tests has the same labeled histogram on either instrument. **Every fixed batch**, of any size, identifies exactly the same named rows and gives the same distribution of surviving set sizes. The adaptive optima differ by one diagnosis. They require different first tests.

| Order | Candidates | Budget | Best fixed | Left | Right |
|---:|---:|---:|---:|---:|---:|
| 3 | 54 | 4 | 2 | 6 | 5 |
| 4 | 166 | 5 | 2 | 8 | 7 |
| 9 | 7,586 | 10 | 2 | 10 | 9 |
| 17 | 1,965,930 | 18 | 2 | 18 | 17 |
| 18 | 3,930,820 | 19 | 2 | 188 | 187 |

The construction changes at order 18 to use every triple within each block of added bits. At high orders both adaptive-to-fixed ratios approach the binomial upper bound $\binom{k+4}{3}$ in relative terms. Even on the better arm at order 18 the absolute success probability is below 0.005%. This family is useful for testing exact reasoning and for exposing sparse rewards. It is a difficult starting point for reinforcement learning.


## What changes with an unknown instrument

`optimal_start_policy(obs)` knows which arm it has. `shared_start(k, history, opening="left")` and its counterpart with `opening="right"` use only answer histories. Select a tree before the first purchase. The controller returns a test or `None` to stop. Its guarantee is for the prescribed tree from the root. It rejects unrelated histories.

At order 18 the first tree certifies 188 names on the left and 186 on the right. The second certifies 187 on each. This is the exact tradeoff when the first decision must be shared. A fair coin between the two minimizes the maximum shortfall, at half a diagnosis per arm. [Calibrate the unknown instrument](calibration.md) with independent preliminary specimens to study how these losses change.

For a small fully materialized family with one of several executable physical renderers, run `python -m probefork construct high-starts --order 3`. Materialization is supported at orders 3 through 8. Start with the symbolic model for larger orders. Its high-order expressions rely on the [mathematical construction](../paper/highstarts.tex), including computer-assisted finite checks. They do not solve arbitrary decision trees in polynomial time.

[Conditional rank and grating checks](../tools/implicitcheck/README.md) · [High-order review](../tools/highcheck/README.md) · [Common tree counts and purchases](../results/calibration/trees.csv) · [Reproduction](../tools/calibrate/README.md)
