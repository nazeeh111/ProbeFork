# When a reading can be wrong

One wrong observation can permanently remove the true diagnosis from a noiseless filter. This extension asks for a report that holds even if one measurement was wrong. It supports [the same public apparatuses](api.md), a separate exact planner and a Gymnasium interface.

## Try a small matched pair

~~~sh
python -m probefork construct tolerance-max --order 3 > twin.json
python -m probefork solve twin.json --arm right --budget 4
python -m probefork robust twin.json --arm left --budget 4
python -m probefork robust twin.json --arm right --budget 4
python -m probefork play twin.json --policy robust --arm left --row 3 --budget 4 --flip 3
~~~

Both instruments have the same noiseless optimum under four purchases. With one possible error the left instrument can certify two of twelve clean records. The right one admits no certificate under any four-test transcript. Their optimal probabilities are $23/150$ and zero under the default prior. The first number includes errors on an unused test. The [proof](tolerance.md) shows how large this difference can grow.

## Interactive contract

The error position is chosen **before** any measurement, independently of the true row and policy randomness. The default Gymnasium distribution is uniform over mechanisms, with a 90% chance of no error. The remaining 10% is split equally among all tests, including those never selected. The proof requirement is independent of this planning prior. A probe may be bought only once.

~~~python
from probefork import FaultEpisode, FaultPlanner, Report
from probefork.realize import realize
from probefork.tolerance import laboratory

pair = realize(laboratory(3, finite=True), "aperture")
run = FaultEpisode(pair.left, row=3, budget=4, flip=3)
actor = FaultPlanner(run.observe().table)
while True:
    action = actor(run.observe())
    if isinstance(action, Report):
        print(action, run.submit(action))
        break
    run.measure(action)
~~~

`FaultObservation.live` includes every row with zero or one discrepancy. The physical simulator runs first. Only the designated reading, if purchased, is complemented. The error position and true mechanism stay outside policy observations. `verify_one` independently compares the proposal with all clean predictions.

* An **identified** report contains the sole compatible row.
* An **ambiguous** report contains several compatible rows with exactly the same complete clean signature. They form a single clean class.
* An **unresolved** report contains compatible rows from different clean classes. Supply a coordinate where two clean predictions differ. It can be a test already taken. It carries no promise that another purchase would eliminate either explanation.

Rewards are +1, +1 and 0 for the three correct reports, with −1 for a false report. A mixture of different clean classes stays unresolved even if the faulty apparatus cannot guarantee further progress. The score asks which **clean** class has been established. A separate collision proof documents lack of a guarantee.

~~~python
import gymnasium as gym
import probefork.gym

env = gym.make("ProbeFork-OneError-v0", domain="optics", budget=4)
observation, info = env.reset(seed=17)
print(observation["readings"], env.unwrapped.action_masks())
env.close()
~~~

The default track selects tests and supplies `prove_one` at termination. Pass `track="verdict"` or `track="submit"` to choose a verdict or submit all evidence. This interface also works with a pool of compatible panels.

## Exact planning and impossible guarantees

For a transcript keep three sets. $Z$ and $O$ are rows with zero or one discrepancy, $U$ comprises unasked tests. If $A$ is the set predicting the observed bit of query $j$,

$$
Z'=Z\cap A,\quad O'=(O\cap A)\cup(Z\setminus A),\quad U'=U\setminus\{j\}.
$$

A zero-discrepancy row admits the clean world and errors at any unasked coordinate. A one-discrepancy row has spent its error. With clean weight $w$ per row and weight one for each error position, state mass is $(w+|U|)|Z|+|O|$. The planner defaults to $w=9m$. Add the child values and charge the parent mass for making a purchase. Maximize solved mass and then minimize total mass-weighted cost. `ErrorOracle.expanded()` produces an explicit list of equally weighted worlds and a target partition by clean signature for comparison with a separate planner.

Two different clean signatures have a common possible completion exactly when their distance over unasked coordinates is at most the sum of their residual error allowances. The triangle inequality proves necessity. For sufficiency divide their differing coordinates between the two allowances. The [verifier](../probefork/robust.py) checks both signatures against the supplied full word, including agreement with all actual readings. Such a witness rules out guaranteed recovery. Other future records may still certify the class.

~~~python
from probefork.robust import collision, check_collision

table = pair.right.compile()
witness = collision(table)
assert witness is not None and check_collision(table, (), witness)
~~~

## Why a splitter-only selector fails

Suppose the menu has several clean signatures. A rule choosing only tests that split *noiseless* survivors can never receive a contradictory record because both outcomes were possible. At its final purchase, rows on the opposite branch were still possible and differ on that purchase. They explain the observed history with just one mistake. No such policy can earn a one-error certificate. A measurement apparently redundant under the noiseless model can be essential here.

We ran [two deliberately misspecified evaluations](../tools/error_study.py) on all 160 main circuit and 320 main optical systems with both refinements and all 16 hidden rows. A noiseless entropy-rollout planner faced either a wrong first answer or a library missing the entire true class. All its positive certificates were false about the originating class. In the separate one-error study the library is complete and the planner requires soundness. The last column gives a recovery probability under the stated prior.

| Domain | Purchases | Wrong first answer, false certificate | Missing class, false certificate | Optimal one-error certificate |
| --- | ---: | ---: | ---: | ---: |
| Diffraction | 3 | 61.02% | 63.67% | 3.20% |
| Diffraction | 4 | 95.08% | 97.34% | 12.95% |
| Circuits | 3 | 70.43% | 61.43% | 0.28% |
| Circuits | 4 | 97.30% | 98.81% | 9.62% |

Each percentage uses all attempted cases as its denominator. See [summary](../results/errors/summary.csv), [optical traces](../results/errors/optics.jsonl.gz) and [circuit traces](../results/errors/circuit.jsonl.gz). These experiments do not validate a model of real measurement errors.

~~~sh
python -m tools.error_study results/datasets work/errors
python -m tools.check_tolerance
python -m pytest tests/test_fault.py tests/test_robust.py
~~~
