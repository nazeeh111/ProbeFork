# ProbeFork

Choose a measurement, diagnose a hidden mechanism and prove when the available tests cannot settle the question. A lucky guess earns no credit. The Python 3.11+ package includes gate and diffraction simulators, two recorded datasets, exact planners, a compact trained selector and a learned certificate reader. The core package uses only the standard library.

## Try one experiment

Run these commands in an empty directory. The first creates a pair of instruments in `twins.json`. The second writes a proof of the optimal count. The third checks the proof independently.

~~~sh
python -m probefork construct different-starts > twins.json
python -m probefork solve twins.json --budget 3 --proof optimum.json
python -m probefork check twins.json optimum.json --budget 3
python -m probefork solve twins.json --budget 3 --arm right
~~~

Both instruments have 38 candidate masks and seven tests. Every fixed batch identifies the same masks on both. When a policy can use earlier readings to choose the next test, the best three purchases identify three masks on the left and four on the right. The optimal first tests are 4 and 6 respectively.

## Run the learned selector on a circuit

~~~python
from probefork import Episode, Selector, generate

panel = generate(211, domain="circuit", n=16, m=6).left
referee = Episode(panel, row=0, budget=3)
observation = referee.observe()
policy = Selector(observation.table)
while type(action := policy(observation)) is int:
    observation = referee.measure(action)
result = referee.submit(action)
assert result.valid
print(observation.history, action.verdict, result.reward)
~~~

The replay row is for the referee alone. A report must include every surviving row. One row means identification. Multiple survivors count as certified ambiguity only if they agree on every available test. Otherwise a correct unresolved report must supply a test separating two survivors. A valid certificate earns +1, an unresolved report earns zero and an invalid submission earns −1. The conclusion is relative to the candidate library and error model.

Change the domain to `optics`, `airfoil` or `iras`. The last two use fixed collections of measurements included in the package. See the distributed license and notices for the data and model credits.

## Diagnose a specimen with unknown calibration

~~~sh
python -m probefork placement
python -m probefork placement --arrangement B > setup-b.json
python -m probefork unknown setup-b.json --plan learned --setting 0 --row 10
python -m probefork unknown setup-b.json --plan verified --setting 0 --row 10
python -m probefork depth --order 3 --device grating --arrangement B > grating.json
python -m probefork unknown grating.json --budget 4 --plan verified --setting 1 --row 0
~~~

On the first pair the best public opening changes even though every common policy sees the same distribution of readings. One point requires proving the same name across all remaining settings. A valid report must include every surviving world. A complete ambiguity certificate can therefore receive zero when two different specimen names remain.

Both policies use the same circuit-trained score. The learned planner adds smooth utilities over simulated branches. The verified planner checks the sign at four boundary cells and optimizes the number of supported names, then expenditure. Its guarantee applies to at most two settings. Use `Utility.shipped()` to access the score, `CanonicalPlanner` to account for identical setting copies and `DepthChallenge(order=3).prices()` for exact counts on the deeper pair.

For a separate policy process, use the saved pair above.

~~~sh
python -m probefork interact setup-b.json --unknown specimen --budget 3
~~~

Read one JSON object per line and reply with one action such as `{"measure":1}`. Protocol `probefork/2` lists both settings without telling you which is active. Prediction row `i` represents setting `settings[i // names]` and specimen `i % names`. Submit every surviving world index in increasing order. If worlds 1 and 20 are the only survivors and agree on all tests, the correct report is `{"report":{"verdict":"ambiguous","candidates":[1,20]}}`. With 16 names this earns zero for the specimen objective because two names remain.

## Retest the same specimen

Which of two possible instruments produced the observations? The sensor can keep its original setting or draw a new private setting each time. Try the same eight-address device in both modes.

~~~sh
python -m probefork retest --design flags --order 3 --budget 6 --frozen
python -m probefork retest --design flags --order 3 --budget 5
python -m probefork retest --design flags --order 3 --budget 6
~~~

The first mode has identical laws under both arrangements. In the second, a guess can beat chance but no five-measurement transcript can prove the answer. With six measurements an adaptive agent can prove one case in eight. A fixed list can prove at most one in 64. Use `--device circuit` or `--device grating` for a physical replay. Use `ProbeFork-Retest-v0` in Gymnasium. The exact proof rate counts justified arrangement identifications only. Verified impossibility earns separate credit in the environment.

## Try a large optical library or an unknown instrument

~~~sh
python -m probefork implicit --order 18 --arm base --name 65 --grating
python -m probefork implicit --order 18 --arm left --name 65 --grating
python -m probefork calibrate --order 3 --trials 2 --budget 5
~~~

The first experiment proves two masks indistinguishable even after all 21 measurements. An upgraded detector identifies mask 65 within 19. The third command compares how observations of preliminary specimens affect performance on a fresh target. Each preliminary specimen gets its own five-test budget.

## Measure the value of feedback

~~~sh
python -m probefork feedback --order 6 --family balance --grating
python -m probefork feedback --order 4 --core --target 1/12 1/24 --grating
python -m probefork signal --order 6 --strength 1/4 --grating
~~~

A trusted reader knows the setting and discloses nothing until the controller stops. Compare raw measurements, a mask of tests with two possible outcomes, exact branch sizes and advance knowledge of the setting. Every unused measurement remains legal. For the first command the respective optimal totals are 80, 80, 130 and 130 out of 528 setting and name pairs. The second finds a design with gains of exactly 1/12 from the mask and another 1/24 from the counts. With a different target the command reports the closest design in its threshold family. The last command uses one possibly unreliable signal before the final purchase. Changing its reliability can change which strategy should be used even before the signal arrives.

## Transfer a selector to 85 billion candidates

~~~sh
python -m probefork mixture --order 34 --name 137438953447 --grating
python -m probefork mixture --order 34 --policy learned --seed 17 --grating
~~~

Both policies use a symmetry of the instrument to buy 29 readings first. This preserves the largest possible number of certified diagnoses. The first policy plans exactly for the last six purchases and identifies its chosen specimen. The second uses the trained selector on the remaining table, leaving four candidates unresolved on this replay. The full library stays implicit.

Use `device = Mixture(34, "left")` and `MixturePlanner(device).maximum(35)` for the count. The planner's `value(35)` method also minimizes total purchases across the entire population. Use `device.residual(history)` to expose a conditional table once there are at most 512 survivors. Its `tests` tuple maps local measurement indices back to the original device. In Gymnasium use `ProbeFork-Counts-v0` with `family="mixture", order=34` to see only the forecasts, readings, survivor count and budget.

## Use Gymnasium

Install the optional `gym` extra with the wheel or from a checkout. Import `probefork.gym` once to register the environments.

~~~python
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
~~~

For uncertain calibration use `ProbeFork-Unknown-v0` with `target="specimen"` or `ProbeFork-Placement-v0` for pairs with different optimal openings. Both support `track="submit"` to grade complete world reports. Import `observation` and `action` from `probefork.unknown_gym` to decode public data and encode a submission.

The other registrations are `ProbeFork-v0` for verdicts, `ProbeFork-Submit-v0` for full certificates, `ProbeFork-OneError-v0` for one faulty reading, `ProbeFork-Pooled-v0` for a shared deadline, `ProbeFork-Counts-v0` for large libraries with forecasts, `ProbeFork-Calibrate-v0` for preliminary calibration and `ProbeFork-Feedback-v0` for a hidden setting on one target. Keep seeds and referee objects private in an evaluation. The raw calibration interface and the count interface expose different information.

Use `python -m probefork --help` for all commands and `python -m probefork guide` to reopen this page. The larger research distribution includes training programs, model provenance, raw evidence, independent replays, offline demos and the paper.
