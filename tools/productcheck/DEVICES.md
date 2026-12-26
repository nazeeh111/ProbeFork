# Can one question replace a missing strategy?

This example uses only 64 possible faults or masks per setting. It has twelve available tests and a budget of three. Across settings 1, 2 and 3 **only test 4 changes**. With any pair of settings in play the experimenter can identify four cases per setting without seeing which instrument it faces. With all three settings possible, the best shared strategy earns ten identifications in total. One binary answer before the first purchase restores all twelve.

The example is a reduction of [the 160-name conflict](SIMPLE.md). It retains all four nonzero tags, but for each tag keeps just two of its six even neighbors as background. In integer notation keep $17,18,20,24,33,34,36,40$. We check this finite version directly. All 4,096 subsets have the same named successes across instruments. All the labeled one- and two-test counts, every size profile through triples and every triple's set of winner counts grouped by one reading agree as well.

## The single question

Call tests 4 and 5 the context. Measure both before any other test. When they disagree use option 0. Otherwise a common policy can choose option 1, serving two settings. A better rule obtains one additional bit about the public model of the instrument before starting.

> Among all candidates with readings 0 and 0 on tests 4 and 5, do exactly two predict 1 on test 1?

If yes, take option 2 on a matching context. If no, take option 1 on a matching context. The answer depends only on the count table for the fixed triple $(1,4,5)$. It has no dependence on which candidate was sampled. A separate reader with the actual instrument interprets the three readings and certifies the name or supplies a separating test if the readings were insufficient. No test is repeated.

## Run the detectors

From the repository root use Python 3.11 or later. These commands write a new panel in a fresh temporary directory under the repository. To inspect the optical version replace `circuit` by `grating`.

~~~sh
mkdir -p work
out=$(mktemp -d work/conflict.XXXXXXXX)
python -BS -m tools.productcheck.devices --device circuit --setting 1 > "$out/panel.json"
python -BS -m probefork play "$out/panel.json" --policy batch --budget 3 --row 32
python -BS -m probefork play "$out/panel.json" --policy batch --budget 3 --row 0
~~~

The first episode reads tests 4, 5, 0, obtaining 1, 0, 1. It identifies fault 32. The second obtains 1, 0, 0 and leaves 15 candidates. Test 1 can separate them, but there is no further budget. The justified report is unresolved. This generic `batch` planner takes a complete set of local clarification bits. The one-question rule above uses the stronger promise that only the three listed settings are possible.

The independent [device check](devices.py) uses Icarus Verilog with `iverilog` and `vvp` on the executable path.

~~~sh
python -BS -m tools.productcheck.devices --check
~~~

Each setting has a common apparatus and the same ordered candidate library within its domain. The circuit changes one input vector of a parity network with a single stuck-low buffer. The grating changes one reference phase, with the same detector location, reference power and threshold. Both simulate the same finite design. The [record](devices.json) compares all 2,304 circuit predictions with gate-level simulation and all 2,304 optical predictions with direct complex field sums. For each domain the checker replays the shared rule and the one-bit rule on all 192 cases, including false guesses and premature ambiguity claims at unresolved histories. It also submits an identified and an unresolved result through the live episode interface at each setting. These are simulation checks within one project.
