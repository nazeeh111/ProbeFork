# ProbeFork experiment bench

[Open the experiment bench](https://nazeeh111.github.io/ProbeFork/) or download [index.html](index.html) for offline use in a modern browser with JavaScript enabled. The single file includes ten pairs of experiments, forward simulators, a verifier, an exact planner and the actions of a trained selector. There is no server, account, build or network requirement. Reloading clears progress.

## Prove a diagnosis

[Play online](https://nazeeh111.github.io/ProbeFork/evidence.html) or open [evidence.html](evidence.html) locally. Two readings have left masks 1 and 4 in play. Measure detector **2** in setup A. Submit mask 1. Change to B and try the same inference. If nothing can separate the two candidates, certify the ambiguity instead. Switch to a blind trial to start with no readings. The suggested next detector depends on who is allowed to see the instrument setting.

The page uses the [first held-out aperture pair](../docs/placement.md). Run `python -BS -m demo.evidence` to compare 336 optical powers and readings, 638 distinct nonempty cells, 11,484 verdicts and 64 blind trials with Python.

## Guess or prove

[Play online](https://nazeeh111.github.io/ProbeFork/retest.html) or open [retest.html](retest.html) locally. The teaching example has already bought five measurements. B has probability two thirds. Click **F5** to eliminate A. Set the budget to five to see whether *any* history can prove a setup at that deadline. Compare **Frozen** and **Redraw each time**, then run the strategies in the [comparison](retest.html#comparison). The [derivation](../docs/retest.md) explains the three regimes. Run `python -BS -m demo.retest` to verify the controls and exact outcomes.

## Change labels without changing the physics

[Play online](https://nazeeh111.github.io/ProbeFork/copies.html) or open [copies.html](copies.html) locally and slide from one label to two, then eleven. The left-hand graph shows the number of public diagnoses out of 64 trials. Select **Normalize copies** or **Verified sign** and compare the new first tests. Use **Find a lost diagnosis** to inspect one mask and its measured bits.

These are [two examples chosen after evaluation](../tools/labelwitness/README.md). For frequencies across the whole study see the [population results](../experiments/refinement/README.md). Run `python -BS -m demo.copies` to compare 2,304 trajectories with Python and check all 96 combinations of example, policy and slider position. To refresh embedded data, append `--refresh` to either page's command. Run `make demo` to test all nine pages locally with Node and Python.

## Edit the opening figure

[Play online](https://nazeeh111.github.io/ProbeFork/starts.html) or open [starts.html](starts.html) locally to change an entire decision tree. The same strategy runs against both sets of optical responses. The initial strategy is the only complete tree that identifies four masks on B. Switch to **Best for A**, or click any circle to edit its test. If the incoming detector occurs below it, the two tests exchange places on those paths. Use **Undo** to back up.

- Select a final box to see exactly which masks it still admits in each instrument.
- Trace mask 36. It changes branches on test 6. Check the received power against the cutoff.
- Open **Can one bit of context change the opening?** Switch from **Score separately** to **Share one bit**. Load each rule's decision tree and inspect its diagnoses. The bit is computed from the public table. See the [information bound](../tools/incidencescope/README.md).
- Select **Fixed batch**. Every branch now uses tests 3, 4 and 6. Only mask 14 is identified in each instrument. Try any of the 35 triples.
- Set a first test, then use **Keep the first test** to optimize the rest for A or B. There is no opening that works optimally for both.

Run `python -BS -m demo.starts` for the optical replay and cross-check of all 128 batches, all 157,500 tree scores in aggregate, every prescribed opening value and 1,064 mask traces. Use `--refresh` to regenerate the embedded geometry. As in the other pages this check exercises JavaScript and controls in Node, without a browser layout engine.

## Eight instruments, one report

[Play online](https://nazeeh111.github.io/ProbeFork/clarify.html) or open [clarify.html](clarify.html) locally. Choose which of five yes-or-no questions to send to every instrument. The highlighted rows show a pair still sending the same reply despite having different optimal scores. Use **Show shortest code**, then switch between **All eight tables** and **One detector changes**. Try removing bits again. The shortest message shrinks from four bits to two when the possibilities are limited to the three optical settings.

Under **Follow a diagnosis**, start with table B and case 10. Detector 0 gives zero and detectors 2 and 1 each give one. Force a different opening and see which cases the new tree identifies. The page reconstructs the eight response tables from the published counts in JavaScript and sums fields at the actual openings in each of the sixteen gratings. It also recomputes every optimal tree shown.

Run `python -BS -m demo.clarify` to compare all 4,608 aperture sites, 64 message selections and 640 executed case histories with Python. It calls the JavaScript controls in Node, without rendering a graphical page.

## What is one bit worth?

[Play online](https://nazeeh111.github.io/ProbeFork/feedback.html) or open [feedback.html](feedback.html) locally. Four possibilities remain, two on each setting of the instrument. Try committing to **Buy X** from raw readings, then draw again and use **Ask for one bit**. The reply is about the current specimen. A trusted reader interprets the resulting measurement under the true setting.

Slide **Signal strength** through 1/6, 1/4 and 1/3. The best strategy for the whole experiment changes at each point at order six. For the separate 38-mask example, switch between **Sometimes wrong** and **Sometimes missing**. They give the same success probability but can cost different numbers of measurements. The [proof and channels](../docs/feedback.md) explain why. Run `python -BS -m demo.feedback` to recheck 366 plotted values, 122 cost comparisons and the four physical possibilities at the displayed decision.

## Find out what the forecast reveals

[Play online](https://nazeeh111.github.io/ProbeFork/calibration.html) or open [calibration.html](calibration.html) locally. An unknown instrument stays fixed. Each possible arm has 54 equally likely masks.

1. Leave the budget at three and choose **Read 3, 4 and 5**. Either instrument can produce that sequence equally often.
2. Choose **Add forecasts**. The simulator's exact survivor counts for detector 6 now reveal which arm is in use. These counts are additional observations.
3. Try **Start over** with the same instrument and mask, then measure 0, 1 and 2. Both views still give equal odds.
4. Choose the first test for the next mask. The page grades the whole strategy over all 54 possible targets. Use **New experiment** to start a fresh draw.

Undo and budget changes are available before grading. They edit the replay. To evaluate an agent with a hard cap, use [the raw Gymnasium task](../docs/calibration.md). The [reference code](calibration.py) constructs every word from its grating and checks all 2,187 partial assignments and 432 revealing three-test histories with Node. Run `python -BS -m demo.calibration`. The JavaScript checks exercise the real inference and control handlers without a graphical layout engine.

## Share a single deadline

[Play online](https://nazeeh111.github.io/ProbeFork/deadline.html) or open [deadline.html](deadline.html) locally to investigate **two devices in nine readings**. Choose a detector on either device. The number under it counts how many of the remaining mask pairs an optimal strategy can still identify if you buy that measurement first. The two branches are previewed without revealing the reading. Mint apertures predict one. Dark masks disagree with an acquired reading.

Choose **load an example**, then use **Measure** until the run ends. The selection automatically advances to a best next test. **Replay both strategies** compares the exact serial and switching policies on those same hidden masks. In this example the serial policy misses the deadline on both instruments. **New pair** replaces the teaching example with two independent uniform draws. The example is selected for contrast. Neither strategy wins on every pair.

The page computes the six optical responses from mask coordinates, optimizes both schedules locally and verifies the final surviving sets. Each instrument retains its own budget. Ending a run reveals the true masks, so the other instrument is for comparison only. Read the [shared-budget analysis](../docs/shared-budget.md) for exact counts and the limits of this effect.

Run `python -BS -m demo.deadline` to compare the page with Python on 249,266 reachable decision and terminal states and 908,638 informative purchases. It replays the two policies on both instruments for every hidden pair, 2,304 runs. `--refresh` rebuilds the embedded masks and detector definitions from the public construction. The tests also exercise event handling with a small document adapter. They do not validate browser layout.

## Seven things to try on the original bench

1. **Identify a mask.** In **Guided → Fork**, measure detector 9. A zero leaves masks 2 and 8. Select detector 12 and measure it. One mask remains. Submit **Identified**. Switch the reference from +2i to −2i and try the same two detectors. Detector 12 now flips its answer for the same hidden mask.
2. **Prove a tie.** In **Fork**, select **Prove a tie** and measure detector 8. The surviving rows 10 and 15 agree on every legal test. **Ambiguous** earns +1. Claiming a unique mask earns −1. Open **What if one bit were wrong?** to see how the compatible set grows if one measurement could be corrupted.
3. **Change the objective.** In **Even split**, open **Compare twins**. All 32 fixed subsets match. With +2i, measure 0 and 4, then 2 on agreement or 1 on disagreement. This leaves two candidates in every case. Reversing the last choice gives four masks a unique certificate at the expense of other rows.
4. **Watch a first choice matter.** In **Opposite starts**, the optimal opening changes from 0 to 4. Opening the same way in both costs one success per 14 uniformly drawn masks on average, even with perfect later decisions. Inspect **Exact hint** to compare the best continuation and the trained selector from the current evidence.
5. **Change the apparatus.** Switch between **Phase switch** and **Parity checker**. Their predictions agree bit for bit despite having different physical mechanisms. Inspect a row to see the optical mask or logic diagnosis behind the bit pattern.
6. **Catch a missing distinction.** Choose **Hidden tie**. Select **Exact hint** on each twin. The seed-101 policy opens with detector 1 in both cases. Expand **Try one step of lookahead** to see another decision. This particular model still falls short of the adaptive optimum on this pair. **Compare twins** checks all fixed batches and shows the cost of using one opening. See [the feature calculation](../docs/census.md).
7. **Decide whose diagnosis to prioritize.** Choose **Same cases**. Open **Compare twins → Explore individual cases** and select mask 0. Both instruments can certify this mask in three readings. Including it costs one certificate elsewhere in the first instrument. With the second it costs nothing. Toggle detectors 2, 3 and 5. These resolve exactly masks 12, 13 and 18 on both instruments. See [how to check a diagnosis](../docs/diagnosis.md).

## Evidence and scoring

**Challenge** draws a hidden mechanism uniformly, keeps separate progress and hides planner hints. **New mask** or **New fault** redraws both twins. A draw may repeat. Switching twins preserves the mechanism and restores that side's own readings and budget. Only those readings count toward its verdict. This paired interface is for teaching. A benchmark policy sees one panel in isolation.

Previewing a column, branch or candidate spends nothing. Each measurement returns one noiseless bit. Forecasts use the uniform prior over the remaining rows, including during a fixed guided replay. A report carries every survivor. **Unresolved** earns 0 if it names a separating test, even when there is no budget left. Every submission ends that run. The one-error view is a sensitivity calculation and leaves the actual run unchanged.

The **Exact hint** also computes a one-step rollout. It simulates the trained policy after each possible answer, ranks the choices by predicted certified count and replans after the real observation. All of this runs on the device.

The guided model is [the first paired numerical policy](../docs/smol.md), trained with seed 101 on circuit menus. It chooses a measurement using public predictions, current support and budget. The application contains one precomputed action per indexed decision state. It never uses the hidden row to choose a hint. Coverage of a known finite set of states permits offline use without downloading model weights.

## Inputs and checks

| Pair | Source | Budget | Single change |
| --- | --- | ---: | --- |
| Fork | [Optical masks](../examples/optics/fork-plus.json) | 4 | Detector 12 reference |
| Crossing | [Optical masks](../examples/optics/crossing-plus.json) | 4 | Detector 10 reference |
| Phase switch | [Optical masks](../examples/optics/switch-plus.json) | 3 | Detector 4 reference |
| Even split | [Optical masks](../examples/optics/information-plus.json) | 3 | Detector 4 reference |
| Opposite starts | [Optical masks](../examples/optics/regret-plus.json) | 3 | Detector 4 reference |
| Hidden tie | [Optical masks](../examples/optics/feature-tie-plus.json) | 3 | Detector 4 reference |
| Same cases | [Optical masks](../examples/optics/same-rows-plus.json) | 3 | Detector 5 reference |
| Multiplexer | [Fault family](../examples/circuit/mux.json) | 3 | Probe 8 input on wire 12 |
| Parity tree | [Generator](../probefork/generate.py) with `generate(500000, n=16, m=6, disjoint_at=3)` | 3 | Probe 2 input on wire 42 |
| Parity checker | [Fault family](../examples/circuit/switch.json) | 3 | Stimulus at probe 4 |

From the repository root, use Python 3.11+ and Node 18+ to run `python -m demo.check`. No JavaScript packages are required. The check compares embedded inputs, powers, wire levels, bits, classes, minimum depths, report decisions and every action's success count and cost with Python. It covers survivor sets and budgets of both twins and the common base at the start. It also exercises the page's handlers with a small document adapter. Browser layout and native control behavior need a separate visual check.

The ten-pair release checks 4,682 states across the simulator and planner. The [deployment comparison](../results/audit/deployment.json) covers the 2,645 decisions that require a learned choice.

The following additional checks require the training dependencies and a C++17 compiler.

~~~sh
python -m experiments.native
python -m demo.agent results/weights/smol-101.safetensors
python -m tools.check_deployment
~~~

After intentionally changing the panels, regenerate the inline data with `python -m demo.check --refresh` and the policy with `python -m demo.agent results/weights/smol-101.safetensors --refresh`. Run both checks again and inspect the guided tasks.
