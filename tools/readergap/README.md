# How much does the reader change the experiment?

[Overfilled decision trees](CAPACITY.md) · [Minimum excess](SCREEN.md) · [Exchanging two pairs](SWAPS.md) · [Exact evidence](exact.json) · [Physical checks](physical.json)

There are two different restrictions here. In both, the controller sees its own readings and the instrument is fixed during an episode.

| Question | Matched seven-test example, 16 names, three purchases |
| --- | --- |
| What if a reader who knew the setting is replaced by one who must prove the name from public evidence? | Every assisted optimum falls from 13 to zero conclusive worlds out of 32. A different policy reaches 12 publicly. |
| Can the best opening change even when every raw observation law stays fixed? | Yes. Two installations have separate public optima of 12, but a shared opening earns at most 20 out of 64. |
| Is transferring the policy of an expert always costly? | No. Another instrument admits a tree scoring 14 on both criteria. An equally cheap assisted optimum scores zero publicly. |

These are deliberately selected mathematical examples. The first comparison has the dimensions of the [hidden-setting study](../../experiments/unknown/PROTOCOL.md). The second uses the matching conditions of the [placement study](../../experiments/placement/DATA.md). No learned policies or held-out test scores enter these controls.

## Reproduce

Run at the repository root with Python 3.11 or later. The first check uses only the standard library. The second also needs Icarus Verilog on the executable path.

~~~sh
python -BS -m tools.readergap
python -BS -m tools.readergap --devices
~~~

Add `--print` to emit the reconstructed JSON instead of comparing it to the receipt.

* [Integer recursion](prices.py) keeps exact survivor sets by setting. It maximizes each objective and tracks both extremes of public success among assisted optima. It permits early stops and charges all purchases, including failures. On the swap cases it also solves for a common strategy by maximizing the sum at every terminal history. A separate histogram recurrence retains multiplicities for every full tree, including constant measurements.
* [Fixtures](examples.py) and [profile masks](profiles.json) define every table. [Policy replay](witness.py) executes the two growing capacity strategies on every world, rejecting repeated purchases and any dependence of the next action on private information. It also checks the sets of necessary measurements in the swap construction.
* [Device replay](hardware.py) realizes the three capacity fixtures and 22 swap profiles on gate networks and gratings. For the swap examples the same detector pixel takes three alternative reference fields. Unoffered pixels distinguish mask geometries when all installed test responses tie. They are absent from the controllers' and verifiers' menus. The check uses [Icarus](../verilog_replay.py) and a [complex field sum](../optical_replay.py) and replays the two native pilot draws. These are numerical simulations.

## Reading the receipts

In `exact.json`, `capacity.controls` is keyed by budget and population excess over $2^h$. The two forced vectors are public and assisted counts in that order. `public` reports maximal public count and its least cost. `assisted` gives the assisted maximum and least cost after choosing the greatest public score among its maximizers. `transferred` gives the entire range's endpoints before cost restrictions. The six small capacity controls have exact recursions. The 42 `policies` rows list budget, excess, name count, test width, distinct words, and the two attained (public, assisted) pairs.

In `swaps.profiles`, records follow the order of `profiles.json`. The two opening vectors now give public counts on A and B. `common` requires one whole tree. `profile` gives the absolute difference in separate optima, the loss for one shared opening and the loss for one shared tree. The `pilots` rows move the configurable test to the end. The `physical.json` pilot rows retain the actual randomized index. The physical counts measure unique combinations of specimen and installed probe within each fixture, counting the shared tests only once.
