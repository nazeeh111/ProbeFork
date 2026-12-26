# Independent audit of the unknown-instrument study

[Protocol](../../experiments/unknown/PROTOCOL.md) · [Source data](../../results/unknown/data) · [Measurement checks](physical.json) · [Optimal values](reference.json) · [Policy census](recount.json) · [Sharp loss theorem](READER.md)

On **75 of 320 aperture systems**, even the best choice among all assisted-optimal trees sacrificed public specimen evidence. Requiring the cheapest assisted optimum increased this count to **91**. On **278 systems**, different assisted optima had different public scores. A single arbitrary tie rule therefore cannot answer whether the sacrifice was necessary.

These are deterministic results for the archived systems, with no choices of trained weights or policy priorities. Exact performance of optimal trees and the performance of a learned controller answer separate questions.

## Reproduce

Run from the source checkout with Python 3.11 or later. The first five commands use the standard library. The array comparison needs NumPy. The final pair of checks additionally needs Icarus Verilog with both `iverilog` and `vvp` available.

```sh
python -BS -m tools.unknowncheck --pilot
python -BS -m tools.unknowncheck --physical
python -BS -m tools.unknowncheck --independent
python -BS -m tools.unknowncheck.recount
python -BS -m tools.unknowncheck.reader
python -B -m tools.unknowncheck
python -BS -m tools.unknowncheck --verilog
python -BS -m tools.unknowncheck.reader --device both
```

The verification run used Python 3.12.13, NumPy 2.5.5 and Icarus Verilog 14.0 development build s20260301-1604-g5cbbda7f6-dirty. The Verilog checks can take several minutes. Use `--print` to emit fresh results. None of these commands overwrites the receipts. The default array directory is `results/unknown/reference`. To check another run, pass its directory of five NPZ files with `--reference DIR`.

For a serialized example of the [sharp construction](READER.md), run `python -BS -m tools.unknowncheck.reader --example 4 --device circuit`. Use `--device grating` for its optical realization. The seven finite checks in [reader.json](reader.json) cover budgets three through six, including the two- and four-aligned variants where applicable. The two physical replays independently checked 10,136 archived measurement positions per device. These designed devices are separate from the generated cohorts.

## What was verified

[The input reader](inputs.py) checks the protocol, cohort definitions, generation receipt, logical data digests, accepted seed order, record identifiers and dimensions. The [measurement audit](physical.py) recomputes signatures from the 35 earlier catalogs listed in the receipt and checks the new systems against 43,848 prior table signatures and 12,624 prior system signatures. It also checks the new systems against one another. The table signature is the sorted multiset of sorted row-to-row Hamming distances together with table width. This conservative screen can exclude different tables and allows repeated smaller subproblems. The checks establish disjointness under these signatures. They do not constitute a statistical independence test or a new search through rejected seeds.

The measurement audit reconstructs the six ordinary tests and three alternatives directly from the saved device. A bit-parallel circuit simulation runs all 16 fault hypotheses together. The [Verilog replay](../verilog_replay.py) separately simulates netlists with Icarus. The optical calculation adds complex fields and checks the [pair-displacement expansion](../optical_replay.py). Deleting the offered column in each arm must recover the common base. The verifier checks partitions by name, strict refinement, unchanged control partition, distinct nonconstant tests up to polarity, alternative counts in ordinary classes and every pair histogram stratified by final class size.

| Scope | Systems | Distinct measurement positions | Archived positions |
| --- | ---: | ---: | ---: |
| Circuits, including training | 1,280 | 184,320 | 552,960 |
| Optical transfer | 576 | 82,944 | 248,832 |
| Total | 1,856 | 267,264 | 801,792 |

Each system contributes $16\times9$ readings across hypotheses and test positions. The base, two offers and control store $16\times(6+7+7+7)$ positions including common tests repeated across the arms. The two offered panels together contain 415,744 positions over all systems. These are repeated deterministic checks on simulations.

## Exact decision audit

[The optimizer](planner.py) forms every projection onto at most three of the seven tests. At a cell with $w$ live worlds a stop gives

* **specimen** $w$ when only one name survives, otherwise zero,
* **assisted** the number of settings with a single surviving name,
* **joint** $w$ when the entire survivor set has a single complete response word, otherwise zero.

For each unused test, add the children's success counts and add $w$ purchases to their pooled costs. Empty branches contribute zero. Backward induction is exact because histories with the same measured coordinates and values have the same future options, and the two child policies can be chosen independently. The recurrence includes stops and predictable tests. The cost comparison counts purchases on failed trials too.

For each objective the program retains the best count and the least cost at that count. For assisted optima it separately propagates the smallest and largest public counts, first over all maximizers, then just the cheapest. For each purchase, both required child counts must be maximal in order to maximize their sum. Minimizing cost subject to this condition again separates across children. These two additivity facts justify propagating the endpoints. No assertion about intermediate counts is needed.

Two separate searches with the true setting supplied before the first purchase give the known-setting count and cost. Enumerating all 35 three-test batches gives the best fixed count, since adding a test cannot destroy a public proof. A full-menu pass supplies the last ceiling. [The comparison](compare.py) computes these 14 integers per system before opening any saved producer arrays. The 832 systems give 11,648 exact integer comparisons. The [receipt](reference.json) also includes a canonical JSON digest of the ordered system IDs and their counts and geometry.

[The independent policy census](recount.py) groups full labeled binary decision trees by the three success counts and cost, without pruning low-scoring choices. With $q$ tests available and $d$ purchases left, the number of complete programs satisfies $P(q,0)=1$ and $P(q,d)=1+qP(q-1,d-1)^2$. The additive one represents stop. Hence $P(7,3)=329{,}624$, including choices on unreachable branches. The census checks this multiplicity, both known settings separately, the adaptive extrema, the cost extrema and every fixed batch by pairwise separation. The [census receipt](recount.json) fingerprints the full distribution of two-setting scores and costs. Program counts are computational checks. They are not sample sizes.

Across the 832 transfer systems the census accounted for 274,247,168 two-setting programs in 1,222,999 system-specific outcome buckets and another 548,494,336 single-setting programs. The census and projection optimizer agreed exactly on the complete 14-field table.

For quick regression tests, [eight training systems](controls.json) cover 2,636,992 two-setting programs and 768 end-to-end trials of the package planner, episode and proof verifier. Six damaged measurement or geometry cases must fail. [The first 32 training systems](pilot.json) also test that every one of the 14 price fields is checked. A corrupted minimum-cost endpoint can still obey the endpoint nesting inequalities, so the control requires exact agreement.

## Counts on transfer systems

All entries except system counts are counts of successful worlds, summed within a cohort. Each system contributes exactly 32 worlds. Assisted and known-setting counts use a reader with additional information. The range columns instead give the public scores of assisted-optimal trees, with each system's extremes chosen separately.

| Cohort | Systems | Best fixed | Best public | Assisted | Known | Public range | Cheapest range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aperture | 320 | 2,304 | 3,367 | 3,655 | 3,690 | 1,475–3,159 | 1,567–3,081 |
| Phase | 128 | 900 | 1,368 | 1,475 | 1,481 | 611–1,271 | 677–1,209 |
| Homometry | 128 | 914 | 1,345 | 1,459 | 1,485 | 576–1,276 | 625–1,222 |
| Rewire | 128 | 1,120 | 1,540 | 1,619 | 1,628 | 806–1,480 | 845–1,458 |
| Adder | 128 | 1,094 | 1,468 | 1,513 | 1,524 | 774–1,442 | 850–1,410 |

Adaptive choice strictly improved on the best fixed batch for 774 of 832 systems. On 158 systems every assisted optimum lost public evidence. Restricting attention to the cheapest assisted optima increased that count to 219. Across the five cohorts, knowing the setting before planning strictly improved assisted success on just 56 systems. Knowing it at interpretation strictly improved the optimum over public success on 282. These are counts in a mixture of five different streams.

## Which proofs are physically possible?

Group names by their six ordinary readings. Within one group the changed column in each setting gives a binary partition. The two partitions agree by name. Thus one setting's bit is either identical to the other's throughout that group, or reversed throughout. This remains true for constant restrictions.

* An ordinary singleton can always be identified after the whole menu. If its bit reverses, each of its two worlds is individually identifiable too.
* In a larger group with aligned bits, each singleton side of the changed bit adds both settings of one name to the public count.
* In a larger group with reversed bits, each name can generate either final bit. No name can be identified publicly, even if one side contains only that name in an individual setting. Each singleton side adds two worlds to the assisted count alone.

Consequently the 26,624 transfer worlds contain 13,522 ordinary singleton successes, 1,192 additional public successes with the offered bit and 2,002 further successes requiring a setting-aware reader. The public full-menu count is 14,714, of which 6,946 worlds have a unique joint explanation. In 11,910 of 26,624 worlds the name cannot be established publicly even with the entire menu. A complete response class can still certify the exact unresolved alternatives under the joint criterion.
