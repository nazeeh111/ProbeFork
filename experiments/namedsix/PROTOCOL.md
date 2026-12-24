# Transfer to instruments with identical fixed diagnoses

## Timing and scope

This exploratory evaluation was designed after inspecting the [five-test census](../../docs/census.md), the [complete six-test search](../../tools/sixlast/README.md), and the primary circuit-to-optics results. The [five-test training study](../strict/PROTOCOL.md) is still running. The models and learning schedules were fixed independently of this evaluation. The protocol precedes computing any of their scores on the six-test population. It has no external registration.

Every task has six binary tests, three purchases, a uniform prior and distinct complete responses. A single replacement preserves labeled counts through order two, every indexed batch profile and every set of names that a fixed batch certifies. Select pairs with no common optimal first purchase. All such pairs in this finite population have equal optimal counts. Include every size, 26, 28, 30, 32 and 34. No subset selection by learned score. Evaluate the separate 38-row seven-test example as a diagnostic only.

## Unit of analysis

Count each **ordered pair of response supports** with the changed position fixed and at least one feasible alignment exactly once. The normalized enumeration records can be equivalent under residual symmetries. Deduplicate by common permutation and complementation of the first five tests, complementation of the last test in both arms and exchange of arms. Weight each representative by orbit size. A feasible alignment is supplied as part of the example, with no extra multiplicity for alternative alignments. None of the outcomes below depends on a choice between these alignments.

Average over arms, then uniform rows in each arm. Integrate over every common permutation of the six tests, used to break exact ties in the same priority order throughout a trajectory. Use a single canonical bank of unique float32 inputs in sorted byte order across all six-test sizes. Compute logits once per input and model in sequential blocks of 2,048 on a single CPU thread. Use the analogous convention for the seven-test example, with 5,040 priorities. The analysis generalizes over menu width and candidate count. It does not constitute a new independent domain or new training.

## Policies and outcomes

Use the complete numerical roster from [the main fit](../run.json), including the 12 SmolLM2 initializations and 12 direct MLP initializations. Use all 60 numerical fits and 12 initializations from [the size-transfer study](../strict/PROTOCOL.md). All are final checkpoints. The 34 features have the same definitions as in the earlier studies, evaluated with a row mask large enough for the new sizes. Compare feature parity on smaller devices against the native training kernel. Withhold the same twelve coordinates for restricted policies.

Include greedy row entropy and the variant that uses an exact final test, breaking equal final counts by row balance. Include the exact optimum, best fixed subset, uniform random opening with exact continuation, and the best shared opening per pair with exact continuation. For each learned and greedy rule, report direct and one-step replanned certification, actual mean purchases, chosen opening with optimal continuation, frequency of switching the opening across arms, and frequency of choosing an optimal opening on both. Use an exact reader in every case. The replanner maximizes the number of cases the proposed purchase would certify with direct continuation, then row balance, then public priority. Replan again after each observation. Simulation is free in measurement units only.

Report the optimum first-action rate available from the unordered multiset of all candidate test features with uniform tie breaking between indistinguishable tests, for both full and restricted inputs. This uses a whole-menu decision rule, unlike a neural score assigned to one action at a time. Check the actual identifiability of the two menus from each observation. Do not assume that the full features distinguish every pair or that an observed failure follows from a feature limit.

## Summary and uncertainty

Show the complete census means and the means by size. Within the main seeds, contrast paired versus conventional, initialization and ordinary training. Within the separate size-transfer seeds, compare Together with Apart and Replaced, and Paired with Together. For both studies compare replanning with direct execution and the best shared opening, including a classical replanning control. All comparisons are descriptive. Give per-seed results and pointwise 95% percentile intervals with 20,000 bootstrap samples of the 12 optimization seeds using NumPy default_rng seed 398729. Share draws within each study. The two sets of training seeds are distinct. Do not treat individual diagnoses, priorities or symmetry copies as independent data. No confidence interval is needed for a deterministic comparison of fixed algorithms integrated over the entire declared finite population.

Retain input orbits, feature bank, tie sets, scores, choices, count and purchase totals by ordering, code and weight provenance, seeds and raw tables. Exhaustive evaluation covers a selected finite task family. The original primary endpoint and its uncertainty remain unchanged.
