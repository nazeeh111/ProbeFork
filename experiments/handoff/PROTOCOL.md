# Which decisions benefit from a learned selector?

## Reason for the experiment

On the original 320 optical systems, the direct paired selector beat entropy overall and trailed it on the opening measured with ideal continuation. The retrospective [prefix replay](../PREFIX.md) split the deficit to the oracle into first, middle and last decision losses. Earlier decisions affect the histories each rule encounters. Those differences alone cannot predict the effect of swapping a component. This additional protocol precedes generating or scoring the new systems. The study is conditional on existing training runs and informed by the earlier findings. It is not a fresh test of the original training hypotheses.

## Inputs and held-out systems

Use all twelve final circuit-trained numerical SmolLM2 paired policies, all twelve corresponding initializations, and the twelve each conventional and ordinary counterparts from the first study. Train nothing new here. Use the [fixed assignments and seed ranges](cohorts.json) with the original [catalog generator](../catalog.py). Sample 512 positive-aperture systems, 256 phase systems and 256 adder systems. For each cohort take the first qualifying 16-row systems in increasing seed order. Exclude every catalog in `results/datasets` in sorted filename order, then each previous cohort of this study in file order. Apply the same apparatus and distance-invariant checks within cohorts. Reject no further systems based on performance. The fresh optical set is the main target for these new comparisons. Phase plates and adders check portability.

Use both upgrades and both budgets, three and four. On each panel enumerate all 16 hidden rows with equal weight. The reader is exact. Only informative tests are eligible. Stop when resolved or out of budget. The reference optimizer may also stop if no remaining plan can succeed. The scalar selectors see the same 34 public statistics as in the original study. In each panel file collect every distinct float32 feature vector on its informative public histories. Sort in raw little-endian byte order, score each vector once per checkpoint in blocks of 2,048 on a single CPU thread. All ties go to the lowest index after any explicit secondary criterion. The study assesses measurements, not equal CPU use at inference.

## Decision rules

A policy has a first step, then all interior steps (one or two), then a final purchase. E maximizes row balance. L uses the paired learned policy. X chooses the maximum immediate certified mass and breaks ties by balance. Evaluate the full 2 × 2 × 3 crossing of E and L for the first and middle roles and E, L and X for the last. Thus EEE is entropy and LLL is direct paired deployment. ELX uses entropy first, learned interior decisions and an exact last test. EEX uses the same end rules with entropy inside. Include ELX variants with an initialized, conventional and ordinary selector in the middle.

Also compare two strategies using an exact suffix of two purchases. Both open with E. With three purchases remaining, if this is an interior step, EED uses E and ELD uses L. At the penultimate step maximize the sum of each prospective child's best count with one last reading. For a single class use its full mass and for two classes count both. For more classes take the maximum mass of any class isolatable by one test, or zero. Break ties by balance and then index. Finish with X. Both strategies must agree at budget three. Compare also exact adaptive planning, EC², class balance, entropy rollout and best fixed subsets. No forward simulation is charged against the number of actual purchases.

## Planned contrasts for the new apertures

Use the following three mean differences in certification rate. The first two give the two budgets equal weight. The third uses budget four.

1. ELX minus EEX. Does the learner improve the middle decisions when the first and last rules are fixed?
2. ELX minus LLL. Does giving the beginning and end to classical algorithms help the trained selector?
3. ELD minus EED. When exactly two downstream decisions are optimized in both strategies, does training improve the intervening purchase after a common opening?

Average both upgrades within each system. Use all twelve seeds. Resample optimization seeds and systems independently, preserving the Cartesian product of the two resamples, with identical draws for all three comparisons. Use 20,000 percentile draws from the original [resampling function](../stats.py) with RNG seed 976121, and two-sided intervals at level $1-0.05/3$ each. Report individual seed means and signs. Treat all other comparisons as descriptive. Report actual purchases, identification, irreducible ambiguity and total certification, including negative outcomes. Agreement among controls is an empirical check, not a guarantee of equivalence. A positive contrast cannot establish benefit over all classical controllers, real-world transfer or the necessity of pretraining.

## Records and checks

Keep physical inputs, weights by reference, feature banks and logits, test indices and final surviving sets on every row, the joint seed/system contributions and tables. Check controls, nonanticipation, terminal sets, the prefix of every controlled comparison, the exact suffix and upper bounds. Use a separate implementation for the new comparisons.
