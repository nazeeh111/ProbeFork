# Choosing a measurement on an archive with an unknown setting

[Local plan](PROTOCOL.md) · [Known-setting study](../RECORDINGS.md) · [Source records and terms](../../probefork/data/recordings/CREDITS.md) · [Frozen circuit study](../placement/PROTOCOL.md)

These tests use actual archived airfoil noise readings and astronomical spectra. Each question asks which one of 16 archived records is consistent with the observations. The learner sees the seven binary predictions for each of two possible detector settings. Only one response column can change between settings. It sees no setting label.

A purchase checks a threshold on a difference of readings within a band. The six ordinary airfoil probes use 800–2,500 Hz, with the uncertain one from 3,150–6,300 Hz. For IRAS the ordinary probes use adjacent channels in the blue array and the uncertain one uses the red array. The records already contain normalization and the experiments count a two-channel comparison as one purchase.

The two possible settings are the left and right arms of each earlier paired design. We keep every design, including those on which the policy cannot improve. All 80 eligible airfoil records form five groups of 16. Of the 531 IRAS spectra, 528 form 33 groups and the incomplete group of three from the earlier study remains excluded. Each group supplies four designs on the same 16 records. This gives 20 airfoil designs and 132 IRAS designs. The original selector required matched, realizable comparators. A different archive or different way of choosing thresholds can give different results.

## How to read the evaluation

For a single design we enumerate 32 worlds, one for each setting and record. Both are fixed during an episode. A trusted program reconstructs the entire surviving set and validates the terminal report. A public win requires all survivors to name the same record. The assisted score asks whether that would hold after revealing the true setting at submission. Both are counted on exactly the same purchased evidence.

Plan and Sample are three-parameter heads fitted to circuit acquisition with a three-purchase cap. Both get the prediction model, the evidence interpreter and full lookahead. Plan used integrated expected terminal rewards. Sample used sampled policy gradients. The comparison to four purchases asks how these **same** weights perform given additional search and one more measurement. The smooth hand score has the same lookahead with fixed coefficients (3, 1, −2). The exact optimum uses the known terminal criterion and minimizes total purchases among ties. The smooth controllers keep buying while there is a nonconstant test and a remaining purchase. This can cost extra even on a branch where no further diagnosis is possible.

The outputs condition on the archived designs. Separate policies had already been evaluated on these same cases with the setting given. No new laboratory observation was collected, and identifying an archived row is a narrower task than inferring a mechanism on a new specimen.

## What an extra measurement can do

Take the first airfoil design (`airfoil-paired-00-0`), its first record and the left setting. With the first Plan seed, three purchases and the fixed priority order, the controller uses the readings below. Indices start at zero. The comparator tests whether a difference is strictly greater than the threshold, with polarity reversed on tests 1 and 3.

| Test | Frequencies in Hz | Difference in dB | Threshold in dB | Bit | Possible records |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | 1,600 minus 1,250 | 130.183 − 129.953 | 0.140 | 0 | 0, 4, 7, 10, 11, 13 |
| 6 | 1,250 minus 800 | 129.953 − 126.713 | −1.440 | 1 | 0, 7, 10, 11 |
| 3 | 2,500 minus 1,250 | 127.763 − 129.953 | −1.670 | 1 | 0 |

Both settings still agree with the observation. Record 0 is proved. With four purchases the same head orders the tests 6, 1, 3, 5. By the third reading the result again proves record 0. The uncertain fourth comparison distinguishes two explanations for the setting. The left compares 5,000 minus 3,150 Hz against −2.870 dB, the right compares 5,000 minus 4,000 Hz against −1.450 dB. Both are inverted. The returned zero rules out the right setting. That last purchase provides new information without improving the public identity score.

~~~python
import gzip
import json
from probefork import Family, UnknownEpisode, Utility

with gzip.open("results/recordings/data/airfoil-paired.jsonl.gz", "rt") as source:
    family = Family.from_dict(json.loads(next(source))["family"])

for budget in (3, 4):
    trial = UnknownEpisode((family.left, family.right), 0, 0, budget, target="specimen")
    obs = trial.observe()
    policy = Utility.shipped().planner(obs, priority=(6, 0, 1, 2, 3, 5, 4))
    while (j := policy.choose(obs.remaining, obs.live)) is not None:
        obs = trial.measure(j)
    print(obs.history, obs.worlds(), trial.submit(obs.prove()))
~~~

## Results on the two archives

**Every Plan fit reached the maximum public win count on every three-purchase design.** The four-purchase test exposed losses. The hand score matched the maximum number of public wins on all designs at both budgets. Neither smooth controller consistently minimized purchases.

| Public identity rate (%) | Airfoil, 3 | Airfoil, 4 | IRAS, 3 | IRAS, 4 |
| --- | ---: | ---: | ---: | ---: |
| Initial scalar | 15.19 | 36.01 | 13.78 | 40.14 |
| Plan | 36.88 | 55.31 | 36.88 | 66.44 |
| Sample | 36.86 | 55.29 | 36.88 | 66.21 |
| Hand score | 36.88 | 55.63 | 36.88 | 66.45 |
| Best fixed batch | 24.06 | 36.72 | 25.00 | 45.05 |
| Entropy | 7.66 | 40.94 | 6.72 | 50.14 |
| Entropy rollout | 30.47 | 51.88 | 30.07 | 62.19 |
| Split and replan | 33.13 | 51.56 | 33.00 | 58.40 |
| One cheapest assisted optimum | 26.56 | 42.81 | 26.23 | 52.58 |
| Exact public optimum | 36.88 | 55.63 | 36.88 | 66.45 |

Each column averages the 32 worlds in a design, then designs in each group and then groups. For the first three rows it also averages all 24 matched seeds. For example, Plan wins 5,664 of 15,360 airfoil trials and 37,392 of 101,376 IRAS trials with three purchases. The exact per-seed maxima are 236 of 640 and 1,558 of 4,224 respectively. The two rates happen to round to the same value.

The [paired comparisons](../../results/archival/contrasts.csv) use 20,000 crossed resamples of seeds and complete groups. At four purchases, Plan minus initialization is +19.30 points on airfoils (descriptive 95% interval [13.11, 25.49]) and +26.30 points on IRAS [18.82, 33.73]. The Plan shortfalls against the public optimum are 0.3125 and 0.0148 points. On IRAS, Plan minus Sample is +0.234 [0.098, 0.398] points. All comparisons are conditional on the chosen archives, groups, prepared designs and tie order. The airfoil sample has only five groups. The intervals and ranges after omitting each group in turn describe sensitivity. Observed ties do not establish equivalence.

[Raw counts and purchases](../../results/archival/summary.csv) · [Group totals](../../results/archival/groups.csv) · [Exact limits](../../results/archival/limits.csv)

### A learned failure at the longer horizon

All 48 trained scalar heads pass the [two-setting sign test](../../tools/leafproof/README.md). The smooth scores can nevertheless choose a worse experiment. After the transfer run we examined the two airfoil designs where Plan lost public wins. All 24 Plan seeds scored 19 against 20 on `airfoil-paired-01-2` and 21 against 22 on `airfoil-paired-03-2`.

On the former design, the shipped Plan seed buys test 3. This still allows 20 wins. After observing a one, the smooth score for test 5 is −18.186722 compared with −18.572909 for test 1. The controller chooses test 5, leaving at most **nine** wins on that branch. Test 1 allows **ten**. The selected tree finishes with 19 wins in 127 purchases across the 32 worlds. The planner using the sign of the same weights achieves 20 in 118 purchases. The [independent check](../../tools/archivalcheck/README.md) found that 62 of the 63 Plan shortfalls across both archives still admit optimal continuation after the opening. On these 63 design–seed combinations, its [interval calculations](../../tools/archivalcheck/margins.json) rule out resolving the loss by changing the tie order or simply permitting early submission.

### Why the cheapest transferred score can mislead

The IRAS four-purchase public optimum solves 2,807 trials. Letting a terminal reader inspect the setting raises the separate optimum to 3,191. Reusing trees optimal for that reader gives a public count between 1,839 and 2,725, or between 1,908 and 2,700 under minimum cost. One chosen cheapest tree therefore cannot represent the objective. Even the most favorable transfer loses on 26 of 132 designs, rising to 30 at minimum assisted expenditure.

Of the 4,224 IRAS worlds, 1,252 can never yield a public record identity. Another 50 have some proof but need more than four readings. The 2,922 remaining worlds each have an affordable proof. A single adaptive policy can realize at most 2,807 such wins, leaving a further deficit of 115. On airfoils, 282 worlds never permit a public proof and two need more than four measurements. The four-purchase optimum realizes all 356 remaining proofs.

### Exploratory check of unnecessary purchases

The first airfoil walkthrough above prompted this separate diagnostic after the plan was frozen. It keeps the original costs intact. Stop on any branch as soon as public identity is already proved, the full response menu leaves every surviving name unprovable, or the exact best public continuation would get zero wins within the remaining budget. Attribute all subsequent purchases on that branch to its first such condition.

[The check](stopping.py) confirms that public success on each world is unchanged, across all 768,512 trial-policy combinations. This does not preserve every claim about the setting or every assisted score. The extra stopping calculation uses the supplied model and an exact solver. It measures how much of the expenditure could be removed by changing the instructions to stop.

| Plan at four purchases | Original mean | Mean with stopping rule | Least cost at optimum | After proof | Permanent failure | Deadline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 3.946 | 3.690 | 3.306 | 1,528 | 2,060 | 336 |
| IRAS | 3.966 | 3.807 | 3.631 | 8,178 | 7,198 | 798 |

The final three columns count saved purchases over 15,360 airfoil and 101,376 IRAS trials with 24 seeds. The least cost at optimum belongs to a different policy maximizing success first. These costs show that stopping alone does not recover the efficiency of that policy. [All methods and both budgets](../../results/archival/stopping.csv)

## Replay and inspect the evidence

Run from a source checkout with the training extras. The first command recalculates the four planned tables from the compressed records with NumPy. The second rebuilds the public tables from the paired archive files, checks them against the recorded measurements, reads the fits and regenerates the untrained starts, then compares every trajectory and table. The last two check the separate stopping analysis and the test cases.

~~~sh
python -B -m experiments.archival.analyze
python -B -m experiments.archival.evaluate --check
python -B -m experiments.archival.stopping --check
python -B -m pytest -q tests/test_archival.py
~~~

For a fresh output directory, replace the default paths with a folder argument.

~~~sh
python -B -m experiments.archival.evaluate work/archival
python -B -m experiments.archival.stopping work/archival
python -B -m experiments.archival.analyze work/archival
~~~

[The manifest](../../results/archival/manifest.json) covers the two original paired catalogs, raw source recordings, the protocol, the 48 circuit fits and the planned products. The weight list in the protocol is sorted by **basename** before joining the digest and basename lines. The gzip digest of the new run uses its uncompressed contents. The [weights](../../results/archival/weights.json) store each scalar triple as $(a,b,c)$.

[Trial records](../../results/archival/replay.jsonl.gz) contain one JSON line per original design. Join on the original design ID in the [paired catalogs](../../results/recordings/data/). Each line stores the common tie order, shortest individual proof lengths in world order (8 means impossible), then the two budgets. The lookup from actor label to trace index deduplicates identical trees without dropping a seed. In a trace, the root is zero, the children of node $i$ are $2i+1$ and $2i+2$, and −1 means stop or unreached. Masks use bit $16z+j$ for record $j$ in setting $z$. The trace gives two masks of winners and, for each actual world, a survivor mask and the total number of purchases.

Data provenance follows [the archive credits](../../probefork/data/recordings/CREDITS.md). The sources are [Brooks, Pope and Marcolini, Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C) and the [Infra-Red Astronomy Satellite project, Low Resolution Spectrometer](https://doi.org/10.24432/C5B02R), both from the UCI Machine Learning Repository. The selection, integer scaling, differences, threshold comparisons and derived archive evaluations retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No endorsement is implied.
