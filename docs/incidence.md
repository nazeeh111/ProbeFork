# Learning from the candidate response table

The first transfer study feeds a numerical selector 34 measurements of each possible split. Here the network starts with **which candidates would return each answer**. It still gets an exact table of predictions and a mask of the compatible rows. That isolates the task of choosing tests. Reconstructing a circuit or proposing a new mask is outside this experiment.

[Study design](../experiments/incidence/PROTOCOL.md) · [Selector](../experiments/incidence/policy.py) · [Reproduce the runs](reproduce.md#learning-from-the-response-table) · [One-bit comparison](../tools/incidencescope/README.md)

## A score made from possible readings

For every possible answer, gather the live rows predicting it. Call one such group $u$. For a row in $u$, go through all available columns in the table, including those that now have constant readings. For each column, count how many members of $u$ would agree with that row's answer. Look up a learned vector at that count. Average the vectors across columns. Each member of $u$ now has one vector.

The full rule sends the mean and mean square of these vectors to a small network. The control sends the mean and the **square of the mean**. Both also receive the outcome size, surviving population and budget in normalized units. The two possible outcomes pass through the same network. Their representations are added before projecting to one action score. This construction ignores the ordering of candidate names and the arbitrary choice of which reading is called one.

The mean depends only on the counts in one- and two-test projections of the current table. The mean square can also depend on three-test counts. This gives a checkable intervention. On the matched pairs the control has identical score inputs before the first measurement. It can still adapt after observing a reading. A [separate calculation](../tools/incidencecheck/probes.py) checks the moments against direct row-wise sums and differentiates both computations.

## A limit of scoring each test separately

Open [the 38-mask comparison](../demo/starts.html#context). Even if we keep **every row's complete list of counts** for a proposed answer, erasing the links back to other test identities can have a cost. On that pair, the proposed answers of tests 4 and 6 retain exactly the same records after the change. A score computed separately for each cannot change their relative priority. Yet the required optimal first measurement changes from 4 to 6.

The information exists elsewhere in the same matrix. A single shared bit computed from the rows of detector 3 restores both optima. There is no extra physical measurement. The proof applies to every order in a family of parity extensions. The [executable score rules](../tools/incidencescope/__init__.py) illustrate that result on the actual masks. They are purpose-built for this separation. The trained network has a count vocabulary through 16, so the 38-row result is about the information restriction and does not represent another neural evaluation.

## Run the training loop

The CPU trainer needs PyTorch and the optional training dependencies. The finite rule above uses the Python standard library. For a short smoke check using eight updates on the released circuit training data, run the following from the repository root.

~~~sh
python -m pip install '.[train]'
python -m experiments.native
python -m experiments.incidence.train work/message-pilot --smoke
python -m experiments.incidence.evaluate work/message-pilot --smoke
python -m experiments.incidence.analyze work/message-pilot --smoke
~~~

Use the [full commands](reproduce.md#learning-from-the-response-table) for experiments. The short run uses seed 408 and eight training systems for evaluation. It cannot measure transfer.

The study uses sixteen common optimization seeds. **Paired** uses a baseline derived from the other instrument's reward. **Own** uses only its own reward centered at the historical average. **Pooled** uses the partner baseline and the restricted representation. All three receive exactly the same exogenous draws and optimizer budget. An initialization control runs the same architecture through the entire episode before any fitting. Every neural policy is trained from scratch on circuit diagnosis. The reader always verifies the complete surviving set.


## What transferred

The planned test used 320 new systems with positive diffraction masks. We held the circuit training population fixed and resampled the 16 optimization seeds and 320 test systems independently. The two-sided 98.33% intervals use the same 30,000 crossed draws for all three comparisons.

| Paired minus | Change in percentage points | Interval | Positive seeds |
| --- | ---: | ---: | ---: |
| Initialization | +21.14 | [15.61, 26.56] | 16 of 16 |
| Own | −0.10 | [−0.67, 0.41] | 6 of 16 |
| Pooled | −0.04 | [−0.51, 0.36] | 10 of 16 |

Only the improvement over initialization clears its planned criterion. Removing the individual second moment or using the conventional baseline had little effect on the observed mean. The intervals leave room for small effects in either direction.

| Measurement policy | Certified | Unique | Proven ties | Mean purchases | Switched opening |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 44.46% | 25.65% | 18.82% | 3.242 | 2.04% |
| Paired | 65.60% | 30.35% | 35.25% | 3.261 | 2.57% |
| Own | 65.70% | 30.17% | 35.53% | 3.258 | 1.76% |
| Pooled | 65.64% | 30.24% | 35.40% | 3.259 | 0% |
| Greedy entropy | 66.62% | 30.51% | 36.11% | 3.260 | 0% |
| Entropy rollout | 73.26% | 35.78% | 37.49% | 3.281 | 11.88% |
| Exact | 75.95% | 38.42% | 37.53% | 3.260 | 10.16% |

Each learned row averages 327,680 trials, counting both arms, all 16 truths and both deadlines on every system for each seed. The same systems recur across policies and seeds. A proven tie is a correct certification, but does not identify a unique physical specimen. Of the 69,267 additional certificates over initialization, **53,860 came from ties** and 15,407 from individual identifications. At three readings on positive masks, training actually lowered unique identification from 16.85% to 11.96%.

The two configurations differed in their initial second-moment inputs on 318 of 320 systems. Pooled had to choose the same opening on both. Paired switched on 263 of 10,240 seed, system and deadline combinations. Only **four of 640** system and deadline combinations lacked a shared optimal opening. Even enforcing a common choice with perfect follow-up would cost only 0.0244 points in aggregate. A large difference in attainable inputs need not change the best decision.

## Transfer failures

Phase masks and adders were descriptive cohorts of 160 fresh systems each. Paired certification averaged 65.97% on phase masks and 52.30% on adders. Entropy rollout led at 74.22% and 64.11%. The adder mean hides opposite effects at the two deadlines.

| Adder deadline | Initial | Paired | Greedy entropy | Entropy rollout | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three | 23.56% | 16.77% | 16.46% | 36.11% | 41.88% |
| Four | 57.71% | 87.82% | 88.83% | 92.11% | 92.93% |

All three training conditions used 589,824 episodes, 6,144 optimizer steps and 2,064,384 padded actions each. Measured actions totaled 2,003,290 (Paired), 2,003,110 (Own) and 2,003,505 (Pooled). Training CPU totals were 175.9, 176.4 and 170.2 seconds. No agent estimated hidden wire geometry or mask positions from an unrestricted hypothesis space.

[Deployment archives](../results/incidence/deploy/) · [Fitted models](../results/incidence/weights/) · [Training records](../results/incidence/tables/training.csv) · [Outcomes](../results/incidence/tables/policies.csv) · [Differences](../results/incidence/tables/contrasts.csv) · [Information](../results/incidence/tables/information.csv) · [Reimplementation](../tools/incidencecheck/README.md)
