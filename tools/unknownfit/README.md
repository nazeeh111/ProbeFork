# Training audit for the hidden-setting experiment

The [protocol](../../experiments/unknown/PROTOCOL.md) asks what happens when the evaluator knows the setting but the controller does not. This checker uses only the [training circuits](../../results/unknown/data/train.jsonl.gz). It rebuilds both instruments, supplies the same public histories to the two settings, computes the actual conditional rewards and reconstructs optimization from the original seeds.

The [isolated reconstruction](isolated.json) and [verification receipt](receipt.json) show that **all 168 fits matched** the [released arrays](../../results/unknown/) across 64,512 optimization steps. The circuit interpreter verified all 229,376 binary predictions for the two training settings. A separate numerical calculation checked all 120,960 first-update gradient entries. These are within-project reproducibility checks.

A separate [training-derived circuit example](WITNESS.md) exhibits a limit of the representation. Two arrangements have exactly the same unmasked opening features and disagree on the best first test. It also gives a repeated experiment in which the choice of feedback determines whether the hidden arrangement can ever be identified. That construction is exploratory and contributes no training or transfer observations.

## Reproduce from the repository root

These commands use only Python 3.11 or later and the standard library.

~~~sh
python -BS -m tools.unknownfit.headers results/unknown
python -BS -m tools.unknownfit.circuits
python -BS -m tools.unknownfit.witness
python -BS -m tools.unknownfit.feedback
python -BS -m tools.unknownfit.search
~~~

The [array reader](headers.py) checks 2,640 saved arrays against the [raw independent fingerprints](tensors.jsonl.gz) using the NPY headers and tensor bytes. It handles the released little-endian, C-order NPY files. It checks whether the archived numbers agree with a previous replay. The later commands reconstruct those numbers again.

The [circuit interpreter](circuits.py) represents the 16 faults as parallel lanes of one integer. It applies every gate and overrides the specified lanes at the corresponding fault sites. It checks each public column, the one-test change, agreement of named complete partitions, the two-test laws and the training apparatus identifiers. Distinct systems may not share a panel invariant. The two settings within a system can share an invariant.

Use NumPy and CPU PyTorch for the training comparison.

~~~sh
python -m pip install '.[train]'
python -B -m tools.unknownfit.controls
python -B -m tools.unknownfit results/unknown
~~~

The [full command](__main__.py) regenerates the input schedule and all parameter initializations. It compares the reconstructed training arrays and final checkpoints by name, shape, scalar type and SHA-256 of the tensor data. The [record checker](records.py) checks the source versions, seed and method identities, step counts, clipping, measured purchases and per-file digests. Timing fields are required to be positive and finite. Run times can differ by machine and load.

The reference run uses Python 3.12.13, NumPy 2.5.5 and PyTorch 2.15.0, CPU float64 on Apple silicon, with one computational thread. This is a separate implementation in the same project. The complete optimization replay uses the same PyTorch primitives and Adam implementation as the study. Bitwise checks are sensitive to library and hardware changes. The manual derivatives below provide an additional check without PyTorch differentiation.

### Isolate the inputs before reconstructing the fits

Choose a new directory and run the two phases separately.

~~~sh
python -BP tools/unknownfit/isolated.py work/hidden-replay
python -B -m tools.unknownfit results/unknown --cache work/hidden-replay/refits
python -BS -m tools.unknownfit.headers results/unknown --cache work/hidden-replay/refits --save work/hidden-replay/tensors.jsonl.gz
~~~

The [first phase](isolated.py) copies nine inputs into a fresh directory. They comprise the plan, one training archive and seven Python files. It counts Python file opens during reconstruction, allowing these inputs, the calling script, installed packages and the fresh output directory. An unexpected project file or import of the simulator or study causes the audit to fail. The check cannot monitor arbitrary native file accesses.

The third command packages the newly computed tensor fingerprints. Compare the digest of the uncompressed records, since compressors can vary.

The [optimizer](optimizer.py) stores one record per completed fit. Each record binds the model and trace fingerprints to source digests, the optimization seed, the draw stream, the starting tensors and the numerical library versions. These are private resumable records. Use a fresh directory for independent evidence. To resume a trusted interrupted run, invoke the optimizer directly.

~~~sh
python -B -m tools.unknownfit.optimizer work/hidden-replay/refits
~~~

For a shorter check, use the following command. It compares the training evidence with the bundled receipt, checks each first gradient manually and reconstructs the sampled histories. It skips later optimization steps.

~~~sh
python -B -m tools.unknownfit results/unknown --quick
~~~

## What was learned from each transcript?

Let $A$ and $B$ be the sets of surviving specimen indices in the two settings. Write $w=|A|+|B|$ and let $k$ be the number of distinct complete words among the surviving worlds. The three terminal success counts over those worlds are

$$
C_{\rm specimen}=w\mathbf 1\{|A\cup B|=1\},\qquad
C_{\rm assisted}=\mathbf 1\{|A|=1\}+\mathbf 1\{|B|=1\},\qquad
C_{\rm joint}=w\mathbf 1\{k=1\}.
$$

The counts above enter the expected objective. In a sampled visit the Assisted flag instead checks the survivor count in the **actual setting**. For example, a record with one remaining left specimen and two right specimens has assisted count one. Its sampled Assisted reward is one for a left visit and zero for a right visit. A single specimen recognized by both settings need not determine the full word. A single full word need not determine the specimen.

The [public state builder](geometry.py) intersects 32-bit masks indexed by test and reading. One representative per complete word suffices for counting response classes, since every public history either keeps or removes the entire class. A union of the two 16-bit halves counts distinct specimens. The masked control replaces that count by $|A|+|B|-|A||B|/16$ in the features only. The actual reward still uses the real labeled sets.

The [actor](actor.py) maps only the 13 child features to each test logit. It cannot inspect the hidden row or setting. It continues until no test separates the surviving worlds or three tests were bought. This continues after a specimen proof if different complete words remain. The actor uses raw Gumbel perturbations for sampled choices. The [random stream](streams.py) reproduces the system and name indices from the high bits of successive 32-bit lanes of PCG64 and the perturbations from 53-bit fractions. Both settings of a sampled pair share the name but use separate random choices.

## Independent derivative calculation

A public state $s$ is an unordered set of test and reading pairs. Several sequences of purchases can reach it. Let $f_s$ be the sum of the probabilities of all legal action prefixes reaching $s$ conditional on those readings, with $f_{\rm root}=1$. If the current policy assigns probability $p_{sj}$ to test $j$, add $f_s p_{sj}$ to **each** compatible child. Do not divide by two. The count of surviving worlds will account for the probability of each reading.

At a terminal state set $V_s$ to the relevant success count. Otherwise write $Q_{sj}=V_{s,j0}+V_{s,j1}$, the sum over the two next readings, and $V_s=\sum_j p_{sj}Q_{sj}$. For a batch of $B_0$ systems the derivative of the negative mean success with respect to logit $z_{sj}$ is

$$
\frac{\partial L}{\partial z_{sj}}=
-\frac{f_s p_{sj}}{32B_0}(Q_{sj}-V_s).
$$

It vanishes on invalid and inactive choices. The two possible child outputs each receive that derivative. The [NumPy check](derivative.py) sums these contributions across all incoming edges, differentiates the tanh and affine layers explicitly and compares every first gradient component after clipping at absolute tolerance $2\times10^{-12}$. Sampled derivatives use the purchased sequence, its actual log probability and the centered outcome. A [literal enumerator](literal.py) checks the expected gradient from complete trajectories in small cases.

Conditional on the system, shared specimen, current parameters and running baseline, the two sampled action sequences are independent. The conditional mean of a sequence's log-probability derivative is zero because the path probabilities sum to one. Thus subtracting half the other setting's centered payoff leaves the expected gradient unchanged before clipping and the adaptive optimizer update. This identity makes no prediction about training variance or final performance.

## Training exposure and score disagreements

Each method took 9,216 updates across the 24 seeds. The shared schedules contain 294,912 system draws and cover all 16,384 combinations of training system and specimen. Specimen, Assisted, Joint and Masked integrate rewards over all 32 worlds and all legal action sequences. Together they account for 1,179,648 integrated system presentations. These expectations do not represent sampled episodes.

The three sampled methods account for 1,769,472 episodes and 5,296,636 measurements. Regrading the actual histories with each terminal rule gives the following counts. The bold number is the score supplied during training.

| Method | Episodes | Purchases | Specimen | Assisted | Joint |
|---|---:|---:|---:|---:|---:|
| Own | 589,824 | 1,765,312 | **134,871** | 150,212 | 124,472 |
| Informed | 589,824 | 1,766,006 | 122,131 | **147,083** | 117,345 |
| Partner | 589,824 | 1,765,318 | **135,055** | 150,276 | 124,428 |

In 26,625 of these episodes both settings were still possible and exactly one had a unique survivor. In those cases a sampled Assisted reward cannot be computed from the public transcript alone. Across the three methods, 11,493 purchases occurred after the specimen was already determined. No gradient reached the unit norm cap in the archived trajectories.

The score cross-tabulation in the training receipt uses index $4p+2a+j$, with Boolean outcomes in the order Specimen, Assisted, Joint. The four stop counts start at zero purchases. These are training records from changing policies. They do not measure transfer.

## Diagnostic controls

The [control suite](controls.py) checks 388,096 public histories per feature view, 39,610 legal logits after relabeling, 15,120 individual derivatives and 84 central finite differences. The tests include terminal histories at the root, empty branches, a required purchase after a specimen proof and different Assisted rewards on identical public evidence. The [control receipt](controls.json) gives separate counts for the constant table, a synthetic short tree and the first training pair. The trajectory-product counts describe the size of the conditional product distribution. The code factors its sums using independence given the specimen.

Reconstruct and alter the eight-step development pilot with seed 257. Use fresh directories and keep the generated copies separate from the study.

~~~sh
python -B -m experiments.unknown.train work/hidden-pilot --pilot
python -B -m tools.unknownfit.moments work/hidden-pilot
python -B -m tools.unknownfit.tampering work/hidden-pilot work/hidden-altered
~~~

The [pilot optimizer check](moments.py) uses PyTorch for initialization and then implements every layer, gradient and both bias-corrected Adam moments directly in NumPy. It follows all 56 pilot updates. The [largest final weight error](moments.json) was below $1.11\times10^{-13}$ on the reference system. All sampled actions and multipliers matched. This supplementary comparison covers the pilot only.

The [negative tests](tampering.py) update local file digests after each edit. The [rejection records](tampering.json) include the exact failing fields. Examples include grading a right visit with the left survivor count and then recomputing the baseline and multipliers, stopping after a specimen proof when two full words still differ, and using the unmasked controller in place of Masked. Another edit changes a legal purchase sequence from 0, 2, 1 to 0, 1, 2 without changing the cost, final evidence or score. Full replay rejects this change, a reversed final gradient and a single representable step in one weight.
