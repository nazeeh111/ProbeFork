# Does one training seed change the conclusion?

[Six-test plan](../../experiments/binding/PROTOCOL.md) · [Seven-test plan](../../experiments/pooling/PROTOCOL.md) · [Exact intervals and counts](evidence.json)

The two studies fixed ten primary comparisons. They estimated percentile intervals from 50,000 and 60,000 paired resamples of optimization seeds. **All ten directional decisions agree with the complete empirical bootstrap distributions.** This removes the Monte Carlo error in estimating those quantiles. It leaves uncertainty about new training runs and new instruments.

A second question is how much a decision depends on any one of the fitted models. Omit each seed in turn from both sides of the comparison, then recompute the complete bootstrap distribution on the remaining seeds. Two results change under some omissions. Both compare Next to an averaging rule. [Mean and Eligible](../poolingreplay/README.md) actually have identical parameters at every seed. They behave differently when some second tests cease to be informative on transfer.

These checks were developed **after** the study outcomes were known. The original reports remain the primary analyses. No fit is dropped from those analyses. The omissions overlap heavily, and their counts are sensitivity measures. They do not estimate replication probabilities.

## Run the checks

From the repository root, run the seven-test check using only Python 3.11 or newer.

~~~sh
python -BS -m tools.seedlaw --study pooling
~~~

For the six-test contrasts, supply a C++17 compiler supporting unsigned 128-bit integer arithmetic, such as Clang or GCC. The commands below run small controls and then both complete studies.

~~~sh
python -BS -m tools.seedlaw --controls
python -BS -m tools.seedlaw
~~~

Set `CXX` to choose a compiler. The compiled helper is placed in `work/seedlaw`. Change that directory with `--scratch`. Select just the six-test study with `--study binding`. Use `--print` to emit the reconstructed JSON. By default the verifier compares all entries of the requested study to the published receipt and leaves that file untouched.

## What changes?

The two-sided individual coverages are 98.75% and approximately 99.17%. The table reports percentage points, rounded only after calculation. A directional comparison passes when its lower endpoint is strictly positive. The last column spans the smallest and largest lower endpoints over all omissions.

| Study | Difference | Full empirical interval | Positive lower endpoint after omission | Range after omission |
|---|---|---:|---:|---:|
| Six | Joint − Shared | [−0.8948, −0.1164] | 0/16 | [−0.9538, −0.5911] |
| Six | Joint − Marginal | [1.7400, 2.4729] | 16/16 | [1.6835, 1.9047] |
| Six | Joint − Total | [2.1835, 2.9468] | 16/16 | [2.1228, 2.4983] |
| Six | Joint − Initial | [2.4051, 6.3837] | 16/16 | [2.1228, 2.8004] |
| Seven | Next − Shared | [−0.9529, 0.1988] | 0/24 | [−1.0164, −0.8778] |
| Seven | Next − Mean | [−0.0364, 1.1518] | 6/24 | [−0.1019, 0.0506] |
| Seven | Next − Eligible | [0.0080, 1.2102] | 8/24 | [−0.0576, 0.1019] |
| Seven | Next − Opposite | [0.6750, 1.8440] | 24/24 | [0.6081, 0.7579] |
| Seven | Max − Shared | [−0.6357, 0.1829] | 0/24 | [−0.6833, −0.5781] |
| Seven | Max − Mean | [0.2352, 1.2169] | 24/24 | [0.1758, 0.3463] |

A nonpositive lower endpoint alone cannot establish a deficit. Joint against Shared is the only full interval entirely below zero. Shared optimizes the common first choice for each pair and allows both policies to continue optimally after that choice. Every learned policy here is scored on all three decisions together.

## How the exact calculation works

The [input checks](study.py) reconstruct differences of direct certification rates from the per-seed tables for [binding](../../results/binding/tables/per_seed.csv) and [pooling](../../results/pooling/tables/per_seed.csv). They verify seed membership, population, native opening rule, aggregation and primary decisions against the frozen study records. Both calculations condition on the evaluation menus. The crossed intervals over newly generated instruments answer a separate question.

Scale the seed differences by a common denominator $D$ to obtain integers $a_1,\ldots,a_n$. Keep every seed index even if two scores coincide. A paired bootstrap sample consists of $n$ draws with replacement from these indices. The score is the sum of the selected integers divided by $nD$. There are exactly $L=n^n$ equally probable ordered draws. The full studies use $n=16$ and $n=24$. The single omissions use $15$ and $23$ respectively.

At probability $p$ take zero-based rank $(L-1)p$ and linearly interpolate its neighboring order statistics. This uses the same percentile convention as in the original simulation, applied to the complete list of ordered draws. The lower probabilities are $1/160$ and $1/240$. Upper probabilities are their complements. Integer counts and fractions suffice throughout.

* **Seven tests.** All 24 per-seed differences in each contrast are integer multiples of $1/13{,}056$. Shift by $a_*=\min_i a_i$ and form the polynomial $(\sum_i x^{a_i-a_*})^n$. The coefficient at degree $k$ counts samples whose sum is $k+n a_*$. [Packed arithmetic](law.py) evaluates the polynomial at a power of 256 strictly larger than $n^n$. Every coefficient fits one digit in that base. Reading digits in increasing order gives the exact distribution without any carries between coefficients.
* **Six tests.** The larger common denominators make a dense polynomial expensive. The [C++ solver](sums.cpp) divides each ordered sample into two halves, enumerates the multiplicities of each seed within each half, and assigns the corresponding multinomial counts. At most $\binom{23}{8}=490{,}314$ multiplicity vectors occur per half. Given a proposed sum, one pass over the sorted half sums counts all combinations at or below it. A binary search locates each required order statistic and checks its two adjacent cumulative counts. Each half has mass at most $2^{32}$. The total can be exactly $2^{64}$, so the solver widens counts before multiplication.

The controls compare both methods against literal ordered draws on tiny populations with ties, zeros, mixed signs and interpolated ranks. They also exercise the case where the mass below zero is exactly $2^{64}$.

The [receipt](evidence.json) records the input hashes and all 218 intervals. Each `full` or `omissions` entry contains the lower and upper endpoints as exact fractions of one unit of probability, then the number of ordered draws with nonpositive mean. Use a reader with arbitrary-precision integers for these counts. The word “exact” concerns the empirical resampling law. Population coverage remains a statistical assumption.
