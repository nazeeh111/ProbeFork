# Recover a binary response distribution of odd size

Knowing the mean surviving set size for every indexed fixed batch reveals the entire response histogram when the uniform library has an odd number of names. Without a polarity convention the histogram is determined up to reversing individual bits. Giving the number of ones on each test fixes those reversals. The physical names attached to the words remain unknown.

The assumptions matter. The two 38-mask instruments in the [interactive figure](../../demo/starts.html) have identical means for every batch and identical labeled one-test frequencies, yet their optimal adaptive counts differ. The [paper](../../paper/density.tex) gives a parity-sensitive result for larger libraries at the first unmatched budget.

## Reproduce

~~~sh
python -BS -m tools.oddprofile
python -BS -m tools.oddprofile.expansion
~~~

The first command compares [the reconstruction](__init__.py) with direct partitions on 32,768 odd supports in the four-bit cube and 15,792 odd multisets on three bits, plus the even-size counterexample. See [the receipt](checked.json). The second checks a reduced example for the exact-size proof. It has a matched edge, addresses with a special group and neutral addresses. One parity lift and added doubletons give exactly 768 rows. It checks all 1,728 potentially discrepant profiles. The negative control removes one unchanged singleton. The one- through eight-test labeled distributions still agree and every fixed batch still isolates the same names, but 144 profiles now differ.

~~~python
from tools.oddprofile import moments, recover

histogram = (2, 1, 0, 2)  # Response words 0 to 3, five equally weighted names
summary = moments(histogram)
assert summary == (25, 13, 13, 9)
assert recover(summary, ones=(3, 2)) == histogram
assert recover(summary) == (1, 2, 2, 0)  # Make each minority outcome one
~~~

A mask $J$ indexes an entry of the summary by its chosen tests. Each entry is the population times the mean number of compatible names. Orthogonality and subset inversion give the squared binary Fourier coefficients. Modulo four the signed coefficient at $S$ is the total size less twice the sum of one-counts over $S$. The two signs are distinguishable for odd size. The inversion works in $O(m2^m)$ integer operations and $O(2^m)$ space for $m$ tests. It requires the full vector of summaries, which has exponential length.
