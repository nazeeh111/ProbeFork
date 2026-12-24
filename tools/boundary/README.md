# Independent threshold checks

Run the checks from a source checkout, with assertions enabled. Python uses only the standard library. The C++ search uses GCC or Clang's integer bit-count and trailing-zero intrinsics.

~~~sh
mkdir -p work/boundary
c++ -std=c++17 -O2 tools/boundary/flags.cpp -o work/boundary/flags
work/boundary/flags > work/boundary/flags.txt
cmp tools/boundary/flags.txt work/boundary/flags.txt
python -B -m tools.boundary.tolerance
python -B -m tools.boundary.width
~~~

The sibling text files contain the reference output. The finite search uses no project dependencies. The two Python checks reconstruct the pairs independently and compare them with the released generators, the manuscript's seed words and the numerical evidence.

## Exact clean coverage at budgets four and five

For a budget q, the problem uses q+1 binary tests, distinct complete words, uniform prior, equal labeled counts through order q−1, equal profiles on every subset and strict refinement by one changed test. The proof of the two normal forms is separate from this search.

In `flags.cpp` the first method enumerates both normal forms for q=3,4. For each strict matched pair it optimizes over every adaptive tree by evaluating the children before the parent. The leaves include all q-test records and all ways to choose an omitted test. A unique explanation receives one clean success if its projected word agrees. It always receives exactly one single-error success, either at the observed discrepancy or at the unused coordinate. Three separate recurrences maximize the clean total, the error total and their sum. Equality of the first two optima with half the third proves simultaneous attainment and tests the attenuation formula for every mixture.

The second method represents even and odd q-bit words by their first q−1 bits. Opposite-parity neighbors become closed distance-one neighborhoods of the shorter cube. E and O have equal size and must intersect as prefix sets for an old tie. The two clean counts are R−|E∪N[O]| and R−|O∪N[E]|, where R=2^(q−1). Simultaneous translations and permutations preserve these counts. Enumerate one E per orbit and every intersecting O of the same size. An independent count verifies the represented total by summing C(R,t)·(C(R,t)−C(R−t,t)) over nonzero t. At q=5 only this reduced search is exhaustive. The two-flag case has equal arm values by the proof. The final examples in the program also pass through the full adaptive recurrence.

| q | E mask | O mask | Clean A | Clean B | Rows | Gap |
|---|---|---|---|---|---|---|
| 4 | 129 | 9 | 2 | 0 | 12 | 1/6 |
| 5 | 6160 | 22 | 5 | 1 | 22 | 2/11 |
| 5 | 1680 | 23 | 4 | 0 | 24 | 1/6 |

A mask contains prefix x exactly when bit x is set. Append the parity bit that makes each E word even and each O word odd. The changed test is this parity bit. Use these words with flag one in both arms. Flag zero carries all even words in A and all odd words in B. For instance, the q=4 row has E prefixes 0 and 7, and O prefixes 0 and 3. Taking prefix bits least significant first gives E={0000,1111}, O={0001,1101}. The search finds an equivalent optimum at masks 36 and 6. The last table entry maximizes the gap with B constrained to zero.

## Generator and convex-cost checks

`tolerance.py` constructs the simple majority-block examples directly. Explicit no-error and single-error worlds are first grouped by the full reported word. To omit a test, union the compatible row sets for both values of its unobserved bit. This catches an erroneous reading that still singles out a row, and prevents duplicate worlds for the same row from blocking certification. The smaller instances also get a forced-first adaptive check. Larger formula-only budgets and majority classes are labeled separately in the output.

`width.py` independently transcribes the paper's columns and builds tagged, complemented and lifted supports. The recurrences optimize each hinge max(s−h,0) separately for every h below the leaf capacity. Fixed and adaptive minima, forced-first boundary hinges, every profile and the displayed optimal witness trees are checked. A convex integer cost vanishing at zero is linear plus a nonnegative combination of these hinges on the finite interval. The displayed trees achieve all hinge bounds simultaneously. This distinguishes an exact convex optimum from lower bounds obtained by optimizing separate terms with incompatible policies.
