# The last two measurements

On uniform, distinct complete response words a decision rule using only three coordinates of the [34-input encoder](../../probefork/selector.py) can maximize the certified count with two purchases left. Any fixed choice of two coordinates can fail, even allowing the decision rule to compare all tests jointly.

~~~python
from probefork import Oracle, Rollout, TwoStep, named_pair

t = named_pair(17, n=30).left.compile()
tail = TwoStep(t)
j = tail.choose(t.full, 2)
assert Oracle(t).q(2)[j].solved == Oracle(t).value(2).solved

# Simulate both outcomes at the root using this continuation.
planner = Rollout(t, tail.choose)
assert max(planner.estimates(t.full, 3).values()) == Oracle(t).value(3).solved
~~~

With two purchases left, try a split and call the smaller child's size $s$. Input 4 is $s/(s+2)$. Inputs 28 and 29 give the proportions of the two children that can be isolated individually by one more test. A singleton is already identified. Two distinct rows can both be identified. On a larger child a binary split can isolate at most one. Its attainable count is one exactly when the corresponding proportion is positive.

For at least five survivors the larger child has at least three rows. For four survivors a split into two pairs always beats isolating one, and at two or three every informative split works. Those cases explain why the [score](../../probefork/short.py) orders actions correctly even when its numerical value differs from a count. With one measurement left, input 4 becomes $s/(s+1)$ and the same rule simply prefers a singleton.

This is a policy using the supplied features with fixed unit costs. Extracting those features already examines the public model. The result does not optimize secondary purchase cost or cover repeated response words. The [proof](../../paper/twoleft.tex) states the exact decision restriction.

## Reproduce

~~~sh
python -IBS tools/twoleft/__main__.py --standalone
python -BS -m tools.twoleft
~~~

The first command uses only the standard library. It reconstructs the rational features, tests three column swaps and checks the reachable sets under entropy. The second also compares the public encoder and optimizer. The [evidence](checked.json) records all three examples. In each, the only previous observation is test 7 returning zero. The supplied masks and previous test indices are the same under each swap. Every swap changes the unique required test. The sets of affected coordinates are nonempty and pairwise disjoint, so every possible choice of two coordinates misses at least one swap.

The same checker explores **every** maximum-entropy split at each reachable history of the [six-test population](../../docs/named-transfer.md). For binary outcomes under uniform weights, this is exactly the set of maximally balanced splits. Across the 300 arms the smallest reachable live sets have 26, 13, 6 and 2 members before the first measurement and after one, two and three measurements. No greedy tie rule can certify anything in three steps. Histograms count a live set once at a given depth within an arm, even if several histories reach it.

## Three sharper checks

- [Which triples suffice?](classification.md) With the live and original row counts and menu width, ten of 5,984 coordinate triples always suffice for distinct complete words. Seven explicit exchanges rule out the other 5,974.
- [Where does entropy lose?](balance.md) Maximal balance required only at the last test rules out optimal certification on all 300 representative arms, even with the best preceding decisions.
- [What if full words repeat?](duplicates.md) A 16-row pair with the same twelve classes agrees on every one of its 272 input entries, yet needs different openings at two purchases.

~~~sh
python -BS -m tools.twoleft.classify
python -BS -m tools.twoleft.balance
python -BS -m tools.twoleft.duplicates
~~~
