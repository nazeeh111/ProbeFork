# When does a balanced split cost a diagnosis?

**Requiring balance only on the third purchase rules out every optimal tree** in this six-test population. Even when the first two purchases and every tied decision are optimized for certification, the final restriction costs one or two diagnoses in each arm. Requiring balance throughout leaves zero successes.

The [population](../../results/namedsix/population.tsv) contains all ordered support pairs satisfying the [six-test named matches and disjoint-opening condition](../namedpopulation/README.md). For each arm separately, a required purchase must maximize the smaller child size at every live history. This maximizes binary reading entropy under the uniform prior. Other purchases are unrestricted. Ties can be broken differently in every branch to maximize the number certified.

| Purchases requiring balance | Arms attaining optimum | Arms certifying none | Mean success | Loss in percentage points |
|---|---:|---:|---:|---:|
| None | 300 | 0 | 10.8542% | 0 |
| First | 84 | 2 | 8.3326% | 2.5216 |
| Second | 129 | 0 | 8.9959% | 1.8583 |
| Third | 0 | 0 | 6.0438% | 4.8103 |
| First and second | 40 | 2 | 6.1059% | 4.7483 |
| First and third | 0 | 184 | 1.8940% | 8.9602 |
| Second and third | 0 | 244 | 0.9256% | 9.9286 |
| All three | 0 | 300 | 0% | 10.8542 |

The arm counts use both arms of each of 150 orbit representatives. Rates average the certified fraction over 1,520,640 ordered support pairs with equal weight on the two arms. Test permutations, bit complements and arm exchange preserve the two-arm totals. The [receipt](balance.json) gives exact fractions and weighted loss histograms. With only the third purchase constrained, 1,858,560 of the 3,041,280 arm occurrences lose one diagnosis and 1,182,720 lose two.

The two zeroes in the first-only row come from the 29th data row of the TSV. Test 3 is the unique 14–14 split in both arms. Even optimal continuation then certifies no one. The best openings are tests 0 and 2 respectively, each certifying three.

## Reproduce

Run `python -BS -m tools.twoleft.balance` from the repository root with Python 3.11+. The [checker](balance.py) works directly on the complete words. At each informative split it adds the two independently optimal child counts. It maximizes this sum over the permitted tests at that depth. A singleton contributes one, and any other cell at the deadline contributes zero. The checker verifies all unrestricted opening scores against the TSV and checks that additional restrictions never improve a score. Use `--print` to see the recomputed JSON.
