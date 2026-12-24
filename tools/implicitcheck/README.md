# Independent checks of compressed diagnosis

The [compressed instrument](../../probefork/implicit.py) names a mechanism by its complete response word on the left. Its rank is the position in increasing order of ordinary site, with the left reading breaking ties. The right instrument and the base instrument use exactly these names and ranks. The verifier compares that contract with the [separate row constructor](../highstarts/construction.py) and the [higher-order proof](../../paper/highstarts.tex).

## Run

From the checkout, use Python 3.11 or later. The core checks use the standard library. Start with one bounded section, or run every core section.

~~~sh
python -BS -m tools.implicitcheck --only dense-3
python -BS -m tools.implicitcheck --only large-18 --only large-40
python -BS -m tools.implicitcheck
python -BS -m unittest tools.implicitcheck.test_review
~~~

Use `--only gym` in an environment with Gymnasium and NumPy. The Gym check is separate so the rest of the verification remains dependency-free.

~~~sh
python -m tools.implicitcheck --only gym
~~~

The default compares the selected results with [verified.json](verified.json). Use `--print` to emit fresh observations instead. The CLI section writes a new optical specimen under the ignored `work/implicit-review` directory, reopens it, and checks that another export refuses to replace the file.

At order 18 both common trees were traversed to completion. The left-opening tree certified 188 rows on the left and 186 on the right. The right-opening tree certified 187 on each instrument. Each traversal accounts for all 3,930,820 names per arm. At order 40 the receipt records 74 selected names per arm. These include all 54 seed rows. The separate counter reproduces the population of 16,492,674,384,234 names. The optimal counts at this order rely on the proof.

| Order | Names per arm | Wins using the left-opening tree (A, B) | Wins using the right-opening tree (A, B) |
|---|---:|---:|---:|
| 3 | 54 | 6, 4 | 5, 5 |
| 4 | 166 | 8, 6 | 7, 7 |
| 5 | 386 | 10, 8 | 9, 9 |
| 6 | 866 | 10, 8 | 9, 9 |
| 9 | 7,586 | 10, 8 | 9, 9 |
| 17 | 1,965,930 | 18, 16 | 17, 17 |
| 18 | 3,930,820 | 188, 186 | 187, 187 |

## Coverage

* [Small orders](small.py) use every assignment of absent, zero or one to every test at orders 3 through 6. The checker includes impossible histories. For every feasible history it compares every next-answer count and every surviving rank with the explicit rows. It checks witnesses, justified ambiguity on the base instrument, the expanded control column, the best fixed subset, and each prescribed opening with optimal continuation. An independent Bellman calculation on explicit row sets also checks every reached decision of the published policy.
* [Large orders](large.py) count separately for each of 64 low words. A binary digit recurrence counts assignments of the higher bits below a given rank boundary, split by parity. The proof constructor supplies the deleted sites. This allows an independent inversion of conditional ranks by counting earlier sites. At orders 9, 17 and 18 the checker traverses every reachable branch of each supplied common strategy and counts both instruments' successes. At order 40 it examines selected ranks, exceptional sites, every seed row and the edge and middle marker labels on both sides. It does not expand the entire order-40 population.
* [Negative cases](negative.py) cover malformed, repeated and impossible readings, invalid names and ranks, forged witnesses and budgets, off-policy transcripts, duplicate submissions and actions after submission. An unresolved report must exhibit a test separating its two witnesses. A positive report must enumerate the whole surviving class.
* [Optics](optics.py) uses every candidate at orders 3 through 6 and selected specimens at orders 18 and 40. It checks that the three instruments share one binary aperture per candidate. At each detector it reduces each opening's phase using the identity $z^{p/2}=-1$ for a primitive $p$th root. After checking cancellation outside the two quadratures, it adds the detector reference and applies the threshold with integers. These bits must agree with both the constructor and the public compiler. Selected complete episodes are also executed with wave summation.
* [The command line](cli.py) is exercised as a subprocess with both symbolic and optical readings, invalid arguments, an on-disk export and a seeded large-order replay by name. The public CLI's `replay_name` and the exported geometry are referee evidence. Neither belongs in a hidden-mechanism observation.
* [The Gym view](gym.py) is compared against explicit rows across fixed and random arms, relabelings, polarity flips, varying budgets and grating reads. The check follows the declared seed sequence and reconstructs all readings, forecasts and rewards without accessing private episode state. A separate order-65 check uses counts beyond signed 64-bit range.

## What a count-only agent can see

The observation omits the arm label. That does not imply that the conditional counts stay indistinguishable throughout an episode. Each next-test forecast after $t$ readings concerns a projection on $t+1$ tests. At a common history the matching theorem guarantees equal forecasts through $t=k-1$. For order 3, seed 0 and an unshuffled presentation, reading tests 3, 4 and 5 gives answers 0, 1 and 0 and leaves three candidates on either instrument. The forecast for test 6 is then $(1,2)$ on the left and $(2,1)$ on the right. These are intended public predictions.

For a blind evaluation the referee must keep the reset seed, environment internals and exported specimen private. The seed reproduces the hidden draws. The observation contract describes the arrays and metadata returned through the interface. Code that can inspect the Python referee object can access its private fields.

## Interpretation

The two common strategies are scored against *both* instruments. The right-opening strategy reaches $V_A-1$ and $V_B$, and the left-opening strategy reaches $V_A$ and $V_B-1$. On the small instances, the sum equals the maximum over openings of the two independently optimized forced values. No policy using a common opening can do better in sum, even if later decisions can exploit the differing forecasts. An equal mixture incurs worst-arm regret $1/(2N)$.

The finite checks support the implementation. The universal result still relies on the proof. The optical replay tests the specified discrete forward model under exact arithmetic and makes no laboratory measurement.
