# Exact row minima at order four

With $k=4$, seven tests and budget five, **$n_4=b_4=26$** under the [matching, refinement and uniform-prior conditions](README.md). The proof combines an explicit witness, an analytic reduction to a single boundary size and a computer-assisted exclusion. Integer bits are numbered from zero throughout this note.

## A witness with 26 rows

Use five regular bits $x_0,\ldots,x_4$. The 16 changing rows in arm $\theta$ have all regular words of parity $\theta$, with bits 5 and 6 both equal to $x_2$. Add these ten common seven-bit words, in decimal.

```text
32 64 33 65 34 66 76 44 112 20
```

The changed test is $x_0$. Sorting by the other six bits and breaking ties with $x_0$ aligns the old responses. Words 32 and 33 are an old pair separated by the new test. All labeled laws through order four and every indexed profile agree. The [witness checker](fourth.py) compares a direct recursion with ProbeFork's Oracle. Its [output](fourth.txt) lists the witness above as layout `2 2`, with an additional example at layout `-1 2`.

| Arm $\theta$ | Optimal certified counts with tests 0–6 forced first | Best adaptive | Best fixed |
| ---: | --- | ---: | ---: |
| 0 | 23, 23, 19, 23, 22, 22, 22 | 23 | 22 |
| 1 | 22, 22, 19, 22, 22, 22, 22 | 22 | 22 |

Thus adaptivity improves the count in arm zero only and the probability gap is $1/26$.

## Why the remaining boundary has 24 rows

The [basic lower bound](scaling.md) requires at least 24 rows and even size. At 24 rows the trade has its minimum volume 16. A larger trade would already require at least 24 changing rows and four common rows. Hence there are five regular groups, two spare tests and $C=8$ common rows.

If a value gap exists, the simulation in the basic proof must encounter one of its two exceptional cases on an optimal tree in the better arm. A triple at a leaf with one deferred purchase would require at least $q+4=9$ common rows. This leaves a regular path with no deferrals whose last test separates multiplicities one and two. In this frame a second site of multiplicity two is required on the opposite parity. Every one of the four earlier purchases sent at least one common row off the path. The second double went together, costing at least one additional row. Together with the final three, this accounts for all eight rows.

## Enumerating the boundary

Order the five representatives by that path. Complement them and their copies to put the final double at zero, swapping the arm names if necessary. The final singleton is then at bit four. For each $j=0,1,2,3$ there is one other occupied site first differing at position $j$, with the higher bits arbitrary. This gives $2^{4+3+2+1}=1024$ shapes before filtering. Mark one of these four sites as the second double. Its parity must be odd, and the six occupied sites must divide evenly by parity. There are 768 such marked shapes.

Each spare test may be constant or copy one of the five representatives after complementing labels, giving 21 unordered layouts with repetition. At a site one spare pattern is consistent and the other three are available for common rows. Either multiplicity one or two thus allows three assignments. In all there are $768\cdot 3^6\cdot21=11{,}757{,}312$ assignments. A changed coordinate must belong to a single-member group, since a remaining copy would determine it on the changing rows. It must also split a pair of common rows.

[The main enumeration](twentyfour.cpp) checks multiplicity histograms on projections where the residual supports differ. It computes the forced optima for both arms, using precomputed values on smaller cubes. [An independent enumeration](audit/recount.cpp) chooses the sites by parity, assigns the actual high bits and compares full projected histograms. It optimizes over sets of live row identities. With $s$ distinct surviving words, at most $s-1$ informative splits on any path suffice.

| Filter | Assignments remaining |
| --- | ---: |
| Marked shape, layout and spare patterns | 11,757,312 |
| Strict old refinement available | 10,453,554 |
| All indexed profiles match | 475,643 |
| Unequal optimal values | 0 |

The [main totals](twentyfour.txt) and [independent totals](audit/recount.txt) agree on every shared column at each layout. The latter also reports the intermediate refinement count. In the main output `-1` denotes a constant and `0` through `4` denote regular indices. The recount uses zero for a constant and a one-bit mask for a regular index. Both implementations found identical forced vectors across arms on every matched assignment. Repetitions of isomorphic supports do not affect the exclusion.

The enumeration exhausts the **reduced 24-row boundary**. The search at 26 rows stopped after finding witnesses. The upper bound uses only the explicit example above.

For a Python-only witness check, run `python3 -I -S -B tools/extrema/extension/fourth.py`. To check the witness and both boundary enumerations, run the following from the repository root.

```sh
python3 -I -S -B tools/extrema/extension/reproduce.py fourth
```
