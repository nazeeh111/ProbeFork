# Checking the one-sixth construction by counting leaves

Run from the repository root with Python 3.11 or newer.

```sh
python -BS -m tools.limitcheck
```

This independent calculation checks the population and the **same prescribed strategy** on both arms of the [finite construction](../limitfamily/README.md). Its inputs are the device and its [recorded counts and replays](../limitfamily/checked.json). It uses only the standard library.

| Prime | Signal words | Distinct pairs of survivor counts | Success on A | Success on B |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 512 | 13 | 52.6515% | 36.8687% |
| 5 | 4,096 | 13 | 56.3314% | 41.7751% |
| 7 | 16,384 | 13 | 55.4348% | 40.5798% |

A pair of counts gives the numbers of names compatible with the same sequence of answers on A and B. Each row of the table covers all $2^{k+1}$ such sequences **symbolically**, including impossible ones. These finite policy scores provide separate lower bounds for the two optima. Their difference does not establish a gap between the optima. The [asymptotic proof](../../paper/deadline-tight.tex) treats arbitrary competing policies.

## How the check works

[reference.py](reference.py) counts changes in a block's majority by conditioning on the number of ones outside the selected bit. It builds the binary signal words by doubling truth tables. For a payload prefix $c$, let $Z_c$ contain all signal addresses with this prefix and $H_j$ contain all unmatched addresses choosing group $j$. The possible marker pairs are exactly

$$
(H_j\times Z_c)\cup(Z_c\times H_j).
$$

Counting this union once removes proposals that represent the same marker. A separate calculation adds the population of every leaf, grouped by its two survivor counts. The weighted sums must recover the total population on each side. The frequencies at count one must recover the respective success counts.

For example, a positive first marker and an all-zero auxiliary word leave one ordinary R candidate and possibly many correction rows. For each prefix $c$, the compatible opposite addresses are $Z_c$ if the observed address $x$ lies outside $Z_c$, and $Z_c\cup H_j$ otherwise. Each opposite address allows two marker settings. A nonzero auxiliary word excludes both settings.

[dense.py](dense.py) builds a small fixture directly from the sites. Its matched edges use three different coordinates. At prefix zero the two distinct addresses 0 and 15 produce overlapping marker proposals. The check enumerates all 24,576 proposals, finds 11,104 distinct names and compares all 4,096 answer sequences on both arms with the symbolic counts and the device.

[The driver](__main__.py) tests every majority pattern at a decisive bit flip, checks every signal key, and replays 15 recorded proposals per prime on both arms. It submits a representative of each survivor-count pair and five invalid history variants per representative. A legal sequence of tests can have zero compatible names. Changing a prescribed test instead makes the history invalid. This check does not count survivors of arbitrary policies.
