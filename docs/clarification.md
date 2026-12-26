# How many bits does the laboratory still need to send?

[Try it in a browser](../demo/clarify.html) · [Local decoding](../probefork/batches.py) · [Shortest codes](../probefork/coding.py) · [Proofs](../tools/batchcheck/README.md) · [All measurements](../tools/codecheck/results/)

A laboratory has tested a population in simulation. You can afford three measurements on one unknown specimen. The lab gives you the counts for each pair of tests and the number of names each triple could identify. That may sound like enough information to choose the best experiment. Try to do it on the following sixteen masks.

## A four-bit example

From the repository root, using Python 3.11 or newer and no dependencies, run

~~~sh
python -BS -m probefork clarify --compact --device grating --panel 1 > panel.json
python -BS -m probefork bits panel.json --task joint --supports
python -BS -m probefork play panel.json --policy coded --row 10
~~~

The report is compatible with **eight** sets of complete response words. Depending on which instrument generated the report, the best adaptive policy can resolve two, three or four of the sixteen names. Four yes-or-no questions, each about one triple of tests, identify the correct optimal count in every case. No three suffice. These same four bits tell you enough to operate an optimal controller. For case 10 the answers from detectors 0, 2 and 1 are 0, 1 and 1. The verifier accepts its identification.

Why four bits for three possible values? The person answering one question can see the full count table on **only one triple**, along with the public statistics. All questions are chosen in advance. An expert with access to the whole database could simply send the answer in two bits.

In the [interactive version](../demo/clarify.html) select **One detector changes**. This additional promise restricts consideration to three physical settings. In that smaller family two bits suffice even under the local restriction.

## Use the solver

~~~python
from probefork import BatchMargins, Clarification, clarification_tables

instrument = clarification_tables(compact=True)[1]
report, separate = BatchMargins.collect(instrument, 3, resolution=0)
search = Clarification(report)
code = search.solve("joint")
message = code.send(instrument)
answer = code.read(message)

print(len(search.family.supports), len(search.representatives))
print(len(separate), len(message))
print(answer.value.solved, -answer.value.neg_cost, answer.choose())
~~~

This prints eight possible supports, seven distinct vectors of triple tables, nine bits for a separate decoding of each triple, and four bits for a shortest code. The returned controller solves three cases at a total cost of 43 purchases over all sixteen. Its first action is detector 0. To continue it, pass a tuple of `(test, reading)` pairs to `answer.choose`. It returns `None` at a stop.

The encoder `send` assumes its table has the public report. The controller receives only the report, message and answers it buys. The terminal reader has the true instrument table and handles names. Communication is charged separately from measurements. Public statistics, computation and delivering a verified terminal report are outside the bit count. For an interpreter who shares the controller's uncertainty, use [hidden settings](unknown.md).

| `solve` task | What the code must recover |
| --- | --- |
| `count` | Largest number of names that can be identified |
| `value` | That count and the minimum total expenditure at that count |
| `openings` | Count and cost for every forced first action |
| `policy` | An executable optimal tree with least cost |
| `joint` | All these outputs together |

For `policy`, a family can have a common optimum for every pair of instruments and no common optimum on the whole family. This is why [the search](../tools/codecheck/README.md) checks an entire group before accepting one message. The algorithm enumerates *all* supports consistent with the report, up to specimen names. Local count bounds alone can admit combinations that cannot coexist. Assembly and search can be exponential. `EnumerationLimit` means the limit was reached. It provides no impossibility certificate.

## Bits for one batch

Suppose there are $m$ tests, $h\ge3$ purchases, distinct complete binary responses and a uniform prior. Give the labeled answer counts on every set of $h-1$ tests. For each $h$-batch give the number of names it identifies grouped by the readings on every subset of $r$ of those tests. At $r=0$ this is a total. At $r=h-1$ the yields of all possible last actions can be read directly.

The sharp worst-case maximum number of additional bits **per batch** for the joint task is

| Width | $r<\lfloor h/2\rfloor$ | $\lfloor h/2\rfloor\le r\le h-2$ | $r=h-1$ |
| --- | ---: | ---: | ---: |
| $m=h$ | 0 | 0 | 0 |
| $m=h+1$ | 1 | 1 | 0 |
| $m\ge h+2$ | 2 | 1 | 0 |

With one spare test, even the full vector of first-action prices is known, yet executing an optimum can still need information. With two spares the worst case already holds for the scalar count alone. See the [arbitrary subset criterion](../tools/batchcheck/THRESHOLD.md), [Lean checks](../tools/batchproof/README.md) and [width examples](../tools/batchcheck/WIDTH.md).

A sharper question fixes all other $h$-batch count tables as well. One uncertain table can then give up to three distinct optimal counts with two spare tests, and four if $h\ge4$ and at least three extra tests are available. With only the total number of isolated names known on the uncertain batch, the supremum of the difference in optimal probability over all budgets is **one fifth**. Requiring four possible count tables lowers the sharp bound to **one eighth**. These claims have different assumptions from the [named-diagnosis comparisons](diagnosis.md). See [number of values](../tools/batchcheck/NARROW.md) and [ranges](../tools/batchcheck/RANGE.md).

## Total communication

The per-batch limit does not bound the sum independently of instrument size. For fixed $h$ and $r=0$ or 1, even the optimal count can require a total of order $m^h$ bits. [The proof](../tools/productcheck/RECTANGLE.md) works with a promise of just two possible values. With named diagnoses also fixed, a different [lower bound](../tools/productcheck/PARITY.md) gives order at least $m^{h-r}$ for $r\le h-2$. These statements concern exact simultaneous messages. They do not apply to adaptive questioning or require large differences in success probability.

Some populations are much easier. On the six-test census with three purchases and $r=1$, all reports determine the optimal count and minimum cost. For an executable optimal policy the shortest code still needs one bit on 1/33 of the weighted arms. Treating each triple separately averages 14/99 bits, compared with 1/33 for all tasks together. An [independent reconstruction](../tools/codereplay/README.md) checks 22,101 records across five, six and seven tests and the two worked examples. The original census weights describe the generated populations.
