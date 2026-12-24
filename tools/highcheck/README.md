# Independent checks of the higher-order opening construction

Two menus differ in one binary test. At order $k$, they have $k+4$ tests and a budget of $k+1$ purchases. In this construction the optimal counts differ and **no first test is optimal in both menus**, even though each fixed batch identifies the same names in both.

## Run

From the repository root, use Python 3.11+ and a C++17 compiler.

```sh
python3 -BS -m tools.highcheck
```

The [driver](__main__.py) uses `c++` by default. Set `CXX` to select another compiler. It builds a temporary executable, tests that a changed first row is rejected, and compares fresh output with [evidence.txt](evidence.txt). Use `python3 -BS -m tools.highcheck --print` to emit fresh counts without comparing. The stages run sequentially on one thread. Allow about 60 MiB of temporary disk space in this directory for the row stream.

## Three different checks

| Order $k$ | Rows | Best fixed count | Adaptive counts in A, B | Evidence |
| ---: | ---: | ---: | ---: | --- |
| 3 | 54 | 2 | 6, 5 | Full enumeration and replay |
| 11 | 30,598 | 2 | 14, 13 | Full enumeration and replay |
| 18 | 3,930,820 | 2 | 188, 187 | Fixed-batch check and attainable scores |

**All projections and adaptive optima, $k=3$ through $11$.** [audit.cpp](audit.cpp) reconstructs both tables from the seed and face rules and compares each pair of words with the [public generator](../highstarts/construction.py). It scans the rows for each subset. The nine cases cover 65,408 subsets and 21,522,267 labeled response cells per arm, including empty ones. Labeled counts agree through order $k$. Cell-size profiles and isolated names agree on every subset. Backward induction maximizes the sum of child values, including the option to stop. The recorded vectors give the value of each prescribed first purchase in test order, with the replacement last. No test maximizes both vectors.

**Budget-sized batches, $k=9,10,11$ and $16$ through $21$.** Three free bits leave eight vertices per response cell. In its own reconstruction the audit reads all 12,001,611 cells per arm meeting the seed slice or a deletion (`direct`). The remaining cells (`dense`) have at least four occupied vertices. If the low three bits are fixed at 111, parity admits half the vertices. Otherwise at least four vertices belong to ordinary doubletons. Thus the dense cells cannot isolate a name. Across all omitted triples, each nonseed success must come from a retained pair with exactly its designated triple free. Padding a shorter batch preserves an isolated row, so this suffices to compute the best fixed score $F$.

**Policy replay, $k=3,9,10,11,18$.** The two explicit policies choose tests using only previous answers. Every purchase is checked for repetition and budget. The audit routes every emitted row and counts singleton terminal transcripts. At $k=18$ it verifies the 91 faces and attains 188 and 187 successes, or 94 and 93.5 times the best fixed count. Optimality at this order and the general asymptotic result follow from the [mathematical proof](../../paper/highstarts.tex). The full dynamic program ends at $k=11$.
