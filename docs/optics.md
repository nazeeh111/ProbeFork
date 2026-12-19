# Coherent diffraction

**Can changing the phase of an optional measurement change the best first experiment?** In the [16-mask pair](../examples/optics/fork-plus.json), both settings of the reference resolve the same candidates. Each detector has the same distribution in both arms. Even the joint distribution of any two detector readings agrees. With four measurements available, the only optimal first choices are different ordinary detectors.

## Reproduce the two comparisons

Run from the repository root with Python 3.11 or newer. The [standalone replay](../tools/optical_replay.py) imports only the standard library.

```sh
python tools/optical_replay.py examples/optics/fork-plus.json --compare examples/optics/fork-minus.json --budget 4
python tools/optical_replay.py examples/optics/crossing-plus.json --compare examples/optics/crossing-minus.json --budget 4
```

The files specify mask geometry, detectors and bit polarity. The checker reconstructs every response, removes the single changed detector to obtain the common original panel, then searches all useful adaptive branches. Each mask has equal prior probability. A mask counts as solved once all surviving candidates agree on every available probe. This includes certified ambiguity. Row and detector indices start at zero.

| Pair | Queries | Original optimum | Positive phase | Negative phase | Optimal first detector by phase |
| --- | ---: | ---: | ---: | ---: | --- |
| [Fork +](../examples/optics/fork-plus.json) · [Fork −](../examples/optics/fork-minus.json) | 4 | 16/16 | 16/16 | 16/16 | 1 versus 6 |
| [Crossing +](../examples/optics/crossing-plus.json) · [Crossing −](../examples/optics/crossing-minus.json) | 4 | 14/17 | 11/17 | 15/17 | 8 versus either 1 or 10 |

Both comparisons add a detector at frequency $(0,1)/4$ with a threshold of 8.5. Only its reference changes between arms, from $+2i$ to $-2i$. The checker confirms the one- and two-detector laws both under a uniform prior over masks and when each distinct full response signature gets one vote.

For **Fork**, each arm adds detector 12 and splits the same two pairs of masks, leaving 15 response classes among 16 candidates. The new reading is positive for five masks in each arm. The triple of detectors $(0,2,12)$ returns three zeros for seven masks in one arm and eight in the other.

Forcing detector 1 first gives 16 successes with positive phase and 14 with negative phase, even with optimal continuation. Detector 6 reverses those counts. No column of the two root-value vectors has a sum above 30. A policy choosing its first action using only the common one- and two-detector distributions and the common resolution partition therefore averages at most 15/16 across the equiprobable arms. This bound allows the policy to learn the arm immediately after that first action. It does not apply to policies that inspect the full response matrix or optical phase.

For **Crossing**, each arm adds detector 10 and splits four pairs, raising the number of response classes from 13 to 17. Adding the positive phase loses three certified masks. Adding the negative phase gains one. The stricter resolution requirement can cost more than the extra detector helps. If the target remained the original 13 classes, the additional measurement could always be ignored.

The first four masks explain why the match works. Detectors 0 and 1 cover all four binary combinations. On these masks every other ordinary detector is constant or copies one of those two bits, possibly complemented. Detector 10 reads their parity in one arm and its complement in the other.

| Mask | Detector 0 | Detector 1 | Detector 10 with positive phase | Detector 10 with negative phase |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 1 |
| 1 | 1 | 0 | 1 | 0 |
| 2 | 0 | 1 | 1 | 0 |
| 3 | 1 | 1 | 0 | 1 |

Within each of the four original pairs of masks numbered 4 through 11, switching phase swaps the final reading. The remaining five masks give the same responses under either phase. Thus all pairwise counts agree, yet detectors 0, 1 and 10 yield three zeros on four masks in the positive arm and three in the negative arm.

These two fixtures were selected by search for their contrasting tree optima. They show existence. Use separately drawn panels to estimate prevalence or evaluate learned policies.

## Read a certificate by eye

Two masks from Fork are shown below. A `#` is an open site and a dot is opaque. The center of each square is the origin. The second mask is the first rotated by 180 degrees.

```text
mask 2    mask 8
.####     .....
.#.#.     .....
#.#..     ..#.#
.....     .#.#.
.....     ####.
```

Detector 9 returning zero leaves exactly these two masks. All twelve original detectors agree on them. With a positive imaginary reference, detector 12 sees normalized powers 4 and 20 respectively. Comparing these values with 8.5 distinguishes the masks. The negative phase swaps the results.

Now consider detector 8 returning one. Only masks 10 and 15 survive. Both yield the complete bit string `0100101111100` in either arm. Reporting those two candidates is justified after that single observation. Choosing a particular one would require evidence outside the panel. Inspect all signatures with the following command.

```sh
python tools/optical_replay.py examples/optics/fork-plus.json
```

## Physical model and independent calculation

A mounted mask contains equal point apertures on an integer grid. Their real field weights $w$ are +1 for an open site and −1 for an aperture with a $\pi$ phase shift. Missing coordinates are opaque. For a coherent plane wave, model a normalized far-field sample at spatial frequency $(u,v)/4$ cycles per site pitch by

$$
F=\sum_{(x,y,w)}w(-i)^{ux+vy},\qquad
I=|F+a+ib|^2,\qquad
y_{\mathrm{read}}=\mathbf 1\{I>t+1/2\}\oplus p.
$$

Here `sites` holds the triples $(x,y,w)$, `ref` is $[a,b]$, `cut` is the nonnegative integer $t$, and `invert` supplies the public bit polarity $p$. One measurement returns one threshold bit for one detector. Directions are sampled modulo four. The nine representative nonzero pixels include one from each pair of conjugates. Sampling on this coarse grid can introduce additional aliases, including positions four pitches apart. The origin gives a common intensity within a generated bank because the signed area is shared.

The [simulator](../probefork/domains/optics.py) sums quadratures using integers. The replay treats the reference as one additional ray. For ray phases $p_j$ in units of $-\pi/2$ and signed amplitudes $w_j$, it computes the ordered-pair sum

$$
I=\sum_{j,k}w_j w_k\cos\bigl((p_j-p_k)\pi/2\bigr).
$$

The cosine takes only the values $0,1,-1$. The two computations need no numerical tolerances. The [tests](../tests/test_optics.py) also compare selected powers with a floating-point complex exponential calculation.

## Generated mechanisms

| Bank mode | Mask family | Source of ambiguity |
| --- | --- | --- |
| `train` | Six, seven or eight open sites on a 5 × 5 grid | A mounted mask and its inverse have conjugate fields. |
| `mechanism` | Same dimensions, one or two sites shifted by $\pi$ | Sign changes affect interference. Inversion of the signed array still conjugates its field. |
| `structure` | Twelve sites on a 9 × 9 grid, from sums or differences of a three-point and a four-point set | Distinct shapes can have equal autocorrelations and equal Fourier intensities at every frequency. |

Each bank has a fixed site count and number of phase plates. For the larger masks, keep $A+B$ and $A-B$ only when each sum has a unique representation and the two shapes differ even after translation or central inversion and translation. Their Fourier fields are $F_A F_B$ and $F_A\overline{F_B}$. Consequently their intensities agree without a reference. This construction follows [work on homometric direct sums](https://arxiv.org/abs/1412.7676).

The bank retains pairs separated by some imaginary reference, adds distractors with distinct ordinary intensity signatures and shuffles the candidates. Subsetting the bank can introduce extra ties. Equality for the listed detectors is sufficient for a panel certificate. It does not imply equality for unsampled angles, arbitrary thresholds or a new reference.

## Scope of the analogy

[Phase-shifting interferometry](https://doi.org/10.1364/OL.22.001268) motivates the coherent reference. [Holographic phase retrieval](https://doi.org/10.1088/1361-6420/ab23d1) studies richer reference designs and noisy image reconstruction. Here the angular response is idealized, the reference phase and scale are calibrated, and the only uncertainty is which listed mask is installed. This experiment tests finite, noiseless design decisions. It supplies no hardware observations or guarantees for recovering unrestricted images.
