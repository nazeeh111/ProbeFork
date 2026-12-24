"""Check the full label map and an exact small adaptive-exposure experiment."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, prod

from . import require

S = 47
N = 4
POSITIONS = 2 * N + 2
DEGREE = 4 * POSITIONS + 2


def _residues(majorities):
    return [
        sum(pow(t, nu, S) for t in range(S) if (majorities >> t) & 1) % S
        for nu in range(1, DEGREE + 1)
    ]


def _decode(u):
    positions = tuple(sum(u[j + k] * S**k for k in range(4)) for j in range(0, 4 * POSITIONS, 4))
    collision = len(set(positions)) < POSITIONS
    if collision:
        positions = tuple(range(POSITIONS))
    # Nearest integer for the type split and consecutive ranges for the offset.
    return positions, "L" if u[-2] < (2 * S + 1) // 3 else "H", N * u[-1] // S, collision


def _address_cases() -> dict:
    length = S**3
    samples = [0, 1, 2, (1 << S) - 1]
    samples.extend(
        sum(1 << j for j in range(S) if (j * j + b * j + 3) % S < S // 2) for b in range(8)
    )
    observed = Counter()
    offsets = set()
    boundaries = 0
    for majorities in samples:
        u = _residues(majorities)
        # Compute each column of the power-sum matrix by repeated multiplication.
        check = [0] * DEGREE
        for t in range(S):
            power = 1
            for j in range(DEGREE):
                power = (power * t) % S
                check[j] += ((majorities >> t) & 1) * power
        require([x % S for x in check] == u, "power-sum order")
        positions, kind, offset, collision = _decode(u)
        require(len(set(positions)) == POSITIONS and max(positions) < S**4, "index list")
        offsets.add(offset)
        observed["fallback" if collision else kind] += 1

        # Prescribe constant signs outside the selected positions. Count signs
        # rather than materializing the whole S**4-bit address as a Python list.
        blocks = [j // length for j in positions]
        count = Counter(blocks)
        outside = [(length - count[t]) * (1 if (majorities >> t) & 1 else -1) for t in range(S)]
        require(all(abs(x) > POSITIONS for x in outside), "unexpected keep failure")
        for values in range(1 << POSITIONS):
            margins = outside.copy()
            for k, t in enumerate(blocks):
                margins[t] += 1 if (values >> k) & 1 else -1
            recovered = sum(1 << j for j, x in enumerate(margins) if x > 0)
            require(recovered == majorities, "selected bits changed a kept label")

        # A small enough outside margin can reverse a nonzero block and its labels.
        for t, q in count.items():
            if t and q >= 1:
                # Outside margin q-1 has the correct parity since length is odd.
                require((q - 1) - q < 0 < (q - 1) + q, "margin control")
                if _decode(_residues(majorities ^ (1 << t))) != _decode(u):
                    boundaries += 1
                    break
    require(all(observed[k] > 0 for k in ("L", "H", "fallback")), "missing class")
    require(boundaries > 0, "near-boundary negative control")
    return {
        "prime": S,
        "address_bits": S**4,
        "moment_count": DEGREE,
        "majority_vectors": len(samples),
        "cases": dict(observed),
        "offsets": sorted(offsets),
        "selected_bit_assignments": len(samples) * (1 << POSITIONS),
        "unstable_boundary_examples": boundaries,
    }


def _advice() -> dict:
    """Compare a correct-guess event with independent residues before rounding.

    A small separate model has seven three-bit blocks, advice U_1 mod 7,
    and five adaptively selected readings. The event is missing the block
    two positions ahead of the advised block. All counts below are integers.
    """
    s, budget = 7, 5
    total = 1 << (3 * s)
    completions = 1 << (3 * s - budget)
    correct = actual = ideal_scaled = twice_tv_scaled = 0
    for guess, answers in product(range(s), range(1 << budget)):
        block = guess
        seen, ones = [0] * s, [0] * s
        for j in range(budget):
            bit = (answers >> j) & 1
            seen[block] += 1
            ones[block] += bit
            block = (block + 1 + bit) % s
        weights = []
        for t in range(s):
            remaining = 3 - seen[t]
            require(remaining >= 0, "repeated exposure")
            positive = sum(comb(remaining, k) for k in range(remaining + 1) if ones[t] + k >= 2)
            weights.append(((1 << remaining) - positive, positive))

        # Compare convolution of the conditional factors with direct enumeration.
        law = Counter({0: 1})
        for t, (zero, one) in enumerate(weights):
            law = Counter({a: zero * law[a] + one * law[(a - t) % s] for a in range(s)})
        direct = Counter()
        for signs in product((0, 1), repeat=s):
            value = sum(t * bit for t, bit in enumerate(signs)) % s
            direct[value] += prod(weights[t][bit] for t, bit in enumerate(signs))
        require(law == direct and sum(law.values()) == completions, "conditional product")
        correct += law[guess]
        if seen[(guess + 2) % s] == 0:
            actual += law[guess]
            ideal_scaled += completions
        twice_tv_scaled += sum(abs(s * law[a] - completions) for a in range(s))

    require(correct == total, "correct guesses failed to partition all addresses")
    require(0 < 2 * abs(s * actual - ideal_scaled) <= twice_tv_scaled, "advice TV bound")
    return {
        "block_length": 3,
        "blocks": s,
        "readings": budget,
        "guessed_transcripts": s * (1 << budget),
        "correct_guess_mass": str(Fraction(correct, total)),
        "actual_miss_probability": str(Fraction(actual, total)),
        "independent_miss_probability": str(Fraction(ideal_scaled, s * total)),
        "sum_of_joint_TV_errors": str(Fraction(twice_tv_scaled, 2 * s * total)),
    }


def inspect_labels() -> dict:
    return {"full_map": _address_cases(), "adaptive_exposure": _advice()}
