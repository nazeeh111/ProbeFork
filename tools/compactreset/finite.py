"""Check finite path counts and a counterexample to reusing the original zero fill."""

from fractions import Fraction
from math import comb

from .linear import require


def profiles(depth):
    """Count shapes by last level size and total vertices, starting at a real split."""
    n = depth+1
    height = depth.bit_length()
    colors = (1 << 40)*n*n
    near = far = 0
    # State values are shape count, number of level sequences and maximum
    # number of shapes sharing one such sequence.
    states = {(2, 3): (1, 1, 1)}
    for length in range(2, depth):
        next_states = {}
        for (m, total), (count, paths, peak) in states.items():
            for following in range(m, min(n, 2*m)+1):
                unary = 2*m-following
                factor = comb(m, unary) << unary
                key = (following, total+following)
                a, b, c = next_states.get(key, (0, 0, 0))
                next_states[key] = (a+factor*count, b+paths, max(c, factor*peak))
        states = next_states
        t = length-height
        if t <= 0:
            continue
        if 2*t <= height:
            pairs = sum(comb(1 << (i-height), 2) << height
                        for i in range(height+1, length+1))
            require(pairs < 1 << (height+2*t+1), "suffix classes")
            require(Fraction(pairs, colors)**(t+1) <= Fraction(1, n*n << (33*t+37)),
                    "nearby collision bound")
            require(1 << (length+1) < 8*n*n, "nearby variables")
        totals = [0]*(n+1)
        for (r, total), (count, paths, peak) in states.items():
            slack = total-length-1-sum((r-1) >> i for i in range(length+1))
            require(slack >= t, "prefix slack")
            totals[r] += count
            if 2*t <= height:
                near += paths
            else:
                far += paths
                require(2*slack > height and length <= 3*slack, "far levels")
                require(total <= min(n*n, 4*slack+2*n) and total-2*r+1 <= 4*slack,
                        "trie size")
                require(peak <= (1024*n)**slack and paths <= 16**slack, "profile")
                require(count*n*n <= (n << 18)**slack, "number of events per variable")
                require(comb(total, slack+1)*min(n, slack+1)**(slack+1) <= (32*n)**(slack+1),
                        "far collisions")
        for r in range(2, n+1):
            require(totals[r] == comb(1 << length, r)-2*comb(1 << (length-1), r),
                    "independent terminal subset count")
    require(Fraction(8, 1023)+Fraction(8 << 16, n**6*((1 << 16)-1)) < Fraction(1, 2),
            "local lemma neighborhood")
    return near, far


def merge_test():
    """Two terminal tests share one label. Try every target and every one-bit rival."""
    depth = 10

    def label(i, history):
        return (i, 0 if i == depth-1 and history == 256 else history)

    def run(address, flip, complementary):
        intended = 0
        history = 0
        for i in range(depth):
            wanted = ((address << 1 | 1) >> (depth-1-i)) & 1
            if label(i, history) == label(i, intended):
                response = wanted ^ (flip == i)
            else:
                response = 1-wanted if complementary else 0
            history = 2*history+response
            intended = 2*intended+wanted
        return history & 1

    counts = tuple(sum(run(key, flip, mode) for key in range(512) for flip in range(depth))
                   for mode in (False, True))
    require(counts == (2, 0), "single merged label", counts)
    return counts


if __name__ == "__main__":
    for d in (6, 8, 10, 12, 16, 20):
        print("Depth", d, "near and far profile counts", *profiles(d), flush=True)
    print("Failures on 5120 blockers with zero and complementary fills", *merge_test())
