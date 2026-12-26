"""Finite checks of the integer obstruction in the uniform-population proof."""

from fractions import Fraction
from math import comb, lcm

from .linear import require


def extra(r):
    # Sum levels independently of the popcount expression in the proof.
    length = 0
    while r > 1:
        length += r-1
        r = (r+1)//2
    return length


def pack(r):
    block = 1 << (r-1).bit_length()
    return block, extra(r)+block.bit_length()-2


def maxima(limit):
    prices = [0]+[extra(i) for i in range(1, 2*limit+limit.bit_length()+1)]
    for r in range(2, limit+1, 2):
        block, spare = pack(r)
        scale = 1 << (spare+1)
        score = r*(scale-scale//block)
        best = max(q*(scale-(1 << prices[q])) for q in range(1, spare+2)
                   if prices[q] <= spare)
        require(best == score, "pack size does not optimize recovery", r)


def groups(depth):
    n = 1 << (depth-1)
    # Unequal synthetic even success counts at the terminal parents.
    values = [2*(i*i+17*i+3) % 58 for i in range(n)]
    checked = 0
    for r in range(2, n+1, 2):
        block, _ = pack(r)
        for anchor in range(0, n, block):
            counts = []
            for mask in range(anchor, anchor+block):
                chosen = [x ^ mask for x in range(r)]
                visited = {(h, parent >> h) for parent in chosen for h in range(depth)}
                require(len(visited) == depth+extra(r), "translated paths", mask)
                counts.append(sum(values[i] for i in chosen))
            total = sum(values[anchor:anchor+block])
            require(sum(counts) == r*total, "parent weight")
            mean = Fraction((block-1)*sum(counts), block*block)
            if mean.denominator == 1:
                require(mean.numerator % (r//(r & -r)) == 0, "odd divisor", r)
            checked += 1
    return checked


def growth():
    for h in range(96, 20_001):
        # Floor h/9 - log2(h) without floating point.
        k = (h-(h**9-1).bit_length())//9
        require(k >= 1, "positive range")
        block, j = pack(2*k)
        require(block <= 4*k and 2*j < h, "saturation range", h)
        require(28*k**3*(4*k)**2 < 3 << (h-9*k), "saturation slack", h)
    multiple = 1
    for k in range(1, 2049):
        multiple = lcm(multiple, k)
        require(multiple % comb(k, k//2) == 0, "binomial divisibility")
        odd = multiple//(multiple & -multiple)
        require(odd*k*(k+1) >= 1 << k, "odd part")


if __name__ == "__main__":
    maxima(1024)
    count = sum(groups(d) for d in range(2, 10))
    growth()
    print("Checked even packs through 1024,", count, "groups through 256 parents,")
    print("the inequalities for 96 to 20000 and common multiples through 2048.")
