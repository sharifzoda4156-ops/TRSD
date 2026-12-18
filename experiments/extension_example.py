"""Public GF(16) example, bits encode coefficients in GF(2)[x]/(x^4+x+1)."""
from itertools import product
from functools import reduce
from operator import xor


def mul(a, b):
    result = 0
    for _ in range(4):
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 0b10011
    return result


def example():
    a, inv = 2, 9
    if mul(a, inv) != 1:
        raise ValueError("inverse mismatch")
    t = [mul(mul(x, y), z) for x, y, z in product([a, 1], [inv, 1], [1, a])]
    return t, [t[0], t[-1], reduce(xor, t)]


if __name__ == "__main__":
    print("GF(16)", *example())
