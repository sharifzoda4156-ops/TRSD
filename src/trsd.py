"""Small examples over prime fields. No key generation or signing."""

from itertools import product
from math import isqrt


def _check(n, q):
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if type(q) is not int or q < 2 or any(q % d == 0 for d in range(2, isqrt(q) + 1)):
        raise ValueError("q must be prime")


def _vector(v, size, q):
    if len(v) != size or any(type(x) is not int or not 0 <= x < q for x in v):
        raise ValueError("invalid length or noncanonical field element")


def expand(n, q, terms):
    """Expand triples of vectors in i,j,k order, with k changing fastest."""
    _check(n, q)
    out = [0] * n**3
    for u, v, w in terms:
        for vector in (u, v, w):
            _vector(vector, n, q)
        for pos, (a, b, c) in enumerate(product(u, v, w)):
            out[pos] = (out[pos] + a * b * c) % q
    return out


def measure(n, q, rows, tensor):
    """Apply a dense measurement matrix to a flattened tensor."""
    _check(n, q)
    _vector(tensor, n**3, q)
    if not rows:
        raise ValueError("at least one measurement required")
    result = []
    for row in rows:
        _vector(row, n**3, q)
        result.append(sum(a * b for a, b in zip(row, tensor)) % q)
    return result


def matches(n, q, bound, rows, y, terms):
    """Check a supplied CP witness. Invalid encodings raise ValueError."""
    if type(bound) is not int or bound < 0:
        raise ValueError("invalid bound")
    _check(n, q)
    _vector(y, len(rows), q)
    actual = measure(n, q, rows, expand(n, q, terms))
    return len(terms) <= bound and actual == list(y)
