"""T51: noise-based trapdoors for encryption on TRSD -- tools for the three scheme shapes.

docs/T51.md studies whether a noisy variant of TRSD plus a secret "tool" generated at
key generation can give public-key encryption.  This module holds the code behind
the experiments:

* analytic rank / bias of a trilinear form (Proposition B of docs/T51.md):
  for e a sum of rho independent rank-1 tensors with uniform factors,
  <e, T> is distributed as (1 - delta) * Uniform + delta * [0] with
  delta = bias(T) ** rho, bias(T) = Pr_{alpha, beta}[T(alpha, beta, .) = 0];
* a toy Alekhnovich-type scheme over F_p whose secret is a tensor in a public
  subspace C, and the "weak key" attack that finds any slice-rank-1 tensor in C;
* the algebra B (x) B (x) B, B = F_p[X]/(f), f irreducible (HQC/ROLLO shape), and
  Koszul-flattening lower bounds for the tensor rank of products.

Coordinates follow the repository: pos(i, j, k) = (i * n + j) * n + k.
Standard library only.
"""

from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from math import comb
from typing import List, Optional, Sequence, Tuple

from src import koszul_sketch_decoder as ksd
from src import tensor_sketch_decoder as tsd

Matrix = List[List[int]]
Vector = List[int]
Tensor = List[List[List[int]]]


# ---------------------------------------------------------------------------
# Tensors as flat vectors
# ---------------------------------------------------------------------------

def rank_one(a: Sequence[int], b: Sequence[int], c: Sequence[int], p: int) -> Vector:
    return [x * y * z % p for x in a for y in b for z in c]


def random_rank(n: int, rho: int, p: int, rng: random.Random) -> Vector:
    """Sum of rho rank-1 tensors with independent uniform factors."""
    out = [0] * (n ** 3)
    for _ in range(rho):
        a = [rng.randrange(p) for _ in range(n)]
        b = [rng.randrange(p) for _ in range(n)]
        c = [rng.randrange(p) for _ in range(n)]
        for idx, v in enumerate(rank_one(a, b, c, p)):
            out[idx] = (out[idx] + v) % p
    return out


def to_cube(vec: Sequence[int], n: int) -> Tensor:
    return [[list(vec[(i * n + j) * n:(i * n + j + 1) * n]) for j in range(n)] for i in range(n)]


def inner(x: Sequence[int], y: Sequence[int], p: int) -> int:
    return sum(a * b for a, b in zip(x, y)) % p


def flattening_rank(vec: Sequence[int], n: int, mode: int, p: int) -> int:
    T = to_cube(vec, n)
    if mode == 0:
        rows = [[T[i][j][k] for j in range(n) for k in range(n)] for i in range(n)]
    elif mode == 1:
        rows = [[T[i][j][k] for i in range(n) for k in range(n)] for j in range(n)]
    else:
        rows = [[T[i][j][k] for i in range(n) for j in range(n)] for k in range(n)]
    return tsd.rank(rows, p)


# ---------------------------------------------------------------------------
# Proposition B: bias and analytic rank
# ---------------------------------------------------------------------------

def bias(vec: Sequence[int], n: int, p: int) -> Fraction:
    """bias(T) = Pr_{alpha,beta}[T(alpha, beta, .) = 0] = E_alpha[p^(-rank T(alpha,.,.))].

    Exact, by enumeration of alpha in F_p^n (p^n matrix ranks).
    """
    T = to_cube(vec, n)
    total = Fraction(0)
    for alpha in product(range(p), repeat=n):
        M = [[sum(alpha[i] * T[i][j][k] for i in range(n)) % p for k in range(n)] for j in range(n)]
        total += Fraction(1, p ** tsd.rank(M, p))
    return total / (p ** n)


def zero_probability(delta: Fraction, rho: int, p: int) -> Fraction:
    """Pr[<e, T> = 0] for e of rank rho with uniform factors (Proposition B)."""
    d = delta ** rho
    return Fraction(1, p) + d * (1 - Fraction(1, p))


# ---------------------------------------------------------------------------
# Toy Alekhnovich-type scheme (shape II-a) and the weak-key attack
# ---------------------------------------------------------------------------

def slice_rank_one_key(n: int, p: int, rng: random.Random) -> Tuple[Vector, Vector, Matrix]:
    """T = x (x) M with M an invertible n x n matrix: slice rank 1, tensor rank n."""
    while True:
        x = [rng.randrange(p) for _ in range(n)]
        if any(x):
            break
    M = tsd.random_invertible(n, p, rng)
    T = [x[i] * M[j][k] % p for i in range(n) for j in range(n) for k in range(n)]
    return T, x, M


def random_annihilator(T: Sequence[int], m: int, p: int, rng: random.Random) -> Matrix:
    """m random rows a with <a, T> = 0 (C = ker A contains T)."""
    piv = next(i for i, t in enumerate(T) if t)
    inv = tsd._inv(T[piv], p)
    rows = []
    for _ in range(m):
        a = [rng.randrange(p) for _ in range(len(T))]
        a[piv] = (a[piv] - inner(a, T, p) * inv) % p
        rows.append(a)
    return rows


def alek_keygen(n: int, m: int, p: int, rng: random.Random, key: Optional[Vector] = None) -> dict:
    if key is None:
        key = slice_rank_one_key(n, p, rng)[0]
    A = random_annihilator(key, m, p, rng)
    return {"n": n, "m": m, "p": p, "A": A, "T": list(key)}


def alek_encrypt(pk: dict, bit: int, rho: int, rng: random.Random) -> Vector:
    """bit 0: c = A^T s + e (e of tensor rank rho); bit 1: c uniform."""
    n, p, A = pk["n"], pk["p"], pk["A"]
    N = n ** 3
    if bit:
        return [rng.randrange(p) for _ in range(N)]
    s = [rng.randrange(p) for _ in range(len(A))]
    c = random_rank(n, rho, p, rng)
    for coeff, row in zip(s, A):
        if coeff:
            for idx, a in enumerate(row):
                c[idx] = (c[idx] + coeff * a) % p
    return c


def alek_decrypt(T: Sequence[int], c: Sequence[int], p: int) -> int:
    return 0 if inner(T, c, p) == 0 else 1


def weak_key_attack(pk: dict) -> Optional[Vector]:
    """Find any T' = x (x) M' in C = ker A by enumerating x in P^{n-1}(F_p).

    For fixed x the map M' -> A (x (x) M') is linear in the n^2 entries of M';
    a kernel vector gives T'.  Cost p^(n-1) small linear systems: this is the
    Grassmannian-guess attack on slice rank 1 of docs/T51.md, Section 3.
    """
    n, p, A = pk["n"], pk["p"], pk["A"]
    n2 = n * n
    for x in product(range(p), repeat=n):
        nz = [v for v in x if v]
        if not nz or nz[0] != 1:  # one representative per projective point
            continue
        rows = []
        for a in A:
            rows.append([sum(x[i] * a[i * n2 + t] for i in range(n)) % p for t in range(n2)])
        ker = tsd.nullspace(rows, n2, p)
        if ker:
            M = ker[0]
            return [x[i] * M[t] % p for i in range(n) for t in range(n2)]
    return None


# ---------------------------------------------------------------------------
# HQC / ROLLO shape: the algebra B (x) B (x) B with B = F_p[X]/(f)
# ---------------------------------------------------------------------------

def is_irreducible(f: Sequence[int], p: int) -> bool:
    """Rabin's test for monic f (coefficients low to high) over F_p."""
    n = len(f) - 1
    f = list(f)
    x = [0, 1]

    def frob(k: int) -> List[int]:
        return ksd._ppowmod(x, p ** k, f, p)

    def minus_x(g: List[int]) -> List[int]:
        g = g + [0] * max(0, 2 - len(g))
        g[1] = (g[1] - 1) % p
        return ksd._trim(g)

    if minus_x(frob(n)):
        return False
    for r in {d for d in range(2, n + 1) if n % d == 0 and all(d % e for e in range(2, d))}:
        g = minus_x(frob(n // r))
        if not g:
            return False
        if len(ksd._pgcd(f, g, p)) > 1:
            return False
    return True


def find_irreducible(n: int, p: int, rng: random.Random) -> List[int]:
    while True:
        f = [rng.randrange(p) for _ in range(n)] + [1]
        if f[0] and is_irreducible(f, p):
            return f


def _reduce_table(n: int, f: Sequence[int], p: int) -> Matrix:
    """Row t = coefficients of X^t mod f for t < 2n - 1."""
    table = []
    for t in range(2 * n - 1):
        mono = [0] * t + [1]
        r = ksd._pmod(mono, list(f), p) if t >= n else mono
        table.append(r + [0] * (n - len(r)))
    return table


def algebra_mul(x: Sequence[int], y: Sequence[int], n: int, f: Sequence[int], p: int,
                table: Optional[Matrix] = None) -> Vector:
    """Product in F_p[X,Y,Z]/(f(X), f(Y), f(Z)); X, Y, Z index modes 1, 2, 3."""
    if table is None:
        table = _reduce_table(n, f, p)
    L = 2 * n - 1
    full = [0] * (L ** 3)
    xs = [(i, j, k, v) for (i, j, k), v in zip(product(range(n), repeat=3), x) if v]
    ys = [(i, j, k, v) for (i, j, k), v in zip(product(range(n), repeat=3), y) if v]
    for i1, j1, k1, a in xs:
        for i2, j2, k2, b in ys:
            idx = ((i1 + i2) * L + (j1 + j2)) * L + (k1 + k2)
            full[idx] = (full[idx] + a * b) % p
    # reduce mode by mode with the table: coefficient at X^t -> table[t]
    out = [0] * (n ** 3)
    for t1 in range(L):
        for t2 in range(L):
            for t3 in range(L):
                v = full[(t1 * L + t2) * L + t3]
                if not v:
                    continue
                r1, r2, r3 = table[t1], table[t2], table[t3]
                for i in range(n):
                    if r1[i]:
                        c1 = v * r1[i] % p
                        for j in range(n):
                            if r2[j]:
                                c2 = c1 * r2[j] % p
                                base = (i * n + j) * n
                                for k in range(n):
                                    if r3[k]:
                                        out[base + k] = (out[base + k] + c2 * r3[k]) % p
    return out


def koszul_lower_bound(vec: Sequence[int], n: int, p: int, ell: Optional[int] = None) -> Tuple[int, int]:
    """Koszul-flattening lower bound ceil(rank M / C(n-1, ell)) on the tensor rank.

    M: Lambda^{ell+1} F^n (x) F^n -> Lambda^ell F^n (x) F^n built from mode 1
    (Landsberg-Ottaviani).  Returns (bound, rank M).  The bound is at most about
    2n - 1 for n x n x n tensors, whatever the true rank.
    """
    if ell is None:
        ell = (n - 1) // 2
    cols, _ = ksd.koszul_columns(to_cube(vec, n), ell, p)
    rk = tsd.rank(cols, p)
    d = comb(n - 1, ell)
    return -(-rk // d), rk
