"""Koszul-flattening decoder for q x n x n sketches of rank R > n (T50, hypothesis H1).

Research prototype only, NOT an encryption scheme.  T49 (docs/T49.md, H1) asked
whether decomposition algorithms of Kothari-Moitra-Wein type (Koszul-Young
flattenings, arXiv:2411.14344) carry over to the sketch decoder of T49 when the
sketch has q = O(1/eps) slices along mode 1, over a prime field F_p, and reach
R <= (2 - eps) n.  This module implements such an algorithm and the end-to-end
decoder built on it.

Field: prime field F_p.  Coordinates as in the rest of the repo:
pos(i, j, k) = (i * n + j) * n + k.

Tensor T = sum_a x_a (x) y_a (x) z_a with x_a in F^q, y_a, z_a in F^n.

Step 1 (Koszul matrix).  For 1 <= ell <= q - 2 let
    M : Lambda^{ell+1} F^q (x) F^n  ->  Lambda^ell F^q (x) F^n,
    e_U (x) e_l  |->  sum_{r in U} sign(r, U) sum_j T[r][j][l] e_{U \\ r} (x) e_j,
sign(r, U) = (-1)^(index of r in U).  A rank-one term contributes
(iota_{x_a}) (x) y_a z_a^T, and iota_x : Lambda^{ell+1} -> Lambda^ell has
rank C(q-1, ell) (exactness of the Koszul complex), so
    col(M) = sum_a ker(iota_{x_a} | Lambda^ell) (x) y_a.
Step 2 (intersection, as in KMW Algorithm 1).  Intersect col(M) with
Z (x) F^n, Z = span{e_S : S subset of {0..ell}}.  For each a,
ker(iota_{x_a}) cap Z is the line spanned by iota_{d_a} e_{0..ell}, where d_a
is x_a restricted to the first ell + 1 coordinates, so the intersection
contains V = span{d'_a (x) y_a} of dimension R (d'_a = signed d_a).  It equals
V when the Grassmann count leaves no room:
    R (C(q-1, ell) - 1) <= (C(q, ell) - ell - 1) n     (see ``thresholds``).
Step 3 (rank-one elements).  Find the R rank-one matrices d'_a y_a^T in the
R-dimensional space V of (ell+1) x n matrices: lift to symmetric R x R
coefficient matrices c with sum_{i,j} c_ij minor(M_i, M_j) = 0 for every 2 x 2
minor (the "S^2 V cap minors" step of Johnston-Lovitz-Vijayaraghavan), and
diagonalise two random elements of that kernel (Jennrich).  This needs the
kernel to have dimension exactly R.
Step 4.  Repeat with modes 2 and 3 swapped to get z_a, and pair y_a with z_a
through the common d'_a.
Step 5.  Solve the linear system for x_a (sketch only) or, inside the
decoder, for u_a from the whole syndrome (T49 ``_complete``).
"""

from __future__ import annotations

import random
from itertools import combinations
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple

from src.tensor_sketch_decoder import (
    Matrix,
    Vector,
    _complete,
    _inv,
    inverse,
    matmul,
    nullspace,
    rref,
    solve,
)

Tensor = List[List[List[int]]]


# ---------------------------------------------------------------------------
# Thresholds (pure dimension counts, see docs/T50.md, Lemma 1 and Lemma 2)
# ---------------------------------------------------------------------------

def koszul_limit(q: int, ell: int) -> float:
    """R/n below which the Koszul matrix of a generic rank-R tensor is not saturated."""
    return min(comb(q, ell), comb(q, ell + 1)) / comb(q - 1, ell)


def intersection_limit(q: int, ell: int) -> float:
    """R/n up to which step 2 can return exactly the R-dimensional space V."""
    return (comb(q, ell) - ell - 1) / (comb(q - 1, ell) - 1)


def thresholds(q: int, ell: int) -> float:
    """R/n up to which steps 1-2 can work (min of the two limits)."""
    return min(koszul_limit(q, ell), intersection_limit(q, ell))


def best_ell(q: int) -> Tuple[int, float]:
    best = max(range(1, q - 1), key=lambda e: (thresholds(q, e), -e))
    return best, thresholds(q, best)


# ---------------------------------------------------------------------------
# Polynomials over F_p and eigen-decomposition with roots in F_p
# ---------------------------------------------------------------------------

def _trim(f: List[int]) -> List[int]:
    while f and f[-1] == 0:
        f.pop()
    return f


def _pmod(a: List[int], b: List[int], p: int) -> List[int]:
    a = _trim([x % p for x in a])
    inv = _inv(b[-1], p)
    db = len(b) - 1
    while len(a) - 1 >= db and a:
        c = a[-1] * inv % p
        shift = len(a) - 1 - db
        for i, bi in enumerate(b):
            a[shift + i] = (a[shift + i] - c * bi) % p
        _trim(a)
    return a


def _pmul(a: List[int], b: List[int], p: int) -> List[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = (out[i + j] + x * y) % p
    return out


def _pgcd(a: List[int], b: List[int], p: int) -> List[int]:
    a, b = _trim(list(a)), _trim(list(b))
    while b:
        a, b = b, _pmod(a, b, p)
    inv = _inv(a[-1], p)
    return [x * inv % p for x in a]


def _ppowmod(base: List[int], e: int, f: List[int], p: int) -> List[int]:
    result = [1]
    base = _pmod(base, f, p)
    while e:
        if e & 1:
            result = _pmod(_pmul(result, base, p), f, p)
        base = _pmod(_pmul(base, base, p), f, p)
        e >>= 1
    return result


def _roots_split(g: List[int], p: int, rng: random.Random) -> List[int]:
    """Roots of a monic squarefree g that splits into linear factors over F_p (p odd)."""
    if len(g) == 1:
        return []
    if len(g) == 2:
        return [(-g[0]) % p]
    while True:
        delta = rng.randrange(p)
        h = _ppowmod([delta, 1], (p - 1) // 2, g, p)
        h = list(h) + [0] * max(0, 1 - len(h))
        h[0] = (h[0] - 1) % p
        d = _pgcd(g, h, p) if _trim(list(h)) else g
        if 1 < len(d) < len(g):
            q_, _ = _pdivmod(g, d, p)
            return _roots_split(d, p, rng) + _roots_split(q_, p, rng)


def _pdivmod(a: List[int], b: List[int], p: int) -> Tuple[List[int], List[int]]:
    a = _trim([x % p for x in a])
    db = len(b) - 1
    inv = _inv(b[-1], p)
    quot = [0] * max(1, len(a) - db)
    while a and len(a) - 1 >= db:
        c = a[-1] * inv % p
        shift = len(a) - 1 - db
        quot[shift] = c
        for i, bi in enumerate(b):
            a[shift + i] = (a[shift + i] - c * bi) % p
        _trim(a)
    return _trim(quot), a


def charpoly(X: Matrix, p: int) -> List[int]:
    """Characteristic polynomial det(t I - X), low degree first (Hessenberg reduction)."""
    n = len(X)
    H = [[x % p for x in row] for row in X]
    for m in range(1, n - 1):
        piv = next((i for i in range(m, n) if H[i][m - 1]), None)
        if piv is None:
            continue
        if piv != m:
            H[m], H[piv] = H[piv], H[m]
            for row in H:
                row[m], row[piv] = row[piv], row[m]
        inv = _inv(H[m][m - 1], p)
        for i in range(m + 1, n):
            f = H[i][m - 1] * inv % p
            if f:
                H[i] = [(a - f * b) % p for a, b in zip(H[i], H[m])]
                for row in H:
                    row[m] = (row[m] + f * row[i]) % p
    polys: List[List[int]] = [[1]]
    for k in range(1, n + 1):
        cur = _pmul([(-H[k - 1][k - 1]) % p, 1], polys[k - 1], p) or [0]
        prod = 1
        for i in range(1, k):
            prod = prod * H[k - i][k - i - 1] % p
            c = prod * H[k - i - 1][k - 1] % p
            term = [(c * x) % p for x in polys[k - i - 1]]
            cur = [((cur[t] if t < len(cur) else 0) - (term[t] if t < len(term) else 0)) % p
                   for t in range(max(len(cur), len(term)))]
        polys.append(cur)
    return polys[n]


def eigen_pairs(X: Matrix, p: int, rng: random.Random) -> Optional[List[Tuple[int, Vector]]]:
    """(mu, v) for all eigenvalues if X has n distinct eigenvalues in F_p, else None."""
    n = len(X)
    f = charpoly(X, p)
    xp = _ppowmod([0, 1], p, f, p)
    xp = list(xp) + [0] * max(0, 2 - len(xp))
    xp[1] = (xp[1] - 1) % p
    g = _pgcd(f, xp, p) if _trim(list(xp)) else f
    if len(g) - 1 != n:
        return None
    roots = _roots_split(g, p, rng)
    pairs = []
    for mu in roots:
        shifted = [[(X[i][j] - (mu if i == j else 0)) % p for j in range(n)] for i in range(n)]
        ker = nullspace(shifted, n, p)
        if len(ker) != 1:
            return None
        pairs.append((mu, ker[0]))
    return pairs


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------

def random_cp(q: int, n: int, R: int, p: int, rng: random.Random) -> Tuple[Matrix, Matrix, Matrix, Tensor]:
    X = [[rng.randrange(p) for _ in range(q)] for _ in range(R)]
    Y = [[rng.randrange(p) for _ in range(n)] for _ in range(R)]
    Z = [[rng.randrange(p) for _ in range(n)] for _ in range(R)]
    return X, Y, Z, cp_tensor(X, Y, Z, p)


def cp_tensor(X: Matrix, Y: Matrix, Z: Matrix, p: int) -> Tensor:
    q, n1, n2 = len(X[0]), len(Y[0]), len(Z[0])
    T = [[[0] * n2 for _ in range(n1)] for _ in range(q)]
    for x, y, z in zip(X, Y, Z):
        for r in range(q):
            if x[r]:
                for j in range(n1):
                    c = x[r] * y[j] % p
                    if c:
                        row = T[r][j]
                        for l in range(n2):
                            row[l] = (row[l] + c * z[l]) % p
    return T


def swap23(T: Tensor) -> Tensor:
    return [[list(col) for col in zip(*sl)] for sl in T]


# ---------------------------------------------------------------------------
# Steps 1-3
# ---------------------------------------------------------------------------

def koszul_columns(T: Tensor, ell: int, p: int) -> Tuple[Matrix, List[Tuple[int, ...]]]:
    """Columns of the Koszul matrix M (each a vector indexed by (S, j)) and the list of S."""
    q, n = len(T), len(T[0])
    S_list = list(combinations(range(q), ell))
    S_index = {S: i for i, S in enumerate(S_list)}
    cols = []
    for U in combinations(range(q), ell + 1):
        terms = []
        for idx, r in enumerate(U):
            S = U[:idx] + U[idx + 1:]
            terms.append((S_index[S], -1 if idx % 2 else 1, r))
        for l in range(n):
            v = [0] * (len(S_list) * n)
            for s_i, sign, r in terms:
                base = s_i * n
                for j in range(n):
                    v[base + j] = (v[base + j] + sign * T[r][j][l]) % p
            cols.append(v)
    return cols, S_list


def intersect_with_Z(T: Tensor, ell: int, p: int) -> Tuple[Matrix, int]:
    """Basis of col(M) cap (Z (x) F^n) as (ell+1) x n matrices (flattened), and dim col(M)."""
    n = len(T[0])
    cols, S_list = koszul_columns(T, ell, p)
    basis, _ = rref(cols, p)
    z_sets = [i for i, S in enumerate(S_list) if max(S) <= ell]  # S subset of {0..ell}
    z_coords = [s * n + j for s in z_sets for j in range(n)]
    z_set = set(z_coords)
    other = [c for c in range(len(S_list) * n) if c not in z_set]
    D = len(basis)
    A = [[basis[t][c] for t in range(D)] for c in other]
    coeffs = nullspace(A, D, p)
    out = []
    for c in coeffs:
        v = [0] * len(z_coords)
        for t, ct in enumerate(c):
            if ct:
                b = basis[t]
                for i, zc in enumerate(z_coords):
                    v[i] = (v[i] + ct * b[zc]) % p
        out.append(v)
    return out, D


def rank_one_basis(mats: Matrix, rows: int, cols: int, p: int,
                   rng: random.Random, attempts: int = 3) -> Tuple[Optional[List[Tuple[Vector, Vector]]], int]:
    """Find R rank-one matrices d y^T spanning the R-dim space spanned by ``mats``.

    Returns ([(d, y)], dim of the symmetric kernel) or (None, dim).
    """
    R = len(mats)
    M = [[m[r * cols:(r + 1) * cols] for r in range(rows)] for m in mats]
    pairs = [(i, j) for i in range(R) for j in range(i, R)]
    eqs = []
    for r1, r2 in combinations(range(rows), 2):
        for c1, c2 in combinations(range(cols), 2):
            def f(a, b):
                return a[r1][c1] * b[r2][c2] - a[r1][c2] * b[r2][c1]
            eqs.append([(f(M[i], M[i]) if i == j else f(M[i], M[j]) + f(M[j], M[i])) % p
                        for i, j in pairs])
    ker = nullspace(eqs, len(pairs), p)
    kdim = len(ker)
    if kdim != R:
        return None, kdim

    def sym(vec):
        C = [[0] * R for _ in range(R)]
        for (i, j), c in zip(pairs, vec):
            C[i][j] = C[j][i] = c
        return C

    for _ in range(attempts):
        a = [rng.randrange(p) for _ in ker]
        b = [rng.randrange(p) for _ in ker]
        C1 = sym([sum(x * k[t] for x, k in zip(a, ker)) % p for t in range(len(pairs))])
        C2 = sym([sum(x * k[t] for x, k in zip(b, ker)) % p for t in range(len(pairs))])
        C2inv = inverse(C2, p)
        if C2inv is None:
            continue
        eig = eigen_pairs(matmul(C1, C2inv, p), p, rng)
        if eig is None:
            continue
        out = []
        for _, beta in eig:
            X = [[sum(bt * M[t][r][c] for t, bt in enumerate(beta)) % p for c in range(cols)]
                 for r in range(rows)]
            nz_r = next((r for r in range(rows) if any(X[r])), None)
            if nz_r is None:
                break
            y = X[nz_r]
            c0 = next(c for c in range(cols) if y[c])
            d = [X[r][c0] for r in range(rows)]
            inv = _inv(y[c0], p)
            # rank-one check: X == d (x) y / y[c0]
            if any((X[r][c] * y[c0] - d[r] * y[c]) % p for r in range(rows) for c in range(cols)):
                break
            out.append((d, [v * inv % p for v in y]))
        else:
            return out, kdim
    return None, kdim


def _normalise(v: Vector, p: int) -> Tuple[int, ...]:
    i = next(k for k, x in enumerate(v) if x)
    inv = _inv(v[i], p)
    return tuple(x * inv % p for x in v)


def decompose_factors(T: Tensor, R: int, ell: int, p: int, rng: random.Random,
                      stats: Optional[Dict[str, int]] = None) -> Optional[Tuple[Matrix, Matrix]]:
    """Recover paired (y_a, z_a) up to scale from a q x n x n tensor of rank R."""
    if stats is None:
        stats = {}
    sides = []
    for side, tensor in (("B", T), ("C", swap23(T))):
        V, D = intersect_with_Z(tensor, ell, p)
        stats[f"col_dim_{side}"] = D
        stats[f"cap_dim_{side}"] = len(V)
        if len(V) != R:
            return None
        rows, cols = ell + 1, len(T[0])
        res, kdim = rank_one_basis(V, rows, cols, p, rng)
        stats[f"sym_ker_{side}"] = kdim
        if res is None:
            return None
        sides.append(res)
    by_d = {}
    for d, y in sides[0]:
        by_d[_normalise(d, p)] = y
    if len(by_d) != R:
        return None
    Ys, Zs = [], []
    for d, z in sides[1]:
        key = _normalise(d, p)
        if key not in by_d:
            return None
        Ys.append(by_d[key])
        Zs.append(z)
    return Ys, Zs


def decompose(T: Tensor, R: int, ell: int, p: int, rng: random.Random,
              stats: Optional[Dict[str, int]] = None) -> Optional[Tuple[Matrix, Matrix, Matrix]]:
    """Full CP decomposition (x_a, y_a, z_a) of T, verified by reconstruction."""
    yz = decompose_factors(T, R, ell, p, rng, stats)
    if yz is None:
        return None
    Ys, Zs = yz
    q, n = len(T), len(T[0])
    system = [[Ys[a][j] * Zs[a][l] % p for a in range(R)] for j in range(n) for l in range(n)]
    X_cols = []
    for r in range(q):
        sol = solve(system, [T[r][j][l] for j in range(n) for l in range(n)], p)
        if sol is None or sol[1] != 0:
            return None
        X_cols.append(sol[0])
    Xs = [[X_cols[r][a] for r in range(q)] for a in range(R)]
    if cp_tensor(Xs, Ys, Zs, p) != [[list(row) for row in sl] for sl in T]:
        return None
    return Xs, Ys, Zs


# ---------------------------------------------------------------------------
# Decoder for the T49 code H = [P (x) I (x) I ; G] with a q-row sketch
# ---------------------------------------------------------------------------

def decode(key: dict, syn: Sequence[int], rng: random.Random, ell: int,
           sketch_rows_count: Optional[int] = None, rows: Optional[Matrix] = None,
           stats: Optional[Dict[str, int]] = None) -> Optional[Vector]:
    """Recover vec(E) of tensor rank R from its syndrome under the T49 code.

    The first q * n^2 syndrome entries are the sketch E x_1 P (q = len(P));
    ``rows`` defaults to the owner's H (the attacker passes its own rows).
    """
    n, R, p = key["n"], key["R"], key["p"]
    q = len(key["P"]) if sketch_rows_count is None else sketch_rows_count
    H = key["H"] if rows is None else rows
    sk = syn[: q * n * n]
    T = [[[sk[(r * n + j) * n + l] for l in range(n)] for j in range(n)] for r in range(q)]
    yz = decompose_factors(T, R, ell, p, rng, stats)
    if yz is None:
        return None
    return _complete(n, R, p, H, syn, yz)
