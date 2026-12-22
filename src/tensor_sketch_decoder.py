"""Average-case decoder for tensor-rank errors via a mode-1 sketch (T49).

Research prototype only, NOT an encryption scheme.  It answers one question
from T48 / P1: can a *designed* parity-check matrix let its owner recover a
syndrome-hidden tensor E of tensor rank R that is larger than the n/2 radius
of flattening (Gabidulin) decoders?  It can, up to R <= n, on average.  It
also shows why this does not give a trapdoor: the structure is found by
linear algebra from the masked public matrix (``find_full_mode_sketch``).

Field: prime field F_p (default p = 251, the prime used by TRSD v0.2).
Coordinates: pos(i, j, k) = (i * n + j) * n + k, as in the rest of the repo.

Code
----
    H = [ P (x) I_n (x) I_n ]    k * n^2 rows, P in F_p^{k x n}
        [        G          ]    g rows, G uniform,  g >= n * R

Syndrome of E = sum_a u_a (x) v_a (x) w_a:
    the first block is the k x n x n sketch S = E x_1 P
        = sum_a (P u_a) (x) v_a (x) w_a,
    the second block is G vec(E).

Decoder
-------
1. Jennrich (simultaneous diagonalisation) on two random combinations of the
   k slices of S gives v_a, w_a up to scale; it needs R <= n and distinct
   generalised eigenvalues.
2. With v_a, w_a fixed the syndrome is linear in U = (u_a): solve.

Step 1 is the only place where R <= n is used.  For R > n the n x n slices
of S have rank n < R and the pencil method has nothing to diagonalise.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

Matrix = List[List[int]]
Vector = List[int]

DEFAULT_P = 251


# ---------------------------------------------------------------------------
# Linear algebra over F_p
# ---------------------------------------------------------------------------

def _inv(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("inverse of 0")
    return pow(a, p - 2, p)


def rref(rows: Sequence[Sequence[int]], p: int, ncols: Optional[int] = None) -> Tuple[Matrix, List[int]]:
    """Reduced row echelon form; returns (nonzero rows, pivot columns)."""
    mat = [[x % p for x in r] for r in rows]
    if ncols is None:
        ncols = len(mat[0]) if mat else 0
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, len(mat)):
            if mat[i][c]:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = _inv(mat[r][c], p)
        row_r = [(x * inv) % p for x in mat[r]]
        mat[r] = row_r
        for i in range(len(mat)):
            if i != r and mat[i][c]:
                f = mat[i][c]
                row_i = mat[i]
                mat[i] = [(x - f * y) % p for x, y in zip(row_i, row_r)]
        pivots.append(c)
        r += 1
        if r == len(mat):
            break
    return mat[:r], pivots


def rank(rows: Sequence[Sequence[int]], p: int) -> int:
    if not rows:
        return 0
    return len(rref(rows, p)[0])


def nullspace(rows: Sequence[Sequence[int]], ncols: int, p: int) -> Matrix:
    """Basis of {x : rows * x = 0} (right kernel)."""
    if not rows:
        return [[1 if i == j else 0 for i in range(ncols)] for j in range(ncols)]
    red, piv = rref(rows, p, ncols)
    free = [c for c in range(ncols) if c not in set(piv)]
    basis = []
    for f in free:
        x = [0] * ncols
        x[f] = 1
        for row, pc in zip(red, piv):
            x[pc] = (-row[f]) % p
        basis.append(x)
    return basis


def solve(rows: Sequence[Sequence[int]], rhs: Sequence[int], p: int) -> Optional[Tuple[Vector, int]]:
    """One solution of rows * x = rhs and the kernel dimension, or None."""
    ncols = len(rows[0])
    aug = [list(r) + [b] for r, b in zip(rows, rhs)]
    red, piv = rref(aug, p, ncols + 1)
    if ncols in piv:
        return None
    x = [0] * ncols
    for row, pc in zip(red, piv):
        x[pc] = row[ncols]
    return x, ncols - len(piv)


def matmul(a: Matrix, b: Matrix, p: int) -> Matrix:
    bt = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) % p for col in bt] for row in a]


def matvec(a: Matrix, v: Sequence[int], p: int) -> Vector:
    return [sum(x * y for x, y in zip(row, v)) % p for row in a]


def transpose(a: Matrix) -> Matrix:
    return [list(r) for r in zip(*a)]


def inverse(a: Matrix, p: int) -> Optional[Matrix]:
    n = len(a)
    aug = [list(r) + [1 if i == j else 0 for j in range(n)] for i, r in enumerate(a)]
    red, piv = rref(aug, p, 2 * n)
    if piv[:n] != list(range(n)) or len(piv) < n or piv[n - 1] != n - 1:
        return None
    return [row[n:] for row in red[:n]]


def random_matrix(rows: int, cols: int, p: int, rng: random.Random) -> Matrix:
    return [[rng.randrange(p) for _ in range(cols)] for _ in range(rows)]


def random_invertible(n: int, p: int, rng: random.Random) -> Matrix:
    while True:
        m = random_matrix(n, n, p, rng)
        if rank(m, p) == n:
            return m


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------

def pos(n: int, i: int, j: int, k: int) -> int:
    return (i * n + j) * n + k


def expand(n: int, U: Matrix, V: Matrix, W: Matrix, p: int) -> Vector:
    """vec(sum_a U[a] (x) V[a] (x) W[a]); U, V, W are lists of R vectors."""
    t = [0] * (n ** 3)
    for u, v, w in zip(U, V, W):
        for i in range(n):
            if u[i] == 0:
                continue
            for j in range(n):
                uv = u[i] * v[j] % p
                if uv == 0:
                    continue
                base = (i * n + j) * n
                for k in range(n):
                    t[base + k] = (t[base + k] + uv * w[k]) % p
    return t


def random_rank_r(n: int, R: int, p: int, rng: random.Random) -> Tuple[Matrix, Matrix, Matrix, Vector]:
    U = random_matrix(R, n, p, rng)
    V = random_matrix(R, n, p, rng)
    W = random_matrix(R, n, p, rng)
    return U, V, W, expand(n, U, V, W, p)


def mode_transform(n: int, vec: Sequence[int], A1: Matrix, A2: Matrix, A3: Matrix, p: int) -> Vector:
    """vec of X'[a,b,c] = sum X[i,j,k] A1[i][a] A2[j][b] A3[k][c]."""
    t = list(vec)
    for mode, A in ((0, A1), (1, A2), (2, A3)):
        out = [0] * (n ** 3)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    x = t[pos(n, i, j, k)]
                    if x == 0:
                        continue
                    idx = (i, j, k)[mode]
                    row = A[idx]
                    for c in range(n):
                        if row[c]:
                            ijk = [i, j, k]
                            ijk[mode] = c
                            q = pos(n, *ijk)
                            out[q] = (out[q] + x * row[c]) % p
        t = out
    return t


# ---------------------------------------------------------------------------
# Code, keys and decoder
# ---------------------------------------------------------------------------

def sketch_rows(n: int, P: Matrix) -> Matrix:
    """Rows of P (x) I (x) I, row index (r, j, l) -> functional on vec(E)."""
    rows = []
    for r in range(len(P)):
        for j in range(n):
            for l in range(n):
                row = [0] * (n ** 3)
                for i in range(n):
                    row[pos(n, i, j, l)] = P[r][i]
                rows.append(row)
    return rows


def keygen(n: int, R: int, k: int, p: int, rng: random.Random, extra: int = 4) -> dict:
    P = random_matrix(k, n, p, rng)
    G = random_matrix(n * R + extra, n ** 3, p, rng)
    H = sketch_rows(n, P) + G
    return {"n": n, "R": R, "k": k, "p": p, "P": P, "G": G, "H": H}


def syndrome(H: Matrix, vec: Sequence[int], p: int) -> Vector:
    return matvec(H, vec, p)


def _eigen_pairs(X: Matrix, p: int) -> Optional[List[Tuple[int, Vector]]]:
    """All (lambda, v) with a one-dimensional eigenspace; None if not diagonalisable with distinct eigenvalues."""
    R = len(X)
    pairs = []
    for lam in range(p):
        shifted = [[(X[i][j] - (lam if i == j else 0)) % p for j in range(R)] for i in range(R)]
        ker = nullspace(shifted, R, p)
        if len(ker) > 1:
            return None
        if ker:
            pairs.append((lam, ker[0]))
    if len(pairs) != R:
        return None
    return pairs


def jennrich_from_slices(slices: Sequence[Matrix], R: int, p: int, rng: random.Random) -> Optional[Tuple[Matrix, Matrix]]:
    """Recover (v_a, w_a) up to scale from n x n slices S_r = V diag(x_r) W^T."""
    n = len(slices[0])
    if R > n:
        return None
    c1 = [rng.randrange(p) for _ in slices]
    c2 = [rng.randrange(p) for _ in slices]
    M1 = [[sum(c * s[i][j] for c, s in zip(c1, slices)) % p for j in range(n)] for i in range(n)]
    M2 = [[sum(c * s[i][j] for c, s in zip(c2, slices)) % p for j in range(n)] for i in range(n)]
    PiL = random_matrix(R, n, p, rng)
    PiR = random_matrix(n, R, p, rng)
    S1 = matmul(matmul(PiL, M1, p), PiR, p)
    S2 = matmul(matmul(PiL, M2, p), PiR, p)
    S2inv = inverse(S2, p)
    if S2inv is None:
        return None
    right = _eigen_pairs(matmul(S1, S2inv, p), p)
    S2invT = transpose(S2inv)
    left = _eigen_pairs(matmul(transpose(S1), S2invT, p), p)
    if right is None or left is None:
        return None
    left_by_lam = {lam: vec for lam, vec in left}
    Vmap = matmul(matmul(M1, PiR, p), S2inv, p)            # V D1 D2^{-1} (PiL V)^{-1}
    Wmap = matmul(matmul(transpose(M1), transpose(PiL), p), S2invT, p)
    Vs, Ws = [], []
    for lam, e in right:
        if lam not in left_by_lam:
            return None
        v = matvec(Vmap, e, p)
        w = matvec(Wmap, left_by_lam[lam], p)
        if not any(v) or not any(w):
            return None
        Vs.append(v)
        Ws.append(w)
    return Vs, Ws


def decode(key: dict, syn: Sequence[int], rng: random.Random,
           sketch_basis: Optional[Matrix] = None, rows: Optional[Matrix] = None,
           attempts: int = 3) -> Optional[Vector]:
    """Recover vec(E) of tensor rank R from its syndrome.

    ``sketch_basis`` (k x n) and ``rows`` (the parity-check rows matching
    ``syn``) default to the owner's P and H; the attacker passes the
    structure it found itself.  The eigenvalue step is randomised and is
    retried ``attempts`` times with fresh random pencils.
    """
    n, R, p = key["n"], key["R"], key["p"]
    P = key["P"] if sketch_basis is None else sketch_basis
    H = key["H"] if rows is None else rows
    k = len(P)
    sk = syn[: k * n * n]
    slices = [[[sk[(r * n + j) * n + l] for l in range(n)] for j in range(n)] for r in range(k)]
    for _ in range(attempts):
        rec = jennrich_from_slices(slices, R, p, rng)
        if rec is None:
            continue
        out = _complete(n, R, p, H, syn, rec)
        if out is not None:
            return out
    return None


def _complete(n: int, R: int, p: int, H: Matrix, syn: Sequence[int],
              rec: Tuple[Matrix, Matrix]) -> Optional[Vector]:
    """Given (v_a, w_a), solve the linear system for (u_a)."""
    Vs, Ws = rec
    # Linear system in U: column (a, i) of the system = H applied to e_i (x) v_a (x) w_a.
    cols = []
    for v, w in zip(Vs, Ws):
        for i in range(n):
            e = [0] * n
            e[i] = 1
            cols.append(matvec(H, expand(n, [e], [v], [w], p), p))
    system = transpose(cols)
    sol = solve(system, syn, p)
    if sol is None or sol[1] != 0:
        return None
    x = sol[0]
    U = [x[a * n:(a + 1) * n] for a in range(R)]
    return expand(n, U, Vs, Ws, p)


# ---------------------------------------------------------------------------
# Public masking and the linear-algebra attack on it
# ---------------------------------------------------------------------------

def mask_public(key: dict, rng: random.Random) -> Tuple[Matrix, Tuple[Matrix, Matrix, Matrix]]:
    """H_pub = S * H * (A1 (x) A2 (x) A3): row mixing plus a tensor-rank isometry.

    Row h of H becomes h x_1 A1 x_2 A2 x_3 A3 (as a tensor), so that
    H_pub vec(E') = S H vec(E) with E = E' x (A1^T, A2^T, A3^T) of the same
    tensor rank.
    """
    n, p = key["n"], key["p"]
    A = tuple(random_invertible(n, p, rng) for _ in range(3))
    At = tuple(transpose(a) for a in A)
    moved = [mode_transform(n, row, At[0], At[1], At[2], p) for row in key["H"]]
    m = len(moved)
    S = random_invertible(m, p, rng)
    return matmul(S, moved, p), A


def find_full_mode_sketch(n: int, H_pub: Matrix, p: int) -> Matrix:
    """Largest X subset F^n with X (x) F^n (x) F^n inside rowspace(H_pub).

    x (x) e_j (x) e_l lies in the row space iff N (x (x) e_j (x) e_l) = 0 for
    a basis N of the annihilator; that is linear in x for each (j, l).
    """
    N = nullspace(H_pub, n ** 3, p)          # annihilator of the row space
    eqs: Matrix = []
    for j in range(n):
        for l in range(n):
            for row in N:
                eqs.append([row[pos(n, i, j, l)] for i in range(n)])
            eqs, _ = rref(eqs, p, n)
            if len(eqs) == n:
                return []
    return nullspace(eqs, n, p)


def attacker_rows(n: int, H_pub: Matrix, X: Matrix, p: int) -> Tuple[Matrix, Matrix]:
    """Coefficients c with c^T H_pub = x_r (x) e_j (x) e_l, and those target rows.

    The attacker turns the public syndrome into the sketch values by
    s_sketch = C * s_pub.
    """
    targets = sketch_rows(n, X)
    HT = transpose(H_pub)
    m = len(H_pub)
    aug = [list(row) + [t[r] for t in targets] for r, row in enumerate(HT)]
    red, piv = rref(aug, p, m + len(targets))
    if any(c >= m for c in piv):
        raise ValueError("sketch row not in the public row space")
    coeffs = []
    for col in range(len(targets)):
        x = [0] * m
        for row, pc in zip(red, piv):
            x[pc] = row[m + col]
        coeffs.append(x)
    return coeffs, targets
