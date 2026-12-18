"""
T14: exact check of the Support Minors linearization heuristic of T13.

T13 prices the hybrid Koszul + Support Minors attack with the heuristic of
Bardet et al. (ASIACRYPT 2020, Sec. 3.3).  For a pencil

    M(x) = M_0 + x_1 M_1 + ... + x_K M_K,   M_i an m x n matrix over F_q,

target rank r, and degree b, the degree-b linearization of the r-minors of
M(x) has

    C_b = C(n, r) * C(K + b, b)

unknowns (each r-minor times each degree-b monomial in x_1..x_K), and T13
bounds the number of independent equations by the closed formula

    A_b = sum_{i=1}^b (-1)^(i+1) C(n, r+i) C(m+i-1, i) C(K+b-i, b-i).

T13 declares the linearization closed at the first b with A_b >= C_b - 1.

A_b is a statement about the rank of the space spanned by the r-minors of a
*generic* pencil, so the heuristic predicts

    dim span r-minors(M(x)) <= A_r for a generic pencil,

and that the degree-b linearization matrix has rank A_b.

In TRSD every M_i is a Koszul flattening K_p(T_i) of a symmetric tensor from
the measurement kernel, so the pencil is far from generic.  This module
measures over a finite field, with no heuristics:

  1. the exact rank of K_p(T) for generic, symmetric and rank-1 tensors;
  2. ``minors_rank``: the exact rank of the span of the r-minors of M(x),
     which is the quantity A_b bounds from above;
  3. ``minor_ideal_rank``: the exact rank of the degree-b linearization
     matrix (each r-minor times every degree-b monomial), which is the number
     of independent linearized equations, against A_b and C_b - 1;
  4. the exact linearization degree (first b with rank >= C_b - 1) against
     ``sm_linearization_degree`` of T13, for a generic pencil and for the
     TRSD Koszul pencil of the same shape.

Requirements: Python >= 3.8, standard library only.

Usage:
    python3 -m experiments.t14_linearization_dimensions
"""

from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb
import random

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree


# ------------------------------------------------------------ field arithmetic

def _gf4_mul(a, b):
    al, ah = a & 1, a >> 1
    bl, bh = b & 1, b >> 1
    low = (al & bl) ^ (ah & bh)
    high = (al & bh) ^ (ah & bl) ^ (ah & bh)
    return low | (high << 1)


GF4_MUL = [[_gf4_mul(a, b) for b in range(4)] for a in range(4)]
GF4_INV = [0] + [next(b for b in range(1, 4) if _gf4_mul(a, b) == 1) for a in range(1, 4)]


class Field:
    """F_4 (q == 4) or a prime field F_q.  Elements are stored as integers."""

    def __init__(self, q):
        self.q = q
        if q == 4:
            self.mul = lambda a, b: GF4_MUL[a][b]
            self.add = lambda a, b: a ^ b
            self.sub = lambda a, b: a ^ b
            self.neg = lambda a: a
            self.inv = lambda a: GF4_INV[a]
        elif q > 1 and all(q % d for d in range(2, q)):
            self.mul = lambda a, b: a * b % q
            self.add = lambda a, b: (a + b) % q
            self.sub = lambda a, b: (a - b) % q
            self.neg = lambda a: (-a) % q
            self.inv = lambda a: pow(a, -1, q)
        else:
            raise ValueError("supported fields: F_4 and prime fields")

    def rank(self, rows, ncols):
        """Rank over F_q of the matrix whose rows are given as lists."""
        if not rows:
            return 0
        a = [list(row) for row in rows]
        nrows = len(a)
        rank = 0
        col = 0
        while col < ncols and rank < nrows:
            pivot = None
            for r in range(rank, nrows):
                if a[r][col]:
                    pivot = r
                    break
            if pivot is None:
                col += 1
                continue
            a[rank], a[pivot] = a[pivot], a[rank]
            inv = self.inv(a[rank][col])
            if inv != 1:
                a[rank] = [self.mul(x, inv) for x in a[rank]]
            head = a[rank]
            for r in range(nrows):
                if r != rank and a[r][col]:
                    f = a[r][col]
                    row = a[r]
                    for j in range(col, ncols):
                        if head[j]:
                            row[j] = self.sub(row[j], self.mul(f, head[j]))
            rank += 1
            col += 1
        return rank


# ------------------------------------------------------------ Koszul flattening

def _parity(perm):
    inv = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inv += 1
    return 1 if inv % 2 == 0 else -1


def koszul_sparse(n, p):
    """
    Sparse form of the linear map K_p: F_q^(n x n x n) -> matrices.

    Rows are (A, i) with A a p-subset of {0..n-1} in lexicographic order and
    i in {0..n-1}; columns are (B, k) with B a (p+1)-subset.  For A <= B \\ {k}

        K_p(T)[(A, i), (B, k)] = sum_{sigma: A -> B \\ {k}} sgn(sigma)
                                 * sum_{a in A} T[i, a, sigma(a)]

    For p = 0 the entry is T[i, k, k].  Returns (nrows, ncols, terms) with each
    term (row, col, flat tensor index, sign); the flat index follows the order
    (i * n + j) * n + k of the project model.
    """
    if p < 0 or p >= n:
        raise ValueError("p must satisfy 0 <= p < n")
    row_sets = list(combinations(range(n), p))
    col_sets = list(combinations(range(n), p + 1))
    nrows = len(row_sets) * n
    ncols = len(col_sets) * n
    terms = []
    for ri, a in enumerate(row_sets):
        for ci, b in enumerate(col_sets):
            if not set(a) <= set(b):
                continue
            for k in b:
                if p == 0:
                    for i in range(n):
                        terms.append((ri * n + i, ci * n + k, (i * n + k) * n + k, 1))
                    continue
                rest = tuple(x for x in b if x != k)
                for sigma in permutations(rest):
                    sign = _parity(sigma)
                    for pos in range(p):
                        for i in range(n):
                            terms.append(
                                (ri * n + i, ci * n + k, (i * n + a[pos]) * n + sigma[pos], sign)
                            )
    return nrows, ncols, terms


def koszul_numeric(t, n, p, fld):
    """K_p(T) of a numeric tensor (flattened, k changing fastest)."""
    nrows, ncols, terms = koszul_sparse(n, p)
    mat = [[0] * ncols for _ in range(nrows)]
    for row, col, idx, sign in terms:
        if sign == 1:
            mat[row][col] = fld.add(mat[row][col], t[idx])
        else:
            mat[row][col] = fld.sub(mat[row][col], t[idx])
    return mat, nrows, ncols


def tensor_rank1(n, u, v, w, fld):
    """T[i, j, k] = u_i v_j w_k, flattened with k fastest."""
    out = []
    for i in range(n):
        for j in range(n):
            uv = fld.mul(u[i], v[j])
            for k in range(n):
                out.append(fld.mul(uv, w[k]))
    return out


def expand_terms(n, terms, fld):
    """Tensor sum_a u_a x v_a x w_a of a CP witness."""
    out = [0] * (n ** 3)
    for u, v, w in terms:
        for i in range(n):
            for j in range(n):
                uv = fld.mul(u[i], v[j])
                if not uv:
                    continue
                base = (i * n + j) * n
                for k in range(n):
                    out[base + k] = fld.add(out[base + k], fld.mul(uv, w[k]))
    return out


def symmetric_random_tensor(n, fld, rng):
    """Generic symmetric tensor of shape n x n x n."""
    T = [0] * (n ** 3)
    for i in range(n):
        for j in range(i, n):
            for k in range(j, n):
                val = rng.randrange(fld.q)
                if val:
                    for perm in set(permutations((i, j, k))):
                        T[(perm[0] * n + perm[1]) * n + perm[2]] = val
    return T


def generic_tensor(n, fld, rng):
    """Fully generic (not necessarily symmetric) tensor of shape n x n x n."""
    return [rng.randrange(fld.q) for _ in range(n ** 3)]


# ---------------------------------------------- Support Minors coefficient rank

def _monomials(k_vars, degree):
    """Exponent tuples of length k_vars with sum exactly ``degree``."""
    if k_vars == 0:
        return [()] if degree == 0 else []
    out = []

    def rec(idx, left, acc):
        if idx == k_vars - 1:
            out.append(tuple(acc + [left]))
            return
        for e in range(left + 1):
            rec(idx + 1, left - e, acc + [e])

    rec(0, degree, [])
    return out


def linearization_bound(m, n, r, k_vars, b):
    """A_b of T13 (Bardet et al. 2020, Sec. 3.3), verbatim."""
    total = 0
    for i in range(1, b + 1):
        if r + i > n:
            break
        term = comb(n, r + i) * comb(m + i - 1, i) * comb(k_vars + b - i, b - i)
        total += term if i % 2 == 1 else -term
    return total


def _minor_polynomials(fld, mats, r):
    """
    The r-minors of M(x) = mats[0] + sum_{k>=1} x_k mats[k] as dicts
    exponent tuple (length k_vars) -> value.
    """
    k_vars = len(mats) - 1
    m = len(mats[0])
    n = len(mats[0][0])
    out = []
    for rs in combinations(range(m), r):
        for cs in combinations(range(n), r):
            cells = [
                [
                    [(k, mats[k][rs[i]][cs[j]]) for k in range(k_vars + 1) if mats[k][rs[i]][cs[j]]]
                    for j in range(r)
                ]
                for i in range(r)
            ]
            poly = {}
            for perm in permutations(range(r)):
                sign = _parity(perm)
                cur = {tuple([0] * k_vars): 1}
                for i in range(r):
                    cell = cells[i][perm[i]]
                    if not cell:
                        cur = {}
                        break
                    nxt = {}
                    for mono, coef in cur.items():
                        for k, val in cell:
                            if k == 0:
                                new = mono
                            else:
                                new = list(mono)
                                new[k - 1] += 1
                                new = tuple(new)
                            nxt[new] = fld.add(nxt.get(new, 0), fld.mul(coef, val))
                    cur = {mono: c for mono, c in nxt.items() if c}
                    if not cur:
                        break
                for mono, coef in cur.items():
                    poly[mono] = fld.add(poly.get(mono, 0), coef if sign == 1 else fld.neg(coef))
            out.append({mono: c for mono, c in poly.items() if c})
    return out


def minors_rank(fld, mats, r):
    """
    Exact rank of the space spanned by the r-minors of the pencil M(x).

    The r-minors are expanded as polynomials in x_1..x_K of total degree <= r;
    the rank of their coefficient matrix (rows: monomials of degree <= r,
    columns: the C(m, r) * C(n, r) minors) is the dimension that A_b of T13
    bounds from above for a generic pencil.

    Returns (rank, number of minors).
    """
    k_vars = len(mats) - 1
    basis = []
    for d in range(r + 1):
        basis.extend(_monomials(k_vars, d))
    pos = {mono: i for i, mono in enumerate(basis)}
    polys = _minor_polynomials(fld, mats, r)
    cols = []
    for poly in polys:
        col = [0] * len(basis)
        for mono, coef in poly.items():
            col[pos[mono]] = coef
        cols.append(col)
    rows = [list(row) for row in zip(*cols)] if cols else []
    return fld.rank(rows, len(cols)), len(cols)


def minor_ideal_rank(fld, mats, r, b):
    """
    Exact rank of the degree-b linearization matrix.

    Columns are the coefficient vectors of (r-minor) * (degree-b monomial in
    x_1..x_K) in the monomial basis of total degree <= r + b.  The rank is the
    number of independent linearized equations of the Support Minors system.

    Returns (rank, C_b) with C_b = C(n, r) * C(K + b, b), K = k_vars.
    """
    k_vars = len(mats) - 1
    n = len(mats[0][0])
    basis = []
    for d in range(r + b + 1):
        basis.extend(_monomials(k_vars, d))
    pos = {mono: i for i, mono in enumerate(basis)}
    b_monomials = _monomials(k_vars, b)
    polys = _minor_polynomials(fld, mats, r)
    cols = []
    for poly in polys:
        for bmono in b_monomials:
            col = [0] * len(basis)
            for mono, coef in poly.items():
                new = tuple(x + y for x, y in zip(mono, bmono))
                col[pos[new]] = fld.add(col[pos[new]], coef)
            if any(col):
                cols.append(col)
    rows = [list(row) for row in zip(*cols)] if cols else []
    return fld.rank(rows, len(cols)), comb(n, r) * comb(k_vars + b, b)


@dataclass(frozen=True)
class DegreeRow:
    b: int
    rank: int
    c_b: int
    a_b: int
    t13_degree: int | None


def measure_pencil(fld, mats, r, max_b=3):
    """Rank history of the degree-b linearization for b = 1..max_b."""
    m = len(mats[0])
    n = len(mats[0][0])
    k_vars = len(mats) - 1
    t13 = sm_linearization_degree(m, n, k_vars, r, max_b=max_b)
    out = []
    for b in range(1, max_b + 1):
        rank, c_b = minor_ideal_rank(fld, mats, r, b)
        out.append(
            DegreeRow(
                b=b,
                rank=rank,
                c_b=c_b,
                a_b=linearization_bound(m, n, r, k_vars, b),
                t13_degree=t13,
            )
        )
    return out


def exact_degree(history):
    """First b with rank >= C_b - 1, or None."""
    for row in history:
        if row.rank >= row.c_b - 1:
            return row.b
    return None


# ------------------------------------------------------------------ TRSD pencils

def trsd_pencil(n, p, k_vars, fld, rng):
    """
    Pencil of Koszul flattenings of generic symmetric tensors:
    mats[0] = K_p(T_0), mats[k] = K_p(T_k) for k = 1..k_vars.
    """
    mats = []
    for _ in range(k_vars + 1):
        T = symmetric_random_tensor(n, fld, rng)
        mat, _, _ = koszul_numeric(T, n, p, fld)
        mats.append(mat)
    return mats


def generic_pencil(m, n, k_vars, fld, rng):
    """m x n pencil with k_vars + 1 independent generic matrices."""
    return [
        [[rng.randrange(fld.q) for _ in range(n)] for _ in range(m)]
        for _ in range(k_vars + 1)
    ]


# ------------------------------------------------------------------ driver

def _fmt(name, rows, exact):
    lines = [name]
    for row in rows:
        lines.append(
            "    b=%d  rank=%d  A_b=%d  C_b=%d  rank>=C_b-1: %s  t13_degree=%s"
            % (row.b, row.rank, row.a_b, row.c_b, row.rank >= row.c_b - 1, row.t13_degree)
        )
    lines.append("    exact linearization degree: %s" % exact)
    return "\n".join(lines)


def run_tables() -> None:
    """
    Small instances on which the linearization rank is computable exactly.

    Every row prints the exact rank of the degree-b linearization matrix next
    to the heuristic A_b of T13 and the unknown count C_b.  The generic pencil
    is the control: on it the heuristic should be sharp.
    """
    fld = Field(7)
    print("Field F_7, rng = random.Random(2026)")
    print()
    print("== generic pencils (control for the Bardet et al. heuristic) ==")
    for (m, n, r, k_vars) in [(2, 3, 1, 2), (3, 4, 2, 1), (3, 4, 2, 2)]:
        rng = random.Random(2026)
        mats = generic_pencil(m, n, k_vars, fld, rng)
        rows = measure_pencil(fld, mats, r, max_b=3)
        print(_fmt("generic m=%d n=%d r=%d K=%d" % (m, n, r, k_vars), rows, exact_degree(rows)))
    print()
    print("== Koszul flattening pencils (TRSD structure) ==")
    for (n, p, r) in [(3, 1, 2), (3, 1, 3), (3, 1, 4)]:
        rng = random.Random(2026)
        mats = trsd_pencil(n, p, 1, fld, rng)
        rows = measure_pencil(fld, mats, r, max_b=3)
        m_rows = len(mats[0])
        n_cols = len(mats[0][0])
        spec = koszul_spec(n)
        print(
            _fmt(
                "TRSD K_p n=%d p=%d r=%d K=1 (%dx%d, step=%d, r_kosz_max=%d)"
                % (n, p, r, m_rows, n_cols, spec.step, spec.r_kosz_max),
                rows,
                exact_degree(rows),
            )
        )


if __name__ == "__main__":
    run_tables()
