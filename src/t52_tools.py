"""T52: tools for checking three further encryption ideas on TRSD (docs/T52.md).

* Idea 3 (rank preservers): products on n x n x n cubes -- the field product
  B (x) B (x) B, the "twisted" product with permuted axes of the second factor, and
  random linear maps; the generic support-guessing attack (Proposition D2) that works
  for ANY linear map y -> mu(h, y); the asymmetric "corner" regime.
* Idea 1 (layered cubic trapdoor): a toy layered ("matryoshka") cubic encryption
  over F_p masked by S, T, and the kernel/peeling attack of Proposition E.
* Idea 2 (commutative action on cubes): Diffie-Hellman with the torus
  (K*)^3 acting on F_p^{n^3}, K = F_{p^n}, plain and conjugated by a secret P, and
  the linear decomposition attack of Theorem F.

Coordinates follow the repository: pos(i, j, k) = (i * n + j) * n + k.
Standard library only.
"""

from __future__ import annotations

import random
from itertools import combinations_with_replacement, product
from typing import Dict, List, Optional, Sequence, Tuple

from src import tensor_noise_trapdoor as tnt
from src import tensor_sketch_decoder as tsd

Matrix = List[List[int]]
Vector = List[int]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def gaussian_binomial(n: int, k: int, q: int) -> int:
    if k < 0 or k > n:
        return 0
    num, den = 1, 1
    for i in range(k):
        num *= q ** (n - i) - 1
        den *= q ** (i + 1) - 1
    return num // den


def contain_probability(n: int, w: int, d: int, q: int) -> float:
    """Pr[a uniform d-dim subspace of F_q^n contains a fixed w-dim subspace]."""
    return gaussian_binomial(n - w, d - w, q) / gaussian_binomial(n, d, q)


def random_subspace(n: int, d: int, p: int, rng: random.Random) -> Matrix:
    while True:
        rows = [[rng.randrange(p) for _ in range(n)] for _ in range(d)]
        if d == 0 or tsd.rank(rows, p) == d:
            return rows


def permute_axes(vec: Sequence[int], n: int, perm: Tuple[int, int, int]) -> Vector:
    """out[idx] with mode t of out equal to mode perm[t] of vec."""
    out = [0] * (n ** 3)
    for i, j, k in product(range(n), repeat=3):
        src = (i, j, k)
        dst = [0, 0, 0]
        for t in range(3):
            dst[t] = src[perm[t]]
        out[tsd.pos(n, *dst)] = vec[tsd.pos(n, i, j, k)]
    return out


def mode_rank(vec: Sequence[int], n: int, mode: int, p: int) -> int:
    return tnt.flattening_rank(vec, n, mode, p)


# ---------------------------------------------------------------------------
# Idea 3: products on cubes and the generic attack D2
# ---------------------------------------------------------------------------

class CubeAlgebra:
    """B (x) B (x) B with B = F_p[X]/(f), f irreducible of degree n."""

    def __init__(self, n: int, p: int, rng: random.Random):
        self.n, self.p = n, p
        self.f = tnt.find_irreducible(n, p, rng)
        self.table = tnt._reduce_table(n, self.f, p)

    def mul(self, x: Sequence[int], y: Sequence[int]) -> Vector:
        return tnt.algebra_mul(x, y, self.n, self.f, self.p, self.table)

    def twisted_mul(self, x: Sequence[int], y: Sequence[int], perm=(1, 2, 0)) -> Vector:
        """mu(a1 a2 a3, b1 b2 b3) = (a1 b_perm[0]) (x) (a2 b_perm[1]) (x) (a3 b_perm[2])."""
        return self.mul(x, permute_axes(y, self.n, perm))

    def left_matrix_columns(self, h: Sequence[int], twisted: bool = False) -> List[Vector]:
        """Columns of y -> mu(h, y) (column idx = image of the idx-th unit tensor)."""
        N = self.n ** 3
        cols = []
        for idx in range(N):
            e = [0] * N
            e[idx] = 1
            cols.append(self.twisted_mul(h, e) if twisted else self.mul(h, e))
        return cols


def unbalanced_product(x: Sequence[int], y: Sequence[int], alg: CubeAlgebra) -> Vector:
    """Right-commutative but unbalanced: (a1 b1 b2) (x) (a2 b3) (x) a3 (Theorem D example)."""
    n, p = alg.n, alg.p
    # contract modes 1, 2 of y by the field product: Y[c, k] with c in B
    out = [0] * (n ** 3)
    # rank-one expansion over unit tensors (bilinear, so this is exact)
    for (i1, i2, i3), a in zip(product(range(n), repeat=3), x):
        if not a:
            continue
        for (j1, j2, j3), b in zip(product(range(n), repeat=3), y):
            if not b:
                continue
            e1 = [0] * n
            e1[i1] = 1
            u1 = [0] * n
            u1[j1] = 1
            u2 = [0] * n
            u2[j2] = 1
            f1 = _bmul(_bmul(e1, u1, alg), u2, alg)
            e2 = [0] * n
            e2[i2] = 1
            v3 = [0] * n
            v3[j3] = 1
            f2 = _bmul(e2, v3, alg)
            c = a * b % p
            for r in range(n):
                if f1[r]:
                    for s in range(n):
                        if f2[s]:
                            idx = tsd.pos(n, r, s, i3)
                            out[idx] = (out[idx] + c * f1[r] * f2[s]) % p
    return out


def _bmul(a: Sequence[int], b: Sequence[int], alg: CubeAlgebra) -> Vector:
    n, p = alg.n, alg.p
    full = [0] * (2 * n - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    full[i + j] = (full[i + j] + x * y) % p
    out = [0] * n
    for t, v in enumerate(full):
        if v:
            row = alg.table[t]
            for i in range(n):
                out[i] = (out[i] + v * row[i]) % p
    return out


def secret_with_mode_rank(n: int, w: int, p: int, rng: random.Random, mode: int = 0) -> Vector:
    """Uniform tensor in W (x) F^n (x) F^n (W uniform of dim w), placed in the given mode."""
    W = random_subspace(n, w, p, rng)
    while True:
        out = [0] * (n ** 3)
        # coefficient tensor c[t, a, b] uniform; x[i, j, k] = sum_t W[t][i] c[t, j', k']
        coeffs = [[rng.randrange(p) for _ in range(n * n)] for _ in range(w)]
        for i, j, k in product(range(n), repeat=3):
            ijk = (i, j, k)
            m = ijk[mode]
            rest = [ijk[t] for t in range(3) if t != mode]
            r = rest[0] * n + rest[1]
            out[tsd.pos(n, i, j, k)] = sum(W[t][m] * coeffs[t][r] for t in range(w)) % p
        if mode_rank(out, n, mode, p) == w:
            return out


# --- F_2 linear algebra on bitmasks (fast enough for n^3 <= 512) --------------

def to_mask(vec: Sequence[int]) -> int:
    m = 0
    for i, v in enumerate(vec):
        if v & 1:
            m |= 1 << i
    return m


def from_mask(m: int, N: int) -> Vector:
    return [(m >> i) & 1 for i in range(N)]


def solve_gf2(col_masks: Sequence[int], rhs_mask: int, N: int) -> Optional[Tuple[int, int]]:
    """Solve sum_j x_j col_j = rhs over F_2.  Returns (solution mask, nullity) or None."""
    u = len(col_masks)
    rows = []
    for r in range(N):
        row = 0
        for j, c in enumerate(col_masks):
            if (c >> r) & 1:
                row |= 1 << j
        if (rhs_mask >> r) & 1:
            row |= 1 << u
        rows.append(row)
    pivots = []
    rank = 0
    for c in range(u):
        bit = 1 << c
        piv = None
        for i in range(rank, N):
            if rows[i] & bit:
                piv = i
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        pr = rows[rank]
        for i in range(N):
            if i != rank and rows[i] & bit:
                rows[i] ^= pr
        pivots.append(c)
        rank += 1
    for i in range(rank, N):
        if rows[i] >> u & 1:
            return None
    sol = 0
    for i, c in enumerate(pivots):
        if rows[i] >> u & 1:
            sol |= 1 << c
    return sol, u - rank


def mode_basis_masks(W: Matrix, n: int, mode: int) -> List[int]:
    """Masks of the tensors w (x) e_a (x) e_b (w in mode `mode`) for w in W."""
    out = []
    for w in W:
        for a in range(n):
            for b in range(n):
                m = 0
                for i in range(n):
                    if w[i] & 1:
                        ijk = [a, b]
                        ijk.insert(mode, i)
                        m |= 1 << tsd.pos(n, *ijk)
                out.append(m)
    return out


def apply_linear_mask(cols: Sequence[int], vmask: int) -> int:
    out = 0
    j = 0
    while vmask:
        if vmask & 1:
            out ^= cols[j]
        vmask >>= 1
        j += 1
    return out


def d2_attack_gf2(n: int, L_cols: Sequence[int], s_mask: int, w_x: int, w_y: int,
                  d_x: int, d_y: int, rng: random.Random, max_trials: int,
                  mode_x: int = 0, mode_y: int = 0) -> Tuple[Optional[Tuple[Vector, Vector]], int]:
    """Proposition D2 over F_2: guess W_x, W_y of dims d_x, d_y; solve s = x + L y.

    Success = unique solution with mode ranks <= (w_x, w_y).  Returns (x, y), trials.
    """
    N = n ** 3
    for trial in range(1, max_trials + 1):
        Wx = random_subspace(n, d_x, 2, rng)
        Wy = random_subspace(n, d_y, 2, rng)
        bx = mode_basis_masks(Wx, n, mode_x)
        by = [apply_linear_mask(L_cols, m) for m in mode_basis_masks(Wy, n, mode_y)]
        res = solve_gf2(bx + by, s_mask, N)
        if res is None or res[1] != 0:
            continue
        sol = res[0]
        xm = 0
        for j, m in enumerate(bx):
            if sol >> j & 1:
                xm ^= m
        ym_basis = mode_basis_masks(Wy, n, mode_y)
        ym = 0
        for j, m in enumerate(ym_basis):
            if sol >> (len(bx) + j) & 1:
                ym ^= m
        x = from_mask(xm, N)
        y = from_mask(ym, N)
        if mode_rank(x, n, mode_x, 2) <= w_x and mode_rank(y, n, mode_y, 2) <= w_y:
            return (x, y), trial
    return None, max_trials


# ---------------------------------------------------------------------------
# Idea 1: layered ("matryoshka") cubic encryption and the peeling attack
# ---------------------------------------------------------------------------

Poly = Dict[Tuple[int, ...], int]   # exponent tuple -> coefficient


def monomials(k: int, deg: int) -> List[Tuple[int, ...]]:
    out = []
    for d in range(deg + 1):
        for combo in combinations_with_replacement(range(k), d):
            e = [0] * k
            for i in combo:
                e[i] += 1
            out.append(tuple(e))
    return out


def poly_eval(f: Poly, x: Sequence[int], p: int) -> int:
    s = 0
    for e, c in f.items():
        t = c
        for i, d in enumerate(e):
            if d:
                t = t * pow(x[i], d, p) % p
        s += t
    return s % p


def poly_add(f: Poly, g: Poly, p: int, cg: int = 1) -> Poly:
    out = dict(f)
    for e, c in g.items():
        out[e] = (out.get(e, 0) + cg * c) % p
    return {e: c for e, c in out.items() if c}


def poly_mul(f: Poly, g: Poly, p: int) -> Poly:
    out: Poly = {}
    for e1, c1 in f.items():
        for e2, c2 in g.items():
            e = tuple(a + b for a, b in zip(e1, e2))
            out[e] = (out.get(e, 0) + c1 * c2) % p
    return {e: c for e, c in out.items() if c}


def random_poly(vars_: Sequence[int], k: int, deg: int, p: int, rng: random.Random,
                min_deg: int = 0) -> Poly:
    """Random dense polynomial of degree <= deg in the variables vars_ (of k)."""
    out: Poly = {}
    for mono in monomials(len(vars_), deg):
        if sum(mono) < min_deg:
            continue
        e = [0] * k
        for v, d in zip(vars_, mono):
            e[v] = d
        c = rng.randrange(p)
        if c:
            out[tuple(e)] = c
    return out


def compose_linear(f: Poly, S: Matrix, p: int) -> Poly:
    """g(x) = f(S x) for a k x k matrix S."""
    k = len(S)
    lin = []
    for i in range(k):
        g: Poly = {}
        for j in range(k):
            if S[i][j]:
                e = [0] * k
                e[j] = 1
                g[tuple(e)] = S[i][j] % p
        lin.append(g)
    one = {tuple([0] * k): 1}
    out: Poly = {}
    for e, c in f.items():
        t = {tuple([0] * k): c}
        for i, d in enumerate(e):
            for _ in range(d):
                t = poly_mul(t, lin[i], p)
        out = poly_add(out, t, p)
    del one
    return out


def layered_keygen(p: int, layers: Sequence[int], rng: random.Random, extra: int = 1) -> dict:
    """Central map F: layer 1 dense cubic in its own variables (len + extra equations);
    layer i >= 2: sum_j c_j(z_<i) z_{i,j} + d(z_<i), c quadratic, d cubic (len + extra eqs).
    Public P(x) = T F(S x)."""
    k = sum(layers)
    blocks, start = [], 0
    for L in layers:
        blocks.append(list(range(start, start + L)))
        start += L
    F: List[Poly] = []
    sizes = []
    for li, blk in enumerate(blocks):
        cnt = len(blk) + extra
        sizes.append(cnt)
        prev = [v for b in blocks[:li] for v in b]
        for _ in range(cnt):
            if li == 0:
                F.append(random_poly(blk, k, 3, p, rng))
            else:
                f = random_poly(prev, k, 3, p, rng)
                for v in blk:
                    c = random_poly(prev, k, 2, p, rng)
                    e = [0] * k
                    e[v] = 1
                    f = poly_add(f, poly_mul(c, {tuple(e): 1}, p), p)
                F.append(f)
    m = len(F)
    S = tsd.random_invertible(k, p, rng)
    T = tsd.random_invertible(m, p, rng)
    FS = [compose_linear(f, S, p) for f in F]
    P = []
    for r in range(m):
        g: Poly = {}
        for t in range(m):
            if T[r][t]:
                g = poly_add(g, FS[t], p, T[r][t])
        P.append(g)
    return {"p": p, "k": k, "layers": list(layers), "sizes": sizes, "blocks": blocks,
            "F": F, "S": S, "T": T, "P": P}


def encrypt_layered(key: dict, x: Sequence[int]) -> Vector:
    return [poly_eval(f, x, key["p"]) for f in key["P"]]


def _solve_layers(p: int, k: int, eval_group, groups: Sequence[Sequence[int]],
                  coord_forms: Sequence[Matrix], targets) -> Optional[Vector]:
    """Generic layer-by-layer inversion used by owner and attacker.

    coord_forms[i]: rows = linear forms (in x) for the i-th layer coordinates; together
    they form an invertible k x k matrix Q (y = Q x).  eval_group(i, x) returns the values
    of the i-th group of polynomials at x; targets[i] are the ciphertext values.
    Layer 0 by exhaustive search, later layers by linear algebra (affine in new coords).
    """
    Q = [row for blk in coord_forms for row in blk]
    Qinv = tsd.inverse(Q, p)
    if Qinv is None:
        return None
    sizes = [len(b) for b in coord_forms]
    y: List[int] = []
    for li, sz in enumerate(sizes):
        rest = k - len(y) - sz

        def x_of(newvals):
            yy = y + list(newvals) + [0] * rest
            return tsd.matvec(Qinv, yy, p)
        tgt = targets[li]
        if li == 0:
            sols = [vals for vals in product(range(p), repeat=sz)
                    if eval_group(li, x_of(vals)) == tgt]
            if len(sols) != 1:
                return None
            y += list(sols[0])
        else:
            base = eval_group(li, x_of([0] * sz))
            rows_cols = []
            for t in range(sz):
                e = [0] * sz
                e[t] = 1
                val = eval_group(li, x_of(e))
                rows_cols.append([(a - b) % p for a, b in zip(val, base)])
            A = tsd.transpose(rows_cols)
            rhs = [(a - b) % p for a, b in zip(tgt, base)]
            res = tsd.solve(A, rhs, p)
            if res is None or res[1] != 0:
                return None
            y += res[0]
    return tsd.matvec(Qinv, y, p)


def owner_decrypt(key: dict, c: Sequence[int]) -> Optional[Vector]:
    p, k = key["p"], key["k"]
    Tinv = tsd.inverse(key["T"], p)
    z_target = tsd.matvec(Tinv, c, p)
    groups, start = [], 0
    for sz in key["sizes"]:
        groups.append(list(range(start, start + sz)))
        start += sz
    targets = [[z_target[i] for i in g] for g in groups]
    S = key["S"]
    coord_forms = [[S[v] for v in blk] for blk in key["blocks"]]

    def eval_group(li, x):
        z = tsd.matvec(S, x, p)
        return [poly_eval(key["F"][i], z, p) for i in groups[li]]
    return _solve_layers(p, k, eval_group, groups, coord_forms, targets)


def derivative_matrix(P: Sequence[Poly], v: Sequence[int], k: int, p: int,
                      monos2: Sequence[Tuple[int, ...]]) -> Matrix:
    """Rows = monomials of degree <= 2, columns = polynomials: coefficients of d_v P_l."""
    index = {e: i for i, e in enumerate(monos2)}
    cols = []
    for f in P:
        col = [0] * len(monos2)
        for e, c in f.items():
            for i, d in enumerate(e):
                if d and v[i]:
                    e2 = list(e)
                    e2[i] -= 1
                    j = index[tuple(e2)]
                    col[j] = (col[j] + c * d * v[i]) % p
        cols.append(col)
    return tsd.transpose(cols)


def directional_kernel(P: Sequence[Poly], lam_basis: Matrix, k: int, p: int,
                       monos2) -> Matrix:
    """Basis of {v : d_v (sum lam_l P_l) = 0 for every lam in lam_basis} (linear in v)."""
    rows = []
    for lam in lam_basis:
        g: Poly = {}
        for l, c in enumerate(lam):
            if c:
                g = poly_add(g, P[l], p, c)
        # d_v g = sum_i v_i d_i g: one row per monomial of degree <= 2, columns i
        index = {e: i for i, e in enumerate(monos2)}
        block = [[0] * k for _ in monos2]
        for e, c in g.items():
            for i, d in enumerate(e):
                if d:
                    e2 = list(e)
                    e2[i] -= 1
                    j = index[tuple(e2)]
                    block[j][i] = (block[j][i] + c * d) % p
        rows.extend(r for r in block if any(r))
    return tsd.nullspace(rows, k, p)


def span_intersection(A: Matrix, B: Matrix, n: int, p: int) -> Matrix:
    """Basis of span(A) cap span(B) (row spaces in F_p^n)."""
    if not A or not B:
        return []
    # a in A, b in B with sum alpha_i A_i - sum beta_j B_j = 0
    M = tsd.transpose([list(r) for r in A] + [[(-x) % p for x in r] for r in B])
    ker = tsd.nullspace(M, len(A) + len(B), p)
    out = []
    for z in ker:
        v = [0] * n
        for i, a in enumerate(A):
            if z[i]:
                v = [(x + z[i] * y) % p for x, y in zip(v, a)]
        out.append(v)
    if not out:
        return []
    red, _ = tsd.rref(out, p)
    return red


def peel_attack(P: Sequence[Poly], k: int, p: int, rng: random.Random,
                level_trials: int = 20000) -> Optional[dict]:
    """Proposition E: recover the flag of layers (L_i, V_i) from the public key only.

    At level i the attacker knows K_{i-1} (directions that kill layers < i); it samples
    v in K_{i-1}; if v also kills layer i, the system {lam : d_v(lam.P) = 0} grows
    beyond L_{i-1}.  Then K_i = {v : d_v f = 0 for f in L_i}.  When no vector of
    K_{i-1} is found within level_trials, the remaining polynomials form the last
    layer.  Returns the flag and the number of sampled vectors.
    """
    m = len(P)
    monos2 = monomials(k, 2)
    K = [[1 if i == j else 0 for i in range(k)] for j in range(k)]   # K_0 = F^k
    L_prev: Matrix = []
    flags = []
    trials = 0
    while len(K) > 0:
        found = None
        for _ in range(level_trials):
            trials += 1
            coeffs = [rng.randrange(p) for _ in K]
            v = [sum(c * row[i] for c, row in zip(coeffs, K)) % p for i in range(k)]
            if not any(v):
                continue
            D = derivative_matrix(P, v, k, p, monos2)
            ns = tsd.nullspace(D, m, p)
            dim_prev = len(L_prev)
            if len(ns) > dim_prev:
                # confirm with a second v from the same candidate kernel later
                found = (v, ns)
                break
        if found is None:
            # nothing in K_{i-1} kills a further layer: the rest is the last layer
            flags.append({"L": [[1 if i == j else 0 for i in range(m)] for j in range(m)], "K": []})
            break
        v, ns = found
        # the new space can be larger than L_i if v kills more layers; intersect with
        # spaces from further random kernel vectors of the candidate until stable
        L_new = tsd.rref(ns, p)[0]
        Kc = directional_kernel(P, L_new, k, p, monos2)
        for _ in range(3):
            # a second vector from the kernel of the candidate layer, then re-derive
            if not Kc:
                break
            coeffs = [rng.randrange(p) for _ in Kc]
            v2 = [sum(c * row[i] for c, row in zip(coeffs, Kc)) % p for i in range(k)]
            ns2 = tsd.nullspace(derivative_matrix(P, v2, k, p, monos2), m, p)
            L_new = span_intersection(L_new, ns2, m, p) if ns2 else L_new
            Kc = directional_kernel(P, L_new, k, p, monos2)
        flags.append({"L": L_new, "K": Kc})
        L_prev = L_new
        K = Kc
        if len(L_new) >= m:
            break
    return {"flags": flags, "trials": trials}


def attacker_decrypt(P: Sequence[Poly], flag: dict, k: int, p: int,
                     c: Sequence[int]) -> Optional[Vector]:
    """Invert with the recovered flag exactly as the owner would."""
    flags = flag["flags"]
    # layer coordinates: forms that vanish on K_i but not on K_{i-1}
    forms: List[Matrix] = []
    acc: Matrix = []
    for fl in flags:
        ann = tsd.nullspace(fl["K"], k, p) if fl["K"] else [[1 if i == j else 0 for i in range(k)] for j in range(k)]
        new = []
        for row in ann:
            if tsd.rank(acc + new + [row], p) > len(acc) + len(new):
                new.append(row)
        forms.append(new)
        acc += new
    if len(acc) != k:
        return None
    # polynomial groups: L_i modulo L_{i-1} (complement basis)
    groups: List[Matrix] = []
    accL: Matrix = []
    for fl in flags:
        new = []
        for row in fl["L"]:
            if tsd.rank(accL + new + [row], p) > len(accL) + len(new):
                new.append(row)
        groups.append(new)
        accL += new
    keep = [i for i, f in enumerate(forms) if f]
    forms = [forms[i] for i in keep]
    groups_all = groups
    # merge polynomial groups so that group i uses L_i (all polys up to layer i)
    cum: List[Matrix] = []
    s: Matrix = []
    for g in groups_all:
        s = s + g
        cum.append(list(s))
    cum = [cum[i] for i in keep]

    def eval_group(li, x):
        vals = [poly_eval(f, x, p) for f in P]
        return [sum(l * v for l, v in zip(lam, vals)) % p for lam in cum[li]]
    targets = [[sum(l * v for l, v in zip(lam, c)) % p for lam in cum[li]] for li in range(len(cum))]
    return _solve_layers(p, k, eval_group, None, forms, targets)


# ---------------------------------------------------------------------------
# Idea 2: commutative torus action on cubes and the linear decomposition attack
# ---------------------------------------------------------------------------

def field_mult_matrix(a: Sequence[int], n: int, f: Sequence[int], p: int, table: Matrix) -> Matrix:
    """n x n matrix M_a with M_a b = a * b in F_p[X]/(f) (column convention)."""
    cols = []
    for j in range(n):
        e = [0] * n
        e[j] = 1
        full = [0] * (2 * n - 1)
        for i, x in enumerate(a):
            if x:
                full[i + j] = (full[i + j] + x) % p
        out = [0] * n
        for t, v in enumerate(full):
            if v:
                for i in range(n):
                    out[i] = (out[i] + v * table[t][i]) % p
        cols.append(out)
    return tsd.transpose(cols)


def kron3(A: Matrix, B: Matrix, C: Matrix, p: int) -> Matrix:
    n = len(A)
    N = n ** 3
    M = [[0] * N for _ in range(N)]
    for i, j, k in product(range(n), repeat=3):
        r = tsd.pos(n, i, j, k)
        for a, b, c in product(range(n), repeat=3):
            v = A[i][a] * B[j][b] % p * C[k][c] % p
            if v:
                M[r][tsd.pos(n, a, b, c)] = v
    return M


def random_torus_element(n: int, f, p: int, table, rng: random.Random) -> Matrix:
    mats = []
    for _ in range(3):
        while True:
            a = [rng.randrange(p) for _ in range(n)]
            if any(a):
                break
        mats.append(field_mult_matrix(a, n, f, p, table))
    return kron3(mats[0], mats[1], mats[2], p)


def matpow(M: Matrix, e: int, p: int) -> Matrix:
    N = len(M)
    R = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    B = M
    while e:
        if e & 1:
            R = tsd.matmul(R, B, p)
        B = tsd.matmul(B, B, p)
        e >>= 1
    return R


def linear_decomposition_attack(samples: Sequence[Matrix], T0: Sequence[int], TA: Sequence[int],
                                TB: Sequence[int], p: int) -> Optional[Vector]:
    """Theorem F: find X in span(samples) with X T0 = TA; return X TB (= shared key)."""
    imgs = [tsd.matvec(g, T0, p) for g in samples]
    A = tsd.transpose(imgs)
    res = tsd.solve(A, list(TA), p)
    if res is None:
        return None
    c = res[0]
    out = [0] * len(T0)
    for ci, g in zip(c, samples):
        if ci:
            gv = tsd.matvec(g, TB, p)
            out = [(x + ci * y) % p for x, y in zip(out, gv)]
    return out
