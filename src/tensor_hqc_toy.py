"""Toy tensor-rank HQC/RQC-style public-key encryption (T48).

Research prototype only. It exists to test whether a noise-based
(Alekhnovich / HQC / RQC-style) encryption scheme can be built on errors of
small *tensor* rank, and to measure how it breaks. It is NOT a secure scheme
and its parameters are toy sizes.

Ambient algebra
---------------
    A_n = F_2[X, Y, Z] / (f(X), f(Y), f(Z)),   deg f = n, f irreducible.

As an F_2-vector space A_n = F_2^{n x n x n}; the coefficient of
X^i Y^j Z^k is the tensor entry T[i, j, k] with the repository convention
pos(i, j, k) = (i * n + j) * n + k.  A_n is isomorphic to
F_{2^n} (x) F_{2^n} (x) F_{2^n}, so a product of rank-one tensors
a(X) b(Y) c(Z) is again rank one and

    tensor_rank(x * y) <= tensor_rank(x) * tensor_rank(y).

Representation: an element is a list of n*n ints; entry j*n+k is the
mode-1 fibre T[:, j, k] packed as an n-bit integer (bit i = T[i, j, k]),
i.e. an element of F_{2^n} = F_2[X]/f(X).

Scheme (HQC/RQC template with tensor-rank weights)
--------------------------------------------------
    KeyGen:  h <- A_n,  x, y <- rank-w tensors,  s = x + h*y
    Enc(m):  r1, r2 <- rank-wr tensors, e <- rank-we tensor
             u = r1 + h*r2,  v = G(m) + s*r2 + e
    Dec:     v + u*y = G(m) + x*r2 + r1*y + e   (characteristic 2)

G is a Gabidulin code of length n over F_{2^N}, N = n^2, applied to the
mode-1 slices.  Its rank metric is the rank of the n x n^2 mode-1
flattening, which is at most the tensor rank, so decryption succeeds when
2*w*wr + we <= (n - k) // 2.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Binary polynomials as Python ints
# ---------------------------------------------------------------------------


def clmul(a: int, b: int) -> int:
    """Carry-less product of two binary polynomials."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def pmod(a: int, f: int) -> int:
    """Remainder of a modulo f in F_2[x]."""
    df = f.bit_length() - 1
    while a.bit_length() - 1 >= df:
        a ^= f << (a.bit_length() - 1 - df)
    return a


def pgcd(a: int, b: int) -> int:
    while b:
        a, b = b, pmod(a, b)
    return a


def is_irreducible(f: int) -> bool:
    """Ben-Or irreducibility test over F_2."""
    d = f.bit_length() - 1
    if d < 1:
        return False
    xp = 2  # x
    for _ in range(d // 2):
        xp = pmod(clmul(xp, xp), f)  # x^(2^i) mod f
        if pgcd(f, xp ^ 2) != 1:
            return False
    return True


def find_irreducible(d: int) -> int:
    """Smallest (as an integer) irreducible binary polynomial of degree d."""
    for low in range(1, 1 << d, 2):
        f = (1 << d) | low
        if is_irreducible(f):
            return f
    raise ValueError("no irreducible polynomial found")


# ---------------------------------------------------------------------------
# Field F_{2^d} with log tables (small d) or generic arithmetic (large d)
# ---------------------------------------------------------------------------


class SmallField:
    """F_{2^n} for n <= 16 with exp/log tables."""

    def __init__(self, n: int):
        self.n = n
        self.f = find_irreducible(n)
        self.order = (1 << n) - 1
        for g in range(2, 1 << n):
            exp = [0] * (2 * self.order)
            x = 1
            ok = True
            for i in range(self.order):
                exp[i] = x
                x = pmod(clmul(x, g), self.f)
                if x == 1 and i < self.order - 1:
                    ok = False
                    break
            if ok:
                break
        for i in range(self.order, 2 * self.order):
            exp[i] = exp[i - self.order]
        log = [0] * (1 << n)
        for i in range(self.order):
            log[exp[i]] = i
        self.exp, self.log = exp, log

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]


class BigField:
    """F_{2^N} with generic carry-less arithmetic (used for Gabidulin)."""

    def __init__(self, N: int):
        self.N = N
        self.f = find_irreducible(N)

    def mul(self, a: int, b: int) -> int:
        return pmod(clmul(a, b), self.f)

    def sq(self, a: int) -> int:
        return self.mul(a, a)

    def frob(self, a: int, e: int) -> int:
        """a^(2^e) for e >= 0 (e taken modulo N)."""
        for _ in range(e % self.N):
            a = self.sq(a)
        return a

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError
        # a^(2^N - 2)
        r, base, e = 1, a, (1 << self.N) - 2
        while e:
            if e & 1:
                r = self.mul(r, base)
            base = self.sq(base)
            e >>= 1
        return r


# ---------------------------------------------------------------------------
# Rank over F_2
# ---------------------------------------------------------------------------


def gf2_rank(vectors: Sequence[int]) -> int:
    basis: Dict[int, int] = {}
    for v in vectors:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    return len(basis)


# ---------------------------------------------------------------------------
# The algebra A_n
# ---------------------------------------------------------------------------


class TensorAlgebra:
    def __init__(self, n: int):
        self.n = n
        self.F = SmallField(n)
        f = self.F.f
        self.taps = [i for i in range(n) if (f >> i) & 1]

    # -- construction -----------------------------------------------------
    def zero(self) -> List[int]:
        return [0] * (self.n * self.n)

    def random(self, rng: random.Random) -> List[int]:
        return [rng.getrandbits(self.n) for _ in range(self.n * self.n)]

    def rank_one(self, a: int, b: int, c: int) -> List[int]:
        """a(X) b(Y) c(Z) with a, b, c given as n-bit coefficient masks."""
        n = self.n
        out = self.zero()
        for j in range(n):
            if (b >> j) & 1:
                for k in range(n):
                    if (c >> k) & 1:
                        out[j * n + k] = a
        return out

    def random_rank(self, w: int, rng: random.Random) -> List[int]:
        """Sum of w random rank-one tensors with non-zero factors."""
        out = self.zero()
        top = 1 << self.n
        for _ in range(w):
            t = self.rank_one(rng.randrange(1, top), rng.randrange(1, top), rng.randrange(1, top))
            out = self.add(out, t)
        return out

    # -- arithmetic -------------------------------------------------------
    @staticmethod
    def add(a: Sequence[int], b: Sequence[int]) -> List[int]:
        return [x ^ y for x, y in zip(a, b)]

    def mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n, F = self.n, self.F
        L = 2 * n - 1
        prod = [[0] * L for _ in range(L)]
        nz_b = [(j, k, b[j * n + k]) for j in range(n) for k in range(n) if b[j * n + k]]
        for j in range(n):
            for k in range(n):
                av = a[j * n + k]
                if not av:
                    continue
                for jj, kk, bv in nz_b:
                    prod[j + jj][k + kk] ^= F.mul(av, bv)
        # reduce Y (first index) modulo f
        for d in range(L - 1, n - 1, -1):
            row = prod[d]
            if any(row):
                for t in self.taps:
                    tgt = prod[d - n + t]
                    for kk in range(L):
                        tgt[kk] ^= row[kk]
        # reduce Z (second index) modulo f
        out = self.zero()
        for j in range(n):
            row = prod[j]
            for d in range(L - 1, n - 1, -1):
                v = row[d]
                if v:
                    for t in self.taps:
                        row[d - n + t] ^= v
            for k in range(n):
                out[j * n + k] = row[k]
        return out

    # -- views ------------------------------------------------------------
    def to_bits(self, a: Sequence[int]) -> int:
        """Pack as an n^3-bit integer with bit pos(i, j, k) = (i*n + j)*n + k."""
        n = self.n
        out = 0
        for jk, v in enumerate(a):
            i = 0
            while v:
                if v & 1:
                    out |= 1 << (i * n * n + jk)
                v >>= 1
                i += 1
        return out

    def from_bits(self, bits: int) -> List[int]:
        n = self.n
        out = self.zero()
        nn = n * n
        for i in range(n):
            sl = (bits >> (i * nn)) & ((1 << nn) - 1)
            jk = 0
            while sl:
                if sl & 1:
                    out[jk] |= 1 << i
                sl >>= 1
                jk += 1
        return out

    def slices(self, a: Sequence[int]) -> List[int]:
        """Mode-1 slices T[i, :, :] as n^2-bit integers (bit j*n+k)."""
        n = self.n
        nn = n * n
        bits = self.to_bits(a)
        return [(bits >> (i * nn)) & ((1 << nn) - 1) for i in range(n)]

    def from_slices(self, sl: Sequence[int]) -> List[int]:
        nn = self.n * self.n
        bits = 0
        for i, s in enumerate(sl):
            bits |= s << (i * nn)
        return self.from_bits(bits)

    def flat_rank(self, a: Sequence[int], mode: int = 1) -> int:
        """Rank of the mode-`mode` flattening (n x n^2 matrix over F_2)."""
        n = self.n
        if mode == 1:
            return gf2_rank(a)
        bits = self.to_bits(a)
        rows = []
        for idx in range(n):
            r = 0
            p = 0
            for i in range(n):
                for o in range(n):
                    j, k = (idx, o) if mode == 2 else (o, idx)
                    if (bits >> ((i * n + j) * n + k)) & 1:
                        r |= 1 << p
                    p += 1
            rows.append(r)
        return gf2_rank(rows)


# ---------------------------------------------------------------------------
# Gabidulin code of length n over F_{2^N}
# ---------------------------------------------------------------------------


def _solve_kernel(rows: List[List[int]], ncols: int, K: BigField) -> Optional[List[int]]:
    """Return a non-zero kernel vector of the matrix `rows` over K, or None."""
    M = [r[:] for r in rows]
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        p = next((i for i in range(r, len(M)) if M[i][c]), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = K.inv(M[r][c])
        M[r] = [K.mul(inv, x) for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                fct = M[i][c]
                M[i] = [x ^ K.mul(fct, y) for x, y in zip(M[i], M[r])]
        piv_cols.append(c)
        r += 1
        if r == len(M):
            break
    free = [c for c in range(ncols) if c not in piv_cols]
    if not free:
        return None
    fc = free[0]
    vec = [0] * ncols
    vec[fc] = 1
    for i, pc in enumerate(piv_cols):
        vec[pc] = M[i][fc]  # characteristic 2: -x = x
    return vec


class Gabidulin:
    def __init__(self, n: int, k: int, N: int):
        if not 1 <= k < n <= N:
            raise ValueError("need 1 <= k < n <= N")
        self.n, self.k, self.N = n, k, N
        self.K = BigField(N)
        self.g = [1 << i for i in range(n)]  # x^i: F_2-linearly independent
        self.t = (n - k) // 2

    def lin_eval(self, coeffs: Sequence[int], z: int) -> int:
        """Evaluate the linearised polynomial sum_l coeffs[l] z^(2^l)."""
        K = self.K
        r, zp = 0, z
        for c in coeffs:
            if c:
                r ^= K.mul(c, zp)
            zp = K.sq(zp)
        return r

    def encode(self, msg: Sequence[int]) -> List[int]:
        return [self.lin_eval(msg, gi) for gi in self.g]

    def decode(self, r: Sequence[int]) -> Optional[List[int]]:
        """Welch-Berlekamp decoder (Loidreau 2006). Returns message or None."""
        K, n, k, t = self.K, self.n, self.k, self.t
        ncols = (t + 1) + (k + t)
        rows = []
        for i in range(n):
            row = []
            zp = r[i]
            for _ in range(t + 1):
                row.append(zp)
                zp = K.sq(zp)
            zp = self.g[i]
            for _ in range(k + t):
                row.append(zp)
                zp = K.sq(zp)
            rows.append(row)
        sol = _solve_kernel(rows, ncols, K)
        if sol is None:
            return None
        V, Np = sol[: t + 1], sol[t + 1:]
        if not any(V):
            return None
        dv = max(i for i, v in enumerate(V) if v)
        inv_top = K.inv(V[dv])
        P = [0] * k
        for l in range(k - 1, -1, -1):
            idx = dv + l
            acc = Np[idx] if idx < len(Np) else 0
            for i in range(dv):
                j = l + dv - i
                if j < k and P[j] and V[i]:
                    acc ^= K.mul(V[i], K.frob(P[j], i))
            P[l] = K.frob(K.mul(acc, inv_top), self.N - dv)
        # verify: re-encode and check rank of the error
        c = self.encode(P)
        err = [a ^ b for a, b in zip(r, c)]
        if gf2_rank(err) > t:
            return None
        return P


# ---------------------------------------------------------------------------
# The toy scheme
# ---------------------------------------------------------------------------


class TensorHQC:
    def __init__(self, n: int, k: int, w: int, wr: int, we: int):
        self.n, self.k, self.w, self.wr, self.we = n, k, w, wr, we
        self.A = TensorAlgebra(n)
        self.code = Gabidulin(n, k, n * n)

    @property
    def noise_bound(self) -> int:
        """Upper bound on the tensor rank of the decryption noise."""
        return 2 * self.w * self.wr + self.we

    def keygen(self, rng: random.Random):
        A = self.A
        h = A.random(rng)
        x = A.random_rank(self.w, rng)
        y = A.random_rank(self.w, rng)
        s = A.add(x, A.mul(h, y))
        return (h, s), (x, y)

    def encrypt(self, pk, msg: Sequence[int], rng: random.Random):
        A = self.A
        h, s = pk
        r1 = A.random_rank(self.wr, rng)
        r2 = A.random_rank(self.wr, rng)
        e = A.random_rank(self.we, rng)
        u = A.add(r1, A.mul(h, r2))
        cw = A.from_slices(self.code.encode(msg))
        v = A.add(A.add(cw, A.mul(s, r2)), e)
        return u, v

    def noise(self, ct, y) -> List[int]:
        """The tensor v + u*y - G(m) is not computable without m; this returns
        v + u*y, i.e. G(m) + noise, for diagnostics."""
        u, v = ct
        return self.A.add(v, self.A.mul(u, y))

    def decrypt(self, y, ct) -> Optional[List[int]]:
        return self.code.decode(self.A.slices(self.noise(ct, y)))

    def random_message(self, rng: random.Random) -> List[int]:
        return [rng.getrandbits(self.code.N) for _ in range(self.k)]


# ---------------------------------------------------------------------------
# Flattening key-recovery attack (support enumeration on mode-1 flattening)
# ---------------------------------------------------------------------------


def subspaces_dim1(n: int):
    for e in range(1, 1 << n):
        yield (e,)


class FlatteningKeyRecovery:
    """Find (x', y') with s = x' + h*y' and mode-1 flattening rank <= w.

    Enumerate column spaces E (of x') and F (of y'); for a fixed guess the
    problem is linear over F_2 with 2*w*n^2 unknowns and n^3 equations.
    Any solution is a working decryption key (Proposition 1 in docs/T48.md),
    whatever the tensor rank of x', y'.
    Implemented for w = 1 (subspaces are lines).
    """

    def __init__(self, A: TensorAlgebra, h: Sequence[int]):
        self.A = A
        n = A.n
        nn = n * n
        # mono[i][jk] = bits of h * X^i Y^j Z^k
        self.mono = []
        for i in range(n):
            row = []
            for jk in range(nn):
                e = A.zero()
                e[jk] = 1 << i
                row.append(A.to_bits(A.mul(h, e)))
            self.mono.append(row)

    def _x_cols(self, e: int) -> List[int]:
        n, nn = self.A.n, self.A.n * self.A.n
        cols = []
        for jk in range(nn):
            v = 0
            for i in range(n):
                if (e >> i) & 1:
                    v |= 1 << (i * nn + jk)
            cols.append(v)
        return cols

    def _y_cols(self, f: int) -> List[int]:
        n, nn = self.A.n, self.A.n * self.A.n
        cols = []
        for jk in range(nn):
            v = 0
            for i in range(n):
                if (f >> i) & 1:
                    v ^= self.mono[i][jk]
            cols.append(v)
        return cols

    @staticmethod
    def _solve(cols: List[int], target: int) -> Optional[int]:
        basis: Dict[int, Tuple[int, int]] = {}
        for idx, c in enumerate(cols):
            combo = 1 << idx
            while c:
                p = c.bit_length() - 1
                if p in basis:
                    bv, bc = basis[p]
                    c ^= bv
                    combo ^= bc
                else:
                    basis[p] = (c, combo)
                    break
        combo = 0
        t = target
        while t:
            p = t.bit_length() - 1
            if p not in basis:
                return None
            bv, bc = basis[p]
            t ^= bv
            combo ^= bc
        return combo

    def try_guess(self, e: int, f: int, s_bits: int):
        nn = self.A.n * self.A.n
        xc, yc = self._x_cols(e), self._y_cols(f)
        combo = self._solve(xc + yc, s_bits)
        if combo is None:
            return None
        x_bits = 0
        for jk in range(nn):
            if (combo >> jk) & 1:
                x_bits ^= xc[jk]
        y = self.A.zero()
        for jk in range(nn):
            if (combo >> (nn + jk)) & 1:
                y[jk] ^= f
        return self.A.from_bits(x_bits), y

    def run(self, s: Sequence[int], rng: random.Random, max_guesses: Optional[int] = None):
        """Random-order enumeration of (E, F); returns (x', y', guesses)."""
        n = self.A.n
        s_bits = self.A.to_bits(s)
        pairs = [(e, f) for e in range(1, 1 << n) for f in range(1, 1 << n)]
        rng.shuffle(pairs)
        for cnt, (e, f) in enumerate(pairs, 1):
            if max_guesses is not None and cnt > max_guesses:
                break
            res = self.try_guess(e, f, s_bits)
            if res is not None:
                return res[0], res[1], cnt
        return None
