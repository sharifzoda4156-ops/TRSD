"""
T17: Structural algebraic analysis of the direct cubic TRSD system.

Explains the gap between naive semi-regular d_Bardet and measured d_F4 observed in T16
by isolating four distinct algebraic mechanisms:
  1. Trilinearity / positive-dimensional components at infinity (M0 -> M2):
     The top homogeneous part vanishes on {u'=0}, {v'=0}, and {w=0}; the trigraded
     Hilbert series H_tri(z_u, z_v, z_w) accurately predicts d_F4 for R = 1.
  2. Block-additive structure T = sum_{a<R} u_a (x) v_a (x) w_a (M2 -> M3):
     Cross-block monomials u_{a,i} v_{b,j} w_{c,k} (a != b or a != c) are absent,
     reducing the degree-3 monomial space by a factor R^2.
  3. Tensor-coordinate factorization and gauge-induced degree drop (M3 -> M4):
     In the gauge u_{a,0} = v_{a,0} = 1, the n^3 tensor coordinates partition into
       D_3 = (n - 1)^2 * n  cubic coordinates (i >= 1, j >= 1),
       D_2 = 2 * (n - 1) * n quadratic coordinates ((i=0,j>=1) or (i>=1,j=0)),
       D_1 = n               linear coordinates (i = 0, j = 0).
     Whenever m > D_3, Gaussian elimination on rows of A deterministically produces
     m_2 = min(m - D_3, D_2) quadratic equations (and m_1 = max(0, m - D_3 - D_2)
     linear equations), explaining the extra drop from M3 to M4 and identifying a
     new corridor boundary m <= D_3 (which is non-empty starting at n = 8, R = 16).
  4. Undercomplete regime artifact in T16 (R <= n vs overcomplete R > n):
     All 9 completed points in T16 had R <= n; at m = n^3, R <= n gives d_F4 ~ R + 1,
     whereas crossing to overcomplete R > n causes an immediate complexity jump.

Requirements:
  - Python >= 3.10 standard library for all analytical tables, gauge reduction,
    ablation generators, and unit tests.
  - Optional external binaries (--msolve, --singular) to reproduce F4 / Hilbert runs.

Run (stdlib analytical mode):
    python3 -m experiments.t17_structural_algebraic_analysis

Run (full mode with msolve and Singular):
    python3 -m experiments.t17_structural_algebraic_analysis --msolve /path/to/msolve --singular /path/to/Singular
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import random
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.t13_hybrid_support_minors import witness_dof
from experiments.t16_cubic_dreg import (
    DEFAULT_Q,
    DEFAULT_SEED,
    bardet_dreg,
    evaluate_instance,
    make_instance,
    run_msolve,
)


# --------------------------------------------------------------------------- #
# 1. Gauge-induced degree layer theorem and exact row reduction on A
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DegreeLayers:
    n: int
    m: int
    d3_cap: int
    d2_cap: int
    d1_cap: int
    m3: int
    m2: int
    m1: int
    m2_single_mode: int


def degree_layer_counts(n: int, m: int) -> DegreeLayers:
    """
    Partition the m generic linear measurements into degree layers induced by
    the gauge u_{a,0} = v_{a,0} = 1:
      D_3 = (n - 1)^2 * n   (cubic: i >= 1, j >= 1, k >= 0)
      D_2 = 2 * (n - 1) * n (quadratic: (i=0,j>=1) or (i>=1,j=0))
      D_1 = n               (linear in w: i = 0, j = 0)
    Also counts equations free of u' (or free of v') when m > D_3 + (n - 1) * n.
    """
    if n < 2 or m < 0 or m > n**3:
        raise ValueError("require n >= 2 and 0 <= m <= n^3")
    d3 = (n - 1) ** 2 * n
    d2 = 2 * (n - 1) * n
    d1 = n
    assert d3 + d2 + d1 == n**3
    m3 = min(m, d3)
    rem = max(0, m - d3)
    m2 = min(rem, d2)
    m1 = max(0, rem - d2)
    m2_single = max(0, m - (d3 + (n - 1) * n))
    return DegreeLayers(
        n=n,
        m=m,
        d3_cap=d3,
        d2_cap=d2,
        d1_cap=d1,
        m3=m3,
        m2=m2,
        m1=m1,
        m2_single_mode=m2_single,
    )


def degree_layer_col_order(n: int) -> List[int]:
    """Column permutation ordering degree-3 coordinates first, then degree-2, then degree-1."""
    d3, d2u, d2v, d1 = [], [], [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                idx = (i * n + j) * n + k
                if i > 0 and j > 0:
                    d3.append(idx)
                elif i > 0 and j == 0:
                    d2u.append(idx)
                elif i == 0 and j > 0:
                    d2v.append(idx)
                else:
                    d1.append(idx)
    return d3 + d2u + d2v + d1


def gaussian_layer_reduce(
    matrix: Sequence[Sequence[int]], rhs: Sequence[int], q: int, n: int
) -> Tuple[List[List[int]], List[int]]:
    """
    Perform exact Gaussian elimination on rows of A over prime field F_q,
    eliminating degree-3 tensor coordinates first, then degree-2, then degree-1.
    Preserves the exact solution set of A * vec(T) = y.
    """
    col_order = degree_layer_col_order(n)
    m = len(matrix)
    ncols = n**3
    rows = [[matrix[r][c] % q for c in col_order] + [rhs[r] % q] for r in range(m)]
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, m) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c], -1, q)
        prow = [(x * inv) % q for x in rows[r]]
        rows[r] = prow
        for i in range(m):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [(a - f * b) % q for a, b in zip(rows[i], prow)]
        r += 1
        if r == m:
            break
    inv_order = [0] * ncols
    for pos, orig in enumerate(col_order):
        inv_order[orig] = pos
    red_a = [[row[inv_order[c]] for c in range(ncols)] for row in rows]
    red_y = [row[-1] for row in rows]
    return red_a, red_y


def build_polys_from_ay(
    n: int, rank: int, matrix: Sequence[Sequence[int]], rhs: Sequence[int], q: int
) -> Tuple[List[str], List[str], List[int]]:
    """Build gauge-fixed TRSD polynomials and their total degrees from (A, y)."""
    names: List[str] = []
    u: List[List[Optional[str]]] = [[None] * n for _ in range(rank)]
    v: List[List[Optional[str]]] = [[None] * n for _ in range(rank)]
    w: List[List[str]] = [[""] * n for _ in range(rank)]
    for a in range(rank):
        for i in range(1, n):
            u[a][i] = f"u{a}_{i}"
            names.append(f"u{a}_{i}")
        for i in range(1, n):
            v[a][i] = f"v{a}_{i}"
            names.append(f"v{a}_{i}")
        for i in range(n):
            w[a][i] = f"w{a}_{i}"
            names.append(f"w{a}_{i}")

    polys: List[str] = []
    degrees: List[int] = []
    for r in range(len(matrix)):
        terms: Dict[Tuple[str, ...], int] = {}
        row = matrix[r]
        for a in range(rank):
            for i in range(n):
                ui = u[a][i]
                for j in range(n):
                    vj = v[a][j]
                    base = (i * n + j) * n
                    for k in range(n):
                        c = row[base + k] % q
                        if not c:
                            continue
                        mon = tuple(sorted(x for x in (ui, vj, w[a][k]) if x is not None))
                        terms[mon] = (terms.get(mon, 0) + c) % q
        maxd = max((len(mon) for mon, c in terms.items() if c), default=0)
        degrees.append(maxd)
        parts = [
            str(c) + ("*" + "*".join(mon) if mon else "")
            for mon, c in terms.items()
            if c
        ]
        const = (-rhs[r]) % q
        if const:
            parts.append(str(const))
        polys.append("+".join(parts) if parts else "0")
    return names, polys, degrees


# --------------------------------------------------------------------------- #
# 2. Semi-regular Hilbert series models (1-graded, mixed, trigraded, bigraded)
# --------------------------------------------------------------------------- #


def mixed_semi_regular_dreg(
    nvars: int, deg_counts: Dict[int, int], limit: int = 250
) -> Optional[int]:
    """First non-positive coeff of prod_d (1 - z^d)^{m_d} / (1 - z)^nvars."""
    coeffs = [0] * (limit + 1)
    coeffs[0] = 1
    for deg, count in sorted(deg_counts.items()):
        for _ in range(count):
            for d in range(limit, deg - 1, -1):
                coeffs[d] -= coeffs[d - deg]
    for _ in range(nvars):
        for d in range(1, limit + 1):
            coeffs[d] += coeffs[d - 1]
    for d, c in enumerate(coeffs):
        if c <= 0:
            return d
    return None


@dataclass(frozen=True)
class MultiGradedDrop:
    total_degree: int
    multidegree: Tuple[int, ...]
    log2_monomials_total: float
    log2_monomials_multi: float


def trigraded_first_drop(
    nu: int, nv: int, nw: int, m: int, max_d: int = 80
) -> Optional[MultiGradedDrop]:
    """
    Least total degree d = du + dv + dw (du, dv, dw >= 1) where the coefficient
    of z_u^du z_v^dv z_w^dw in
        H_tri(z_u, z_v, z_w) = (1 - z_u z_v z_w)^m / ((1-z_u)^nu (1-z_v)^nv (1-z_w)^nw)
    is <= 0.
    """
    cm = [math.comb(m, k) for k in range(min(m, max_d // 3) + 1)]
    cu = [math.comb(nu - 1 + a, a) for a in range(max_d + 1)]
    cv = [math.comb(nv - 1 + a, a) for a in range(max_d + 1)]
    cw = [math.comb(nw - 1 + a, a) for a in range(max_d + 1)]
    n_tot = nu + nv + nw
    sym = nu == nv

    for d in range(3, max_d + 1):
        best: Optional[MultiGradedDrop] = None
        for du in range(1, d - 1):
            dv_max = min(du, d - du - 1) if sym else (d - du - 1)
            for dv in range(1, dv_max + 1):
                dw = d - du - dv
                if dw < 1:
                    continue
                kmax = min(du, dv, dw, m)
                s = 0
                for k in range(kmax + 1):
                    term = cm[k] * cu[du - k] * cv[dv - k] * cw[dw - k]
                    s += term if (k & 1) == 0 else -term
                if s <= 0:
                    mt = math.log2(math.comb(n_tot + d, d))
                    mm = math.log2(
                        math.comb(nu + du, du)
                        * math.comb(nv + dv, dv)
                        * math.comb(nw + dw, dw)
                    )
                    if best is None or mm < best.log2_monomials_multi:
                        best = MultiGradedDrop(
                            total_degree=d,
                            multidegree=(du, dv, dw),
                            log2_monomials_total=round(mt, 2),
                            log2_monomials_multi=round(mm, 2),
                        )
        if best is not None:
            return best
    return None


def bigraded_first_drop(
    nuv: int, nw: int, m1: int, m2: int, m3: int, max_d: int = 80
) -> Optional[MultiGradedDrop]:
    """
    Least total degree d = duv + dw (dw >= 1) where the coefficient of z_uv^duv z_w^dw in
        H_bi(z_uv, z_w) = (1 - z_w)^m1 (1 - z_uv z_w)^m2 (1 - z_uv^2 z_w)^m3
                          / ((1 - z_uv)^nuv (1 - z_w)^nw)
    is <= 0. Models the ((u, v), w) bigrading after gauge-induced degree reduction.
    """
    n_tot = nuv + nw
    limits = [35, max_d] if max_d > 35 else [max_d]
    for limit in limits:
        grid = [[0] * (limit + 1 - duv) for duv in range(limit + 1)]
        grid[0][0] = 1
        for _ in range(m1):
            for duv in range(limit + 1):
                row = grid[duv]
                for dw in range(len(row) - 1, 0, -1):
                    row[dw] -= row[dw - 1]
        for _ in range(m2):
            for duv in range(limit, 0, -1):
                row = grid[duv]
                prev = grid[duv - 1]
                for dw in range(len(row) - 1, 0, -1):
                    row[dw] -= prev[dw - 1]
        for _ in range(m3):
            for duv in range(limit, 1, -1):
                row = grid[duv]
                prev2 = grid[duv - 2]
                for dw in range(len(row) - 1, 0, -1):
                    row[dw] -= prev2[dw - 1]
        for _ in range(nuv):
            for duv in range(1, limit + 1):
                row = grid[duv]
                prev = grid[duv - 1]
                for dw in range(len(row)):
                    row[dw] += prev[dw]
        for _ in range(nw):
            for duv in range(limit + 1):
                row = grid[duv]
                for dw in range(1, len(row)):
                    row[dw] += row[dw - 1]

        for d in range(1, limit + 1):
            best: Optional[MultiGradedDrop] = None
            for dw in range(1, d + 1):
                duv = d - dw
                if grid[duv][dw] <= 0:
                    mt = math.log2(math.comb(n_tot + d, d))
                    mm = math.log2(math.comb(nuv + duv, duv) * math.comb(nw + dw, dw))
                    if best is None or mm < best.log2_monomials_multi:
                        best = MultiGradedDrop(
                            total_degree=d,
                            multidegree=(duv, dw),
                            log2_monomials_total=round(mt, 2),
                            log2_monomials_multi=round(mm, 2),
                        )
            if best is not None:
                return best
    return None


# --------------------------------------------------------------------------- #
# 3. Ablation generators: M4 (TRSD) vs M3 (block-trilinear) vs M2 (generic tri)
# --------------------------------------------------------------------------- #


def _format_poly(terms: Dict[Tuple[str, ...], int], const: int, q: int) -> str:
    parts = [
        str(c) + ("*" + "*".join(mon) if mon else "")
        for mon, c in terms.items()
        if c % q
    ]
    c0 = const % q
    if c0:
        parts.append(str(c0))
    return "+".join(parts) if parts else "0"


def _eval_terms(terms: Dict[Tuple[str, ...], int], sol: Dict[str, int], q: int) -> int:
    total = 0
    for mon, c in terms.items():
        val = c
        for var in mon:
            val = (val * sol[var]) % q
        total = (total + val) % q
    return total


def make_ablation_models(
    n: int, rank: int, m: int, q: int = DEFAULT_Q, seed: int = DEFAULT_SEED
) -> Dict[str, Tuple[List[str], List[str], Dict[str, int]]]:
    """
    Build three controlled polynomial systems sharing the exact same variables
    and planted solution:
      - M4_TRSD:   actual TRSD system (shared A across all R blocks)
      - M3_blkTri: block-additive trilinear system (independent A^(a) per block a)
      - M2_genTri: generic trilinear system across all (U, V, W) without blocks
    """
    names, trsd_polys, sol, _, _ = make_instance(n, rank, m, q, seed)
    u_blk: List[List[Optional[str]]] = [
        [None] + [f"u{a}_{i}" for i in range(1, n)] for a in range(rank)
    ]
    v_blk: List[List[Optional[str]]] = [
        [None] + [f"v{a}_{i}" for i in range(1, n)] for a in range(rank)
    ]
    w_blk: List[List[str]] = [[f"w{a}_{i}" for i in range(n)] for a in range(rank)]

    rng3 = random.Random(seed + 1000)
    m3_polys: List[str] = []
    for _ in range(m):
        terms: Dict[Tuple[str, ...], int] = {}
        for a in range(rank):
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        c = rng3.randrange(q)
                        if not c:
                            continue
                        mon = tuple(
                            sorted(x for x in (u_blk[a][i], v_blk[a][j], w_blk[a][k]) if x is not None)
                        )
                        terms[mon] = (terms.get(mon, 0) + c) % q
        val = _eval_terms(terms, sol, q)
        m3_polys.append(_format_poly(terms, (-val) % q, q))

    rng2 = random.Random(seed + 2000)
    all_u: List[Optional[str]] = [None] + [x for blk in u_blk for x in blk[1:] if x is not None]
    all_v: List[Optional[str]] = [None] + [x for blk in v_blk for x in blk[1:] if x is not None]
    all_w: List[str] = [x for blk in w_blk for x in blk]
    m2_polys: List[str] = []
    for _ in range(m):
        terms = {}
        for xu in all_u:
            for xv in all_v:
                for xw in all_w:
                    c = rng2.randrange(q)
                    if not c:
                        continue
                    mon = tuple(sorted(x for x in (xu, xv, xw) if x is not None))
                    terms[mon] = (terms.get(mon, 0) + c) % q
        val = _eval_terms(terms, sol, q)
        m2_polys.append(_format_poly(terms, (-val) % q, q))

    return {
        "M4_TRSD": (names, trsd_polys, sol),
        "M3_blkTri": (names, m3_polys, sol),
        "M2_genTri": (names, m2_polys, sol),
    }


# --------------------------------------------------------------------------- #
# 4. Optional Singular Hilbert-series and infinity-dimension probe
# --------------------------------------------------------------------------- #


def run_singular_homog_probe(
    singular_bin: str, names: Sequence[str], polys: Sequence[str], q: int, timeout: float = 20.0
) -> Dict[str, object]:
    """Compute dimension, degree, maxdeg(GB), and 2nd Hilbert numerator of homog(I, hh)."""
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "job.sing")
        vstr = ",".join(names) + ",hh"
        lines = [
            f"ring RR = {q}, ({vstr}), dp;",
            "ideal I = " + ",\n".join(polys) + ";",
            "ideal Ih = homog(I, hh);",
            "ideal G = std(Ih);",
            "bigintvec hb = hilb(G, 2);",
            'printf("DIM=%s;DEG=%s;MAXDEG=%s;HILB2=%s", dim(G), mult(G), deg(G), hb);',
            "quit;",
        ]
        with open(script, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        t0 = time.time()
        try:
            proc = subprocess.run(
                [singular_bin, "-q", script],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = round(time.time() - t0, 2)
            out = proc.stdout.strip()
            parsed: Dict[str, object] = {"ok": proc.returncode == 0, "seconds": elapsed, "raw": out}
            for part in out.split(";"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    parsed[k.strip().lower()] = v.strip()
            return parsed
        except subprocess.TimeoutExpired:
            return {"ok": False, "seconds": round(timeout, 1), "timed_out": True}


# --------------------------------------------------------------------------- #
# 5. Corridor cubic-pure window (m <= D_3) & report formatting
# --------------------------------------------------------------------------- #


def cubic_pure_window(n: int, R: int, q: int, sec_bits: int = 128, quantum: bool = False) -> Dict[str, object]:
    """
    Compute the full measurement window [dof, m_max_ker] and the strictly cubic
    sub-window [dof, min(m_max_ker, D_3)] where gauge-induced Gaussian row reduction
    produces zero quadratic equations (m_2 = 0).
    """
    dof = witness_dof(n, R)
    d3 = (n - 1) ** 2 * n
    factor = 2 if quantum else 1
    k_min = math.ceil(factor * sec_bits / math.log2(q))
    m_max_ker = n**3 - k_min
    m_max_pure = min(m_max_ker, d3)
    return {
        "n": n,
        "R": R,
        "q": q,
        "n3": n**3,
        "dof": dof,
        "D3": d3,
        "m_max_ker": m_max_ker,
        "full_window": (dof, m_max_ker) if dof <= m_max_ker else None,
        "pure_cubic_window": (dof, m_max_pure) if dof <= m_max_pure else None,
        "min_quad_eqs_at_dof": max(0, dof - d3),
    }


ANALYTICAL_GRID: List[Tuple[int, int, int]] = [
    (3, 1, 7), (3, 1, 9), (3, 1, 12), (3, 1, 15),
    (4, 1, 10), (4, 1, 14), (4, 1, 20), (4, 1, 36),
    (5, 1, 13), (5, 1, 20), (5, 1, 30),
    (3, 2, 14), (3, 2, 16), (3, 2, 18), (3, 2, 20), (3, 2, 22), (3, 2, 27),
    (3, 3, 21), (3, 3, 24), (3, 3, 27),
    (4, 2, 20), (4, 2, 28), (4, 2, 40), (4, 2, 64),
    (4, 3, 30), (4, 3, 45), (4, 3, 64),
    (5, 2, 26), (5, 2, 40), (5, 2, 60), (5, 2, 125),
    (7, 14, 266), (7, 14, 273), (7, 14, 311),
    (8, 16, 352), (8, 16, 360), (8, 16, 392), (8, 16, 480),
    (9, 18, 450), (9, 18, 459), (9, 18, 576),
]


def format_analytical_report() -> str:
    lines: List[str] = []
    lines.append("T17: Structural Algebraic Analysis of the Direct Cubic TRSD System")
    lines.append("=" * 88)

    lines.append("\n1. Degree-layer decomposition and Hilbert-series models (d_B3 vs d_mix vs d_tri vs d_bi)")
    hdr = (
        f"{'n':>2} {'R':>2} {'m':>3} {'N':>3} {'D3':>3} | "
        f"{'m3':>3} {'m2':>3} {'m1':>2} | {'d_B3':>4} {'d_mix':>5} {'d_tri':>5} {'d_bi':>4}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for n, R, m in ANALYTICAL_GRID:
        N = witness_dof(n, R)
        ly = degree_layer_counts(n, m)
        d_b3 = bardet_dreg(N, m, 3, limit=250)
        d_mix = mixed_semi_regular_dreg(N, {1: ly.m1, 2: ly.m2, 3: ly.m3}, limit=250)
        nu = R * (n - 1)
        nw = R * n
        tr = trigraded_first_drop(nu, nu, nw, m, max_d=50)
        bi = bigraded_first_drop(2 * nu, nw, ly.m1, ly.m2, ly.m3, max_d=50)
        s_tr = str(tr.total_degree) if tr else ">50"
        s_bi = str(bi.total_degree) if bi else ">50"
        lines.append(
            f"{n:>2} {R:>2} {m:>3} {N:>3} {ly.d3_cap:>3} | "
            f"{ly.m3:>3} {ly.m2:>3} {ly.m1:>2} | "
            f"{str(d_b3):>4} {str(d_mix):>5} {s_tr:>5} {s_bi:>4}"
        )

    lines.append("\n2. Corridor pure-cubic window m <= D_3 = (n-1)^2 * n (zero gauge-induced quadrics)")
    for q in (16, 251):
        lines.append(f"\n   Field GF({q}):")
        hdr2 = f"   {'n':>2} {'R':>2} {'n^3':>4} {'dof':>4} {'D3':>4} | {'Win(cl128)':<12} {'PureCubic(cl)':<14} {'PureCubic(q128)':<15} {'min_m2':>6}"
        lines.append(hdr2)
        lines.append("   " + "-" * (len(hdr2) - 3))
        for n, R in [(7, 14), (7, 16), (8, 16), (8, 20), (9, 18), (10, 20)]:
            w_cl = cubic_pure_window(n, R, q, sec_bits=128, quantum=False)
            w_q = cubic_pure_window(n, R, q, sec_bits=128, quantum=True)
            f_str = f"[{w_cl['full_window'][0]},{w_cl['full_window'][1]}]" if w_cl["full_window"] else "EMPTY"
            pc_cl = f"[{w_cl['pure_cubic_window'][0]},{w_cl['pure_cubic_window'][1]}]" if w_cl["pure_cubic_window"] else "EMPTY"
            pc_q = f"[{w_q['pure_cubic_window'][0]},{w_q['pure_cubic_window'][1]}]" if w_q["pure_cubic_window"] else "EMPTY"
            lines.append(
                f"   {n:>2} {R:>2} {w_cl['n3']:>4} {w_cl['dof']:>4} {w_cl['D3']:>4} | "
                f"{f_str:<12} {pc_cl:<14} {pc_q:<15} {w_cl['min_quad_eqs_at_dof']:>6}"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T17 structural algebraic analysis")
    ap.add_argument("--msolve", help="optional path to msolve binary for F4 ablation & overcomplete checks")
    ap.add_argument("--singular", help="optional path to Singular binary for exact Hilbert probe")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", help="optional path to save CAS probe results as JSON")
    args = ap.parse_args(argv)

    print(format_analytical_report(), end="", flush=True)

    cas_data: Dict[str, object] = {}
    if args.msolve:
        print("\n3. Controlled ablation (M4_TRSD vs M3_blkTri vs M2_genTri) with msolve", flush=True)
        ablation_pts = [
            (3, 1, 7), (3, 1, 9), (3, 1, 12), (3, 1, 15),
            (4, 1, 14), (4, 1, 20), (4, 1, 36),
            (2, 2, 8),
            (3, 2, 16), (3, 2, 18), (3, 2, 20), (3, 2, 22),
        ]
        abl_rows = []
        for n, R, m in ablation_pts:
            models = make_ablation_models(n, R, m, DEFAULT_Q, DEFAULT_SEED)
            entry: Dict[str, object] = {"n": n, "R": R, "m": m, "N": witness_dof(n, R)}
            for label in ("M4_TRSD", "M3_blkTri", "M2_genTri"):
                if R == 1 and label != "M4_TRSD":
                    entry[label] = "same_as_M4"
                    continue
                names, polys, sol = models[label]
                assert all(v == 0 for v in evaluate_instance(polys, sol, DEFAULT_Q))
                info = run_msolve(args.msolve, names, polys, DEFAULT_Q, args.timeout, args.threads)
                entry[label] = info
            abl_rows.append(entry)
            m4 = entry["M4_TRSD"]
            m3 = entry["M3_blkTri"]
            m2 = entry["M2_genTri"]
            def fmt(x):
                if isinstance(x, str):
                    return "(=M4)"
                tag = ">=" if x["timed_out"] else "  "
                return f"{tag}{str(x['d_f4']):>2} ({x['seconds']:>4.1f}s)"
            print(f"   ({n},{R},{m:<2}) N={entry['N']:<2} | M4={fmt(m4):<12} | M3={fmt(m3):<12} | M2={fmt(m2):<12}", flush=True)
        cas_data["ablation"] = abl_rows

        print("\n4. Full-tensor regime transition (m = n^3, K = 0): undercomplete R <= n vs overcomplete R > n", flush=True)
        trans_rows = []
        for n, Rs in [(2, [1, 2, 3]), (3, [1, 2, 3, 4]), (4, [2, 3, 4, 5])]:
            m = n**3
            for R in Rs:
                names, polys, sol, _, _ = make_instance(n, R, m, DEFAULT_Q, DEFAULT_SEED)
                info = run_msolve(args.msolve, names, polys, DEFAULT_Q, args.timeout, args.threads)
                regime = "under" if R < n else ("crit" if R == n else "over")
                row = {"n": n, "R": R, "m": m, "N": len(names), "regime": regime, **info}
                trans_rows.append(row)
                tag = ">=" if info["timed_out"] else "  "
                print(
                    f"   n={n} R={R} m={m:<3} N={len(names):<2} [{regime:<5}] | "
                    f"d_F4={tag}{str(info['d_f4']):>2} mat={info['max_rows']}x{info['max_cols']} t={info['seconds']}s",
                    flush=True,
                )
        cas_data["full_tensor_transition"] = trans_rows

    if args.singular:
        print("\n5. Singular exact homogenized ideal probe (positive dimension at infinity)", flush=True)
        sing_rows = []
        for n, R, m in [(2, 1, 4), (2, 1, 6), (2, 1, 8), (2, 2, 8), (3, 1, 9), (3, 1, 12), (3, 1, 15)]:
            names, polys, _, _, _ = make_instance(n, R, m, DEFAULT_Q, DEFAULT_SEED)
            res = run_singular_homog_probe(args.singular, names, polys, DEFAULT_Q, timeout=args.timeout)
            sing_rows.append({"n": n, "R": R, "m": m, "N": len(names), **res})
            print(
                f"   ({n},{R},{m:<2}) N={len(names):<2} | dim={res.get('dim')} deg={res.get('deg')} "
                f"maxdegG={res.get('maxdeg')} t={res.get('seconds')}s",
                flush=True,
            )
        cas_data["singular_homog"] = sing_rows

    if args.json_out and cas_data:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump(cas_data, fh, indent=1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
