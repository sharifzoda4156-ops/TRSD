"""
T22: Higher-degree (nonlinear) flattenings, rank-method barriers, and full-tensor
decomposition algorithms assessed against TRSD v0.2 (pure-cubic corridor n >= 8).

What this script proves and verifies numerically (stdlib only):
  1. Concrete degree-2 matrix constructions on n x n x n tensors over GF(101) and GF(16):
       (a) Naive cross-flattening M_naive(T)_{(i1,j2,k1),(i2,j1,k2)} = T_{i1,j1,k1} T_{i2,j2,k2}:
           algebraically equals T_{(2)}^T (x) T_{(2)}, so rank(M_naive(T)) = rank(T_{(2)})^2 <= n^2
           for EVERY tensor T (even generic full-rank tensors). Hence it cannot distinguish
           any R >= n.
       (b) Compound-slice antisymmetrization C^(2)(T) on (Lambda^2 A (x) C) x (Lambda^2 B (x) C):
           rank <= min(n^2, R(R-1)) (still bounded by n^2 on generic T because each summand
           factors through a mode-2 unfolding pair). Empirically detects R <= 4 at n=3 (8 < 9)
           and R <= 5 at n=4 (15 < 16), never exceeding Koszul (r_kosz = 4, 5).
       (c) Multi-partition degree-2 flattenings M_sum3(T) and M_diff2(T) of size n^3 x n^3:
           summing distinct index partitions breaks the single-Kronecker n^2 ceiling on
           generic tensors (at n=3: random_T rank = 25 and 16 vs n^2 = 9), while on rank-R
           tensors rank(M_sum3) <= 3 R^2 - 2 R and rank(M_diff2) <= 2 R(R - 1). Because
           the rank bound grows as Theta(R^2) while the generic rank ceiling grows as O(n^2),
           saturation still occurs at linear rank R = O(n) (R = 4 at n = 3).
     This concretely illustrates the barrier theorems of:
       - Efremenko, Garg, Oliveira, Wigderson (ITCS 2018, arXiv:1710.09502): no linear
         subadditive rank method can prove tensor rank > 8n for n x n x n tensors.
       - Kothari, Moitra, Wein (FOCS 2025, arXiv:2411.14344): Koszul-Young flattenings
         succeed up to (2 - eps)n for known generic tensors, cannot surpass 2n, and general
         degree-d polynomial flattenings cannot surpass C(d) * n.
  2. Cryptanalytic barrier on HIDDEN T(x) = T_0 + sum_{l=1}^K x_l T_l in TRSD v0.2:
     Even under an optimistic oracle assumption that a degree-d (d >= 2) polynomial
     flattening F^(d)(T) of size M x M exists with target rank r < M at R = 2n:
       - Entries of F^(d)(T(x)) have degree d in the K kernel variables.
       - Linearizing into an affine MinRank pencil inflates variables from K to
             K_lin(K, d) = C(K + d, d) - 1  (for q > d),
         giving K_lin = 11,780 (d=2) and 608,684 (d=3) at the minimal v0.2 point
         (n=8, R=16, m=360, K=152).
       - Support Minors at b = 1 requires M * (M - r) / (r + 1) >= K_lin + 1, which is
         infeasible for M = n^3 and r >= R^2 (and even for optimistic r = R^2/2) across
         the entire v0.2 corridor; at b >= 2, Macaulay column counts exceed q^K or require
         massive linearization matrices.
       - Direct (r + 1)-minors without linearization have degree d * (r + 1) in x.

Requirements: Python >= 3.10 standard library only.

Run:
    python3 -m experiments.t22_higher_flattenings_and_barriers
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.t13_hybrid_support_minors import (
    koszul_spec,
    sm_linearization_degree,
)
from src.trsd_v02 import GF16_INV, GF16_MUL, expand_v02


# --------------------------------------------------------------------------- #
# 1. Exact linear algebra and concrete degree-2 flattening constructions
# --------------------------------------------------------------------------- #


def exact_matrix_rank(mat: Sequence[Sequence[int]], q: int) -> int:
    """Exact Gaussian elimination rank over prime GF(p) or GF(16)."""
    rows = [list(r) for r in mat]
    nrows = len(rows)
    ncols = len(rows[0]) if nrows else 0
    rank = 0
    if q == 16:
        mul = GF16_MUL
        inv_tbl = GF16_INV
        for c in range(ncols):
            piv = next((i for i in range(rank, nrows) if rows[i][c]), None)
            if piv is None:
                continue
            rows[rank], rows[piv] = rows[piv], rows[rank]
            inv = inv_tbl[rows[rank][c]]
            prow = [mul[x][inv] for x in rows[rank]]
            rows[rank] = prow
            for i in range(rank + 1, nrows):
                f = rows[i][c]
                if f:
                    mf = mul[f]
                    rows[i] = [a ^ mf[b] for a, b in zip(rows[i], prow)]
            rank += 1
            if rank == nrows:
                break
        return rank

    for c in range(ncols):
        piv = next((i for i in range(rank, nrows) if rows[i][c] % q), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = pow(rows[rank][c], -1, q)
        prow = [(x * inv) % q for x in rows[rank]]
        rows[rank] = prow
        for i in range(rank + 1, nrows):
            f = rows[i][c] % q
            if f:
                rows[i] = [(a - f * b) % q for a, b in zip(rows[i], prow)]
        rank += 1
        if rank == nrows:
            break
    return rank


def build_naive_quadratic_flattening(n: int, q: int, tensor: Sequence[int]) -> List[List[int]]:
    """
    Naive degree-2 cross-flattening M_naive(T) of size n^3 x n^3:
        M[(i1, j2, k1), (i2, j1, k2)] = T[i1, j1, k1] * T[i2, j2, k2].
    Algebraically factors as T_{(2)}^T (x) T_{(2)}, so rank <= n^2 for EVERY tensor T.
    """
    n3 = n**3
    if len(tensor) != n3:
        raise ValueError("tensor length must be n^3")
    mat = [[0] * n3 for _ in range(n3)]
    for i1 in range(n):
        for j2 in range(n):
            for k1 in range(n):
                r_idx = (i1 * n + j2) * n + k1
                row = mat[r_idx]
                for i2 in range(n):
                    for j1 in range(n):
                        t1 = tensor[(i1 * n + j1) * n + k1]
                        if not t1:
                            continue
                        base2 = (i2 * n + j2) * n
                        col_base = (i2 * n + j1) * n
                        if q == 16:
                            mul_t1 = GF16_MUL[t1]
                            for k2 in range(n):
                                t2 = tensor[base2 + k2]
                                if t2:
                                    row[col_base + k2] = mul_t1[t2]
                        else:
                            for k2 in range(n):
                                t2 = tensor[base2 + k2]
                                if t2:
                                    row[col_base + k2] = (t1 * t2) % q
    return mat


def build_compound_slice_flattening(n: int, q: int, tensor: Sequence[int]) -> List[List[int]]:
    """
    Antisymmetrized degree-2 compound-slice matrix C^(2)(T) of size (C(n,2)*n) x (C(n,2)*n):
        C[(i1<i2, k1), (j1<j2, k2)] =
            T[i1,j1,k1] T[i2,j2,k2] - T[i2,j1,k1] T[i1,j2,k2]
          - T[i1,j2,k1] T[i2,j1,k2] + T[i2,j2,k1] T[i1,j1,k2].
    Satisfies rank(C^(2)(T)) <= min(n^2, R(R - 1)) over any field F_q.
    """
    if len(tensor) != n**3:
        raise ValueError("tensor length must be n^3")
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    dim = len(pairs) * n
    mat = [[0] * dim for _ in range(dim)]

    def mul(x: int, y: int) -> int:
        return GF16_MUL[x][y] if q == 16 else (x * y) % q

    for pi, (i1, i2) in enumerate(pairs):
        for k1 in range(n):
            r = pi * n + k1
            row = mat[r]
            for pj, (j1, j2) in enumerate(pairs):
                for k2 in range(n):
                    t1 = mul(tensor[(i1 * n + j1) * n + k1], tensor[(i2 * n + j2) * n + k2])
                    t2 = mul(tensor[(i2 * n + j1) * n + k1], tensor[(i1 * n + j2) * n + k2])
                    t3 = mul(tensor[(i1 * n + j2) * n + k1], tensor[(i2 * n + j1) * n + k2])
                    t4 = mul(tensor[(i2 * n + j2) * n + k1], tensor[(i1 * n + j1) * n + k2])
                    if q == 16:
                        row[pj * n + k2] = t1 ^ t2 ^ t3 ^ t4
                    else:
                        row[pj * n + k2] = (t1 - t2 - t3 + t4) % q
    return mat


def build_multipartition_quadratic_flattening(
    n: int, q: int, tensor: Sequence[int], mode: str = "sum3"
) -> List[List[int]]:
    """
    Multi-partition degree-2 flattening of size n^3 x n^3:
      - mode='sum3':
            M[(i1,j1,k1),(i2,j2,k2)] = T[i1,j2,k1]T[i2,j1,k2]
                                     + T[i2,j1,k1]T[i1,j2,k2]
                                     + T[i1,j1,k2]T[i2,j2,k1]
        Proven bound on CP-rank R: rank <= 3 R^2 - 2 R (diagonal a=b terms coincide).
        Breaks the single-Kronecker n^2 ceiling on generic tensors (e.g. rank=25 > 9 at n=3).
      - mode='diff2':
            M[(i1,j1,k1),(i2,j2,k2)] = T[i1,j2,k1]T[i2,j1,k2] - T[i2,j1,k1]T[i1,j2,k2]
        Proven bound on CP-rank R: rank <= 2 R(R - 1) (diagonal a=b terms cancel).
        Breaks the n^2 ceiling on generic tensors (e.g. rank=16 > 9 at n=3).
    """
    n3 = n**3
    if len(tensor) != n3:
        raise ValueError("tensor length must be n^3")
    if mode not in ("sum3", "diff2"):
        raise ValueError("mode must be 'sum3' or 'diff2'")
    mat = [[0] * n3 for _ in range(n3)]

    def mul(x: int, y: int) -> int:
        return GF16_MUL[x][y] if q == 16 else (x * y) % q

    for i1 in range(n):
        for j1 in range(n):
            for k1 in range(n):
                r = (i1 * n + j1) * n + k1
                row = mat[r]
                for i2 in range(n):
                    for j2 in range(n):
                        for k2 in range(n):
                            t1 = mul(tensor[(i1 * n + j2) * n + k1], tensor[(i2 * n + j1) * n + k2])
                            t2 = mul(tensor[(i2 * n + j1) * n + k1], tensor[(i1 * n + j2) * n + k2])
                            if mode == "sum3":
                                t3 = mul(
                                    tensor[(i1 * n + j1) * n + k2],
                                    tensor[(i2 * n + j2) * n + k1],
                                )
                                val = (t1 ^ t2 ^ t3) if q == 16 else (t1 + t2 + t3) % q
                            else:
                                val = (t1 ^ t2) if q == 16 else (t1 - t2) % q
                            row[(i2 * n + j2) * n + k2] = val
    return mat


def _sample_rank_r_tensor(n: int, q: int, R: int, rng: Random) -> List[int]:
    terms = []
    for _ in range(R):
        triple = []
        for _ in range(3):
            while True:
                v = [rng.randrange(q) for _ in range(n)]
                if any(v):
                    triple.append(v)
                    break
        terms.append(triple)
    return expand_v02(n, q, terms)


def run_degree2_flattening_experiments(
    n: int, q: int, ranks: Sequence[int], seed: int = 2026
) -> Dict[str, object]:
    """
    Measure exact ranks of M_naive, C^(2), M_sum3, and M_diff2 on a random full-space
    tensor and on synthetic CP-rank <= R tensors over F_q.
    """
    rng = Random(seed)
    rand_t = [rng.randrange(q) for _ in range(n**3)]
    out: Dict[str, object] = {
        "n": n,
        "q": q,
        "seed": seed,
        "random": {
            "naive": exact_matrix_rank(build_naive_quadratic_flattening(n, q, rand_t), q),
            "compound": exact_matrix_rank(build_compound_slice_flattening(n, q, rand_t), q),
            "sum3": exact_matrix_rank(
                build_multipartition_quadratic_flattening(n, q, rand_t, "sum3"), q
            ),
            "diff2": exact_matrix_rank(
                build_multipartition_quadratic_flattening(n, q, rand_t, "diff2"), q
            ),
        },
        "by_rank": [],
    }
    for R in ranks:
        t = _sample_rank_r_tensor(n, q, R, rng)
        rk_naive = exact_matrix_rank(build_naive_quadratic_flattening(n, q, t), q)
        rk_comp = exact_matrix_rank(build_compound_slice_flattening(n, q, t), q)
        rk_sum3 = exact_matrix_rank(
            build_multipartition_quadratic_flattening(n, q, t, "sum3"), q
        )
        rk_diff2 = exact_matrix_rank(
            build_multipartition_quadratic_flattening(n, q, t, "diff2"), q
        )
        assert rk_naive <= min(n * n, R * R)
        assert rk_comp <= min(n * n, R * (R - 1))
        assert rk_sum3 <= min(n**3, 3 * R * R - 2 * R)
        assert rk_diff2 <= min(n**3, 2 * R * (R - 1))
        out["by_rank"].append(
            {
                "R": R,
                "naive": rk_naive,
                "compound": rk_comp,
                "sum3": rk_sum3,
                "diff2": rk_diff2,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# 2. Flattening threshold hierarchy & hidden-tensor linearization barrier
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FlatteningThresholds:
    n: int
    one_mode_max: int
    strassen_max: int
    koszul_max: int
    egow_linear_barrier: int
    v02_min_rank: int
    generic_rank_approx: int


def flattening_thresholds(n: int) -> FlatteningThresholds:
    """Compare known degree-1 flattening thresholds and rank-method barriers on n x n x n."""
    k_max = koszul_spec(n).r_kosz_max if n >= 3 else 1
    strassen = (3 * n - 1) // 2 - 1
    gen_approx = math.ceil((n**3) / (3 * n - 2))
    return FlatteningThresholds(
        n=n,
        one_mode_max=n - 1,
        strassen_max=max(n - 1, strassen),
        koszul_max=k_max,
        egow_linear_barrier=8 * n,
        v02_min_rank=2 * n,
        generic_rank_approx=gen_approx,
    )


@dataclass(frozen=True)
class NonlinearHiddenTensorAudit:
    n: int
    R: int
    m: int
    q: int
    degree_d: int
    mat_dim: int
    target_rank_r: int
    max_corank: int
    K: int
    K_lin: int
    delta_needed_b1: float
    b1_feasible: bool
    sm_min_b_at_r_plus_1: Optional[int]
    log2_C2_at_r_plus_1: float
    direct_minor_degree_in_x: int
    kernel_enum_bits: float


def audit_nonlinear_flattening_minrank(
    n: int,
    R: int,
    m: int,
    q: int,
    degree_d: int = 2,
    mat_dim: Optional[int] = None,
    target_rank_r: Optional[int] = None,
) -> NonlinearHiddenTensorAudit:
    """
    Optimistic-for-solver audit of an idealized degree-d polynomial flattening F^(d)(T)
    applied to a HIDDEN tensor T(x) = T_0 + sum_{l=1}^K x_l T_l in TRSD v0.2.

    Defaults (d=2): mat_dim = n^3, target_rank_r = R^2 (strictly more favorable to the
    solver than concrete multi-partition flattenings whose rank bounds are 2R(R-1) or 3R^2-2R,
    and assuming full generic rank n^3 rather than O(n^2)). Even under this optimistic model,
    linearizing degree-d entries inflates variables to K_lin = C(K + d, d) - 1, blocking
    Support Minors across the entire v0.2 corridor.
    """
    n3 = n**3
    M = n3 if mat_dim is None else mat_dim
    r = (R**degree_d) if target_rank_r is None else target_rank_r
    if r >= M:
        raise ValueError("idealized flattening must have target_rank_r < mat_dim")
    K = n3 - m
    k_lin = math.comb(K + degree_d, degree_d) - 1
    max_corank = M - r
    # At b = 1, Support Minors requires M * delta / (r + 1) >= K_lin + 1
    delta_needed = ((k_lin + 1) * (r + 1)) / M
    b1_ok = delta_needed <= max_corank

    lin = sm_linearization_degree(M, r + 1, k_lin, r, max_b=6)
    min_b = lin[0] if lin is not None else None
    c2_bits = math.log2(r + 1) + math.log2(math.comb(k_lin + 2, 2))
    ker_bits = K * math.log2(q)

    return NonlinearHiddenTensorAudit(
        n=n,
        R=R,
        m=m,
        q=q,
        degree_d=degree_d,
        mat_dim=M,
        target_rank_r=r,
        max_corank=max_corank,
        K=K,
        K_lin=k_lin,
        delta_needed_b1=round(delta_needed, 1),
        b1_feasible=b1_ok,
        sm_min_b_at_r_plus_1=min_b,
        log2_C2_at_r_plus_1=round(c2_bits, 1),
        direct_minor_degree_in_x=degree_d * (r + 1),
        kernel_enum_bits=round(ker_bits, 1),
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def format_report() -> str:
    lines: List[str] = []
    lines.append("T22: Higher-Degree (Nonlinear) Flattenings and Rank-Method Barriers in TRSD v0.2")
    lines.append("=" * 94)

    lines.append("\n1. Known-tensor degree-1 flattening thresholds vs v0.2 corridor and EGOW barrier")
    hdr1 = (
        f"{'n':>2} {'n^3':>4} | {'1-mode':>6} {'Strassen':>8} {'Koszul':>6} | "
        f"{'v0.2 R=2n':>9} {'EGOW 8n':>7} {'generic~':>8}"
    )
    lines.append(hdr1)
    lines.append("-" * len(hdr1))
    for n in (3, 4, 5, 7, 8, 9, 10, 12):
        ft = flattening_thresholds(n)
        lines.append(
            f"{ft.n:>2} {ft.n**3:>4} | {ft.one_mode_max:>6} {ft.strassen_max:>8} "
            f"{ft.koszul_max:>6} | {ft.v02_min_rank:>9} {ft.egow_linear_barrier:>7} "
            f"{ft.generic_rank_approx:>8}"
        )

    lines.append(
        "\n2. Exact rank experiments on concrete degree-2 flattenings (n=3, n^2=9, n^3=27, seed=2026)"
    )
    lines.append(
        "   Demonstrates: (a) M_naive & C^(2) saturate at n^2; (b) M_sum3 & M_diff2 break n^2"
    )
    lines.append(
        "   on random tensors (ranks 25 and 16 > 9) yet still saturate at linear R=4 (O(n))."
    )
    for q in (101, 16):
        res = run_degree2_flattening_experiments(n=3, q=q, ranks=[1, 2, 3, 4, 5], seed=2026)
        rnd = res["random"]
        lines.append(f"   Field GF({q}) [n=3, Koszul r_max=4]:")
        lines.append(
            f"      random T : M_naive={rnd['naive']:>2} (<=n^2=9), "
            f"C^(2)={rnd['compound']:>2} (<=9), "
            f"M_sum3={rnd['sum3']:>2} (>9), M_diff2={rnd['diff2']:>2} (>9)"
        )
        for row in res["by_rank"]:
            R = row["R"]
            lines.append(
                f"      R={R}      : M_naive={row['naive']:>2}, C^(2)={row['compound']:>2}, "
                f"M_sum3={row['sum3']:>2} (bnd {min(27, 3*R*R-2*R):>2}), "
                f"M_diff2={row['diff2']:>2} (bnd {min(27, 2*R*(R-1)):>2})"
            )

    lines.append("\n   Additional compound-slice check at n=4 (dim=24, n^2=16, Koszul r_max=5):")
    for q in (101, 16):
        rng = Random(2026)
        rand4 = [rng.randrange(q) for _ in range(64)]
        rk_rand = exact_matrix_rank(build_compound_slice_flattening(4, q, rand4), q)
        vals = []
        for R in (3, 4, 5, 6):
            t4 = _sample_rank_r_tensor(4, q, R, rng)
            rk = exact_matrix_rank(build_compound_slice_flattening(4, q, t4), q)
            vals.append(f"R={R}:{rk}")
        lines.append(f"      GF({q:>3}): random={rk_rand} (<=n^2=16) | " + ", ".join(vals))

    lines.append(
        "\n3. Optimistic-oracle Support Minors barrier on linearized degree-2 flattening F^(2)(T(x))"
    )
    lines.append(
        "   (Assumes hypothetical M=n^3, target r=R^2 < n^3; real degree-2 flattenings are weaker)"
    )
    hdr3 = (
        f"{'q':>3} {'n':>2} {'R':>2} {'m':>3} {'K':>3} | {'mat':>9} {'r=R^2':>5} {'corank':>6} | "
        f"{'K_lin':>7} {'delta_b1':>8} {'b1_ok':<5} {'SM(b<=6)':<8} {'deg_x':>5} | {'Ker_bits':>8}"
    )
    lines.append(hdr3)
    lines.append("-" * len(hdr3))
    for q, n, R, m in [
        (16, 8, 16, 360),
        (16, 8, 16, 392),
        (251, 8, 16, 360),
        (16, 9, 18, 459),
        (251, 9, 18, 459),
        (16, 10, 20, 570),
        (251, 10, 20, 570),
    ]:
        a = audit_nonlinear_flattening_minrank(n, R, m, q, degree_d=2)
        mat_s = f"{a.mat_dim}x{a.mat_dim}"
        lines.append(
            f"{a.q:>3} {a.n:>2} {a.R:>2} {a.m:>3} {a.K:>3} | {mat_s:>9} {a.target_rank_r:>5} "
            f"{a.max_corank:>6} | {a.K_lin:>7} {a.delta_needed_b1:>8.1f} "
            f"{str(a.b1_feasible):<5} {str(a.sm_min_b_at_r_plus_1):<8} "
            f"{a.direct_minor_degree_in_x:>5} | {a.kernel_enum_bits:>8.1f}"
        )

    lines.append("\n   Even with degree-3 linearization at minimal v0.2 point (n=8, R=16, m=360, K=152):")
    k_lin3 = math.comb(152 + 3, 3) - 1
    lines.append(f"      K_lin(K=152, d=3) = C(155, 3) - 1 = {k_lin3:,} linearized variables.")

    return "\n".join(lines) + "\n"


def main() -> int:
    print(format_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
