"""
Stage 9 (T44): Cryptanalysis of Projective Hyperplane / Multi-Slice MinRank over GF(16) vs GF(251).

Analyzes:
  1. Exact combinatorics of hyperplanes alpha in P^{n-1}(F_q) annihilating >= h factor vectors
     for planted tensors T(W) (R = 2n, n = 4..9) vs random-tensor background rank<=r slices.
  2. Exact Monte Carlo verification (random.Random(2026), >= 200 trials) + direct audit of
     the open corridor_n8 fixture in results/example_v02_gf16.json.
  3. Spurious solution count E[#spurious(r, s)] = q^{K + s*((n-1) - (n-r)^2)} and structural
     deficit of simultaneous low-rank slices for Kipnis-Shamir / Multi-Slice MinRank.
  4. Algebraic Kipnis-Shamir / Support-Minors feasibility on T26 ladder levels n = 3, 4, 5.

Run:
    python3 -m experiments.t44_multislice_minrank_analysis
"""

from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Sequence, Tuple

from src.trsd_v02 import GF16_INV, GF16_MUL, field_add, field_inv, field_mul

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = REPO_ROOT / "results" / "t44_multislice_minrank_analysis.txt"


# --------------------------------------------------------------------------- #
# 1. Exact finite-field linear algebra helpers (stdlib only)
# --------------------------------------------------------------------------- #


def matrix_rank_fq(rows: Sequence[Sequence[int]], q: int) -> int:
    """Exact rank of a matrix over F_q (q = 16 or prime) via Gaussian elimination."""
    if not rows:
        return 0
    mat = [list(r) for r in rows]
    nrows = len(mat)
    ncols = len(mat[0])
    r = 0
    if q == 16:
        mul = GF16_MUL
        inv_tbl = GF16_INV
        for c in range(ncols):
            piv = -1
            for i in range(r, nrows):
                if mat[i][c]:
                    piv = i
                    break
            if piv == -1:
                continue
            mat[r], mat[piv] = mat[piv], mat[r]
            inv_p = inv_tbl[mat[r][c]]
            row_r = mat[r]
            if inv_p != 1:
                for j in range(c, ncols):
                    row_r[j] = mul[row_r[j]][inv_p]
            for i in range(r + 1, nrows):
                f = mat[i][c]
                if f:
                    row_i = mat[i]
                    mf = mul[f]
                    for j in range(c, ncols):
                        row_i[j] ^= mf[row_r[j]]
            r += 1
            if r == nrows:
                break
        return r

    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if mat[i][c] % q:
                piv = i
                break
        if piv == -1:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv_p = field_inv(mat[r][c] % q, q)
        row_r = mat[r]
        for j in range(c, ncols):
            row_r[j] = (row_r[j] * inv_p) % q
        for i in range(r + 1, nrows):
            f = mat[i][c] % q
            if f:
                row_i = mat[i]
                for j in range(c, ncols):
                    row_i[j] = (row_i[j] - f * row_r[j]) % q
        r += 1
        if r == nrows:
            break
    return r


def left_kernel_vector_fq(rows: Sequence[Sequence[int]], q: int) -> List[int] | None:
    """Return a canonical nonzero vector alpha with alpha * rows == 0 (if rows has rank < n)."""
    nrows = len(rows)
    if nrows == 0:
        return None
    ncols = len(rows[0])
    # Transpose to find right kernel of rows^T (i.e. vectors alpha orthogonal to all rows)
    mat = [list(r) for r in rows]
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if mat[i][c]:
                piv = i
                break
        if piv == -1:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv_p = GF16_INV[mat[r][c]] if q == 16 else field_inv(mat[r][c], q)
        for j in range(c, ncols):
            mat[r][j] = field_mul(mat[r][j], inv_p, q)
        for i in range(nrows):
            if i != r and mat[i][c]:
                f = mat[i][c]
                for j in range(c, ncols):
                    if q == 16:
                        mat[i][j] ^= GF16_MUL[f][mat[r][j]]
                    else:
                        mat[i][j] = (mat[i][j] - f * mat[r][j]) % q
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break
    if len(piv_cols) == ncols:
        return None
    piv_set = set(piv_cols)
    free_col = next(c for c in range(ncols) if c not in piv_set)
    alpha = [0] * ncols
    alpha[free_col] = 1
    for row_idx, pc in enumerate(piv_cols):
        val = mat[row_idx][free_col]
        alpha[pc] = val if q == 16 else (-val) % q
    # Canonicalize first nonzero coordinate to 1
    for x in alpha:
        if x:
            inv_x = GF16_INV[x] if q == 16 else field_inv(x, q)
            return [field_mul(v, inv_x, q) for v in alpha]
    return None


# --------------------------------------------------------------------------- #
# 2. Exact combinatorics: planted degenerate slices vs random background
# --------------------------------------------------------------------------- #


def prob_matrix_rank_le(n: int, r: int, q: int) -> float:
    """Exact probability that a uniform random n x n matrix over F_q has rank <= r."""
    if r >= n:
        return 1.0
    if r < 0:
        return 0.0
    total = 0.0
    log_q = math.log(q)
    for k in range(r + 1):
        # Number of n x n matrices of exact rank k over F_q:
        # prod_{j=0}^{k-1} (q^n - q^j)^2 / (q^k - q^j)
        log_num = 0.0
        log_den = 0.0
        for j in range(k):
            log_num += 2.0 * (n * log_q + math.log1p(-(q ** (j - n))))
            log_den += k * log_q + math.log1p(-(q ** (j - k)))
        log_prob = log_num - log_den - (n * n) * log_q
        total += math.exp(log_prob)
    return total


def expected_planted_hyperplanes(n: int, R: int, q: int, h: int) -> float:
    """
    Exact expected number of projective hyperplanes alpha in P^{n-1}(F_q)
    that annihilate EXACTLY h out of R i.i.d. uniform nonzero vectors in F_q^n.
    """
    if h < 0 or h > R:
        return 0.0
    p_proj = (q ** n - 1) / (q - 1)
    p_hit = (q ** (n - 1) - 1) / (q ** n - 1)
    return p_proj * math.comb(R, h) * (p_hit ** h) * ((1.0 - p_hit) ** (R - h))


def expected_planted_hyperplanes_ge(n: int, R: int, q: int, h_min: int) -> float:
    """Exact expected number of hyperplanes annihilating >= h_min out of R vectors (1 mode)."""
    return sum(expected_planted_hyperplanes(n, R, q, h) for h in range(h_min, R + 1))


def expected_random_slices_rank_le(n: int, r: int, q: int) -> float:
    """Expected number of rank<=r hyperplane slices in a UNIFORM RANDOM n x n x n tensor."""
    p_proj = (q ** n - 1) / (q - 1)
    return p_proj * prob_matrix_rank_le(n, r, q)


def spurious_log_q_exponent(n: int, K: int, r: int, s: int) -> float:
    """
    Approximate log_q(E[#spurious(r, s)]) = K + s * ((n - 1) - (n - r)^2)
    for s simultaneous independent rank<=r hyperplane slices on a K-dimensional kernel.
    """
    net_codim = (n - r) ** 2 - (n - 1)
    return float(K - s * net_codim)


def count_hyperplane_hits_for_vectors(
    vecs: Sequence[Sequence[int]], n: int, q: int, min_hits: int
) -> Dict[int, int]:
    """
    Exact count of distinct hyperplanes alpha in P^{n-1}(F_q) annihilating >= min_hits
    vectors from `vecs` (by enumerating (n-1)-subsets of `vecs` spanning a hyperplane).
    For small n (n <= 8, R <= 16) this is fast when restricted to finding high-hit hyperplanes.
    """
    R = len(vecs)
    seen_alphas: Dict[Tuple[int, ...], int] = {}
    # Every hyperplane containing >= n-1 linearly independent vectors from `vecs` is uniquely
    # determined by at least one (n-1)-subset.
    for comb in combinations(range(R), n - 1):
        sub = [vecs[idx] for idx in comb]
        alpha = left_kernel_vector_fq(sub, q)
        if alpha is None:
            continue
        key = tuple(alpha)
        if key in seen_alphas:
            continue
        # Count how many of the R vectors lie in alpha^perp
        hits = 0
        for v in vecs:
            dot = 0
            if q == 16:
                for a_i, v_i in zip(alpha, v):
                    dot ^= GF16_MUL[a_i][v_i]
            else:
                for a_i, v_i in zip(alpha, v):
                    dot = (dot + a_i * v_i) % q
            if dot == 0:
                hits += 1
        seen_alphas[key] = hits
    hist: Dict[int, int] = {}
    for h in seen_alphas.values():
        if h >= min_hits:
            hist[h] = hist.get(h, 0) + 1
    return hist


def count_corridor_n8_fixture_mode_u_subsets() -> Dict[str, int]:
    """
    Direct verification on the open corridor_n8 fixture (results/example_v02_gf16.json):
    counts exact 9-subsets and 10-subsets of mode-u vectors of rank <= 7 (lying in a hyperplane).
    """
    doc = json.loads((REPO_ROOT / "results" / "example_v02_gf16.json").read_text(encoding="utf-8"))
    u_vecs = [triple[0] for triple in doc["corridor_n8"]["terms"]]
    sub9 = sum(1 for comb in combinations(range(16), 9) if matrix_rank_fq([u_vecs[i] for i in comb], 16) <= 7)
    sub10 = sum(1 for comb in combinations(range(16), 10) if matrix_rank_fq([u_vecs[i] for i in comb], 16) <= 7)
    sub11 = sum(1 for comb in combinations(range(16), 11) if matrix_rank_fq([u_vecs[i] for i in comb], 16) <= 7)
    return {"subsets_9_rank_le_7": sub9, "subsets_10_rank_le_7": sub10, "subsets_11_rank_le_7": sub11}


def monte_carlo_planted_slices(
    n: int, R: int, q: int, trials: int = 200, seed: int = 2026
) -> Dict[str, float]:
    """
    Monte Carlo over `trials` random factor matrices U in (F_q^n \\ {0})^R.
    Counts hyperplanes annihilating >= n+1 (rank <= n-1), >= n+2 (rank <= n-2), >= n+3 (rank <= n-3)
    by exact (n-1)-subset enumeration for n <= 5, and exact random hyperplane / subset sampling for n >= 6.
    """
    rng = random.Random(seed + 100 * n + q)
    # Exact enumeration of C(R, n-1) is small for n=4 (C(8,3)=56) and n=5 (C(10,4)=210).
    # For n=6..9, C(2n, n-1) grows up to 43758; we verify exact subset hit probabilities on
    # random (n-1)-subsets (500 per trial) and compare directly against exact combinatorics.
    if n <= 5:
        c_n1 = 0
        c_n2 = 0
        c_n3 = 0
        for _ in range(trials):
            vecs = []
            for _ in range(R):
                while True:
                    v = [rng.randrange(q) for _ in range(n)]
                    if any(v):
                        vecs.append(v)
                        break
            hist = count_hyperplane_hits_for_vectors(vecs, n, q, min_hits=n + 1)
            c_n1 += sum(cnt for h, cnt in hist.items() if h >= n + 1)
            c_n2 += sum(cnt for h, cnt in hist.items() if h >= n + 2)
            c_n3 += sum(cnt for h, cnt in hist.items() if h >= n + 3)
        return {
            "exact_enum": 1.0,
            "emp_N_le_n_minus_1": c_n1 / trials,
            "emp_N_le_n_minus_2": c_n2 / trials,
            "emp_N_le_n_minus_3": c_n3 / trials,
        }

    # For n >= 6: estimate empirical hyperplane hit distribution by sampling 200 random
    # (n-1)-subsets per trial and scaling by C(R, n-1) / C(h, n-1) (Horvitz-Thompson estimator)
    samples_per_trial = 200
    c_total = math.comb(R, n - 1)
    est_n1 = 0.0
    est_n2 = 0.0
    est_n3 = 0.0
    for _ in range(trials):
        vecs = []
        for _ in range(R):
            while True:
                v = [rng.randrange(q) for _ in range(n)]
                if any(v):
                    vecs.append(v)
                    break
        for _ in range(samples_per_trial):
            idxs = rng.sample(range(R), n - 1)
            alpha = left_kernel_vector_fq([vecs[i] for i in idxs], q)
            if alpha is None:
                continue
            hits = 0
            for v in vecs:
                dot = 0
                if q == 16:
                    for a_i, v_i in zip(alpha, v):
                        dot ^= GF16_MUL[a_i][v_i]
                else:
                    for a_i, v_i in zip(alpha, v):
                        dot = (dot + a_i * v_i) % q
                if dot == 0:
                    hits += 1
            if hits >= n + 1:
                w = c_total / (samples_per_trial * math.comb(hits, n - 1))
                est_n1 += w
                if hits >= n + 2:
                    est_n2 += w
                if hits >= n + 3:
                    est_n3 += w
    return {
        "exact_enum": 0.0,
        "emp_N_le_n_minus_1": est_n1 / trials,
        "emp_N_le_n_minus_2": est_n2 / trials,
        "emp_N_le_n_minus_3": est_n3 / trials,
    }


def kipnis_shamir_t26_audit() -> List[Dict[str, object]]:
    """
    Evaluate Kipnis-Shamir / Multi-Slice MinRank bilinear system parameters on T26 GF(16)
    challenge levels n = 3, 4, 5, 8 (gf16_l0_toy_n3 .. gf16_l5_corridor_n8).
    """
    levels = [
        ("gf16_l0_toy_n3", 16, 3, 3, 12, 15),
        ("gf16_l1_small_n4", 16, 4, 8, 36, 28),
        ("gf16_l2_small_n5", 16, 5, 10, 76, 49),
        ("gf16_l5_corridor_n8", 16, 8, 16, 360, 152),
    ]
    rows: List[Dict[str, object]] = []
    for name, q, n, R, m, K in levels:
        for r in (n - 1, n - 2, n - 3):
            if r < 1:
                continue
            codim_r = (n - r) ** 2
            net_codim = codim_r - (n - 1)
            h_needed = max(0, R - r)
            exp_planted_3modes = 3.0 * expected_planted_hyperplanes_ge(n, R, q, h_needed)
            exp_rand_1mode = expected_random_slices_rank_le(n, r, q)
            s_needed = math.ceil(K / net_codim) if net_codim > 0 else None
            # Kipnis-Shamir bilinear system for 1 slice: M_alpha(x) * Y = 0
            # Variables: K (kernel x) + (n-1) (alpha) + r*(n-r) (kernel basis Y)
            ks_vars_1 = K + (n - 1) + r * (n - r)
            ks_eqs_1 = n * (n - r)
            rows.append(
                {
                    "level": name,
                    "n": n,
                    "R": R,
                    "K": K,
                    "target_r": r,
                    "codim_r": codim_r,
                    "net_codim_per_slice": net_codim,
                    "s_needed_to_kill_spurious": s_needed,
                    "exp_planted_3modes": exp_planted_3modes,
                    "exp_rand_bg_1mode": exp_rand_1mode,
                    "ks_vars_1slice": ks_vars_1,
                    "ks_eqs_1slice": ks_eqs_1,
                }
            )
    return rows


def format_report() -> str:
    lines: List[str] = [
        "T44: Projective Hyperplane / Multi-Slice MinRank Cryptanalysis over GF(16) vs GF(251)",
        "=" * 94,
        "",
        "1. Direct verification on open corridor_n8 fixture (results/example_v02_gf16.json, mode u):",
    ]
    fix = count_corridor_n8_fixture_mode_u_subsets()
    lines.append(
        f"   subsets of size 9 with rank<=7  : {fix['subsets_9_rank_le_7']}"
    )
    lines.append(
        f"   subsets of size 10 with rank<=7 : {fix['subsets_10_rank_le_7']}"
    )
    lines.append(
        f"   subsets of size 11 with rank<=7 : {fix['subsets_11_rank_le_7']}"
    )
    lines.append("")
    lines.append(
        "2. Exact Combinatorics vs Monte Carlo (random.Random(2026), 200 trials, R=2n, 1 mode):"
    )
    lines.append(
        "   q   n  R |  E_th[N<=n-1] E_mc[N<=n-1] |  E_th[N<=n-2] E_mc[N<=n-2] |  E_th[N<=n-3] | RandBg(n-2) RandBg(n-3)"
    )
    lines.append("   " + "-" * 107)
    for q in (16, 251):
        for n in range(4, 10):
            R = 2 * n
            th1 = expected_planted_hyperplanes_ge(n, R, q, n + 1)
            th2 = expected_planted_hyperplanes_ge(n, R, q, n + 2)
            th3 = expected_planted_hyperplanes_ge(n, R, q, n + 3)
            bg2 = expected_random_slices_rank_le(n, n - 2, q)
            bg3 = expected_random_slices_rank_le(n, n - 3, q)
            mc = monte_carlo_planted_slices(n, R, q, trials=200, seed=2026)
            lines.append(
                f"  {q:3d}  {n:2d} {R:2d} | {th1:13.3f} {mc['emp_N_le_n_minus_1']:12.3f} |"
                f" {th2:13.4f} {mc['emp_N_le_n_minus_2']:12.4f} |"
                f" {th3:13.5f} | {bg2:11.2e} {bg3:11.2e}"
            )

    lines.append("")
    lines.append(
        "3. Spurious-Solution Barrier & Kipnis-Shamir Bilinear Parameters on T26 GF(16) Levels:"
    )
    lines.append(
        "   Level                 n  R   K  r | codim net_c | s_need | E_planted(3m)  RandBg(1m) | KS_vars KS_eqs"
    )
    lines.append("   " + "-" * 103)
    for row in kipnis_shamir_t26_audit():
        s_str = f"{row['s_needed_to_kill_spurious']:6d}" if row["s_needed_to_kill_spurious"] is not None else "   inf"
        lines.append(
            f"   {row['level']:20s} {row['n']:2d} {row['R']:2d} {row['K']:3d} {row['target_r']:2d} |"
            f" {row['codim_r']:5d} {row['net_codim_per_slice']:+5d} | {s_str} |"
            f" {row['exp_planted_3modes']:13.4f} {row['exp_rand_bg_1mode']:11.2e} |"
            f" {row['ks_vars_1slice']:7d} {row['ks_eqs_1slice']:6d}"
        )

    lines.append("")
    lines.append("4. Verdict for Corridor Point (GF(16), n=8, R=16, m=360, K=152):")
    lines.append(
        "   - For r=7 (codim 1) and r=6 (codim 4): net_codim = (n-r)^2 - (n-1) = -6 and -3 < 0."
    )
    lines.append(
        "     Even a uniform RANDOM 8x8x8 tensor already has ~1.90e7 slices of rank<=7 and"
    )
    lines.append(
        "     ~4.68e3 slices of rank<=6 per mode! Thus r=7 and r=6 slice equations carry ZERO"
    )
    lines.append(
        "     distinguishing power over ker(A) for ANY number of simultaneous slices."
    )
    lines.append(
        "   - For r=5 (codim 9): net_codim = 9 - 7 = +2 > 0, so killing spurious solutions across K=152"
    )
    lines.append(
        "     requires s >= ceil(152 / 2) = 76 independent rank<=5 slices. However, a planted tensor T(W)"
    )
    lines.append(
        "     has only E[N<=5 (3 modes)] = 0.1588 slices (~85% of instances have ZERO rank<=5 slices),"
    )
    lines.append(
        "     a >478x structural slice deficit! Multi-Slice / Projective Hyperplane MinRank is"
    )
    lines.append(
        "     inapplicable at (16, 8, 16, 360) without modifying the corridor parameters."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    report = format_report()
    RESULT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
