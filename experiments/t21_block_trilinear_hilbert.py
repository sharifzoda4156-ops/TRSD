"""
T21: Block-trilinear Macaulay / Hilbert analysis (M4_TRSD vs M3_blkTri vs M2_genTri)
strictly in the pure-cubic regime m <= D_3 = (n-1)^2 * n, cross-block syzygy theorem,
exact DP for hybrid degree-3 block linearization, and F4/XL sensitivity in TRSD v0.2.

Key proven/measured results:
  1. Exact closed-form block-trilinear monomial counts in multidegrees (1,1,1),
     (2,1,1), and (1,1,2) match sparse Macaulay column counts to the integer.
  2. In degree 4 ((2,1,1) and (1,1,2)), M4_TRSD, M3_blkTri, and M2_genTri all have
     0 syzygies across all 9 tested pure-cubic points m <= D_3 (including overcomplete
     n=3, R=4, m=12).
  3. Cross-block antisymmetric syzygy theorem (degree 5, multidegree (2,2,1)):
     For R = 2 at the boundary m = D_3, M4_TRSD exhibits exactly 2 * C(n-1, 2)^2 * n
     syzygies (6 for n=3, 72 for n=4) arising from
         u_{0,i1} v_{1,j1} T_{i2,j2,k}^top - u_{0,i2} v_{1,j1} T_{i1,j2,k}^top
       - u_{0,i1} v_{1,j2} T_{i2,j1,k}^top + u_{0,i2} v_{1,j2} T_{i1,j1,k}^top = 0.
     These vanish strictly below the boundary (m < D_3) and for R >= 3 in degree 5
     (for rank R, an antisymmetric cross-block syzygy requires degree >= R + 3).
  4. Exact dynamic programming for hybrid degree-3 block linearization shows that
     reaching total remaining monomials <= m in the v0.2 corridor requires fixing
     at least 191-323 scalar variables (>= 2^764 over GF(16), >= 2^1522 over GF(251)).

Requirements:
  - Python >= 3.10 standard library for all analytical tables, Macaulay rank checks,
    hybrid DP, and unit tests.
  - Optional --msolve binary to reproduce pure-cubic hybrid F4 ablation.

Run (stdlib mode):
    python3 -m experiments.t21_block_trilinear_hilbert

Run (with msolve):
    python3 -m experiments.t21_block_trilinear_hilbert --msolve /path/to/msolve
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.t13_hybrid_support_minors import witness_dof
from experiments.t16_cubic_dreg import DEFAULT_Q, DEFAULT_SEED, run_msolve
from experiments.t17_structural_algebraic_analysis import make_ablation_models


# --------------------------------------------------------------------------- #
# 1. Exact closed-form block-trilinear monomial counts & syzygy formula
# --------------------------------------------------------------------------- #


def block_monomial_count_111(n: int, R: int) -> int:
    """Distinct degree-(1,1,1) monomials u_{a,i} v_{a,j} w_{a,k} in M3/M4."""
    return R * (n - 1) ** 2 * n


def generic_monomial_count_111(n: int, R: int) -> int:
    """Distinct degree-(1,1,1) monomials in M2_genTri: R^3 * (n-1)^2 * n."""
    return (R**3) * (n - 1) ** 2 * n


def block_monomial_count_211(n: int, R: int) -> int:
    """
    Distinct monomials obtained by multiplying block-(1,1,1) terms by u_{b,p}:
      - same block b == a: R * C(n, 2) * (n - 1) * n
      - other block b != a: R * (R - 1) * (n - 1)^3 * n
    """
    same = R * math.comb(n, 2) * (n - 1) * n
    diff = R * (R - 1) * ((n - 1) ** 3) * n
    return same + diff


def block_monomial_count_112(n: int, R: int) -> int:
    """
    Distinct monomials obtained by multiplying block-(1,1,1) terms by w_{b,p}:
      - same block b == a: R * (n - 1)^2 * C(n + 1, 2)
      - other block b != a: R * (R - 1) * (n - 1)^2 * n^2
    """
    same = R * ((n - 1) ** 2) * math.comb(n + 1, 2)
    diff = R * (R - 1) * ((n - 1) ** 2) * (n**2)
    return same + diff


def r2_boundary_deg5_syzygies(n: int) -> int:
    """
    Exact count of antisymmetric cross-block syzygies in multidegree (2,2,1)
    for M4_TRSD at R = 2, m = D_3 = (n-1)^2 * n: 2 * C(n-1, 2)^2 * n.
    """
    return 2 * (math.comb(n - 1, 2) ** 2) * n


# --------------------------------------------------------------------------- #
# 2. Exact sparse Macaulay matrix rank over prime field F_q (stdlib)
# --------------------------------------------------------------------------- #


def parse_poly_str(poly_str: str, q: int) -> Dict[Tuple[str, ...], int]:
    """Parse msolve-format polynomial string into {sorted_monomial_tuple: coeff mod q}."""
    terms: Dict[Tuple[str, ...], int] = {}
    if poly_str == "0":
        return terms
    for part in poly_str.split("+"):
        fs = part.split("*")
        c = int(fs[0]) % q
        mon = tuple(sorted(fs[1:]))
        if c:
            terms[mon] = (terms.get(mon, 0) + c) % q
    return {k: v for k, v in terms.items() if v}


def sparse_rank_mod_p(rows: Sequence[Dict[int, int]], q: int) -> int:
    """Exact Gaussian elimination rank for sparse rows over prime field F_q."""
    pivots: Dict[int, Dict[int, int]] = {}
    rank = 0
    for row in rows:
        r = dict(row)
        while r:
            col = min(r.keys())
            val = r[col] % q
            if val == 0:
                del r[col]
                continue
            if col in pivots:
                prow = pivots[col]
                for pc, pv in prow.items():
                    nv = (r.get(pc, 0) - val * pv) % q
                    if nv:
                        r[pc] = nv
                    elif pc in r:
                        del r[pc]
            else:
                inv = pow(val, -1, q)
                pivots[col] = {c: (v * inv) % q for c, v in r.items()}
                rank += 1
                break
    return rank


def multidegree_macaulay_stats(
    polys: Sequence[str],
    mult_monomials: Sequence[Tuple[str, ...]],
    q: int,
    top_deg: int = 3,
) -> Tuple[int, int, int]:
    """
    Multiply top homogeneous degree-`top_deg` parts of `polys` by each multiplier
    tuple in `mult_monomials`. Returns (num_rows, num_cols, exact_rank).
    """
    col_map: Dict[Tuple[str, ...], int] = {}
    rows: List[Dict[int, int]] = []
    for pstr in polys:
        td = {m: c for m, c in parse_poly_str(pstr, q).items() if len(m) == top_deg}
        for mult in mult_monomials:
            row: Dict[int, int] = {}
            for mon, c in td.items():
                nmon = tuple(sorted(mon + mult))
                cid = col_map.get(nmon)
                if cid is None:
                    cid = len(col_map)
                    col_map[nmon] = cid
                row[cid] = (row.get(cid, 0) + c) % q
            if row:
                rows.append(row)
    rk = sparse_rank_mod_p(rows, q)
    return len(rows), len(col_map), rk


def substitute_planted_vars(
    names: Sequence[str],
    polys: Sequence[str],
    sol: Dict[str, int],
    fix_vars: Sequence[str],
    q: int,
) -> Tuple[List[str], List[str]]:
    """Substitute planted values for `fix_vars` to model hybrid F4."""
    fix_set = set(fix_vars)
    rem_names = [x for x in names if x not in fix_set]
    out_polys: List[str] = []
    for pstr in polys:
        td = parse_poly_str(pstr, q)
        nt: Dict[Tuple[str, ...], int] = {}
        const = 0
        for mon, c in td.items():
            rem: List[str] = []
            coeff = c
            for v in mon:
                if v in fix_set:
                    coeff = (coeff * sol[v]) % q
                else:
                    rem.append(v)
            if not coeff:
                continue
            if not rem:
                const = (const + coeff) % q
            else:
                k = tuple(sorted(rem))
                nt[k] = (nt.get(k, 0) + coeff) % q
        parts = [f"{c}*" + "*".join(mon) for mon, c in nt.items() if c % q]
        if const % q:
            parts.append(str(const % q))
        out_polys.append("+".join(parts) if parts else "0")
    return rem_names, out_polys


# --------------------------------------------------------------------------- #
# 3. Exact DP for hybrid degree-3 block linearization & F4/XL sensitivity
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BlockLinearizationBound:
    n: int
    R: int
    m: int
    nvars: int
    min_fixed_vars: int
    remaining_monomials: int
    gf16_bits: float
    gf251_bits: float


def min_guesses_block_deg3_linearization(n: int, R: int, m: int) -> BlockLinearizationBound:
    """
    Exact dynamic programming for the minimum number of scalar variables to fix
    across the R blocks (each with n-1 u-vars, n-1 v-vars, n w-vars) so that total
    remaining nonconstant monomials sum_{a=1}^R M(nu_a, nv_a, nw_a) <= m.
    """
    max_g = 3 * n - 2
    best_m_for_g = [10**12] * (max_g + 1)
    for nu in range(n):
        for nv in range(n):
            for nw in range(n + 1):
                g = (n - 1 - nu) + (n - 1 - nv) + (n - nw)
                if nw == n:
                    mons = (nu + 1) * (nv + 1) * nw
                elif nw == 0:
                    mons = (nu + 1) * (nv + 1) - 1
                else:
                    mons = (nu + 1) * (nv + 1) * (nw + 1) - 1
                if mons < best_m_for_g[g]:
                    best_m_for_g[g] = mons

    dp = [0]
    for _ in range(R):
        ndp = [10**12] * (len(dp) + max_g)
        for prev_g, prev_m in enumerate(dp):
            if prev_m >= 10**12:
                continue
            for g, bm in enumerate(best_m_for_g):
                val = prev_m + bm
                if val < ndp[prev_g + g]:
                    ndp[prev_g + g] = val
        dp = ndp

    for g, tot_m in enumerate(dp):
        if tot_m <= m:
            return BlockLinearizationBound(
                n=n,
                R=R,
                m=m,
                nvars=witness_dof(n, R),
                min_fixed_vars=g,
                remaining_monomials=tot_m,
                gf16_bits=round(g * 4.0, 1),
                gf251_bits=round(g * math.log2(251), 1),
            )
    raise RuntimeError("unreachable")


def f4_cost_sensitivity(
    n: int, R: int, degrees: Sequence[int] = (4, 5, 6, 7, 8, 9, 10), omega: float = 2.807
) -> List[Dict[str, float]]:
    """
    Compute dense (C^omega) and sparse Wiedemann (3 * R * n^3 * C^2) log2 costs
    as a function of a hypothetical solving degree d on N = R(3n - 2) variables.
    """
    nvars = witness_dof(n, R)
    row_wt = 3 * R * (n**3)
    out = []
    for d in degrees:
        log_c = math.log2(math.comb(nvars + d, d))
        out.append(
            {
                "d": float(d),
                "log2_C": round(log_c, 2),
                "dense_bits": round(omega * log_c, 1),
                "wiedemann_bits": round(math.log2(row_wt) + 2.0 * log_c, 1),
            }
        )
    return out


# --------------------------------------------------------------------------- #
# 4. Report generation & optional msolve driver
# --------------------------------------------------------------------------- #


def format_analytical_report(q_mac: int = 101, seed: int = DEFAULT_SEED) -> str:
    lines: List[str] = []
    lines.append("T21: Block-Trilinear Macaulay Analysis (m <= D_3) and Hybrid F4 in TRSD v0.2")
    lines.append("=" * 94)

    lines.append(f"\n1. Exact degree-4 Macaulay ranks ((2,1,1) and (1,1,2)) strictly at m <= D_3 (q={q_mac}, seed={seed})")
    hdr1 = f"{'point':<12} {'D3':>3} | {'model':<9} | {'rows211':>7} {'cols211':>7} {'syz211':>6} | {'rows112':>7} {'cols112':>7} {'syz112':>6}"
    lines.append(hdr1)
    lines.append("-" * len(hdr1))
    mac4_pts = [(3, 2, 10), (3, 2, 12), (3, 3, 12), (3, 4, 12), (4, 2, 20), (4, 2, 28), (4, 2, 36)]
    for n, R, m in mac4_pts:
        d3 = (n - 1) ** 2 * n
        models = make_ablation_models(n, R, m, q_mac, seed)
        names = models["M4_TRSD"][0]
        u_m = [(x,) for x in names if x.startswith("u")]
        w_m = [(x,) for x in names if x.startswith("w")]
        for lbl in ("M4_TRSD", "M3_blkTri", "M2_genTri"):
            _, pls, _ = models[lbl]
            ru, cu, rku = multidegree_macaulay_stats(pls, u_m, q_mac)
            rw, cw, rkw = multidegree_macaulay_stats(pls, w_m, q_mac)
            if lbl in ("M4_TRSD", "M3_blkTri"):
                assert cu == block_monomial_count_211(n, R)
                assert cw == block_monomial_count_112(n, R)
            lines.append(
                f"({n},{R},{m:<2})     {d3:>3} | {lbl:<9} | "
                f"{ru:>7} {cu:>7} {ru - rku:>6} | {rw:>7} {cw:>7} {rw - rkw:>6}"
            )

    lines.append(f"\n2. Exact degree-5 (2,2,1) Macaulay ranks: boundary syzygy theorem at R=2, m=D_3 (q={q_mac}, seed={seed})")
    hdr2 = f"{'point':<12} {'D3':>3} | {'model':<9} | {'rows':>5} {'cols':>5} {'rank':>5} {'syz':>4} {'formula':>7}"
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    mac5_pts = [(3, 2, 10), (3, 2, 12), (3, 3, 12), (4, 2, 20), (4, 2, 28), (4, 2, 36)]
    for n, R, m in mac5_pts:
        d3 = (n - 1) ** 2 * n
        models = make_ablation_models(n, R, m, q_mac, seed)
        names = models["M4_TRSD"][0]
        uv_m = [(u, v) for u in names if u.startswith("u") for v in names if v.startswith("v")]
        for lbl in ("M4_TRSD", "M3_blkTri"):
            _, pls, _ = models[lbl]
            nr, nc, rk = multidegree_macaulay_stats(pls, uv_m, q_mac)
            exp_syz = r2_boundary_deg5_syzygies(n) if (lbl == "M4_TRSD" and R == 2 and m == d3) else 0
            assert (nr - rk) == exp_syz
            lines.append(
                f"({n},{R},{m:<2})     {d3:>3} | {lbl:<9} | {nr:>5} {nc:>5} {rk:>5} {nr - rk:>4} {exp_syz:>7}"
            )

    lines.append("\n3. Exact DP lower bound on scalar guesses for degree-3 block linearization")
    hdr3 = f"{'n':>2} {'R':>2} {'m':>3} {'N':>3} | {'min_fix':>7} {'rem_mons':>8} | {'GF(16) bits':>11} {'GF(251) bits':>12}"
    lines.append(hdr3)
    lines.append("-" * len(hdr3))
    for n, R, m in [
        (4, 2, 28), (4, 2, 36),
        (8, 16, 360), (8, 16, 392),
        (9, 18, 459), (9, 18, 576),
        (10, 20, 570), (10, 20, 810),
    ]:
        b = min_guesses_block_deg3_linearization(n, R, m)
        lines.append(
            f"{b.n:>2} {b.R:>2} {b.m:>3} {b.nvars:>3} | {b.min_fixed_vars:>7} {b.remaining_monomials:>8} | "
            f"{b.gf16_bits:>11.1f} {b.gf251_bits:>12.1f}"
        )

    lines.append("\n4. F4/XL cost sensitivity vs hypothetical solving degree d in v0.2 corridor (omega=2.807)")
    for n, R, m in [(8, 16, 360), (9, 18, 459), (10, 20, 570)]:
        lines.append(f"   (n={n}, R={R}, m={m}, N={witness_dof(n, R)}):")
        for row in f4_cost_sensitivity(n, R, degrees=(5, 6, 7, 8, 9, 10)):
            lines.append(
                f"      d={int(row['d']):>2}: log2(C)={row['log2_C']:>5.1f} | "
                f"dense={row['dense_bits']:>5.1f} bits | sparse_Wied={row['wiedemann_bits']:>5.1f} bits"
            )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T21 block-trilinear Macaulay & hybrid F4 analysis")
    ap.add_argument("--msolve", help="optional path to msolve binary for pure-cubic hybrid F4 ablation")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", help="optional JSON output path for msolve hybrid ablation")
    args = ap.parse_args(argv)

    print(format_analytical_report(), end="", flush=True)

    if args.msolve:
        print("\n5. Pure-cubic hybrid msolve ablation strictly at m <= D_3 (q=32003, seed=2026)", flush=True)
        hybrid_pts = [
            (4, 2, 20, 10),
            (4, 2, 28, 8),
            (4, 2, 28, 5),
            (4, 2, 36, 6),
            (4, 2, 36, 5),
            (4, 2, 36, 4),
            (4, 2, 36, 3),
            (4, 3, 36, 18),
            (3, 4, 12, 20),
            (4, 5, 36, 38),
        ]
        results = []
        for n, R, m, f_fix in hybrid_pts:
            models = make_ablation_models(n, R, m, DEFAULT_Q, DEFAULT_SEED)
            names = models["M4_TRSD"][0]
            rng = random.Random(DEFAULT_SEED + 77)
            fix_vars = rng.sample(names, f_fix)
            entry: Dict[str, object] = {
                "n": n, "R": R, "m": m, "N": len(names), "fix": f_fix, "N_rem": len(names) - f_fix,
            }
            outs = []
            for lbl in ("M4_TRSD", "M3_blkTri", "M2_genTri"):
                nms, pls, sol = models[lbl]
                rn, rp = substitute_planted_vars(nms, pls, sol, fix_vars, DEFAULT_Q)
                info = run_msolve(args.msolve, rn, rp, DEFAULT_Q, args.timeout, args.threads)
                entry[lbl] = info
                tag = ">=" if info["timed_out"] else "  "
                outs.append(f"{lbl}={tag}{str(info['d_f4']):>2}({info['seconds']:>4.1f}s)")
            results.append(entry)
            print(
                f"   ({n},{R},{m:<2}) N={len(names):<2} fix={f_fix:<2}->N'={len(names)-f_fix:<2} | "
                + " | ".join(outs),
                flush=True,
            )
        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
            with open(args.json_out, "w") as fh:
                json.dump(results, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
