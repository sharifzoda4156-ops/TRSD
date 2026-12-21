"""
T46: justified parameter selection for TRSD-SIG-v1 (replaces "research estimates").

For each candidate (q, n, R, m) all attacks implemented in T13-T24, T44 are combined with two
algebraic attack models added here:

  A. Generic hybrid F4/XL (Bettale-Faugere-Perret style): guess k scalar unknowns, solve the
     remaining system of m cubics in N-k unknowns at the Bardet semi-regular degree; cost
     k*log2(q) + log2(row_weight) + 2*log2 C(N-k+d, d)   (Wiedemann, omega = 2 granted to the
     attacker, which is more favourable to the attacker than the omega = 2.807 of T21).
  B. Structured hybrid (block-trilinear Macaulay model of T24): guess t whole rank-one terms
     (t*(3n-2) unknowns), solve the remaining (n, R-t, m) system at the first degree where the
     exact block-trilinear defect Delta_blkTri <= 0; cost t*(3n-2)*log2(q) + log2(weight)
     + 2*log2(columns). If no such degree exists up to d_max the cost is bounded below by the
     matrix size at d_max (a lower bound, flagged with '>=').

Both are HEURISTIC cost models, not proofs; section 3 of the report states where they were
validated against msolve and where they are known to be non-conservative.

Run:  python3 -m experiments.t46_parameter_selection
Writes results/t46_parameter_selection.txt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from experiments.t13_hybrid_support_minors import witness_dof
from experiments.t19_corridor_synthesis import evaluate_candidate
from experiments.t24_block_trilinear_hilbert_r3 import (
    block_trilinear_columns,
    first_block_trilinear_semiregular_deg,
)

RESULT = Path(__file__).resolve().parent.parent / "results" / "t46_parameter_selection.txt"
D_MAX = 30

# Completed msolve points of T16 (results/t16_cubic_dreg.txt), points with exact d_F4 only.
CALIBRATION = [(3, 2, 18, 5), (3, 2, 22, 4), (3, 3, 24, 5), (3, 3, 27, 4)]


def bardet_degree(nvars: int, m: int, d_max: int = 200) -> Optional[int]:
    """First d >= 3 with a non-positive coefficient of (1 - z^3)^m / (1 - z)^nvars."""
    for d in range(3, d_max + 1):
        c = 0
        for j in range(0, d // 3 + 1):
            if j > m:
                break
            term = math.comb(m, j) * math.comb(nvars + d - 3 * j - 1, d - 3 * j)
            c += -term if j & 1 else term
        if c <= 0:
            return d
    return None


def generic_hybrid_bits(n: int, R: int, m: int, q: int) -> Tuple[float, int, int]:
    """Minimum over k of the generic hybrid cost. Returns (bits, k, d)."""
    N = witness_dof(n, R)
    w = 3 * R * n**3
    best = (float("inf"), 0, 0)
    for k in range(0, N, 2):
        d = bardet_degree(N - k, m, d_max=80)
        if d is None:
            continue
        bits = k * math.log2(q) + math.log2(w) + 2.0 * math.log2(math.comb(N - k + d, d))
        if bits < best[0]:
            best = (bits, k, d)
    return best


def structured_hybrid_bits(n: int, R: int, m: int, q: int, t_max: int = 4) -> Tuple[float, int, str]:
    """Min over t guessed terms of the block-trilinear model. Returns (bits, t, note)."""
    best = (float("inf"), 0, "")
    for t in range(0, min(t_max, R - 1) + 1):
        Rr = R - t
        res = first_block_trilinear_semiregular_deg(n, Rr, m, max_d=D_MAX)
        guess = t * (3 * n - 2) * math.log2(q)
        w = 3 * Rr * n**3
        if res is None:
            a = D_MAX // 3
            cols = block_trilinear_columns(n, Rr, a, a, a)
            bits, note = guess + math.log2(w) + 2.0 * math.log2(cols), f">= (no drop up to d={D_MAX})"
        else:
            d, _abc, cols, _rows = res
            bits, note = guess + math.log2(w) + 2.0 * math.log2(cols), f"d={d}"
        if bits < best[0]:
            best = (bits, t, note)
    return best


@dataclass
class Row:
    q: int
    n: int
    R: int
    m: int
    classical: float
    quantum: float
    gen_bits: float
    gen_k: int
    gen_d: int
    str_bits: float
    str_t: int
    str_note: str
    pk_bytes: int
    wit_bytes: int

    @property
    def overall(self) -> float:
        return min(self.classical, self.gen_bits, self.str_bits)

    @property
    def overall_quantum_floor(self) -> float:
        # Quantum: Grover halves exponential enumeration terms; algebraic costs are kept as is
        # (no quantum speed-up is claimed for linear algebra) -> min(T18 quantum, algebraic).
        return min(self.quantum, self.gen_bits, self.str_bits)


def evaluate(q: int, n: int, R: int, m: int) -> Row:
    c = evaluate_candidate(q, n, R, m)
    gb, gk, gd = generic_hybrid_bits(n, R, m, q)
    sb, st, sn = structured_hybrid_bits(n, R, m, q)
    return Row(q, n, R, m, c.min_classical_bits, c.min_quantum_bits, gb, gk, gd, sb, st, sn,
               c.seed_instance_bytes, c.witness_bytes)


def candidate_for_n(n: int) -> Tuple[int, int]:
    """Project rule: R = 2n and m = dof + 8 (strictly below D_3 = (n-1)^2 n)."""
    R = 2 * n
    m = witness_dof(n, R) + 8
    assert m < (n - 1) ** 2 * n
    return R, m


def report() -> str:
    L: List[str] = []
    P = L.append
    P("T46: parameter selection for TRSD-SIG-v1 (q = 16)")
    P("=" * 110)
    P("All numbers are log2 of operations in the models stated in the module docstring; they are")
    P("cost-model estimates, not proofs, and no external cryptanalysis has been performed.")
    P("")
    P("1. Candidate sweep, R = 2n, m = R(3n-2) + 8 (pure-cubic window m <= D_3, Koszul threshold R > R_kosz)")
    P("-" * 110)
    P(f"{'n':>2} {'R':>3} {'m':>4} | {'T13-T18 cl.':>11} {'T18 quant.':>10} | {'generic hybrid (k,d)':>22} | "
      f"{'block-trilinear hybrid':>28} | {'min cl.':>7} {'pk B':>5} {'wit B':>6}")
    rows = []
    for n in range(8, 16):
        R, m = candidate_for_n(n)
        r = evaluate(16, n, R, m)
        rows.append(r)
        P(f"{n:2d} {R:3d} {m:4d} | {r.classical:11.1f} {r.quantum:10.1f} | "
          f"{r.gen_bits:10.1f} ({r.gen_k:3d},{r.gen_d:2d}) | "
          f"{r.str_bits:10.1f} t={r.str_t} {r.str_note:>14s} | {r.overall:7.1f} {r.pk_bytes:5d} {r.wit_bytes:6d}")
    P("")
    P("2. Selection by security target")
    P("-" * 110)
    weakest = min(r.overall for r in rows[:1])
    P(f"  n = 8 is the smallest admissible n (section 4) and its weakest modelled attack is 2^{weakest:.0f}")
    P("  (a truncation lower bound, see section 3), above 2^256. The algebraic problem therefore does not")
    P("  force larger n for 128, 192 or 256-bit targets in these models. What does bind is the proof layer:")
    P("  TZK2 gives 128.42-bit QROM soundness (T29), so 192/256-bit signatures would need new TZK2")
    P("  profiles (more repetitions), which this task does not provide. Larger n only costs size:")
    P("  pk 212 B -> 681 B between n = 8 and n = 15 without a gain that any target needs.")
    P("")
    base = rows[0]
    P("3. Chosen point (8, 16, 360) over GF(16): margin analysis")
    P("-" * 110)
    P(f"  weakest modelled classical attack: 2^{base.overall:.1f} "
      f"(generic hybrid 2^{base.gen_bits:.1f} at k={base.gen_k}, Bardet d={base.gen_d}; "
      f"block-trilinear 2^{base.str_bits:.1f}, {base.str_note})")
    P(f"  margin over 128 bits: {base.overall - 128:.1f} bits; the proof layer (TZK2 QROM soundness 128.42 bits,")
    P("  T29) is the binding constraint of the signature, not the algebraic problem.")
    P("")
    P("4. Why n = 8, R = 16, m = 360 (and not smaller)")
    P("-" * 110)
    P("  n = 7 is excluded structurally: dof = 266 > D_3 = 252, so the window dof <= m <= D_3 is empty (T19).")
    P("  m = 360 = dof + 8 keeps the witness determined by the measurements with 8 spare equations and stays")
    P("  below the D_3 = 392 boundary where cross-block syzygies appear (T21, T24).")
    P("")
    P("5. Calibration of the block-trilinear estimator against measured msolve F4 degrees (T16, F_32003)")
    P("-" * 110)
    P(f"  {'n':>2} {'R':>2} {'m':>4} {'D_3':>4} {'in window':>9} {'msolve d_F4':>11} {'model d':>8}  comment")
    for (n, R, m, meas) in CALIBRATION:
        res = first_block_trilinear_semiregular_deg(n, R, m, max_d=D_MAX)
        pred = res[0] if res else None
        d3 = (n - 1) ** 2 * n
        inw = witness_dof(n, R) <= m <= d3
        cm = "model = measured" if pred == meas else ("model OVER-estimates degree" if pred and pred > meas else "")
        P(f"  {n:2d} {R:2d} {m:4d} {d3:4d} {str(inw):>9s} {meas:11d} {str(pred):>8s}  {cm}")
    P("  No calibration point lies inside the window (n >= 4 needed; msolve times out there, T16 gives only")
    P("  d_F4 >= 6 for n = 4, R = 3, m = 30 against model d = 19). For R >= 3 the model over-estimates the")
    P("  degree that F4 actually needs. Consequence: the 2^299 figure is a model value, NOT a proven lower")
    P("  bound, and the closing statement is limited to: no known attack and no tested structure gives a")
    P("  cheaper path; this is exactly what external cryptanalysis of the T26 challenges must test.")
    return "\n".join(L) + "\n"


def main() -> int:
    text = report()
    RESULT.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
