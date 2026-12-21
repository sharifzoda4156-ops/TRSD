"""
T19: Unified corridor synthesis across all analyzed solver families (T13-T18)
and formal criteria for exiting HOLD into TRSD v0.2 (REVISE).

Combines:
  - Kernel enumeration (classical and asymptotic Grover) [T13, T18]
  - Hybrid Koszul flattening + Support Minors [T13, T14]
  - Meet-in-the-middle, BJMM-2 representation technique, vOW, Ambainis [T15, T18]
  - Gauge-induced degree layer bound m <= D_3 = (n-1)^2 * n and multigraded bounds [T16, T17]
  - Instance and witness byte sizes (explicit A vs 32-byte XOF seed) [T12, T13]

Note: No signature scheme is designed and no cryptographic security is claimed.
All algebraic/quantum numbers are asymptotic model estimates (constants omitted).

Requirements: Python >= 3.10 standard library only.

Run:
    python3 -m experiments.t19_corridor_synthesis
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from experiments.t13_hybrid_support_minors import (
    best_hybrid_koszul_estimate,
    koszul_spec,
    witness_dof,
)
from experiments.t17_structural_algebraic_analysis import (
    cubic_pure_window,
    degree_layer_counts,
)
from experiments.t18_representations_and_generator import (
    exact_collinear_prob_one_mode,
    exact_zero_gauge_coord_prob,
    memory_and_quantum_summary,
    optimize_representation_2level,
)


@dataclass(frozen=True)
class CorridorCandidate:
    q: int
    n: int
    R: int
    m: int
    n3: int
    dof: int
    d3_cap: int
    m2_quadrics: int
    K: int
    ker_cl_bits: float
    ker_q_bits: float
    koszul_sm_bits: float
    bjmm2_bits: float
    ambainis_q_bits: float
    min_classical_bits: float
    min_quantum_bits: float
    pure_cubic: bool
    seed_instance_bytes: int
    explicit_a_bytes: int
    witness_bytes: int
    p_zero_gauge: float
    p_collinear_mode: float


def _bits_per_elem(q: int) -> int:
    return math.ceil(math.log2(q))


def evaluate_candidate(q: int, n: int, R: int, m: int, seed_bytes: int = 32) -> CorridorCandidate:
    """Assemble all T12-T18 metrics for a single corridor parameter tuple (q, n, R, m)."""
    n3 = n**3
    dof = witness_dof(n, R)
    ly = degree_layer_counts(n, m)
    K = n3 - m

    kosz = best_hybrid_koszul_estimate(n, R, m, q)
    bjmm = optimize_representation_2level(n, q, R, m)
    mq = memory_and_quantum_summary(n, q, R, m)

    min_cl = min(mq.kernel_classical, kosz.total_bits, bjmm.time_bits)
    min_q = min(mq.kernel_grover, mq.mitm_quantum_grover, mq.mitm_quantum_ambainis)

    bpe = _bits_per_elem(q)
    y_bytes = math.ceil(m * bpe / 8)
    seed_inst = seed_bytes + y_bytes
    explicit_a = math.ceil(m * n3 * bpe / 8)
    # Uncompressed witness: 3 * R * n field elements
    wit_bytes = math.ceil(3 * R * n * bpe / 8)

    return CorridorCandidate(
        q=q,
        n=n,
        R=R,
        m=m,
        n3=n3,
        dof=dof,
        d3_cap=ly.d3_cap,
        m2_quadrics=ly.m2,
        K=K,
        ker_cl_bits=round(mq.kernel_classical, 1),
        ker_q_bits=round(mq.kernel_grover, 1),
        koszul_sm_bits=round(kosz.total_bits, 1),
        bjmm2_bits=round(bjmm.time_bits, 1),
        ambainis_q_bits=round(mq.mitm_quantum_ambainis, 1),
        min_classical_bits=round(min_cl, 1),
        min_quantum_bits=round(min_q, 1),
        pure_cubic=(ly.m2 == 0 and ly.m1 == 0),
        seed_instance_bytes=seed_inst,
        explicit_a_bytes=explicit_a,
        witness_bytes=wit_bytes,
        p_zero_gauge=exact_zero_gauge_coord_prob(n, q, R),
        p_collinear_mode=exact_collinear_prob_one_mode(n, q, R),
    )


def revised_v02_window(
    n: int, R: int, q: int, sec_bits: int = 128, quantum_kernel: bool = True
) -> Optional[Tuple[int, int]]:
    """
    Revised v0.2 measurement window incorporating all four conditions:
      1. m >= dof = R(3n - 2)                         (witness uniqueness / non-underdetermined, T13/T15)
      2. m <= n^3 - ceil(c * sec_bits / log2(q))      (kernel enumeration, c=2 for Grover, T13/T18)
      3. m <= D_3 = (n - 1)^2 * n                     (pure-cubic: zero gauge-induced quadrics, T17)
      4. R > r_kosz_max(n)                            (above Koszul flattening threshold, T13)
    Returns (m_lo, m_hi) if non-empty and R > r_kosz_max(n), else None.
    """
    spec = koszul_spec(n)
    if R <= spec.r_kosz_max:
        return None
    w = cubic_pure_window(n, R, q, sec_bits=sec_bits, quantum=quantum_kernel)
    return w["pure_cubic_window"]


SYNTHESIS_POINTS: List[Tuple[int, int, int, int]] = [
    # Old corridor (n=7): inevitably above D_3 = 252
    (16, 7, 14, 273),
    (251, 7, 14, 273),
    # Revised v0.2 pure-cubic corridor (n >= 8, m <= D_3)
    (16, 8, 16, 360),
    (16, 8, 16, 392),
    (251, 8, 16, 360),
    (251, 8, 16, 392),
    (16, 9, 18, 459),
    (16, 9, 18, 576),
    (251, 9, 18, 459),
    (16, 10, 20, 570),
    (251, 10, 20, 570),
]


def format_synthesis_report() -> str:
    lines: List[str] = []
    lines.append("T19: Unified TRSD Corridor Synthesis (T13-T18) and Exit-HOLD Assessment")
    lines.append("=" * 98)

    lines.append("\n1. Combined solver bounds (log2) and data sizes across corridor candidates")
    hdr = (
        f"{'q':>3} {'n':>2} {'R':>2} {'m':>3} {'D3':>3} {'m2':>2} {'K':>3} | "
        f"{'Ker':>6} {'KoszSM':>6} {'BJMM2':>6} | {'KerQ':>6} {'AmbQ':>6} | "
        f"{'instB':>5} {'witB':>4} {'A_KB':>6} | {'pure'}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for q, n, R, m in SYNTHESIS_POINTS:
        c = evaluate_candidate(q, n, R, m)
        tag = "YES" if c.pure_cubic else "NO"
        lines.append(
            f"{c.q:>3} {c.n:>2} {c.R:>2} {c.m:>3} {c.d3_cap:>3} {c.m2_quadrics:>2} {c.K:>3} | "
            f"{c.ker_cl_bits:>6.1f} {c.koszul_sm_bits:>6.1f} {c.bjmm2_bits:>6.1f} | "
            f"{c.ker_q_bits:>6.1f} {c.ambainis_q_bits:>6.1f} | "
            f"{c.seed_instance_bytes:>5d} {c.witness_bytes:>4d} {c.explicit_a_bytes/1024:>6.1f} | {tag}"
        )

    lines.append("\n2. Revised v0.2 pure-cubic window [dof, min(D_3, m_max_ker)] (Grover-128 kernel bound)")
    hdr2 = f"{'n':>2} {'R':>2} {'r_kosz':>6} {'dof':>4} {'D3':>4} | {'GF(16) v0.2 window':<20} {'GF(251) v0.2 window':<20}"
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    for n, R in [(7, 14), (8, 16), (8, 17), (9, 18), (9, 20), (10, 20), (10, 24)]:
        spec = koszul_spec(n)
        w16 = revised_v02_window(n, R, 16, sec_bits=128, quantum_kernel=True)
        w251 = revised_v02_window(n, R, 251, sec_bits=128, quantum_kernel=True)
        s16 = f"[{w16[0]}, {w16[1]}] (w={w16[1]-w16[0]+1})" if w16 else "EMPTY"
        s251 = f"[{w251[0]}, {w251[1]}] (w={w251[1]-w251[0]+1})" if w251 else "EMPTY"
        lines.append(
            f"{n:>2} {R:>2} {spec.r_kosz_max:>6} {witness_dof(n, R):>4} {(n-1)**2*n:>4} | "
            f"{s16:<20} {s251:<20}"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    print(format_synthesis_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
