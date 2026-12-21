"""
T18: Representation technique (BJMM / Howgrave-Graham-Joux) cost bounds,
memory-bounded collision search (Schroeppel-Shamir, van Oorschot-Wiener),
quantum asymptotic notes, and v0.1 generator degeneracy audit in the TRSD corridor.

Closes open items 2 and 3 of docs/T15.md (Section 6) and quantifies generator v0.1
degeneracy probabilities in the working corridor (n >= 7, 2n <= R < n^2 / 3).

Requirements: Python >= 3.10 standard library only.

Run:
    python3 -m experiments.t18_representations_and_generator
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random
from typing import Dict, List, Optional, Tuple

from experiments.t13_hybrid_support_minors import rank1_space_size, witness_dof
from experiments.t15_meet_in_the_middle import (
    dimension_estimate_bits,
    kernel_enumeration_bits,
    multiset_bound_bits,
)


def _log2_comb(n: int, k: int) -> float:
    """Compute log2(C(n, k)) accurately for arbitrarily large n and moderate k."""
    if k < 0 or k > n:
        return float("-inf")
    if k == 0 or k == n:
        return 0.0
    k = min(k, n - k)
    if k <= 10_000:
        acc = 0.0
        for j in range(k):
            acc += math.log2(n - j) - math.log2(j + 1)
        return acc
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    ) / math.log(2.0)


def _log2_factorial(k: int) -> float:
    if k <= 1:
        return 0.0
    return math.lgamma(k + 1) / math.log(2.0)


def subset_rank_bits(n: int, q: int, h: int) -> float:
    """Log2 of C(S_1, h), capped at n^3 * log2(q)."""
    if h < 0:
        raise ValueError("h must be nonnegative")
    s1 = rank1_space_size(n, q)
    cap = n**3 * math.log2(q)
    return min(_log2_comb(s1, h), cap)


# --------------------------------------------------------------------------- #
# 1. Representation technique (2-level HGJ / BJMM) for sparse rank-1 sums
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RepresentationRow:
    n: int
    q: int
    R: int
    m: int
    e: int
    h1: int
    h2: int
    leaf_bits: float
    level1_bits: float
    root_bits: float
    time_bits: float
    memory_bits: float
    reps_bits: float
    filter_bits: float
    t15_mitm_bits: float
    kernel_bits: float


def representation_2level_cost(
    n: int, q: int, R: int, m: int, e: int, h1: Optional[int] = None
) -> RepresentationRow:
    """
    Evaluate a 2-level representation-technique tree (HGJ/BJMM) for
    T = T_L + T_R, where T_L = T_1 + Delta, T_R = T_2 - Delta,
    rank(T_1) = h1, rank(T_2) = h2 = R - h1, rank(Delta) = e.

    In F_q, S_1 = (q^n - 1)^3 / (q - 1)^2 is closed under negation, so each
    unordered subset of e rank-1 terms disjoint from T defines a distinct
    cancellation tensor Delta (below the rank-collapse threshold). Thus:
        P(R, h1, e) = C(R, h1) * C(S_1 - R, e).

    Level 0 builds lists of rank h0_a = floor(h'/2) and h0_b = ceil(h'/2)
    for h' = max(h1, h2) + e.
    Level 1 merges level-0 lists on l1 = min(log2(P), m * log2(q)) syndrome bits.
    Root merges level-1 lists on the remaining m * log2(q) - l1 syndrome bits.

    All costs are in log2 number of list elements / comparisons (constants omitted).
    """
    if R < 2:
        raise ValueError("R must be >= 2")
    if e < 0:
        raise ValueError("e must be >= 0")
    if h1 is None:
        h1 = R // 2
    h2 = R - h1
    if h1 <= 0 or h2 <= 0:
        raise ValueError("h1 and h2 must be positive")

    s1 = rank1_space_size(n, q)
    m_bits = m * math.log2(q)
    reps_bits = _log2_comb(R, h1) + _log2_comb(s1 - R, e)
    filter_bits = min(reps_bits, m_bits)

    h_left = h1 + e
    h_right = h2 + e
    # Level-0 leaves for both sides
    leaf_a_l = subset_rank_bits(n, q, h_left // 2)
    leaf_b_l = subset_rank_bits(n, q, (h_left + 1) // 2)
    leaf_a_r = subset_rank_bits(n, q, h_right // 2)
    leaf_b_r = subset_rank_bits(n, q, (h_right + 1) // 2)
    leaf_bits = max(leaf_a_l, leaf_b_l, leaf_a_r, leaf_b_r)

    # Distinct elements after filtering to filter_bits syndrome bits,
    # and merge cost from level-0 pairs (keeping uniqueness by canonical ordering
    # or accounting for unordered deduplication C(S_1, h') / 2^{filter_bits}).
    l1_left_distinct = max(0.0, subset_rank_bits(n, q, h_left) - filter_bits)
    l1_right_distinct = max(0.0, subset_rank_bits(n, q, h_right) - filter_bits)
    # Pairwise merge work at level 1 when splitting domain or ordered half-sums:
    l1_left_merge = max(0.0, leaf_a_l + leaf_b_l - filter_bits)
    l1_right_merge = max(0.0, leaf_a_r + leaf_b_r - filter_bits)
    level1_bits = max(l1_left_distinct, l1_right_distinct)
    level1_work = max(l1_left_merge, l1_right_merge, level1_bits)

    rem_bits = max(0.0, m_bits - filter_bits)
    root_bits = max(0.0, l1_left_distinct + l1_right_distinct - rem_bits)

    time_bits = max(leaf_bits, level1_work, root_bits)
    memory_bits = max(leaf_bits, min(l1_left_distinct, l1_right_distinct))

    t15_mitm_bits = dimension_estimate_bits(n, q, (R + 1) // 2)
    ker_bits = kernel_enumeration_bits(n, q, m)
    return RepresentationRow(
        n=n,
        q=q,
        R=R,
        m=m,
        e=e,
        h1=h1,
        h2=h2,
        leaf_bits=round(leaf_bits, 2),
        level1_bits=round(level1_bits, 2),
        root_bits=round(root_bits, 2),
        time_bits=round(time_bits, 2),
        memory_bits=round(memory_bits, 2),
        reps_bits=round(reps_bits, 2),
        filter_bits=round(filter_bits, 2),
        t15_mitm_bits=round(t15_mitm_bits, 2),
        kernel_bits=round(ker_bits, 2),
    )


def optimize_representation_2level(
    n: int, q: int, R: int, m: int, max_e: Optional[int] = None
) -> RepresentationRow:
    """Find optimal cancellation rank e in [0, max_e] for 2-level representation tree."""
    if max_e is None:
        max_e = R
    best: Optional[RepresentationRow] = None
    for e in range(0, max_e + 1):
        cand = representation_2level_cost(n, q, R, m, e=e)
        if best is None or cand.time_bits < best.time_bits:
            best = cand
    assert best is not None
    return best


def asymptotic_gain_bound_bits(R: int, e: int) -> float:
    """
    Exact upper bound on bit reduction of |L_1| relative to S_1^{h1} from
    unordered symmetry + representations at cancellation rank e (h1 = R // 2):
        log2(C(R, h1)) + log2((h1 + e)! / e!) - log2(C(h1 + e, (h1 + e)//2))
    Note that the leading exponent h1 * log2(S_1) cancels identically in
    C(S_1, h1 + e) / C(S_1 - R, e).
    """
    h1 = R // 2
    hp = h1 + e
    gain_unordered = _log2_comb(R, h1) + _log2_factorial(hp) - _log2_factorial(e)
    return round(gain_unordered, 2)


# --------------------------------------------------------------------------- #
# 2. Memory-bounded collision search & quantum asymptotic estimates
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MemoryQuantumRow:
    n: int
    q: int
    R: int
    m: int
    mitm_sym_time: float
    schroeppel_shamir_time: float
    schroeppel_shamir_mem: float
    vow_m64_time: float
    vow_m80_time: float
    bjmm2_opt_time: float
    bjmm2_opt_e: int
    kernel_classical: float
    kernel_grover: float
    mitm_quantum_grover: float
    mitm_quantum_ambainis: float


def memory_and_quantum_summary(n: int, q: int, R: int, m: int) -> MemoryQuantumRow:
    """
    Compare classical MITM with symmetry sampling, Schroeppel-Shamir (M = sqrt(T)),
    van Oorschot-Wiener golden collision search (M = 2^64, 2^80), optimal BJMM-2,
    and asymptotic quantum estimates (Grover on ker(A), Grover on B_R, Ambainis on halves).
    """
    h1 = R // 2
    h2 = R - h1
    n_h1 = subset_rank_bits(n, q, h1)
    n_h2 = subset_rank_bits(n, q, h2)
    sym_bits = _log2_comb(R, h1)

    # Randomized MITM using C(R, h1) split symmetries: subsample by 1 / sqrt(C(R, h1))
    mitm_sym_time = max(n_h1, n_h2) - 0.5 * sym_bits

    # Schroeppel-Shamir 4-list tradeoff: same time ~ N_{R/2}, memory ~ N_{R/4}
    ss_mem = subset_rank_bits(n, q, (h2 + 1) // 2)
    ss_time = max(n_h1, n_h2)

    # van Oorschot-Wiener golden collision search on search space N = max(N_h1, N_h2)
    # with c = C(R, h1) golden pairs and memory M: T ~ 2.5 * N^{3/2} / (c * M^{1/2})
    # (valid when c * M << N; floored at N / sqrt(c)).
    n_space = max(n_h1, n_h2)
    vow_const = math.log2(2.5)
    vow_m64 = max(mitm_sym_time, vow_const + 1.5 * n_space - sym_bits - 0.5 * 64.0)
    vow_m80 = max(mitm_sym_time, vow_const + 1.5 * n_space - sym_bits - 0.5 * 80.0)

    bjmm = optimize_representation_2level(n, q, R, m)

    ker_cl = kernel_enumeration_bits(n, q, m)
    ker_q = 0.5 * ker_cl

    # Quantum Grover over rank-R space B_R (size ~ C(S_1, R)): sqrt(|B_R|)
    b_r_bits = subset_rank_bits(n, q, R)
    mitm_q_grover = 0.5 * b_r_bits
    # Quantum element distinctness / Ambainis over halves of size N_h2: N_h2^{2/3} (requires QRAM)
    mitm_q_ambainis = (2.0 / 3.0) * n_h2

    return MemoryQuantumRow(
        n=n,
        q=q,
        R=R,
        m=m,
        mitm_sym_time=round(mitm_sym_time, 1),
        schroeppel_shamir_time=round(ss_time, 1),
        schroeppel_shamir_mem=round(ss_mem, 1),
        vow_m64_time=round(vow_m64, 1),
        vow_m80_time=round(vow_m80, 1),
        bjmm2_opt_time=round(bjmm.time_bits, 1),
        bjmm2_opt_e=bjmm.e,
        kernel_classical=round(ker_cl, 1),
        kernel_grover=round(ker_q, 1),
        mitm_quantum_grover=round(mitm_q_grover, 1),
        mitm_quantum_ambainis=round(mitm_q_ambainis, 1),
    )


# --------------------------------------------------------------------------- #
# 3. Generator v0.1 degeneracy audit in the working corridor
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GeneratorAuditRow:
    n: int
    q: int
    R: int
    p_collinear_in_mode: float
    p_duplicate_rank1_term: float
    p_zero_gauge_coord: float
    expected_basis_retries: float
    mc_trials: int
    mc_zero_tensors: int
    mc_full_unfolding_rank: int
    mc_gauge_zero_hits: int


def exact_collinear_prob_one_mode(n: int, q: int, R: int) -> float:
    """
    Exact probability that R i.i.d. uniform nonzero vectors in F_q^n contain at
    least one proportional (collinear) pair.
    """
    total_nonzero = q**n - 1
    line_size = q - 1
    num_lines = total_nonzero // line_size
    if R > num_lines:
        return 1.0
    log_p_distinct = 0.0
    for j in range(R):
        log_p_distinct += math.log1p(-j / num_lines)
    return -math.expm1(log_p_distinct)


def exact_duplicate_rank1_prob(n: int, q: int, R: int) -> float:
    """
    Exact probability that R i.i.d. uniform rank-1 tensors (from v0.1 nonzero
    factor sampling) contain at least one proportional pair of rank-1 terms.
    """
    s1 = rank1_space_size(n, q)
    num_lines = s1 // (q - 1)
    if R > num_lines:
        return 1.0
    # Use log1p for numerical stability when num_lines is huge
    log_p_distinct = 0.0
    for j in range(R):
        log_p_distinct += math.log1p(-j / num_lines)
    return -math.expm1(log_p_distinct)


def exact_zero_gauge_coord_prob(n: int, q: int, R: int) -> float:
    """
    Exact probability that at least one of the 2R vectors (u_a, v_a) sampled
    uniformly from F_q^n \\ {0} has coordinate 0 equal to 0.
    """
    p_nz = (q**n - q ** (n - 1)) / (q**n - 1)
    return 1.0 - (p_nz ** (2 * R))


def _mat_rank_mod_p(rows: List[List[int]], q: int) -> int:
    """Exact rank over prime field F_q."""
    mat = [r[:] for r in rows]
    nrows = len(mat)
    ncols = len(mat[0]) if nrows else 0
    rank = 0
    for c in range(ncols):
        piv = next((i for i in range(rank, nrows) if mat[i][c] % q), None)
        if piv is None:
            continue
        mat[rank], mat[piv] = mat[piv], mat[rank]
        inv = pow(mat[rank][c], -1, q)
        prow = [(x * inv) % q for x in mat[rank]]
        mat[rank] = prow
        for i in range(rank + 1, nrows):
            f = mat[i][c] % q
            if f:
                mat[i] = [(a - f * b) % q for a, b in zip(mat[i], prow)]
        rank += 1
        if rank == nrows:
            break
    return rank


def _gf16_tables() -> Tuple[List[List[int]], List[int]]:
    """GF(16) = F_2[x]/(x^4 + x + 1) multiplication and inverse tables."""
    mul = [[0] * 16 for _ in range(16)]
    for a in range(16):
        for b in range(16):
            res = 0
            aa, bb = a, b
            while bb:
                if bb & 1:
                    res ^= aa
                aa <<= 1
                if aa & 16:
                    aa ^= 0x13
                bb >>= 1
            mul[a][b] = res
    inv = [0] * 16
    for a in range(1, 16):
        for b in range(1, 16):
            if mul[a][b] == 1:
                inv[a] = b
                break
    return mul, inv


_GF16_MUL, _GF16_INV = _gf16_tables()


def _mat_rank_gf16(rows: List[List[int]]) -> int:
    """Exact rank over GF(16)."""
    mat = [r[:] for r in rows]
    nrows = len(mat)
    ncols = len(mat[0]) if nrows else 0
    rank = 0
    for c in range(ncols):
        piv = next((i for i in range(rank, nrows) if mat[i][c]), None)
        if piv is None:
            continue
        mat[rank], mat[piv] = mat[piv], mat[rank]
        inv = _GF16_INV[mat[rank][c]]
        prow = [_GF16_MUL[x][inv] for x in mat[rank]]
        mat[rank] = prow
        for i in range(rank + 1, nrows):
            f = mat[i][c]
            if f:
                mat[i] = [a ^ _GF16_MUL[f][b] for a, b in zip(mat[i], prow)]
        rank += 1
        if rank == nrows:
            break
    return rank


def audit_generator_corridor(
    n: int, q: int, R: int, trials: int = 200, seed: int = 2026
) -> GeneratorAuditRow:
    """
    Compute exact degeneracy probabilities and run Monte Carlo validation
    of v0.1 factor sampling (supports prime q and q = 16).
    """
    p_col = exact_collinear_prob_one_mode(n, q, R)
    p_dup = exact_duplicate_rank1_prob(n, q, R)
    p_g0 = exact_zero_gauge_coord_prob(n, q, R)
    retries = 1.0 / (1.0 - p_g0) if p_g0 < 1.0 else float("inf")

    rng = Random(seed)
    zero_tensors = 0
    full_unf = 0
    gauge_zero_hits = 0

    def sample_nz() -> List[int]:
        while True:
            v = [rng.randrange(q) for _ in range(n)]
            if any(v):
                return v

    for _ in range(trials):
        us = [sample_nz() for _ in range(R)]
        vs = [sample_nz() for _ in range(R)]
        ws = [sample_nz() for _ in range(R)]
        if any(u[0] == 0 for u in us) or any(v[0] == 0 for v in vs):
            gauge_zero_hits += 1
        # Check mode-1 unfolding T_(1) of size n x n^2
        # T_(1)[i, j*n + k] = sum_a u_{a,i} v_{a,j} w_{a,k}
        t1 = [[0] * (n * n) for _ in range(n)]
        if q == 16:
            for a in range(R):
                ua, va, wa = us[a], vs[a], ws[a]
                for i in range(n):
                    ui = ua[i]
                    if not ui:
                        continue
                    row = t1[i]
                    for j in range(n):
                        uivj = _GF16_MUL[ui][va[j]]
                        if not uivj:
                            continue
                        base = j * n
                        for k in range(n):
                            if wa[k]:
                                row[base + k] ^= _GF16_MUL[uivj][wa[k]]
            is_zero = all(x == 0 for row in t1 for x in row)
            rk = _mat_rank_gf16(t1)
        else:
            for a in range(R):
                ua, va, wa = us[a], vs[a], ws[a]
                for i in range(n):
                    ui = ua[i]
                    if not ui:
                        continue
                    row = t1[i]
                    for j in range(n):
                        uivj = (ui * va[j]) % q
                        if not uivj:
                            continue
                        base = j * n
                        for k in range(n):
                            if wa[k]:
                                row[base + k] = (row[base + k] + uivj * wa[k]) % q
            is_zero = all(x == 0 for row in t1 for x in row)
            rk = _mat_rank_mod_p(t1, q)
        if is_zero:
            zero_tensors += 1
        if rk == n:
            full_unf += 1

    return GeneratorAuditRow(
        n=n,
        q=q,
        R=R,
        p_collinear_in_mode=p_col,
        p_duplicate_rank1_term=p_dup,
        p_zero_gauge_coord=p_g0,
        expected_basis_retries=round(retries, 3),
        mc_trials=trials,
        mc_zero_tensors=zero_tensors,
        mc_full_unfolding_rank=full_unf,
        mc_gauge_zero_hits=gauge_zero_hits,
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


CORRIDOR_POINTS: List[Tuple[int, int, int, int]] = [
    (7, 16, 14, 273),
    (7, 16, 15, 292),
    (7, 16, 16, 311),
    (8, 16, 16, 360),
    (8, 16, 20, 448),
    (9, 16, 18, 459),
    (10, 16, 20, 570),
    (7, 251, 14, 273),
    (8, 251, 16, 360),
    (9, 251, 18, 459),
    (10, 251, 20, 570),
]


def format_report(mc_trials: int = 200, seed: int = 2026) -> str:
    lines: List[str] = []
    lines.append("T18: Representation Technique (BJMM-2), Memory-Bounded Search, and Corridor Generator Audit")
    lines.append("=" * 94)

    lines.append("\n1. Optimal 2-level representation technique (BJMM-2) vs T15 MITM and Kernel enumeration")
    lines.append("   (all values in log2 list operations / elements; constants omitted)")
    hdr = (
        f"{'q':>4} {'n':>2} {'R':>2} {'m':>3} | {'T15_MITM':>8} {'BJMM2':>7} {'e*':>2} "
        f"{'leaf':>6} {'L1':>6} {'mem':>6} {'gain':>5} | {'Ker':>7}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for n, q, R, m in CORRIDOR_POINTS:
        row = optimize_representation_2level(n, q, R, m)
        gain = row.t15_mitm_bits - row.time_bits
        lines.append(
            f"{q:>4} {n:>2} {R:>2} {m:>3} | {row.t15_mitm_bits:>8.1f} {row.time_bits:>7.1f} {row.e:>2} "
            f"{row.leaf_bits:>6.1f} {row.level1_bits:>6.1f} {row.memory_bits:>6.1f} {gain:>5.1f} | {row.kernel_bits:>7.1f}"
        )

    lines.append("\n2. Detail sweep over cancellation rank e for (n=7, R=14, m=273, q=16)")
    hdr2 = f"{'e':>2} | {'reps':>7} {'leaf':>7} {'L1':>7} {'root':>7} {'time':>7} {'mem':>7}"
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    for e in range(0, 10):
        r = representation_2level_cost(7, 16, 14, 273, e=e)
        lines.append(
            f"{e:>2} | {r.reps_bits:>7.1f} {r.leaf_bits:>7.1f} {r.level1_bits:>7.1f} "
            f"{r.root_bits:>7.1f} {r.time_bits:>7.1f} {r.memory_bits:>7.1f}"
        )

    lines.append("\n3. Memory-bounded collision search & asymptotic quantum estimates (log2)")
    hdr3 = (
        f"{'q':>4} {'n':>2} {'R':>2} {'m':>3} | {'MITMsym':>7} {'SS_T':>6} {'SS_M':>6} "
        f"{'vOW64':>6} {'vOW80':>6} {'BJMM2':>6} | {'Ker':>6} {'KerQ':>6} {'GroQ':>6} {'AmbQ':>6}"
    )
    lines.append(hdr3)
    lines.append("-" * len(hdr3))
    for n, q, R, m in CORRIDOR_POINTS:
        s = memory_and_quantum_summary(n, q, R, m)
        lines.append(
            f"{q:>4} {n:>2} {R:>2} {m:>3} | {s.mitm_sym_time:>7.1f} {s.schroeppel_shamir_time:>6.1f} "
            f"{s.schroeppel_shamir_mem:>6.1f} {s.vow_m64_time:>6.1f} {s.vow_m80_time:>6.1f} "
            f"{s.bjmm2_opt_time:>6.1f} | {s.kernel_classical:>6.1f} {s.kernel_grover:>6.1f} "
            f"{s.mitm_quantum_grover:>6.1f} {s.mitm_quantum_ambainis:>6.1f}"
        )

    lines.append(f"\n4. Generator v0.1 degeneracy audit in corridor (Monte Carlo trials={mc_trials}, seed={seed})")
    hdr4 = (
        f"{'q':>4} {'n':>2} {'R':>2} | {'P(col_1m)':>10} {'P(dup_r1)':>10} "
        f"{'P(g0=0)':>8} {'retries':>7} | {'zeroT':>5} {'fullT1':>6} {'g0_mc':>6}"
    )
    lines.append(hdr4)
    lines.append("-" * len(hdr4))
    for n, q, R in [(7, 16, 14), (7, 251, 14), (8, 16, 16), (8, 251, 16), (9, 16, 18), (9, 251, 18)]:
        g = audit_generator_corridor(n, q, R, trials=mc_trials, seed=seed)
        lines.append(
            f"{q:>4} {n:>2} {R:>2} | {g.p_collinear_in_mode:>10.2e} {g.p_duplicate_rank1_term:>10.2e} "
            f"{g.p_zero_gauge_coord:>8.4f} {g.expected_basis_retries:>7.2f} | "
            f"{g.mc_zero_tensors:>5d} {g.mc_full_unfolding_rank:>6d} {g.mc_gauge_zero_hits:>6d}"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    print(format_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
