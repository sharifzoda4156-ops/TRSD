"""
T23: Arithmetization of the TRSD v0.2 cubic relation and analytical cost evaluation
for MPCitH and VOLEitH (degree-2 and direct degree-3 QuickSilver).

Strategies compared for A * vec(sum_{a=1}^R u_a (x) v_a (x) w_a) = y:
  - S1 (Naive explicit tensor in VOLEitH): compute M_a = u_a (x) v_a and T = sum M_a (x) w_a
        explicitly. Multiplications: R*(n^2 + n^3).
  - S2 (Pre-commit M_a, Degree-2 VOLEitH / QuickSilver): commit witness W and M_a = u_a (x) v_a,
        turning all constraints into degree-2 (R*n^2 rank-1 + m bilinear).
  - S3 (5-pass Hypercube-MPCitH with Schwartz-Zippel batching): commit W, sample gamma in F_{q^e}^m,
        fold A into C = sum gamma_l A_l, evaluate R*n + 1 inner products over F_{q^e}.
  - S4 (Direct Degree-3 VOLEitH / QuickSilver): commit ONLY base witness W (3*R*n or R*(3n-2)
        elements of F_q), fold A into C = sum gamma_l A_l in F_{q^e}^{n^3}, and verify
            F_C(Q) - y_tilde * Delta^3 + Q*_0 + Q*_1 * Delta = A~_0 + A~_1 * Delta + A~_2 * Delta^2
        with zero intermediate witness wires and only 2 masked coefficients (A~_1, A~_2).

Also verifies the exact algebraic identities of S3 (batching) and S4 (degree-3 QuickSilver
with 2-mask ZK blinding) over:
  - GF(16) -> GF(2^128) = F_2[Z]/(Z^128 + Z^7 + Z^2 + Z + 1),
  - GF(251) -> GF(251^17) = F_251[Z]/(Z^17 + Z + 14)
on the real open TRSD v0.2 corridor fixtures (n=8, R=16, m=360).

Requirements: Python >= 3.10 standard library only.

Run:
    python3 -m experiments.t23_zk_arithmetization
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from random import Random
from typing import Dict, List, Sequence, Tuple

from src.trsd_v02 import expand_matrix_a_v02


# --------------------------------------------------------------------------- #
# 1. Exact extension field arithmetic (stdlib only)
# --------------------------------------------------------------------------- #

# GF(2^128) = F_2[Z] / (Z^128 + Z^7 + Z^2 + Z + 1)
GF2_128_MOD = (1 << 128) | (1 << 7) | (1 << 2) | (1 << 1) | 1
# Root alpha = Z^((2^128 - 1) / 15) satisfying alpha^4 + alpha + 1 = 0 in GF(2^128)
GF16_ALPHA_IN_GF2_128 = 0x8B49849339334E30987A355CBF0C842B


def gf2_128_mul(a: int, b: int) -> int:
    """Multiply two elements of GF(2^128) represented as 128-bit integers."""
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << 128):
            a ^= GF2_128_MOD
        b >>= 1
    return res


def _build_gf16_embedding() -> Tuple[int, ...]:
    a1 = GF16_ALPHA_IN_GF2_128
    a2 = gf2_128_mul(a1, a1)
    a3 = gf2_128_mul(a2, a1)
    basis = (1, a1, a2, a3)
    table = []
    for x in range(16):
        val = 0
        for bit in range(4):
            if (x >> bit) & 1:
                val ^= basis[bit]
        table.append(val)
    return tuple(table)


GF16_TO_GF2_128: Tuple[int, ...] = _build_gf16_embedding()


def gf2_128_mul_by_gf16(elem128: int, scalar16: int) -> int:
    """Subfield multiplication: elem128 * embed(scalar16) in GF(2^128)."""
    if scalar16 == 0 or elem128 == 0:
        return 0
    if scalar16 == 1:
        return elem128
    return gf2_128_mul(elem128, GF16_TO_GF2_128[scalar16])


# GF(251^17) = F_251[Z] / (Z^17 + Z + 14)  (irreducibility verified in SageMath 10.8.17)
GF251_EXT_DEG = 17
GF251_MOD_C1 = 1
GF251_MOD_C0 = 14


def gf251_ext_zero() -> Tuple[int, ...]:
    return (0,) * GF251_EXT_DEG


def gf251_ext_embed(x: int) -> Tuple[int, ...]:
    return (x % 251,) + (0,) * (GF251_EXT_DEG - 1)


def gf251_ext_add(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    return tuple((x + y) % 251 for x, y in zip(a, b))


def gf251_ext_sub(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    return tuple((x - y) % 251 for x, y in zip(a, b))


def gf251_ext_scale(a: Sequence[int], s: int) -> Tuple[int, ...]:
    s = s % 251
    if s == 0:
        return gf251_ext_zero()
    if s == 1:
        return tuple(a)
    return tuple((x * s) % 251 for x in a)


def gf251_ext_mul(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    """Multiply two elements of GF(251^17) = F_251[Z]/(Z^17 + Z + 14)."""
    d = GF251_EXT_DEG
    tmp = [0] * (2 * d - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    tmp[i + j] += ai * bj
    # Reduce Z^(17+k) = -(Z^(k+1) + 14 * Z^k) mod 251
    for deg in range(2 * d - 2, d - 1, -1):
        c = tmp[deg] % 251
        if c:
            k = deg - d
            tmp[k + 1] -= GF251_MOD_C1 * c
            tmp[k] -= GF251_MOD_C0 * c
    return tuple(tmp[i] % 251 for i in range(d))


# --------------------------------------------------------------------------- #
# 2. Algebraic verification of S3 (batching) and S4 (degree-3 QuickSilver)
# --------------------------------------------------------------------------- #


def _eval_trilinear_gf2_128(
    C: Sequence[int], n: int, u: Sequence[int], v: Sequence[int], w: Sequence[int]
) -> int:
    """Evaluate sum_{i,j,k} C[i,j,k] * u[i] * v[j] * w[k] in GF(2^128)."""
    total = 0
    for i in range(n):
        ui = u[i]
        if ui == 0:
            continue
        s_i = 0
        base_i = i * n * n
        for j in range(n):
            vj = v[j]
            if vj == 0:
                continue
            s_j = 0
            base_ij = base_i + j * n
            for k in range(n):
                wk = w[k]
                if wk:
                    c_ijk = C[base_ij + k]
                    if c_ijk:
                        s_j ^= gf2_128_mul(c_ijk, wk)
            if s_j:
                s_i ^= gf2_128_mul(vj, s_j)
        if s_i:
            total ^= gf2_128_mul(ui, s_i)
    return total


def verify_quicksilver_deg3_gf16(
    n: int,
    R: int,
    m: int,
    seed_a_hex: str,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
    seed: int = 2026,
    tamper_witness: bool = False,
) -> Dict[str, object]:
    """
    Verify both S3 (Schwartz-Zippel folded trilinear form) and S4 (direct degree-3
    QuickSilver with 2-mask ZK blinding) over GF(16) -> GF(2^128).
    """
    rng = Random(seed)
    n3 = n**3
    rows = expand_matrix_a_v02(n, 16, m, bytes.fromhex(seed_a_hex))
    gamma = [rng.getrandbits(128) for _ in range(m)]

    # Public folded tensor C = sum_l gamma_l A_l in GF(2^128)^{n^3}
    # Precompute 16-entry lookup per row gamma_l to use only XORs (subfield mul).
    C = [0] * n3
    y_tilde = 0
    for l in range(m):
        g = gamma[l]
        if g == 0:
            continue
        # 16-entry table for g * embed(x)
        g_a1 = gf2_128_mul(g, GF16_TO_GF2_128[2])
        g_a2 = gf2_128_mul(g, GF16_TO_GF2_128[4])
        g_a3 = gf2_128_mul(g, GF16_TO_GF2_128[8])
        tbl = [0] * 16
        for x in range(1, 16):
            v = 0
            if x & 1:
                v ^= g
            if x & 2:
                v ^= g_a1
            if x & 4:
                v ^= g_a2
            if x & 8:
                v ^= g_a3
            tbl[x] = v
        y_tilde ^= tbl[y[l]]
        row = rows[l]
        for idx, a_val in enumerate(row):
            if a_val:
                C[idx] ^= tbl[a_val]

    # Witness (optionally tampered by 1 coordinate)
    w_terms = [[list(vec) for vec in triple] for triple in terms]
    if tamper_witness:
        w_terms[0][0][0] ^= 1

    # Embed witness into GF(2^128) and check S3 identity: sum_a C(u_a, v_a, w_a) == y_tilde
    emb_terms = [
        [[GF16_TO_GF2_128[val] for val in vec] for vec in triple] for triple in w_terms
    ]
    s3_lhs = 0
    for u_e, v_e, w_e in emb_terms:
        s3_lhs ^= _eval_trilinear_gf2_128(C, n, u_e, v_e, w_e)
    s3_ok = s3_lhs == y_tilde

    # Sample random VOLE tags V_t in GF(2^128) BEFORE Delta is chosen
    V_terms = [
        [[rng.getrandbits(128) for _ in range(n)] for _ in range(3)] for _ in range(R)
    ]
    # Two random ZK masks (u*_0, V*_0), (u*_1, V*_1) in GF(2^128)
    u_star0, v_star0 = rng.getrandbits(128), rng.getrandbits(128)
    u_star1, v_star1 = rng.getrandbits(128), rng.getrandbits(128)

    # Prover computes A_0, A_1, A_2 (degree 0, 1, 2 coefficients in Delta)
    A0 = 0
    A1 = 0
    A2 = 0
    for a in range(R):
        u_e, v_e, w_e = emb_terms[a]
        Vu, Vv, Vw = V_terms[a]
        A0 ^= _eval_trilinear_gf2_128(C, n, Vu, Vv, Vw)
        A1 ^= _eval_trilinear_gf2_128(C, n, u_e, Vv, Vw)
        A1 ^= _eval_trilinear_gf2_128(C, n, Vu, v_e, Vw)
        A1 ^= _eval_trilinear_gf2_128(C, n, Vu, Vv, w_e)
        A2 ^= _eval_trilinear_gf2_128(C, n, u_e, v_e, Vw)
        A2 ^= _eval_trilinear_gf2_128(C, n, u_e, Vv, w_e)
        A2 ^= _eval_trilinear_gf2_128(C, n, Vu, v_e, w_e)

    # Blinded coefficients committed/sent before Delta
    A0_tilde = A0 ^ v_star0
    A1_tilde = A1 ^ u_star0 ^ v_star1
    A2_tilde = A2 ^ u_star1

    # Verifier picks random Delta in GF(2^128)
    Delta = rng.getrandbits(128)
    Delta2 = gf2_128_mul(Delta, Delta)
    Delta3 = gf2_128_mul(Delta2, Delta)

    # Verifier's authenticated shares Q_t = V_t + x_t * Delta
    Q_terms = [
        [
            [V_terms[a][mode][idx] ^ gf2_128_mul(emb_terms[a][mode][idx], Delta) for idx in range(n)]
            for mode in range(3)
        ]
        for a in range(R)
    ]
    Q_star0 = v_star0 ^ gf2_128_mul(u_star0, Delta)
    Q_star1 = v_star1 ^ gf2_128_mul(u_star1, Delta)

    # Verifier evaluates F_C(Q) - y_tilde * Delta^3 + Q*_0 + Q*_1 * Delta
    fc_q = 0
    for Qu, Qv, Qw in Q_terms:
        fc_q ^= _eval_trilinear_gf2_128(C, n, Qu, Qv, Qw)
    lhs = fc_q ^ gf2_128_mul(y_tilde, Delta3) ^ Q_star0 ^ gf2_128_mul(Q_star1, Delta)
    rhs = A0_tilde ^ gf2_128_mul(A1_tilde, Delta) ^ gf2_128_mul(A2_tilde, Delta2)

    return {
        "q": 16,
        "n": n,
        "R": R,
        "m": m,
        "tamper_witness": tamper_witness,
        "s3_batch_ok": s3_ok,
        "s4_quicksilver_deg3_ok": lhs == rhs,
    }


def _eval_trilinear_gf251_ext(
    C: Sequence[Tuple[int, ...]],
    n: int,
    u: Sequence[Tuple[int, ...]],
    v: Sequence[Tuple[int, ...]],
    w: Sequence[Tuple[int, ...]],
) -> Tuple[int, ...]:
    zero = gf251_ext_zero()
    total = zero
    for i in range(n):
        ui = u[i]
        if not any(ui):
            continue
        s_i = zero
        base_i = i * n * n
        for j in range(n):
            vj = v[j]
            if not any(vj):
                continue
            s_j = zero
            base_ij = base_i + j * n
            for k in range(n):
                wk = w[k]
                if any(wk):
                    c_ijk = C[base_ij + k]
                    if any(c_ijk):
                        s_j = gf251_ext_add(s_j, gf251_ext_mul(c_ijk, wk))
            if any(s_j):
                s_i = gf251_ext_add(s_i, gf251_ext_mul(vj, s_j))
        if any(s_i):
            total = gf251_ext_add(total, gf251_ext_mul(ui, s_i))
    return total


def verify_quicksilver_deg3_gf251(
    n: int,
    R: int,
    m: int,
    seed_a_hex: str,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
    seed: int = 2026,
    tamper_witness: bool = False,
) -> Dict[str, object]:
    """
    Verify S3 (batching) and S4 (degree-3 QuickSilver with 2-mask ZK blinding) over
    GF(251) -> GF(251^17) = F_251[Z]/(Z^17 + Z + 14) (odd characteristic signs checked).
    """
    rng = Random(seed)
    n3 = n**3
    rows = expand_matrix_a_v02(n, 251, m, bytes.fromhex(seed_a_hex))
    gamma = [tuple(rng.randrange(251) for _ in range(GF251_EXT_DEG)) for _ in range(m)]

    # Public folded tensor C = sum_l gamma_l A_l in GF(251^17)^{n^3}
    C_acc = [[0] * GF251_EXT_DEG for _ in range(n3)]
    y_acc = [0] * GF251_EXT_DEG
    for l in range(m):
        g = gamma[l]
        yl = y[l]
        if yl:
            for d_i in range(GF251_EXT_DEG):
                y_acc[d_i] += g[d_i] * yl
        row = rows[l]
        for idx, a_val in enumerate(row):
            if a_val:
                dst = C_acc[idx]
                for d_i in range(GF251_EXT_DEG):
                    dst[d_i] += g[d_i] * a_val
    C = [tuple(x % 251 for x in vec) for vec in C_acc]
    y_tilde = tuple(x % 251 for x in y_acc)

    w_terms = [[list(vec) for vec in triple] for triple in terms]
    if tamper_witness:
        w_terms[0][0][0] = (w_terms[0][0][0] + 1) % 251

    emb_terms = [
        [[gf251_ext_embed(val) for val in vec] for vec in triple] for triple in w_terms
    ]
    s3_lhs = gf251_ext_zero()
    for u_e, v_e, w_e in emb_terms:
        s3_lhs = gf251_ext_add(s3_lhs, _eval_trilinear_gf251_ext(C, n, u_e, v_e, w_e))
    s3_ok = s3_lhs == y_tilde

    def rand_ext() -> Tuple[int, ...]:
        return tuple(rng.randrange(251) for _ in range(GF251_EXT_DEG))

    V_terms = [[[rand_ext() for _ in range(n)] for _ in range(3)] for _ in range(R)]
    u_star0, v_star0 = rand_ext(), rand_ext()
    u_star1, v_star1 = rand_ext(), rand_ext()

    def _contract_k_ext(C_in, vec_ext):
        """Compute n x n matrix Z[i,j] = sum_k C[i,j,k] * vec_ext[k] in GF(251^17)."""
        zero = gf251_ext_zero()
        Z = [[zero] * n for _ in range(n)]
        for i in range(n):
            base_i = i * n * n
            for j in range(n):
                s = zero
                base_ij = base_i + j * n
                for k in range(n):
                    vk = vec_ext[k]
                    if any(vk):
                        c_ijk = C_in[base_ij + k]
                        if any(c_ijk):
                            s = gf251_ext_add(s, gf251_ext_mul(c_ijk, vk))
                Z[i][j] = s
        return Z

    def _contract_k_sub(C_in, vec_fq):
        """Compute n x n matrix Z[i,j] = sum_k C[i,j,k] * vec_fq[k] using subfield scaling."""
        Z = []
        for i in range(n):
            row_z = []
            base_i = i * n * n
            for j in range(n):
                acc = [0] * GF251_EXT_DEG
                base_ij = base_i + j * n
                for k in range(n):
                    vk = vec_fq[k]
                    if vk:
                        c_ijk = C_in[base_ij + k]
                        for d_i in range(GF251_EXT_DEG):
                            acc[d_i] += c_ijk[d_i] * vk
                row_z.append(tuple(x % 251 for x in acc))
            Z.append(row_z)
        return Z

    def _bilinear_ext(Z, u_ext, v_ext):
        zero = gf251_ext_zero()
        total = zero
        for i in range(n):
            ui = u_ext[i]
            if not any(ui):
                continue
            s_i = zero
            zi = Z[i]
            for j in range(n):
                vj = v_ext[j]
                if any(vj) and any(zi[j]):
                    s_i = gf251_ext_add(s_i, gf251_ext_mul(vj, zi[j]))
            if any(s_i):
                total = gf251_ext_add(total, gf251_ext_mul(ui, s_i))
        return total

    def _bilinear_u_sub(Z, u_fq, v_ext):
        zero = gf251_ext_zero()
        total = zero
        for i in range(n):
            ui = u_fq[i]
            if not ui:
                continue
            s_i = zero
            zi = Z[i]
            for j in range(n):
                vj = v_ext[j]
                if any(vj) and any(zi[j]):
                    s_i = gf251_ext_add(s_i, gf251_ext_mul(vj, zi[j]))
            if any(s_i):
                total = gf251_ext_add(total, gf251_ext_scale(s_i, ui))
        return total

    def _bilinear_v_sub(Z, u_ext, v_fq):
        zero = gf251_ext_zero()
        total = zero
        for i in range(n):
            ui = u_ext[i]
            if not any(ui):
                continue
            acc = [0] * GF251_EXT_DEG
            zi = Z[i]
            for j in range(n):
                vj = v_fq[j]
                if vj:
                    zij = zi[j]
                    for d_i in range(GF251_EXT_DEG):
                        acc[d_i] += zij[d_i] * vj
            s_i = tuple(x % 251 for x in acc)
            if any(s_i):
                total = gf251_ext_add(total, gf251_ext_mul(ui, s_i))
        return total

    def _bilinear_uv_sub(Z, u_fq, v_fq):
        acc = [0] * GF251_EXT_DEG
        for i in range(n):
            ui = u_fq[i]
            if not ui:
                continue
            zi = Z[i]
            for j in range(n):
                vj = v_fq[j]
                if vj:
                    uv = (ui * vj) % 251
                    zij = zi[j]
                    for d_i in range(GF251_EXT_DEG):
                        acc[d_i] += zij[d_i] * uv
        return tuple(x % 251 for x in acc)

    A0 = gf251_ext_zero()
    A1 = gf251_ext_zero()
    A2 = gf251_ext_zero()
    for a in range(R):
        u_fq, v_fq, w_fq = w_terms[a]
        Vu, Vv, Vw = V_terms[a]
        Z0 = _contract_k_ext(C, Vw)
        Z1 = _contract_k_sub(C, w_fq)
        A0 = gf251_ext_add(A0, _bilinear_ext(Z0, Vu, Vv))
        A1 = gf251_ext_add(A1, _bilinear_u_sub(Z0, u_fq, Vv))
        A1 = gf251_ext_add(A1, _bilinear_v_sub(Z0, Vu, v_fq))
        A1 = gf251_ext_add(A1, _bilinear_ext(Z1, Vu, Vv))
        A2 = gf251_ext_add(A2, _bilinear_uv_sub(Z0, u_fq, v_fq))
        A2 = gf251_ext_add(A2, _bilinear_u_sub(Z1, u_fq, Vv))
        A2 = gf251_ext_add(A2, _bilinear_v_sub(Z1, Vu, v_fq))

    A0_tilde = gf251_ext_add(A0, v_star0)
    A1_tilde = gf251_ext_add(gf251_ext_add(A1, u_star0), v_star1)
    A2_tilde = gf251_ext_add(A2, u_star1)

    Delta = rand_ext()
    Delta2 = gf251_ext_mul(Delta, Delta)
    Delta3 = gf251_ext_mul(Delta2, Delta)

    Q_terms = [
        [
            [
                gf251_ext_add(
                    V_terms[a][mode][idx],
                    gf251_ext_scale(Delta, w_terms[a][mode][idx]),
                )
                for idx in range(n)
            ]
            for mode in range(3)
        ]
        for a in range(R)
    ]
    Q_star0 = gf251_ext_add(v_star0, gf251_ext_mul(u_star0, Delta))
    Q_star1 = gf251_ext_add(v_star1, gf251_ext_mul(u_star1, Delta))

    fc_q = gf251_ext_zero()
    for Qu, Qv, Qw in Q_terms:
        fc_q = gf251_ext_add(fc_q, _eval_trilinear_gf251_ext(C, n, Qu, Qv, Qw))
    lhs = gf251_ext_add(
        gf251_ext_sub(fc_q, gf251_ext_mul(y_tilde, Delta3)),
        gf251_ext_add(Q_star0, gf251_ext_mul(Q_star1, Delta)),
    )
    rhs = gf251_ext_add(
        A0_tilde,
        gf251_ext_add(gf251_ext_mul(A1_tilde, Delta), gf251_ext_mul(A2_tilde, Delta2)),
    )

    return {
        "q": 251,
        "n": n,
        "R": R,
        "m": m,
        "tamper_witness": tamper_witness,
        "s3_batch_ok": s3_ok,
        "s4_quicksilver_deg3_ok": lhs == rhs,
    }


# --------------------------------------------------------------------------- #
# 3. Analytical cost calculator (S1, S2, S3, S4 across VOLEitH & MPCitH)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ArithmetizationStats:
    strategy: str
    calibrated: bool
    witness_elems_fq: int
    mult_constraints: int
    poly_degree: int
    ext_degree_e: int
    # Proof sizes (bytes) at lambda = 128 under strict soundness (accounting for deg penalty)
    size_fast_bytes: int
    size_small_bytes: int
    size_small_grind_bytes: int
    # Estimated field operations (prover / verifier) for polynomial evaluation part
    prover_ext_muls: int
    verifier_ext_muls: int
    prover_subfield_muls: int


def _pack_fq_bytes(num_elems: int, q: int) -> int:
    if q == 16:
        return (num_elems + 1) // 2
    bits_per = math.ceil(math.log2(q))
    return (num_elems * bits_per + 7) // 8


def _voleith_proof_bytes(
    witness_elems: int,
    q: int,
    e: int,
    poly_degree: int,
    tau: int,
    tree_bits_total: int,
    grind_bits: int,
    lam: int = 128,
) -> int:
    """
    Analytical VOLEitH proof size (Small-Field VOLE-in-the-Head, Baum et al. CRYPTO 2023):
      - salt (16 B) + h_com (32 B) + h_check/A0_hash (32 B) + optional grind counter (4 B)
      - GGM co-path seeds: tree_bits_total * (lam / 8) bytes
      - Hidden leaf commitments: tau * (2 * lam / 8) bytes
      - Consistency corrections corr_1..corr_{tau-1}: (tau - 1) * pack(L + (d - 1) * e, q)
      - Masked witness d = W - u^(0): pack(L, q)
      - QuickSilver blinded coefficients A~_1..A~_{d-1}: (d - 1) * pack(e, q)
    """
    seed_bytes = lam // 8
    com_bytes = (2 * lam) // 8
    header = 16 + 32 + 32 + (4 if grind_bits > 0 else 0)
    ggm_and_leafs = tree_bits_total * seed_bytes + tau * com_bytes
    mask_elems = (poly_degree - 1) * e
    corr_bytes = (tau - 1) * _pack_fq_bytes(witness_elems + mask_elems, q)
    wit_bytes = _pack_fq_bytes(witness_elems, q)
    qs_bytes = (poly_degree - 1) * _pack_fq_bytes(e, q)
    return header + ggm_and_leafs + corr_bytes + wit_bytes + qs_bytes


def _mpcit_h_5pass_s3_bytes(
    witness_elems: int,
    inner_products: int,
    q: int,
    e: int,
    tau: int,
    k_bits: int,
    grind_bits: int,
    lam: int = 128,
) -> int:
    """
    Analytical 5-pass Hypercube-MPCitH proof size for S3 (committed W, gamma-batched
    R*n + 1 inner products over F_{q^e}):
      - header (80 B + optional 4 B counter)
      - GGM co-paths + hidden leaf commitments: tau * (k * 16 + 32)
      - Per repetition: masked witness W (pack(L, q)) + inner_products * pack(e, q)
        (each inner product requires 1 broadcast element of F_{q^e} per round).
    """
    header = 80 + (4 if grind_bits > 0 else 0)
    ggm_and_leafs = tau * (k_bits * (lam // 8) + (2 * lam // 8))
    per_round = _pack_fq_bytes(witness_elems, q) + inner_products * _pack_fq_bytes(e, q)
    return header + ggm_and_leafs + tau * per_round


def compute_arithmetization_table(
    q: int, n: int, R: int, m: int, calibrated: bool = False, lam: int = 128
) -> List[ArithmetizationStats]:
    """Compare S1, S2, S3, and S4 for a TRSD v0.2 parameter tuple (q, n, R, m)."""
    e = math.ceil(lam / math.log2(q))
    base_w = R * (3 * n - 2) if calibrated else 3 * R * n
    n_eff = n - 1 if calibrated else n
    m_a_elems = R * (n_eff * n_eff)

    # Strict soundness profiles (tree_bits + grind_bits - log2(poly_degree) >= 128):
    # - fast:        tau=17, k=8 -> 136 bits (strictly >= 128 + log2(3) without grinding)
    # - small:       tau=11, 10*12 + 1*10 = 130 bits (strictly >= 128 + log2(3) without grinding)
    # - small+grind: tau=10, 10*12 = 120 bits + 10 bits grinding = 130 bits
    fast_tau, fast_bits, fast_grind = 17, 17 * 8, 0
    small_tau, small_bits, small_grind = 11, 10 * 12 + 10, 0
    sg_tau, sg_bits, sg_grind = 10, 10 * 12, 10

    # S1: Naive explicit tensor (degree 2 with explicit M_a and T wires)
    s1_mults = R * (n_eff * n_eff) + R * (n_eff * n_eff * n)
    s1_w = base_w + s1_mults
    s1 = ArithmetizationStats(
        strategy="S1_naive_VOLEitH",
        calibrated=calibrated,
        witness_elems_fq=s1_w,
        mult_constraints=s1_mults,
        poly_degree=2,
        ext_degree_e=e,
        size_fast_bytes=_voleith_proof_bytes(s1_w, q, e, 2, fast_tau, fast_bits, fast_grind, lam),
        size_small_bytes=_voleith_proof_bytes(s1_w, q, e, 2, small_tau, small_bits, small_grind, lam),
        size_small_grind_bytes=_voleith_proof_bytes(s1_w, q, e, 2, sg_tau, sg_bits, sg_grind, lam),
        prover_ext_muls=2 * s1_mults,
        verifier_ext_muls=s1_mults,
        prover_subfield_muls=m * (n**3),
    )

    # S2: Pre-commit M_a = u_a (x) v_a, degree-2 QuickSilver VOLEitH
    s2_w = base_w + m_a_elems
    s2_mults = m_a_elems + m
    s2 = ArithmetizationStats(
        strategy="S2_precommitMa_deg2_VOLEitH",
        calibrated=calibrated,
        witness_elems_fq=s2_w,
        mult_constraints=s2_mults,
        poly_degree=2,
        ext_degree_e=e,
        size_fast_bytes=_voleith_proof_bytes(s2_w, q, e, 2, fast_tau, fast_bits, fast_grind, lam),
        size_small_bytes=_voleith_proof_bytes(s2_w, q, e, 2, small_tau, small_bits, small_grind, lam),
        size_small_grind_bytes=_voleith_proof_bytes(s2_w, q, e, 2, sg_tau, sg_bits, sg_grind, lam),
        prover_ext_muls=2 * m_a_elems + 2 * R * (n**3),
        verifier_ext_muls=m_a_elems + R * (n**3),
        prover_subfield_muls=m * (n**3),
    )

    # S3: 5-pass Hypercube-MPCitH with gamma-batching (R*n + 1 inner products over F_{q^e})
    s3_ips = R * n + 1
    s3 = ArithmetizationStats(
        strategy="S3_5pass_batched_MPCitH",
        calibrated=calibrated,
        witness_elems_fq=base_w,
        mult_constraints=s3_ips,
        poly_degree=2,
        ext_degree_e=e,
        size_fast_bytes=_mpcit_h_5pass_s3_bytes(base_w, s3_ips, q, e, 16, 8, 0, lam),
        size_small_bytes=_mpcit_h_5pass_s3_bytes(base_w, s3_ips, q, e, 11, 12, 0, lam),
        size_small_grind_bytes=_mpcit_h_5pass_s3_bytes(base_w, s3_ips, q, e, 10, 12, 8, lam),
        prover_ext_muls=16 * (R * (n**3) + R * (n**2)),
        verifier_ext_muls=16 * (R * (n**3) + R * (n**2)),
        prover_subfield_muls=m * (n**3),
    )

    # S4: Direct Degree-3 VOLEitH / QuickSilver (ZERO intermediate wires!)
    # Grouped evaluation: Z^(0)_a = C(.,.,V_{w_a}) [R*n^3 ext muls], Z^(1)_a = C(.,.,w_a) [R*n^3 subfield muls],
    # plus 7 bilinear contractions of size n^2 per rank term (~7*R*n^2 ext muls).
    # Verifier evaluates 1 trilinear form F_C(Q): R*(n^3 + n^2 + n) ext muls.
    s4 = ArithmetizationStats(
        strategy="S4_direct_deg3_VOLEitH",
        calibrated=calibrated,
        witness_elems_fq=base_w,
        mult_constraints=1,  # single batched degree-3 polynomial check over F_{q^e}
        poly_degree=3,
        ext_degree_e=e,
        size_fast_bytes=_voleith_proof_bytes(base_w, q, e, 3, fast_tau, fast_bits, fast_grind, lam),
        size_small_bytes=_voleith_proof_bytes(base_w, q, e, 3, small_tau, small_bits, small_grind, lam),
        size_small_grind_bytes=_voleith_proof_bytes(base_w, q, e, 3, sg_tau, sg_bits, sg_grind, lam),
        prover_ext_muls=R * (n**3) + 7 * R * (n**2),
        verifier_ext_muls=R * (n**3 + n**2 + n),
        prover_subfield_muls=m * (n**3) + R * (n**3),
    )

    return [s1, s2, s3, s4]


# --------------------------------------------------------------------------- #
# 4. Report
# --------------------------------------------------------------------------- #


def format_report() -> str:
    lines: List[str] = []
    lines.append("T23: TRSD v0.2 ZK Arithmetization & MPCitH / VOLEitH Analytical Cost Report")
    lines.append("=" * 98)

    lines.append("\n1. Strategy comparison at minimal pure-cubic corridor points (lambda=128, strict soundness)")
    lines.append("   Profiles: fast (tau=17,N=256,w=0), small (tau=11,130b,w=0), small+g (tau=10,N=4096,w=10b)")
    hdr = (
        f"{'Point (q,n,R,m,cal)':<24} | {'Strategy':<27} | {'|W|':>5} {'Mults':>5} {'d':>1} | "
        f"{'fast_B':>7} {'small_B':>7} {'sm+g_B':>7} | {'P_ext':>7} {'V_ext':>7}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    configs = [
        (16, 8, 16, 360, False),
        (16, 8, 16, 360, True),
        (251, 8, 16, 360, False),
        (251, 8, 16, 360, True),
        (16, 9, 18, 459, False),
        (251, 9, 18, 459, False),
        (16, 10, 20, 570, False),
    ]
    for q, n, R, m, cal in configs:
        tag = f"({q},{n},{R},{m},{'cal' if cal else 'raw'})"
        rows = compute_arithmetization_table(q, n, R, m, calibrated=cal)
        for st in rows:
            if not (q in (16, 251) and n == 8 and not cal) and st.strategy != "S4_direct_deg3_VOLEitH":
                continue
            lines.append(
                f"{tag:<24} | {st.strategy:<27} | {st.witness_elems_fq:>5} {st.mult_constraints:>5} "
                f"{st.poly_degree:>1} | {st.size_fast_bytes:>7} {st.size_small_bytes:>7} "
                f"{st.size_small_grind_bytes:>7} | {st.prover_ext_muls:>7} {st.verifier_ext_muls:>7}"
            )

    lines.append("\n2. Exact algebraic verification of S3 (batching) & S4 (degree-3 QuickSilver) on open v0.2 fixtures")
    root = Path(__file__).resolve().parent.parent
    gf16_doc = json.loads((root / "results" / "example_v02_gf16.json").read_text(encoding="utf-8"))
    gf251_doc = json.loads((root / "results" / "example_v02_gf251.json").read_text(encoding="utf-8"))

    for label, entry in [
        ("GF(16) small n=2", gf16_doc["small_cross_check"]),
        ("GF(16) corridor n=8,R=16,m=360", gf16_doc["corridor_n8"]),
    ]:
        ok_res = verify_quicksilver_deg3_gf16(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=False,
        )
        bad_res = verify_quicksilver_deg3_gf16(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=True,
        )
        lines.append(
            f"   {label:<32} : honest(S3={ok_res['s3_batch_ok']}, S4={ok_res['s4_quicksilver_deg3_ok']}) | "
            f"tampered(S3={bad_res['s3_batch_ok']}, S4={bad_res['s4_quicksilver_deg3_ok']})"
        )

    for label, entry in [
        ("GF(251) small n=2", gf251_doc["small_cross_check"]),
        ("GF(251) corridor n=8,R=16,m=360", gf251_doc["corridor_n8"]),
    ]:
        ok_res = verify_quicksilver_deg3_gf251(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=False,
        )
        bad_res = verify_quicksilver_deg3_gf251(
            entry["n"], entry["R"], entry["m"], entry["seed_a_hex"], entry["y"], entry["terms"],
            seed=2026, tamper_witness=True,
        )
        lines.append(
            f"   {label:<32} : honest(S3={ok_res['s3_batch_ok']}, S4={ok_res['s4_quicksilver_deg3_ok']}) | "
            f"tampered(S3={bad_res['s3_batch_ok']}, S4={bad_res['s4_quicksilver_deg3_ok']})"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    print(format_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
