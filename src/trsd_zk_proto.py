"""
Research prototype: Non-Interactive Zero-Knowledge Proof of Knowledge (NIZK / Fiat-Shamir)
for TRSD v0.2 over GF(16) via Direct Degree-3 Small-Field VOLE-in-the-Head (Strategy S4).

WARNING: This is a research feasibility prototype (Stage 5, T25). It is NOT audited,
NOT constant-time, and NOT intended for securing real-world data. Average-case hardness
of TRSD v0.2 remains an open research problem.

Construction (stdlib Python 3.10+ only, zero external dependencies):
  - Base field: GF(16) = F_2[x] / (x^4 + x + 1) (exact match with src/trsd_v02.py).
  - Extension field: GF(2^128) = F_2[Z] / (Z^128 + Z^7 + Z^2 + Z + 1) with exact field
    embedding alpha = Z^((2^128 - 1) / 15) = 0x8b49849339334e30987a355cbf0c842b
    (alpha^4 + alpha + 1 = 0). The set {1, Z, ..., Z^31} is a GF(16)-basis of GF(2^128).
  - Small-field VOLEitH (Baum et al., CRYPTO 2023): tau SHAKE-256 GGM trees of depths
    k_0, ..., k_{tau-1} with sum(k_i) = 128 generate correlated randomness (u, V) with
        Q_t = V_t ^ (emb(u_t) * Delta)  in GF(2^128)
    for witness coordinates t = 0..L-1 (L = 3*R*n, raw witness without calibration) and
    2 * 32 = 64 tail coordinates encoding two uniform GF(2^128) ZK masks (u*_0, V*_0)
    and (u*_1, V*_1).
  - Direct Degree-3 QuickSilver check (zero intermediate witness wires):
    After committing (salt, com_root, corr_1..corr_{tau-1}, d = W ^ u^(0)), Fiat-Shamir
    derives gamma in GF(2^128)^m, folding A into C = sum_l gamma_l A_l and y_tilde = <gamma, y>.
    Prover computes blinded degree 0, 1, 2 coefficients (A~_0, A~_1, A~_2) of
        F_C(V + W * Delta) - y_tilde * Delta^3 + (V*_0 + u*_0 * Delta) + (V*_1 + u*_1 * Delta) * Delta,
    commits h_2 = H2(h_1, A~_0, A~_1, A~_2), grinds w_grind bits for Delta = (Delta_0..Delta_{tau-1}),
    and opens all-but-one GGM co-paths plus hidden leaf commitments.
  - Verifier reconstructs com_root -> checks h_1 -> recomputes gamma, C, y_tilde ->
    reconstructs Q^(W), Q*_0, Q*_1 -> recovers A^_0 and checks H2(h_1, A^_0, A~_1, A~_2) == h_2.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from struct import Struct
from typing import Dict, List, Optional, Sequence, Tuple

from src.trsd_v02 import SEED_BYTES, expand_matrix_a_v02


# --------------------------------------------------------------------------- #
# 1. Exact GF(2^128) arithmetic and GF(16) -> GF(2^128) field embedding
# --------------------------------------------------------------------------- #

GF2_128_MOD = (1 << 128) | (1 << 7) | (1 << 2) | (1 << 1) | 1
GF16_ALPHA_IN_GF2_128 = 0x8B49849339334E30987A355CBF0C842B


def gf2_128_mul(a: int, b: int) -> int:
    """Multiply two elements of GF(2^128) = F_2[Z]/(Z^128 + Z^7 + Z^2 + Z + 1)."""
    if a == 0 or b == 0:
        return 0
    # 4-bit windowing with precomputed small multiples of `a` (approx 3x faster in CPython)
    a1 = a
    a2 = a1 << 1
    if a2 & (1 << 128):
        a2 ^= GF2_128_MOD
    a4 = a2 << 1
    if a4 & (1 << 128):
        a4 ^= GF2_128_MOD
    a8 = a4 << 1
    if a8 & (1 << 128):
        a8 ^= GF2_128_MOD
    a3 = a1 ^ a2
    a5 = a1 ^ a4
    a6 = a2 ^ a4
    a7 = a3 ^ a4
    a9 = a1 ^ a8
    a10 = a2 ^ a8
    a11 = a3 ^ a8
    a12 = a4 ^ a8
    a13 = a5 ^ a8
    a14 = a6 ^ a8
    a15 = a7 ^ a8
    tbl = (0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)

    # Shift-and-add by 4 bits from MSB nibble to LSB nibble
    res = 0
    for shift in range(124, -1, -4):
        # Multiply res by Z^4 mod (Z^128 + Z^7 + Z^2 + Z + 1)
        top = res >> 124
        res = (res & ((1 << 124) - 1)) << 4
        if top:
            # Z^128 = Z^7 + Z^2 + Z + 1 => top * Z^128 = (top << 7) ^ (top << 2) ^ (top << 1) ^ top
            res ^= (top << 7) ^ (top << 2) ^ (top << 1) ^ top
        nib = (b >> shift) & 0xF
        if nib:
            res ^= tbl[nib]
    return res


def _gf2_128_mul_z_pow(a: int, power: int) -> int:
    """Compute a * Z^power in GF(2^128) for 0 <= power < 128."""
    res = a
    for _ in range(power):
        res <<= 1
        if res & (1 << 128):
            res ^= GF2_128_MOD
    return res


def _build_gf16_tables() -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    a1 = GF16_ALPHA_IN_GF2_128
    a2 = gf2_128_mul(a1, a1)
    a3 = gf2_128_mul(a2, a1)
    basis = (1, a1, a2, a3)
    emb = []
    for x in range(16):
        val = 0
        for bit in range(4):
            if (x >> bit) & 1:
                val ^= basis[bit]
        emb.append(val)
    emb_t = tuple(emb)
    # SHIFT_EMB[bit_pos][nibble] = emb(nibble) * Z^bit_pos in GF(2^128)
    shift_emb = []
    for bit_pos in range(128):
        row = tuple(_gf2_128_mul_z_pow(emb_t[x], bit_pos) for x in range(16))
        shift_emb.append(row)
    return emb_t, tuple(shift_emb)


GF16_TO_GF2_128, SHIFT_EMB = _build_gf16_tables()


def _gf16_mul_table_for(g: int) -> Tuple[int, ...]:
    """16-entry lookup table for g * emb(x) in GF(2^128) using 3 full muls + XORs."""
    if g == 0:
        return (0,) * 16
    g1 = gf2_128_mul(g, GF16_TO_GF2_128[2])
    g2 = gf2_128_mul(g, GF16_TO_GF2_128[4])
    g3 = gf2_128_mul(g, GF16_TO_GF2_128[8])
    return (
        0,
        g,
        g1,
        g ^ g1,
        g2,
        g ^ g2,
        g1 ^ g2,
        g ^ g1 ^ g2,
        g3,
        g ^ g3,
        g1 ^ g3,
        g ^ g1 ^ g3,
        g2 ^ g3,
        g ^ g2 ^ g3,
        g1 ^ g2 ^ g3,
        g ^ g1 ^ g2 ^ g3,
    )


# --------------------------------------------------------------------------- #
# 2. Profiles and binary proof format (TZK1)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ZKProfile:
    profile_id: int
    name: str
    depths: Tuple[int, ...]  # sum(depths) == 128
    w_grind: int             # grinding bits on Fiat-Shamir challenge Delta

    @property
    def tau(self) -> int:
        return len(self.depths)

    @property
    def total_tree_bits(self) -> int:
        return sum(self.depths)


# Profiles with strict degree-3 soundness (total_tree_bits + w_grind - log2(3) > 128):
# - fast:    16 * 8  = 128 bits + 2 grind bits = 130 bits (~6.2 KB at n=8, R=16)
# - small:   10 * 12 + 8 = 128 bits + 2 grind bits = 130 bits (~4.95 KB)
# - compact: 10 * 12 = 120 bits + 10 grind bits = 130 bits (~4.57 KB; grinding touches only CHAL hash)
PROFILE_FAST = ZKProfile(profile_id=1, name="fast", depths=(8,) * 16, w_grind=2)
PROFILE_SMALL = ZKProfile(profile_id=2, name="small", depths=(12,) * 10 + (8,), w_grind=2)
PROFILE_COMPACT = ZKProfile(profile_id=3, name="compact", depths=(12,) * 10, w_grind=10)
PROFILES_BY_NAME: Dict[str, ZKProfile] = {
    "fast": PROFILE_FAST,
    "small": PROFILE_SMALL,
    "compact": PROFILE_COMPACT,
}
PROFILES_BY_ID: Dict[int, ZKProfile] = {
    1: PROFILE_FAST,
    2: PROFILE_SMALL,
    3: PROFILE_COMPACT,
}

PROOF_MAGIC = b"TZK1"
# magic(4) + profile_id(1) + salt(16) + ctr(4) + h1(32) + A1_tilde(16) + A2_tilde(16) + h2(32) = 121 B
HEADER_STRUCT = Struct(">4sB16sI32s16s16s32s")
SEED_LEN = 16
COM_LEN = 32


# --------------------------------------------------------------------------- #
# 3. Packing helpers & GGM tree (SHAKE-256)
# --------------------------------------------------------------------------- #


def _pack_nibbles(vals: Sequence[int]) -> bytes:
    """Pack GF(16) elements (low nibble first, matching src/trsd_v02.py)."""
    out = bytearray((len(vals) + 1) // 2)
    for idx, v in enumerate(vals):
        if idx & 1:
            out[idx >> 1] |= (v & 0xF) << 4
        else:
            out[idx >> 1] = v & 0xF
    return bytes(out)


def _unpack_nibbles(data: bytes, count: int) -> List[int]:
    out = [0] * count
    for idx in range(count):
        b = data[idx >> 1]
        out[idx] = (b >> 4) if (idx & 1) else (b & 0xF)
    return out


def _flatten_witness(terms: Sequence[Sequence[Sequence[int]]], n: int, R: int) -> List[int]:
    if len(terms) != R:
        raise ValueError(f"expected {R} rank-1 terms, got {len(terms)}")
    flat: List[int] = []
    for triple in terms:
        if len(triple) != 3:
            raise ValueError("each term must be (u, v, w)")
        for vec in triple:
            if len(vec) != n:
                raise ValueError(f"each factor must have length {n}")
            for val in vec:
                if type(val) is not int or not 0 <= val < 16:
                    raise ValueError("witness coordinates must be integers in GF(16) [0..15]")
                flat.append(val)
    return flat


def _ggm_expand_node(node_seed: bytes, salt: bytes, tree_idx: int, node_idx: int) -> Tuple[bytes, bytes]:
    raw = hashlib.shake_256(
        b"TRSD-ZK-GGM" + salt + bytes((tree_idx,)) + node_idx.to_bytes(2, "big") + node_seed
    ).digest(2 * SEED_LEN)
    return raw[:SEED_LEN], raw[SEED_LEN:]


def _ggm_build_tree(root_seed: bytes, depth: int, salt: bytes, tree_idx: int) -> List[bytes]:
    """
    Build full binary GGM tree in 1-indexed heap array `nodes[1 .. 2^(depth+1)-1]`.
    Leaves occupy `nodes[2^depth .. 2^(depth+1)-1]`.
    """
    size = 1 << (depth + 1)
    nodes = [b""] * size
    nodes[1] = root_seed
    for idx in range(1, 1 << depth):
        left, right = _ggm_expand_node(nodes[idx], salt, tree_idx, idx)
        nodes[2 * idx] = left
        nodes[2 * idx + 1] = right
    return nodes


def _ggm_open_copath(nodes: Sequence[bytes], depth: int, hidden_leaf: int) -> bytes:
    """Return concatenated `depth` sibling seeds along the path to `hidden_leaf`."""
    pos = (1 << depth) + hidden_leaf
    copath = bytearray()
    for _ in range(depth):
        copath.extend(nodes[pos ^ 1])
        pos >>= 1
    return bytes(copath)


def _ggm_reconstruct_leaves(
    copath: bytes, depth: int, hidden_leaf: int, salt: bytes, tree_idx: int
) -> List[Optional[bytes]]:
    """Reconstruct all 2^depth leaf seeds except `hidden_leaf` (which is None)."""
    num_leaves = 1 << depth
    nodes: List[Optional[bytes]] = [None] * (2 * num_leaves)
    # Place sibling seeds from leaf level upward
    pos = num_leaves + hidden_leaf
    for level in range(depth):
        sib = pos ^ 1
        nodes[sib] = copath[level * SEED_LEN : (level + 1) * SEED_LEN]
        pos >>= 1
    # Expand downward from every known node
    for idx in range(1, num_leaves):
        ns = nodes[idx]
        if ns is not None:
            left, right = _ggm_expand_node(ns, salt, tree_idx, idx)
            nodes[2 * idx] = left
            nodes[2 * idx + 1] = right
    return nodes[num_leaves:]


def _leaf_commit_and_tape_int(
    leaf_seed: bytes, salt: bytes, tree_idx: int, leaf_idx: int, tape_bytes: int
) -> Tuple[bytes, int]:
    """Derive 32-byte commitment and packed integer tape of `tape_bytes` bytes from leaf seed."""
    raw = hashlib.shake_256(
        b"TRSD-ZK-LEAF" + salt + bytes((tree_idx,)) + leaf_idx.to_bytes(2, "big") + leaf_seed
    ).digest(COM_LEN + tape_bytes)
    return raw[:COM_LEN], int.from_bytes(raw[COM_LEN:], "little")


# --------------------------------------------------------------------------- #
# 4. Folded tensor C and fast grouped trilinear evaluations over GF(2^128)
# --------------------------------------------------------------------------- #


def _instance_digest(n: int, R: int, m: int, seed_a: bytes, y: Sequence[int]) -> bytes:
    if len(seed_a) != SEED_BYTES:
        raise ValueError("seed_a must be 32 bytes")
    if len(y) != m:
        raise ValueError("y length must equal m")
    return hashlib.shake_256(
        b"TRSD-ZK-INST"
        + n.to_bytes(2, "big")
        + R.to_bytes(2, "big")
        + m.to_bytes(2, "big")
        + seed_a
        + _pack_nibbles(y)
    ).digest(32)


def _derive_gamma(h1: bytes, m: int) -> List[int]:
    raw = hashlib.shake_256(b"TRSD-ZK-GAMMA" + h1).digest(16 * m)
    return [int.from_bytes(raw[16 * i : 16 * (i + 1)], "little") for i in range(m)]


def _fold_public_tensor(
    n: int, m: int, seed_a: bytes, y: Sequence[int], gamma: Sequence[int]
) -> Tuple[List[int], int]:
    """Compute public folded tensor C = sum_l gamma_l A_l in GF(2^128)^{n^3} and y_tilde."""
    rows = expand_matrix_a_v02(n, 16, m, seed_a)
    n3 = n**3
    C = [0] * n3
    y_tilde = 0
    for l in range(m):
        g = gamma[l]
        if g == 0:
            continue
        tbl = _gf16_mul_table_for(g)
        yl = y[l]
        if yl:
            y_tilde ^= tbl[yl]
        row = rows[l]
        for idx, a_val in enumerate(row):
            if a_val:
                C[idx] ^= tbl[a_val]
    return C, y_tilde


def _eval_trilinear_ext(
    C: Sequence[int], n: int, u: Sequence[int], v: Sequence[int], w: Sequence[int]
) -> int:
    """Evaluate sum_{i,j,k} C[i,j,k] * u[i] * v[j] * w[k] in GF(2^128)."""
    total = 0
    n2 = n * n
    for i in range(n):
        ui = u[i]
        if ui == 0:
            continue
        s_i = 0
        base_i = i * n2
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


def _prover_degree3_coeffs(
    C: Sequence[int],
    n: int,
    R: int,
    w_flat: Sequence[int],
    V_flat: Sequence[int],
) -> Tuple[int, int, int]:
    """
    Compute (A0, A1, A2) for F_C(V + W * Delta) = A0 + A1*Delta + A2*Delta^2 + F_C(W)*Delta^3
    using grouped k-contraction Z0 = C(.,.,Vw) and Z1 = C(.,.,w) (subfield mul for Z1).
    """
    n2 = n * n
    A0 = 0
    A1 = 0
    A2 = 0
    for a in range(R):
        off = a * 3 * n
        u_fq = w_flat[off : off + n]
        v_fq = w_flat[off + n : off + 2 * n]
        w_fq = w_flat[off + 2 * n : off + 3 * n]
        Vu = V_flat[off : off + n]
        Vv = V_flat[off + n : off + 2 * n]
        Vw = V_flat[off + 2 * n : off + 3 * n]

        u_ext = [GF16_TO_GF2_128[x] for x in u_fq]
        v_ext = [GF16_TO_GF2_128[x] for x in v_fq]
        w_ext = [GF16_TO_GF2_128[x] for x in w_fq]

        # Z0[i][j] = sum_k C[i,j,k] * Vw[k],  Z1[i][j] = sum_k C[i,j,k] * emb(w[k])
        Z0 = [[0] * n for _ in range(n)]
        Z1 = [[0] * n for _ in range(n)]
        for i in range(n):
            base_i = i * n2
            z0_i = Z0[i]
            z1_i = Z1[i]
            for j in range(n):
                s0 = 0
                s1 = 0
                base_ij = base_i + j * n
                for k in range(n):
                    c_ijk = C[base_ij + k]
                    if c_ijk:
                        vwk = Vw[k]
                        if vwk:
                            s0 ^= gf2_128_mul(c_ijk, vwk)
                        wek = w_ext[k]
                        if wek:
                            s1 ^= gf2_128_mul(c_ijk, wek)
                z0_i[j] = s0
                z1_i[j] = s1

        def bil(Z: Sequence[Sequence[int]], lhs: Sequence[int], rhs: Sequence[int]) -> int:
            tot = 0
            for i in range(n):
                li = lhs[i]
                if li == 0:
                    continue
                si = 0
                zi = Z[i]
                for j in range(n):
                    rj = rhs[j]
                    if rj and zi[j]:
                        si ^= gf2_128_mul(rj, zi[j])
                if si:
                    tot ^= gf2_128_mul(li, si)
            return tot

        A0 ^= bil(Z0, Vu, Vv)
        A1 ^= bil(Z0, u_ext, Vv) ^ bil(Z0, Vu, v_ext) ^ bil(Z1, Vu, Vv)
        A2 ^= bil(Z0, u_ext, v_ext) ^ bil(Z1, u_ext, Vv) ^ bil(Z1, Vu, v_ext)
    return A0, A1, A2


def _assemble_ext_vector(bit_planes: Sequence[int], count: int) -> List[int]:
    """
    Given `B <= 128` packed nibble-vectors `bit_planes[0..B-1]` (each an int of 4*count bits),
    assemble `out[t] = XOR_{p=0}^{B-1} SHIFT_EMB[p][nibble(bit_planes[p], t)]` in GF(2^128).
    """
    out = [0] * count
    for p, plane in enumerate(bit_planes):
        if plane == 0:
            continue
        tbl = SHIFT_EMB[p]
        for t in range(count):
            nib = (plane >> (4 * t)) & 0xF
            if nib:
                out[t] ^= tbl[nib]
    return out


def _derive_delta_with_grind(h2: bytes, profile: ZKProfile) -> Tuple[int, int, Tuple[int, ...]]:
    """
    Grind 32-bit counter `ctr` over ONLY the lightweight final Fiat-Shamir hash
    `SHAKE256("TRSD-ZK-CHAL" || h2 || ctr)` until `w_grind` check bits are zero.
    """
    w = profile.w_grind
    mask = ((1 << w) - 1) if w > 0 else 0
    delta_mask = (1 << profile.total_tree_bits) - 1
    ctr = 0
    while True:
        raw = hashlib.shake_256(b"TRSD-ZK-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
        if w == 0 or (int.from_bytes(raw[16:18], "big") & mask) == 0:
            delta_int = int.from_bytes(raw[:16], "little") & delta_mask
            indices = []
            bit_off = 0
            for k in profile.depths:
                indices.append((delta_int >> bit_off) & ((1 << k) - 1))
                bit_off += k
            return ctr, delta_int, tuple(indices)
        ctr += 1


def _check_delta_from_ctr(
    h2: bytes, ctr: int, profile: ZKProfile
) -> Optional[Tuple[int, Tuple[int, ...]]]:
    raw = hashlib.shake_256(b"TRSD-ZK-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
    w = profile.w_grind
    if w > 0 and (int.from_bytes(raw[16:18], "big") & ((1 << w) - 1)) != 0:
        return None
    delta_mask = (1 << profile.total_tree_bits) - 1
    delta_int = int.from_bytes(raw[:16], "little") & delta_mask
    indices = []
    bit_off = 0
    for k in profile.depths:
        indices.append((delta_int >> bit_off) & ((1 << k) - 1))
        bit_off += k
    return delta_int, tuple(indices)


# --------------------------------------------------------------------------- #
# 4b. Optional C99 accelerator wrapper (ctypes; transparent fallback to stdlib)
# --------------------------------------------------------------------------- #


class GF128CAccel:
    """
    Optional ctypes wrapper around `c_accel/trsd_gf128.c`.
    Produces bit-for-bit identical outputs to the pure-Python stdlib implementation.
    """

    def __init__(self, so_path: str) -> None:
        import ctypes

        self._ctypes = ctypes
        lib = ctypes.CDLL(so_path)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)

        lib.trsd_gf128_backend_name.argtypes = []
        lib.trsd_gf128_backend_name.restype = ctypes.c_char_p

        lib.trsd_gf128_mul.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            u64_p, u64_p,
        ]
        lib.trsd_gf128_mul.restype = None

        lib.trsd_fold_public_tensor.argtypes = [
            ctypes.c_int, ctypes.c_int,
            u8_p, u8_p,
            u64_p, u64_p,
            u64_p, u64_p,
            u64_p, u64_p,
            u64_p, u64_p,
        ]
        lib.trsd_fold_public_tensor.restype = None

        lib.trsd_prover_deg3_coeffs.argtypes = [
            u64_p, u64_p,
            ctypes.c_int, ctypes.c_int,
            u8_p,
            u64_p, u64_p,
            u64_p, u64_p,
            u64_p, u64_p,
        ]
        lib.trsd_prover_deg3_coeffs.restype = None

        lib.trsd_verifier_fc_q.argtypes = [
            u64_p, u64_p,
            ctypes.c_int, ctypes.c_int,
            u64_p, u64_p,
            u64_p, u64_p,
        ]
        lib.trsd_verifier_fc_q.restype = None

        self._lib = lib
        self.backend_name: str = lib.trsd_gf128_backend_name().decode("ascii")
        self._emb_lo = (ctypes.c_uint64 * 16)(*(x & 0xFFFFFFFFFFFFFFFF for x in GF16_TO_GF2_128))
        self._emb_hi = (ctypes.c_uint64 * 16)(*(x >> 64 for x in GF16_TO_GF2_128))

    def mul(self, a: int, b: int) -> int:
        ct = self._ctypes
        olo = ct.c_uint64()
        ohi = ct.c_uint64()
        self._lib.trsd_gf128_mul(
            a & 0xFFFFFFFFFFFFFFFF, a >> 64,
            b & 0xFFFFFFFFFFFFFFFF, b >> 64,
            ct.byref(olo), ct.byref(ohi),
        )
        return int(olo.value) | (int(ohi.value) << 64)

    def fold_public_tensor(
        self, n: int, m: int, seed_a: bytes, y: Sequence[int], gamma: Sequence[int]
    ) -> Tuple[List[int], int]:
        ct = self._ctypes
        rows = expand_matrix_a_v02(n, 16, m, seed_a)
        n3 = n**3
        flat_a = bytearray(m * n3)
        for l, row in enumerate(rows):
            flat_a[l * n3 : (l + 1) * n3] = bytes(row)
        a_buf = (ct.c_uint8 * len(flat_a)).from_buffer(flat_a)
        y_buf = (ct.c_uint8 * m)(*y)
        g_lo = (ct.c_uint64 * m)(*(g & 0xFFFFFFFFFFFFFFFF for g in gamma))
        g_hi = (ct.c_uint64 * m)(*(g >> 64 for g in gamma))
        c_lo = (ct.c_uint64 * n3)()
        c_hi = (ct.c_uint64 * n3)()
        yt_lo = ct.c_uint64()
        yt_hi = ct.c_uint64()
        self._lib.trsd_fold_public_tensor(
            n3, m, a_buf, y_buf, g_lo, g_hi, self._emb_lo, self._emb_hi,
            c_lo, c_hi, ct.byref(yt_lo), ct.byref(yt_hi),
        )
        C = [int(c_lo[i]) | (int(c_hi[i]) << 64) for i in range(n3)]
        y_tilde = int(yt_lo.value) | (int(yt_hi.value) << 64)
        return C, y_tilde

    def prover_deg3_coeffs(
        self, C: Sequence[int], n: int, R: int, w_flat: Sequence[int], V_flat: Sequence[int]
    ) -> Tuple[int, int, int]:
        ct = self._ctypes
        n3 = len(C)
        L = len(w_flat)
        c_lo = (ct.c_uint64 * n3)(*(x & 0xFFFFFFFFFFFFFFFF for x in C))
        c_hi = (ct.c_uint64 * n3)(*(x >> 64 for x in C))
        w_buf = (ct.c_uint8 * L)(*w_flat)
        v_lo = (ct.c_uint64 * L)(*(x & 0xFFFFFFFFFFFFFFFF for x in V_flat))
        v_hi = (ct.c_uint64 * L)(*(x >> 64 for x in V_flat))
        out_lo = (ct.c_uint64 * 3)()
        out_hi = (ct.c_uint64 * 3)()
        self._lib.trsd_prover_deg3_coeffs(
            c_lo, c_hi, n, R, w_buf, v_lo, v_hi, self._emb_lo, self._emb_hi, out_lo, out_hi
        )
        return (
            int(out_lo[0]) | (int(out_hi[0]) << 64),
            int(out_lo[1]) | (int(out_hi[1]) << 64),
            int(out_lo[2]) | (int(out_hi[2]) << 64),
        )

    def verifier_fc_q(
        self, C: Sequence[int], n: int, R: int, Q_wit: Sequence[int]
    ) -> int:
        ct = self._ctypes
        n3 = len(C)
        L = len(Q_wit)
        c_lo = (ct.c_uint64 * n3)(*(x & 0xFFFFFFFFFFFFFFFF for x in C))
        c_hi = (ct.c_uint64 * n3)(*(x >> 64 for x in C))
        q_lo = (ct.c_uint64 * L)(*(x & 0xFFFFFFFFFFFFFFFF for x in Q_wit))
        q_hi = (ct.c_uint64 * L)(*(x >> 64 for x in Q_wit))
        out_lo = ct.c_uint64()
        out_hi = ct.c_uint64()
        self._lib.trsd_verifier_fc_q(
            c_lo, c_hi, n, R, q_lo, q_hi, ct.byref(out_lo), ct.byref(out_hi)
        )
        return int(out_lo.value) | (int(out_hi.value) << 64)


def load_c_accel(so_path: Optional[str] = None) -> Optional[GF128CAccel]:
    """
    Attempt to load the optional C99 accelerator shared library.
    Returns None cleanly if unavailable (transparent fallback to pure Python stdlib).
    """
    path = so_path or os.environ.get("TRSD_ZK_ACCEL_SO")
    if not path or not os.path.exists(path):
        return None
    try:
        return GF128CAccel(path)
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# 5. Public API: prove, verify, parse_proof
# --------------------------------------------------------------------------- #


def prove_trsd_v02_gf16(
    n: int,
    R: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
    message: bytes,
    profile: str = "fast",
    salt: Optional[bytes] = None,
    accel: Optional[GF128CAccel] = None,
) -> bytes:
    """
    Generate a non-interactive Direct Degree-3 VOLEitH proof of knowledge for a TRSD v0.2
    GF(16) instance (n, R, m, seed_a, y) bound to `message`.
    """
    if profile not in PROFILES_BY_NAME:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES_BY_NAME)}")
    prof = PROFILES_BY_NAME[profile]
    w_flat = _flatten_witness(terms, n, R)
    L = 3 * R * n
    L_ext = L + 64  # + 2 * 32 GF(16) elements for two uniform GF(2^128) ZK masks
    tape_bytes = (L_ext + 1) // 2
    wit_bytes = (L + 1) // 2

    if salt is None:
        salt_bytes = os.urandom(16)
    else:
        if len(salt) != 16:
            raise ValueError("salt must be 16 bytes")
        salt_bytes = salt

    inst_hash = _instance_digest(n, R, m, seed_a, y)
    # Derive deterministic per-tree root seeds from salt + witness + message (hedged randomness)
    root_master = hashlib.shake_256(
        b"TRSD-ZK-ROOTS" + salt_bytes + inst_hash + message + _pack_nibbles(w_flat)
    ).digest(prof.tau * SEED_LEN)

    trees: List[List[bytes]] = []
    leaf_coms: List[List[bytes]] = []
    u_trees: List[int] = []
    v_planes: List[int] = []
    tree_com_hashes = bytearray()

    for i, depth in enumerate(prof.depths):
        root_i = root_master[i * SEED_LEN : (i + 1) * SEED_LEN]
        nodes = _ggm_build_tree(root_i, depth, salt_bytes, i)
        trees.append(nodes)
        num_leaves = 1 << depth
        leaf_offset = num_leaves

        u_i = 0
        v_i = [0] * depth
        coms_i: List[bytes] = []
        tree_hasher = hashlib.shake_256(b"TRSD-ZK-TCOM" + salt_bytes + bytes((i,)))
        for j in range(num_leaves):
            com_ij, tape_int = _leaf_commit_and_tape_int(
                nodes[leaf_offset + j], salt_bytes, i, j, tape_bytes
            )
            coms_i.append(com_ij)
            tree_hasher.update(com_ij)
            u_i ^= tape_int
            # Accumulate bit-planes v^(i, b) = XOR_{j: bit b of j == 1} s_{i,j}
            jj = j
            b = 0
            while jj:
                if jj & 1:
                    v_i[b] ^= tape_int
                jj >>= 1
                b += 1
        leaf_coms.append(coms_i)
        tree_com_hashes.extend(tree_hasher.digest(32))
        u_trees.append(u_i)
        v_planes.extend(v_i)

    com_root = hashlib.shake_256(b"TRSD-ZK-CROOT" + bytes(tree_com_hashes)).digest(32)

    # Consistency corrections corr_i = u^(0) ^ u^(i) for i = 1..tau-1
    u0 = u_trees[0]
    corrs = bytearray()
    for i in range(1, prof.tau):
        corrs.extend((u0 ^ u_trees[i]).to_bytes(tape_bytes, "little"))

    # Witness mask d = W ^ u^(0)_{0:L}
    u0_nibbles = _unpack_nibbles(u0.to_bytes(tape_bytes, "little"), L_ext)
    d_nibbles = [w_flat[t] ^ u0_nibbles[t] for t in range(L)]
    d_bytes = _pack_nibbles(d_nibbles)

    # Fiat-Shamir H1 -> challenge gamma
    h1 = hashlib.shake_256(
        b"TRSD-ZK-H1" + inst_hash + message + salt_bytes + com_root + bytes(corrs) + d_bytes
    ).digest(32)
    gamma = _derive_gamma(h1, m)

    # Fold public matrix A into C in GF(2^128)^{n^3}
    if accel is not None:
        C, _ = accel.fold_public_tensor(n, m, seed_a, y, gamma)
    else:
        C, _ = _fold_public_tensor(n, m, seed_a, y, gamma)

    # Assemble V_flat (length L_ext) in GF(2^128)
    V_ext = _assemble_ext_vector(v_planes, L_ext)
    V_wit = V_ext[:L]

    # Assemble the two uniform GF(2^128) ZK masks (u*_0, V*_0) and (u*_1, V*_1)
    # using the verified GF(16)-basis {1, Z, ..., Z^31}
    u_star0 = 0
    v_star0 = 0
    u_star1 = 0
    v_star1 = 0
    for s in range(32):
        u_star0 ^= SHIFT_EMB[s][u0_nibbles[L + s]]
        v_star0 ^= _gf2_128_mul_z_pow(V_ext[L + s], s)
        u_star1 ^= SHIFT_EMB[s][u0_nibbles[L + 32 + s]]
        v_star1 ^= _gf2_128_mul_z_pow(V_ext[L + 32 + s], s)

    # Compute blinded degree 0, 1, 2 QuickSilver coefficients
    if accel is not None:
        A0, A1, A2 = accel.prover_deg3_coeffs(C, n, R, w_flat, V_wit)
    else:
        A0, A1, A2 = _prover_degree3_coeffs(C, n, R, w_flat, V_wit)
    A0_tilde = A0 ^ v_star0
    A1_tilde = A1 ^ u_star0 ^ v_star1
    A2_tilde = A2 ^ u_star1

    A0_b = A0_tilde.to_bytes(16, "little")
    A1_b = A1_tilde.to_bytes(16, "little")
    A2_b = A2_tilde.to_bytes(16, "little")

    # Fiat-Shamir H2 -> challenge Delta (with w_grind-bit grinding)
    h2 = hashlib.shake_256(b"TRSD-ZK-H2" + h1 + A0_b + A1_b + A2_b).digest(32)
    ctr, _, delta_indices = _derive_delta_with_grind(h2, prof)

    # Open all-but-one GGM co-paths + hidden leaf commitment per tree
    openings = bytearray()
    for i, depth in enumerate(prof.depths):
        hid = delta_indices[i]
        openings.extend(_ggm_open_copath(trees[i], depth, hid))
        openings.extend(leaf_coms[i][hid])

    header = HEADER_STRUCT.pack(PROOF_MAGIC, prof.profile_id, salt_bytes, ctr, h1, A1_b, A2_b, h2)
    return header + d_bytes + bytes(corrs) + bytes(openings)


def parse_proof(proof: bytes, n: int, R: int) -> Dict[str, object]:
    """Parse and validate structural lengths of a serialized TZK1 proof."""
    if len(proof) < HEADER_STRUCT.size:
        raise ValueError("proof truncated before header")
    magic, prof_id, salt_bytes, ctr, h1, a1_b, a2_b, h2 = HEADER_STRUCT.unpack_from(proof, 0)
    if magic != PROOF_MAGIC:
        raise ValueError("invalid proof magic")
    if prof_id not in PROFILES_BY_ID:
        raise ValueError(f"unknown profile_id {prof_id}")
    prof = PROFILES_BY_ID[prof_id]
    L = 3 * R * n
    L_ext = L + 64
    wit_bytes = (L + 1) // 2
    tape_bytes = (L_ext + 1) // 2
    corr_len = (prof.tau - 1) * tape_bytes
    openings_len = prof.total_tree_bits * SEED_LEN + prof.tau * COM_LEN
    expected_len = HEADER_STRUCT.size + wit_bytes + corr_len + openings_len
    if len(proof) != expected_len:
        raise ValueError(f"proof length mismatch: got {len(proof)}, expected {expected_len}")

    pos = HEADER_STRUCT.size
    d_bytes = proof[pos : pos + wit_bytes]
    pos += wit_bytes
    corrs_bytes = proof[pos : pos + corr_len]
    pos += corr_len
    openings_bytes = proof[pos:]
    return {
        "profile": prof,
        "salt": salt_bytes,
        "ctr": ctr,
        "h1": h1,
        "A1_tilde": int.from_bytes(a1_b, "little"),
        "A2_tilde": int.from_bytes(a2_b, "little"),
        "A1_bytes": a1_b,
        "A2_bytes": a2_b,
        "h2": h2,
        "d_bytes": d_bytes,
        "corrs_bytes": corrs_bytes,
        "openings_bytes": openings_bytes,
        "total_bytes": len(proof),
        "header_bytes": HEADER_STRUCT.size,
        "wit_bytes": wit_bytes,
        "corr_bytes": corr_len,
        "openings_bytes_len": openings_len,
    }


def verify_trsd_v02_gf16(
    n: int,
    R: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    message: bytes,
    proof: bytes,
    accel: Optional[GF128CAccel] = None,
) -> bool:
    """
    Verify a Direct Degree-3 VOLEitH NIZK proof for TRSD v0.2 over GF(16).
    Returns True iff all Fiat-Shamir, GGM commitment, and degree-3 QuickSilver checks pass.
    """
    try:
        parsed = parse_proof(proof, n, R)
    except ValueError:
        return False

    prof: ZKProfile = parsed["profile"]  # type: ignore[assignment]
    salt_bytes: bytes = parsed["salt"]  # type: ignore[assignment]
    ctr: int = parsed["ctr"]  # type: ignore[assignment]
    h1: bytes = parsed["h1"]  # type: ignore[assignment]
    a1_tilde: int = parsed["A1_tilde"]  # type: ignore[assignment]
    a2_tilde: int = parsed["A2_tilde"]  # type: ignore[assignment]
    a1_b: bytes = parsed["A1_bytes"]  # type: ignore[assignment]
    a2_b: bytes = parsed["A2_bytes"]  # type: ignore[assignment]
    h2: bytes = parsed["h2"]  # type: ignore[assignment]
    d_bytes: bytes = parsed["d_bytes"]  # type: ignore[assignment]
    corrs_bytes: bytes = parsed["corrs_bytes"]  # type: ignore[assignment]
    openings_bytes: bytes = parsed["openings_bytes"]  # type: ignore[assignment]

    # 1. Verify grinding and reconstruct Delta = (Delta_0..Delta_{tau-1})
    chal = _check_delta_from_ctr(h2, ctr, prof)
    if chal is None:
        return False
    delta_int, delta_indices = chal

    L = 3 * R * n
    L_ext = L + 64
    tape_bytes = (L_ext + 1) // 2

    # 2. Reconstruct all-but-one leaves, com_root, and bit-planes q_tilde^(i, b)
    q_planes: List[int] = []
    tree_com_hashes = bytearray()
    opos = 0
    for i, depth in enumerate(prof.depths):
        copath_len = depth * SEED_LEN
        copath = openings_bytes[opos : opos + copath_len]
        opos += copath_len
        hid_com = openings_bytes[opos : opos + COM_LEN]
        opos += COM_LEN

        hid = delta_indices[i]
        leaves = _ggm_reconstruct_leaves(copath, depth, hid, salt_bytes, i)
        corr_i = (
            0
            if i == 0
            else int.from_bytes(corrs_bytes[(i - 1) * tape_bytes : i * tape_bytes], "little")
        )

        q_i = [0] * depth
        tree_hasher = hashlib.shake_256(b"TRSD-ZK-TCOM" + salt_bytes + bytes((i,)))
        num_leaves = 1 << depth
        for j in range(num_leaves):
            if j == hid:
                tree_hasher.update(hid_com)
                continue
            leaf_sd = leaves[j]
            if leaf_sd is None:
                return False
            com_ij, tape_int = _leaf_commit_and_tape_int(leaf_sd, salt_bytes, i, j, tape_bytes)
            tree_hasher.update(com_ij)
            # Include tape_int into q_i[b] iff bit b of j != bit b of hid
            diff = j ^ hid
            b = 0
            while diff:
                if diff & 1:
                    q_i[b] ^= tape_int
                diff >>= 1
                b += 1

        # Apply tree consistency correction: q_tilde^(i, b) = q^(i, b) ^ (Delta_{i, b} * corr_i)
        if i > 0:
            for b in range(depth):
                if (hid >> b) & 1:
                    q_i[b] ^= corr_i

        tree_com_hashes.extend(tree_hasher.digest(32))
        q_planes.extend(q_i)

    com_root = hashlib.shake_256(b"TRSD-ZK-CROOT" + bytes(tree_com_hashes)).digest(32)
    inst_hash = _instance_digest(n, R, m, seed_a, y)

    # 3. Check Fiat-Shamir H1
    h1_check = hashlib.shake_256(
        b"TRSD-ZK-H1" + inst_hash + message + salt_bytes + com_root + corrs_bytes + d_bytes
    ).digest(32)
    if h1_check != h1:
        return False

    # 4. Recompute gamma, folded tensor C, and y_tilde
    gamma = _derive_gamma(h1, m)
    if accel is not None:
        C, y_tilde = accel.fold_public_tensor(n, m, seed_a, y, gamma)
    else:
        C, y_tilde = _fold_public_tensor(n, m, seed_a, y, gamma)

    # 5. Assemble Q_ext = V_ext ^ u^(0) * Delta, then shift witness slots by d * Delta
    Q_ext = _assemble_ext_vector(q_planes, L_ext)
    d_nibbles = _unpack_nibbles(d_bytes, L)
    delta_tbl = _gf16_mul_table_for(delta_int)
    Q_wit = [Q_ext[t] ^ delta_tbl[d_nibbles[t]] for t in range(L)]

    # Assemble Q*_0 and Q*_1 from the 64 tail coordinates
    Q_star0 = 0
    Q_star1 = 0
    for s in range(32):
        Q_star0 ^= _gf2_128_mul_z_pow(Q_ext[L + s], s)
        Q_star1 ^= _gf2_128_mul_z_pow(Q_ext[L + 32 + s], s)

    # 6. Evaluate single trilinear form F_C(Q_wit) and recover A^_0
    if accel is not None:
        fc_q = accel.verifier_fc_q(C, n, R, Q_wit)
    else:
        fc_q = 0
        for a in range(R):
            off = a * 3 * n
            fc_q ^= _eval_trilinear_ext(
                C, n, Q_wit[off : off + n], Q_wit[off + n : off + 2 * n], Q_wit[off + 2 * n : off + 3 * n]
            )

    delta2 = gf2_128_mul(delta_int, delta_int)
    delta3 = gf2_128_mul(delta2, delta_int)
    a0_hat = (
        fc_q
        ^ gf2_128_mul(y_tilde, delta3)
        ^ Q_star0
        ^ gf2_128_mul(Q_star1, delta_int)
        ^ gf2_128_mul(a1_tilde, delta_int)
        ^ gf2_128_mul(a2_tilde, delta2)
    )
    a0_b = a0_hat.to_bytes(16, "little")

    # 7. Check Fiat-Shamir H2
    h2_check = hashlib.shake_256(b"TRSD-ZK-H2" + h1 + a0_b + a1_b + a2_b).digest(32)
    return h2_check == h2
