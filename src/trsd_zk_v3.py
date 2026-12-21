"""
Research prototype (T47): TZK3 = TZK2 + explicit VOLE consistency check + PRF root seed.

TZK3 keeps the TZK2 geometry (interleaved One-Tree BAVC, AES-128 MMO/CTR leaves,
direct degree-3 VOLEitH check over GF(2^128)) and changes three things:

  1. VOLE consistency check (as in FAEST / SoftSpokenOT, adapted). Every tree tape is
     extended by a 144-bit hiding block r. After h1 the verifier derives a random
     GF(2)-linear hash  H_chi(x) = M_chi * x[0:4(L+64)]  XOR  x[r-block]  (144-bit output)
     from SHAKE256("TRSD-ZK3-CHI" || h1). The prover sends u_tilde = H_chi(u^(0)) and binds
     V_tilde_p = H_chi(v_p) for all 128 bit planes through h_V. The verifier recomputes
     V_tilde_p = H_chi(q_p) XOR delta_p * u_tilde and h_V = SHAKE256("TRSD-ZK3-HV" || ...).
     A prover whose effective tapes u^(i) XOR corr_i differ between trees must then guess
     every bit of Delta belonging to each inconsistent tree (proof in docs/T47.md).
  2. root_seed = SHAKE256("TRSD-ZK3-ROOT" || sk_prf || salt || inst || M), where sk_prf is
     an independent 32-byte secret key component, instead of hashing the witness W.
  3. All Fiat-Shamir labels are domain-separated with the "TRSD-ZK3-" prefix.

Wire format (profile ids 21, 22, 23):
    magic "TZK3" (4) | profile_id (1) | salt (16) | ctr (4, BE) | A1~ (16) | A2~ (16)
    | h2 (32) | u_tilde (18) | d (L/2) | corrs ((tau-1) * tape_bytes) | nodes (T_open*16)
    | hidden leaf commitments (tau*32)
with tape_bytes = ceil((L + 64 + 36) / 2).

WARNING: research prototype, not constant-time in Python, no security claim beyond the
statements proven in docs/T47.md.
"""

from __future__ import annotations

import hashlib
import os
from struct import Struct
from typing import Dict, List, Optional, Sequence, Tuple, Union

from src.trsd_zk_proto import (
    COM_LEN,
    SEED_LEN,
    SHIFT_EMB,
    _assemble_ext_vector,
    _derive_gamma,
    _eval_trilinear_ext,
    _flatten_witness,
    _fold_public_tensor,
    _gf16_mul_table_for,
    _gf2_128_mul_z_pow,
    _instance_digest,
    _pack_nibbles,
    _prover_degree3_coeffs,
    _unpack_nibbles,
    gf2_128_mul,
)
from src.trsd_zk_v2 import (
    TZK2Profile,
    TZK2CEngine,
    _U32_4_BE,
    _bavc_build_one_tree,
    _bavc_leaf_commit_and_tape,
    _bavc_reconstruct_leaves,
    _resolve_c_engine,
    _unpack_delta_indices,
    bavc_leaf_pos,
    bavc_opening_indices,
)

TZK3_MAGIC = b"TZK3"
# Output length of the VOLE consistency hash: lambda + B = 128 + 16 bits (as in FAEST).
CHECK_BITS = 144
CHECK_BYTES = CHECK_BITS // 8
CHECK_NIBBLES = CHECK_BITS // 4
SK_PRF_LEN = 32

# magic(4) + pid(1) + salt(16) + ctr(4) + A1(16) + A2(16) + h2(32) + u_tilde(18) = 107 B
TZK3_HEADER_STRUCT = Struct(">4sB16sI16s16s32s18s")

TZK3_PROFILE_FAST = TZK2Profile(
    profile_id=21, name="tzk3-fast", depths=(11,) * 8 + (10,) * 4, w_grind=4, t_open=107
)
TZK3_PROFILE_SMALL = TZK2Profile(
    profile_id=22, name="tzk3-small", depths=(13,) * 8 + (12,) * 2, w_grind=4, t_open=109
)
TZK3_PROFILE_COMPACT = TZK2Profile(
    profile_id=23, name="tzk3-compact", depths=(16,) * 8, w_grind=4, t_open=109
)
TZK3_PROFILES_BY_NAME: Dict[str, TZK2Profile] = {
    "tzk3-fast": TZK3_PROFILE_FAST,
    "tzk3-small": TZK3_PROFILE_SMALL,
    "tzk3-compact": TZK3_PROFILE_COMPACT,
}
TZK3_PROFILES_BY_ID: Dict[int, TZK2Profile] = {p.profile_id: p for p in TZK3_PROFILES_BY_NAME.values()}


def tzk3_lengths(n: int, R: int) -> Tuple[int, int, int, int]:
    """Return (L, L_ext, tape_bytes, main_bits) for TZK3."""
    L = 3 * R * n
    L_ext = L + 64 + CHECK_NIBBLES
    return L, L_ext, (L_ext + 1) // 2, 4 * (L + 64)


def tzk3_proof_size(prof: TZK2Profile, n: int, R: int) -> int:
    L, _, tape_bytes, _ = tzk3_lengths(n, R)
    return (
        TZK3_HEADER_STRUCT.size
        + (L + 1) // 2
        + (prof.tau - 1) * tape_bytes
        + prof.t_open * SEED_LEN
        + prof.tau * COM_LEN
    )


# --------------------------------------------------------------------------- #
# VOLE consistency hash
# --------------------------------------------------------------------------- #


class VoleCheckHash:
    """
    GF(2)-linear hash H(x) = M * x[0:main_bits] XOR x[main_bits : main_bits + 144].

    Column t of M is bytes [18 t, 18 t + 18) of SHAKE256("TRSD-ZK3-CHI" || h1), read as a
    little-endian 144-bit integer. Inputs are little-endian packed tapes (Python ints).
    For any fixed x != 0 and uniformly random M, Pr[H(x) = 0] <= 2^-144.
    """

    def __init__(self, h1: bytes, main_bits: int) -> None:
        if main_bits % 8:
            raise ValueError("main_bits must be a multiple of 8")
        stream = hashlib.shake_256(b"TRSD-ZK3-CHI" + h1).digest(CHECK_BYTES * main_bits)
        cols = [
            int.from_bytes(stream[CHECK_BYTES * t : CHECK_BYTES * (t + 1)], "little")
            for t in range(main_bits)
        ]
        self.main_bits = main_bits
        self.main_bytes = main_bits // 8
        # Byte-wise lookup tables: tables[b][v] = XOR of columns 8b+k for bits k of v.
        tables: List[List[int]] = []
        for b in range(self.main_bytes):
            tbl = [0] * 256
            base = 8 * b
            for v in range(1, 256):
                low = (v & -v).bit_length() - 1
                tbl[v] = tbl[v & (v - 1)] ^ cols[base + low]
            tables.append(tbl)
        self._tables = tables
        self._mask = (1 << CHECK_BITS) - 1

    def __call__(self, x: int) -> int:
        acc = (x >> self.main_bits) & self._mask
        raw = (x & ((1 << self.main_bits) - 1)).to_bytes(self.main_bytes, "little")
        tables = self._tables
        for b, v in enumerate(raw):
            if v:
                acc ^= tables[b][v]
        return acc


def _h_v_digest(v_tilde: Sequence[int]) -> bytes:
    hv = hashlib.shake_256(b"TRSD-ZK3-HV")
    for val in v_tilde:
        hv.update(val.to_bytes(CHECK_BYTES, "little"))
    return hv.digest(32)


def _derive_delta3(
    h2: bytes, prof: TZK2Profile, ctr: int
) -> Optional[Tuple[int, Tuple[int, ...], List[int]]]:
    raw = hashlib.shake_256(b"TRSD-ZK3-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
    w = prof.w_grind
    if w > 0 and (int.from_bytes(raw[16:18], "big") & ((1 << w) - 1)) != 0:
        return None
    delta_int = int.from_bytes(raw[:16], "little") & ((1 << prof.total_tree_bits) - 1)
    indices = _unpack_delta_indices(delta_int, prof)
    revealed = bavc_opening_indices(prof, indices)
    if len(revealed) > prof.t_open:
        return None
    return delta_int, indices, revealed


def _grind_delta3(h2: bytes, prof: TZK2Profile, max_ctr: int = 0xFFFFFFFF, accept=None):
    for ctr in range(min(int(max_ctr), 0xFFFFFFFF) + 1):
        if accept is not None:
            raw = hashlib.shake_256(b"TRSD-ZK3-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(16)
            if not accept(int.from_bytes(raw, "little") & ((1 << prof.total_tree_bits) - 1)):
                continue
        res = _derive_delta3(h2, prof, ctr)
        if res is not None:
            return (ctr,) + res
    raise RuntimeError("TZK3 grinding counter exhausted")


# --------------------------------------------------------------------------- #
# Prover
# --------------------------------------------------------------------------- #


def prove_trsd_v02_gf16_v3(
    n: int,
    R: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
    message: bytes,
    sk_prf: bytes,
    profile: str = "tzk3-fast",
    salt: Optional[bytes] = None,
    c_engine: Union[None, str, TZK2CEngine] = None,
    _corr_error: Optional[Tuple[int, int]] = None,
    _accept_delta=None,
) -> bytes:
    """
    Generate a TZK3 proof (TZK2 + VOLE consistency check + PRF root seed).

    `_corr_error = (i, e)` and `_accept_delta` are test hooks for experiments/t47: they XOR
    `e` into corr_i (an inconsistent VOLE) and restrict the ground challenges. Never use
    them for signing.
    """
    if profile not in TZK3_PROFILES_BY_NAME:
        raise ValueError(f"unknown TZK3 profile {profile!r}")
    if len(sk_prf) != SK_PRF_LEN:
        raise ValueError("sk_prf must be 32 bytes")
    if salt is None:
        salt = os.urandom(16)
    if len(salt) != 16:
        raise ValueError("salt must be 16 bytes")
    eng = _resolve_c_engine(c_engine)
    if eng is not None and _corr_error is None and _accept_delta is None:
        return eng.prove3(n, R, m, seed_a, y, terms, message, sk_prf, profile=profile, salt=salt)

    prof = TZK3_PROFILES_BY_NAME[profile]
    w_flat = _flatten_witness(terms, n, R)
    L, L_ext, tape_bytes, main_bits = tzk3_lengths(n, R)
    salt_w = _U32_4_BE.unpack(salt)
    inst_hash = _instance_digest(n, R, m, seed_a, y)

    root_seed = hashlib.shake_256(
        b"TRSD-ZK3-ROOT" + sk_prf + salt + inst_hash + message
    ).digest(SEED_LEN)

    L_tot = prof.total_leaves
    tree_nodes = _bavc_build_one_tree(root_seed, L_tot, salt)

    leaf_coms: List[List[bytes]] = []
    u_trees: List[int] = []
    v_planes: List[int] = []
    tree_com_hashes = bytearray()
    for i, depth in enumerate(prof.depths):
        u_i = 0
        v_i = [0] * depth
        coms_i: List[bytes] = []
        tree_hasher = hashlib.shake_256(b"TRSD-ZK3-TCOM" + salt + bytes((i,)))
        for j in range(1 << depth):
            com_ij, tape_int = _bavc_leaf_commit_and_tape(
                tree_nodes[L_tot + bavc_leaf_pos(prof, i, j)], salt_w, i, j, tape_bytes
            )
            coms_i.append(com_ij)
            tree_hasher.update(com_ij)
            u_i ^= tape_int
            jj, b = j, 0
            while jj:
                if jj & 1:
                    v_i[b] ^= tape_int
                jj >>= 1
                b += 1
        leaf_coms.append(coms_i)
        tree_com_hashes.extend(tree_hasher.digest(32))
        u_trees.append(u_i)
        v_planes.extend(v_i)

    com_root = hashlib.shake_256(b"TRSD-ZK3-CROOT" + bytes(tree_com_hashes)).digest(32)

    u0 = u_trees[0]
    corrs = bytearray()
    for i in range(1, prof.tau):
        err = _corr_error[1] if _corr_error is not None and _corr_error[0] == i else 0
        corrs.extend((u0 ^ u_trees[i] ^ err).to_bytes(tape_bytes, "little"))

    u0_nibbles = _unpack_nibbles(u0.to_bytes(tape_bytes, "little"), L_ext)
    d_bytes = _pack_nibbles([w_flat[t] ^ u0_nibbles[t] for t in range(L)])

    h1 = hashlib.shake_256(
        b"TRSD-ZK3-H1" + inst_hash + message + salt + com_root + bytes(corrs) + d_bytes
    ).digest(32)
    gamma = _derive_gamma(h1, m)
    C, _ = _fold_public_tensor(n, m, seed_a, y, gamma)

    # VOLE consistency check messages
    hasher = VoleCheckHash(h1, main_bits)
    u_tilde = hasher(u0)
    h_v = _h_v_digest([hasher(v) for v in v_planes])

    V_ext = _assemble_ext_vector(v_planes, L + 64)
    u_star0 = v_star0 = u_star1 = v_star1 = 0
    for s in range(32):
        u_star0 ^= SHIFT_EMB[s][u0_nibbles[L + s]]
        v_star0 ^= _gf2_128_mul_z_pow(V_ext[L + s], s)
        u_star1 ^= SHIFT_EMB[s][u0_nibbles[L + 32 + s]]
        v_star1 ^= _gf2_128_mul_z_pow(V_ext[L + 32 + s], s)
    A0, A1, A2 = _prover_degree3_coeffs(C, n, R, w_flat, V_ext[:L])
    A0_b = (A0 ^ v_star0).to_bytes(16, "little")
    A1_b = (A1 ^ u_star0 ^ v_star1).to_bytes(16, "little")
    A2_b = (A2 ^ u_star1).to_bytes(16, "little")
    u_tilde_b = u_tilde.to_bytes(CHECK_BYTES, "little")

    h2 = hashlib.shake_256(
        b"TRSD-ZK3-H2" + h1 + u_tilde_b + h_v + A0_b + A1_b + A2_b
    ).digest(32)
    ctr, _, delta_indices, revealed_nodes = _grind_delta3(h2, prof, accept=_accept_delta)

    nodes_bytes = bytearray()
    for u in revealed_nodes:
        nodes_bytes.extend(tree_nodes[u])
    nodes_bytes.extend(b"\x00" * ((prof.t_open - len(revealed_nodes)) * SEED_LEN))
    hid_coms = b"".join(leaf_coms[i][j] for i, j in enumerate(delta_indices))

    header = TZK3_HEADER_STRUCT.pack(
        TZK3_MAGIC, prof.profile_id, salt, ctr, A1_b, A2_b, h2, u_tilde_b
    )
    return header + d_bytes + bytes(corrs) + bytes(nodes_bytes) + hid_coms


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #


def verify_trsd_v02_gf16_v3(
    n: int,
    R: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    message: bytes,
    proof: bytes,
    c_engine: Union[None, str, TZK2CEngine] = None,
) -> bool:
    """Verify a TZK3 proof."""
    eng = _resolve_c_engine(c_engine)
    if eng is not None:
        return eng.verify3(n, R, m, seed_a, y, message, proof)

    if len(proof) < TZK3_HEADER_STRUCT.size:
        return False
    magic, pid, salt, ctr, a1_b, a2_b, h2, u_tilde_b = TZK3_HEADER_STRUCT.unpack_from(proof, 0)
    if magic != TZK3_MAGIC or pid not in TZK3_PROFILES_BY_ID:
        return False
    prof = TZK3_PROFILES_BY_ID[pid]
    if len(proof) != tzk3_proof_size(prof, n, R):
        return False
    L, L_ext, tape_bytes, main_bits = tzk3_lengths(n, R)
    wit_bytes = (L + 1) // 2
    pos = TZK3_HEADER_STRUCT.size
    d_bytes = proof[pos : pos + wit_bytes]
    pos += wit_bytes
    corr_len = (prof.tau - 1) * tape_bytes
    corrs_bytes = proof[pos : pos + corr_len]
    pos += corr_len
    nodes_bytes = proof[pos : pos + prof.t_open * SEED_LEN]
    pos += prof.t_open * SEED_LEN
    hid_coms_bytes = proof[pos:]
    if L & 1 and d_bytes[-1] >> 4:
        return False

    chal = _derive_delta3(h2, prof, ctr)
    if chal is None:
        return False
    delta_int, delta_indices, revealed_nodes = chal
    if any(nodes_bytes[len(revealed_nodes) * SEED_LEN :]):
        return False

    salt_w = _U32_4_BE.unpack(salt)
    leaves = _bavc_reconstruct_leaves(revealed_nodes, nodes_bytes, prof.total_leaves, salt)

    q_planes: List[int] = []
    tree_com_hashes = bytearray()
    for i, depth in enumerate(prof.depths):
        hid = delta_indices[i]
        hid_com = hid_coms_bytes[i * COM_LEN : (i + 1) * COM_LEN]
        q_i = [0] * depth
        tree_hasher = hashlib.shake_256(b"TRSD-ZK3-TCOM" + salt + bytes((i,)))
        for j in range(1 << depth):
            leaf_sd = leaves[bavc_leaf_pos(prof, i, j)]
            if j == hid:
                if leaf_sd is not None:
                    return False
                tree_hasher.update(hid_com)
                continue
            if leaf_sd is None:
                return False
            com_ij, tape_int = _bavc_leaf_commit_and_tape(leaf_sd, salt_w, i, j, tape_bytes)
            tree_hasher.update(com_ij)
            diff, b = j ^ hid, 0
            while diff:
                if diff & 1:
                    q_i[b] ^= tape_int
                diff >>= 1
                b += 1
        if i > 0:
            corr_i = int.from_bytes(corrs_bytes[(i - 1) * tape_bytes : i * tape_bytes], "little")
            for b in range(depth):
                if (hid >> b) & 1:
                    q_i[b] ^= corr_i
        tree_com_hashes.extend(tree_hasher.digest(32))
        q_planes.extend(q_i)

    com_root = hashlib.shake_256(b"TRSD-ZK3-CROOT" + bytes(tree_com_hashes)).digest(32)
    inst_hash = _instance_digest(n, R, m, seed_a, y)
    h1 = hashlib.shake_256(
        b"TRSD-ZK3-H1" + inst_hash + message + salt + com_root + corrs_bytes + d_bytes
    ).digest(32)

    # VOLE consistency check: V~_p = H(q_p) XOR delta_p * u~
    hasher = VoleCheckHash(h1, main_bits)
    u_tilde = int.from_bytes(u_tilde_b, "little")
    v_tilde = [
        hasher(q) ^ (u_tilde if (delta_int >> p) & 1 else 0) for p, q in enumerate(q_planes)
    ]
    h_v = _h_v_digest(v_tilde)

    gamma = _derive_gamma(h1, m)
    C, y_tilde = _fold_public_tensor(n, m, seed_a, y, gamma)
    Q_ext = _assemble_ext_vector(q_planes, L + 64)
    d_nibbles = _unpack_nibbles(d_bytes, L)
    delta_tbl = _gf16_mul_table_for(delta_int)
    Q_wit = [Q_ext[t] ^ delta_tbl[d_nibbles[t]] for t in range(L)]
    Q_star0 = Q_star1 = 0
    for s in range(32):
        Q_star0 ^= _gf2_128_mul_z_pow(Q_ext[L + s], s)
        Q_star1 ^= _gf2_128_mul_z_pow(Q_ext[L + 32 + s], s)
    fc_q = 0
    for a in range(R):
        off = a * 3 * n
        fc_q ^= _eval_trilinear_ext(
            C, n, Q_wit[off : off + n], Q_wit[off + n : off + 2 * n], Q_wit[off + 2 * n : off + 3 * n]
        )
    a1 = int.from_bytes(a1_b, "little")
    a2 = int.from_bytes(a2_b, "little")
    delta2 = gf2_128_mul(delta_int, delta_int)
    delta3 = gf2_128_mul(delta2, delta_int)
    a0_hat = (
        fc_q
        ^ gf2_128_mul(y_tilde, delta3)
        ^ Q_star0
        ^ gf2_128_mul(Q_star1, delta_int)
        ^ gf2_128_mul(a1, delta_int)
        ^ gf2_128_mul(a2, delta2)
    )
    h2_check = hashlib.shake_256(
        b"TRSD-ZK3-H2" + h1 + u_tilde_b + h_v + a0_hat.to_bytes(16, "little") + a1_b + a2_b
    ).digest(32)
    return h2_check == h2
