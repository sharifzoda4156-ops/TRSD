"""
Research prototype (Stage 7, T29): TZK2 — Direct Degree-3 Small-Field VOLE-in-the-Head
with Interleaved One-Tree BAVC (Batch All-but-One Vector Commitment) and strict
ROM & conservative QROM soundness >= 128 bits for TRSD v0.2 over GF(16).

WARNING: This is a research feasibility prototype. Average-case hardness of TRSD v0.2
remains an open research problem, and this pure-Python module is NOT constant-time
and NOT intended for securing real-world data.

Improvements over TZK1 (`src/trsd_zk_proto.py`):
  1. Single Interleaved One-Tree BAVC (Baum et al., ASIACRYPT 2024 / FAEST v2):
     All tau VOLE repetitions share one complete binary GGM tree of L_tot = sum(2^{k_i})
     interleaved leaves. Opening tau all-but-one vectors reveals at most T_open internal
     nodes (canonical ascending order, zero-padded to T_open * 16 bytes for fixed size).
  2. Strict ROM and conservative QROM soundness >= 128 bits across ALL profiles:
     - Round 1 (gamma in GF(2^128)^m): 128.00 bits (ROM and QROM).
     - Round 2 (Delta in {0,1}^128, degree-3 check <= 3 roots, w_grind = 4):
       ROM  = 128 + 4 - log2(3)   = 130.42 bits >= 128
       QROM = 128 + 4/2 - log2(3) = 128.42 bits >= 128
     (Rejection probability p_open = Pr[N_open <= T_open] is conservatively NOT counted
     toward soundness; h2 remains 256-bit for >= 128-bit quantum preimage resistance.)
  3. Header compaction: redundant h1 (32 B) is omitted from the wire format because the
     verifier recomputes h1 directly from (inst_hash, message, salt, com_root, corrs, d).
     Header is 89 B (vs 121 B in TZK1).
  4. Full backward compatibility with TZK1 (`verify_trsd_v02_gf16_any` dispatches on magic).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from struct import Struct
from typing import Dict, List, Optional, Sequence, Tuple

from src.trsd_zk_proto import (
    COM_LEN,
    GF128CAccel,
    GF16_TO_GF2_128,
    PROOF_MAGIC as TZK1_MAGIC,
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
    verify_trsd_v02_gf16 as verify_tzk1,
)


# --------------------------------------------------------------------------- #
# 1. TZK2 profiles (One-Tree BAVC, strict ROM >= 130.42b & QROM >= 128.42b)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TZK2Profile:
    profile_id: int
    name: str
    depths: Tuple[int, ...]  # descending, max(depths) - min(depths) <= 1, sum == 128
    w_grind: int             # grinding bits on TRSD-ZK2-CHAL (w >= 4 => QROM >= 128.42b)
    t_open: int              # max revealed One-Tree BAVC internal nodes

    @property
    def tau(self) -> int:
        return len(self.depths)

    @property
    def total_tree_bits(self) -> int:
        return sum(self.depths)

    @property
    def total_leaves(self) -> int:
        return sum(1 << d for d in self.depths)

    @property
    def k_max(self) -> int:
        return max(self.depths)

    @property
    def k_min(self) -> int:
        return min(self.depths)

    @property
    def tau1(self) -> int:
        km = self.k_max
        return sum(1 for d in self.depths if d == km)

    @property
    def half_leaves(self) -> int:
        return (1 << (self.k_max - 1)) if self.k_max > self.k_min else (1 << self.k_max)

    def soundness_bits(self) -> Dict[str, float]:
        b = self.total_tree_bits
        w = self.w_grind
        log2_3 = math.log2(3.0)
        return {
            "round1_gamma_bits": 128.0,
            "round2_delta_rom_bits": b + w - log2_3,
            "round2_delta_qrom_bits": b + 0.5 * w - log2_3,
            "min_rom_bits": min(128.0, b + w - log2_3),
            "min_qrom_bits": min(128.0, b + 0.5 * w - log2_3),
        }

    def proof_size_bytes(self, n: int, R: int) -> int:
        L = 3 * R * n
        wit_bytes = (L + 1) // 2
        tape_bytes = (L + 64 + 1) // 2
        return (
            TZK2_HEADER_STRUCT.size
            + wit_bytes
            + (self.tau - 1) * tape_bytes
            + self.t_open * SEED_LEN
            + self.tau * COM_LEN
        )


# Corridor (GF(16), n=8, R=16, m=360) exact sizes:
# - tzk2-fast    (tau=12, B=128, w=4, T_open=107, L_tot= 20,480): 4,841 B
# - tzk2-small   (tau=10, B=128, w=4, T_open=109, L_tot= 73,728): 4,361 B
# - tzk2-compact (tau= 8, B=128, w=4, T_open=109, L_tot=524,288): 3,849 B
TZK2_PROFILE_FAST = TZK2Profile(
    profile_id=11, name="tzk2-fast", depths=(11,) * 8 + (10,) * 4, w_grind=4, t_open=107
)
TZK2_PROFILE_SMALL = TZK2Profile(
    profile_id=12, name="tzk2-small", depths=(13,) * 8 + (12,) * 2, w_grind=4, t_open=109
)
TZK2_PROFILE_COMPACT = TZK2Profile(
    profile_id=13, name="tzk2-compact", depths=(16,) * 8, w_grind=4, t_open=109
)

TZK2_PROFILES_BY_NAME: Dict[str, TZK2Profile] = {
    "tzk2-fast": TZK2_PROFILE_FAST,
    "tzk2-small": TZK2_PROFILE_SMALL,
    "tzk2-compact": TZK2_PROFILE_COMPACT,
    "fast": TZK2_PROFILE_FAST,
    "small": TZK2_PROFILE_SMALL,
    "compact": TZK2_PROFILE_COMPACT,
}
TZK2_PROFILES_BY_ID: Dict[int, TZK2Profile] = {
    11: TZK2_PROFILE_FAST,
    12: TZK2_PROFILE_SMALL,
    13: TZK2_PROFILE_COMPACT,
}

TZK2_MAGIC = b"TZK2"
# magic(4) + profile_id(1) + salt(16) + ctr(4) + A1_tilde(16) + A2_tilde(16) + h2(32) = 89 B
TZK2_HEADER_STRUCT = Struct(">4sB16sI16s16s32s")


# --------------------------------------------------------------------------- #
# 2. Interleaved One-Tree BAVC geometry & opening/reconstruction
# --------------------------------------------------------------------------- #


def bavc_leaf_pos(prof: TZK2Profile, rep_i: int, leaf_j: int) -> int:
    """
    Map repetition `rep_i` in [0, tau-1] and leaf index `leaf_j` in [0, 2^{k_i}-1]
    to a unique interleaved leaf slot in [0, L_tot - 1].
    """
    if prof.k_max == prof.k_min or leaf_j < prof.half_leaves:
        return leaf_j * prof.tau + rep_i
    return prof.half_leaves * prof.tau + (leaf_j - prof.half_leaves) * prof.tau1 + rep_i


def bavc_pos_to_rep_leaf(prof: TZK2Profile, pos: int) -> Tuple[int, int]:
    """Exact inverse of `bavc_leaf_pos`."""
    split = prof.half_leaves * prof.tau
    if prof.k_max == prof.k_min or pos < split:
        return pos % prof.tau, pos // prof.tau
    rem = pos - split
    return rem % prof.tau1, prof.half_leaves + (rem // prof.tau1)


def bavc_opening_indices(prof: TZK2Profile, delta_indices: Sequence[int]) -> List[int]:
    """
    Compute the canonical ascending list of One-Tree heap node indices `u in [2..2*L_tot-1]`
    that must be revealed to open all leaves except the `tau` hidden leaves `delta_indices`.
    """
    L_tot = prof.total_leaves
    hidden = set()
    for i, hid_j in enumerate(delta_indices):
        u = L_tot + bavc_leaf_pos(prof, i, hid_j)
        while u >= 1:
            if u in hidden:
                break
            hidden.add(u)
            u //= 2
    revealed: List[int] = []
    for u in sorted(hidden):
        if u < L_tot:
            left = 2 * u
            right = left + 1
            if left not in hidden:
                revealed.append(left)
            if right not in hidden:
                revealed.append(right)
    return revealed


def _bavc_expand_node(node_seed: bytes, salt: bytes, node_idx: int) -> Tuple[bytes, bytes]:
    """Expand 16-byte parent seed into two 16-byte child seeds (domain-separated by node_idx)."""
    raw = hashlib.shake_256(
        b"TRSD-ZK2-NODE" + salt + node_idx.to_bytes(4, "big") + node_seed
    ).digest(2 * SEED_LEN)
    return raw[:SEED_LEN], raw[SEED_LEN:]


def _bavc_build_one_tree(root_seed: bytes, L_tot: int, salt: bytes) -> List[bytes]:
    """
    Build single complete binary GGM tree in 1-indexed heap array `nodes[1 .. 2*L_tot - 1]`.
    Internal nodes: `1 .. L_tot - 1`. Leaves: `L_tot .. 2*L_tot - 1`.
    """
    nodes = [b""] * (2 * L_tot)
    nodes[1] = root_seed
    for u in range(1, L_tot):
        left, right = _bavc_expand_node(nodes[u], salt, u)
        nodes[2 * u] = left
        nodes[2 * u + 1] = right
    return nodes


def _bavc_reconstruct_leaves(
    revealed_nodes: Sequence[int],
    opening_bytes: bytes,
    L_tot: int,
    salt: bytes,
) -> List[Optional[bytes]]:
    """Reconstruct all L_tot leaf seeds except the tau hidden leaves (which remain None)."""
    nodes: List[Optional[bytes]] = [None] * (2 * L_tot)
    for k, u in enumerate(revealed_nodes):
        nodes[u] = opening_bytes[k * SEED_LEN : (k + 1) * SEED_LEN]
    for u in range(1, L_tot):
        ns = nodes[u]
        if ns is not None:
            left, right = _bavc_expand_node(ns, salt, u)
            nodes[2 * u] = left
            nodes[2 * u + 1] = right
    return nodes[L_tot:]


def _bavc_leaf_commit_and_tape(
    leaf_seed: bytes, salt: bytes, rep_i: int, leaf_j: int, tape_bytes: int
) -> Tuple[bytes, int]:
    """Derive 32-byte commitment and packed tape integer from a leaf seed."""
    raw = hashlib.shake_256(
        b"TRSD-ZK2-LEAF" + salt + bytes((rep_i,)) + leaf_j.to_bytes(4, "big") + leaf_seed
    ).digest(COM_LEN + tape_bytes)
    return raw[:COM_LEN], int.from_bytes(raw[COM_LEN:], "little")


# --------------------------------------------------------------------------- #
# 3. Challenge derivation with combined w_grind + One-Tree T_open rejection
# --------------------------------------------------------------------------- #


def _unpack_delta_indices(delta_int: int, prof: TZK2Profile) -> Tuple[int, ...]:
    indices = []
    bit_off = 0
    for k in prof.depths:
        indices.append((delta_int >> bit_off) & ((1 << k) - 1))
        bit_off += k
    return tuple(indices)


def _derive_delta_bavc_with_grind(
    h2: bytes, prof: TZK2Profile
) -> Tuple[int, int, Tuple[int, ...], List[int]]:
    """
    Grind 32-bit `ctr` over ONLY the lightweight 52-byte Fiat-Shamir hash
    `SHAKE256("TRSD-ZK2-CHAL" || h2 || ctr)` until:
      1. `w_grind` check bits are all zero, AND
      2. One-Tree BAVC opening node count `len(revealed) <= prof.t_open`.
    """
    w = prof.w_grind
    w_mask = ((1 << w) - 1) if w > 0 else 0
    delta_mask = (1 << prof.total_tree_bits) - 1
    ctr = 0
    while True:
        raw = hashlib.shake_256(b"TRSD-ZK2-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
        if w == 0 or (int.from_bytes(raw[16:18], "big") & w_mask) == 0:
            delta_int = int.from_bytes(raw[:16], "little") & delta_mask
            indices = _unpack_delta_indices(delta_int, prof)
            revealed = bavc_opening_indices(prof, indices)
            if len(revealed) <= prof.t_open:
                return ctr, delta_int, indices, revealed
        ctr += 1


def _check_delta_bavc_from_ctr(
    h2: bytes, ctr: int, prof: TZK2Profile
) -> Optional[Tuple[int, Tuple[int, ...], List[int]]]:
    raw = hashlib.shake_256(b"TRSD-ZK2-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
    w = prof.w_grind
    if w > 0 and (int.from_bytes(raw[16:18], "big") & ((1 << w) - 1)) != 0:
        return None
    delta_mask = (1 << prof.total_tree_bits) - 1
    delta_int = int.from_bytes(raw[:16], "little") & delta_mask
    indices = _unpack_delta_indices(delta_int, prof)
    revealed = bavc_opening_indices(prof, indices)
    if len(revealed) > prof.t_open:
        return None
    return delta_int, indices, revealed


# --------------------------------------------------------------------------- #
# 4. Public API: prove_v2, parse_proof_v2, verify_v2, verify_any
# --------------------------------------------------------------------------- #


def prove_trsd_v02_gf16_v2(
    n: int,
    R: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
    message: bytes,
    profile: str = "tzk2-fast",
    salt: Optional[bytes] = None,
    accel: Optional[GF128CAccel] = None,
) -> bytes:
    """
    Generate a TZK2 (Interleaved One-Tree BAVC + Direct Degree-3 VOLEitH) NIZK proof
    for TRSD v0.2 over GF(16) bound to `message`.
    """
    if profile not in TZK2_PROFILES_BY_NAME:
        raise ValueError(
            f"unknown TZK2 profile {profile!r}; choose from {sorted(TZK2_PROFILES_BY_NAME)}"
        )
    prof = TZK2_PROFILES_BY_NAME[profile]
    w_flat = _flatten_witness(terms, n, R)
    L = 3 * R * n
    L_ext = L + 64
    tape_bytes = (L_ext + 1) // 2

    if salt is None:
        salt_bytes = os.urandom(16)
    else:
        if len(salt) != 16:
            raise ValueError("salt must be 16 bytes")
        salt_bytes = salt

    inst_hash = _instance_digest(n, R, m, seed_a, y)
    # Single 16-byte root seed for the merged One-Tree BAVC (hedged deterministic derivation)
    root_seed = hashlib.shake_256(
        b"TRSD-ZK2-ROOT" + salt_bytes + inst_hash + message + _pack_nibbles(w_flat)
    ).digest(SEED_LEN)

    L_tot = prof.total_leaves
    tree_nodes = _bavc_build_one_tree(root_seed, L_tot, salt_bytes)

    leaf_coms: List[List[bytes]] = []
    u_trees: List[int] = []
    v_planes: List[int] = []
    tree_com_hashes = bytearray()

    for i, depth in enumerate(prof.depths):
        num_leaves = 1 << depth
        u_i = 0
        v_i = [0] * depth
        coms_i: List[bytes] = []
        tree_hasher = hashlib.shake_256(b"TRSD-ZK2-TCOM" + salt_bytes + bytes((i,)))
        for j in range(num_leaves):
            pos = bavc_leaf_pos(prof, i, j)
            com_ij, tape_int = _bavc_leaf_commit_and_tape(
                tree_nodes[L_tot + pos], salt_bytes, i, j, tape_bytes
            )
            coms_i.append(com_ij)
            tree_hasher.update(com_ij)
            u_i ^= tape_int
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

    com_root = hashlib.shake_256(b"TRSD-ZK2-CROOT" + bytes(tree_com_hashes)).digest(32)

    # VOLE consistency corrections corr_i = u^(0) ^ u^(i) for i = 1..tau-1
    u0 = u_trees[0]
    corrs = bytearray()
    for i in range(1, prof.tau):
        corrs.extend((u0 ^ u_trees[i]).to_bytes(tape_bytes, "little"))

    # Witness mask d = W ^ u^(0)_{0:L}
    u0_nibbles = _unpack_nibbles(u0.to_bytes(tape_bytes, "little"), L_ext)
    d_nibbles = [w_flat[t] ^ u0_nibbles[t] for t in range(L)]
    d_bytes = _pack_nibbles(d_nibbles)

    # Fiat-Shamir H1 (not stored in proof — verifier recomputes h1 directly)
    h1 = hashlib.shake_256(
        b"TRSD-ZK2-H1" + inst_hash + message + salt_bytes + com_root + bytes(corrs) + d_bytes
    ).digest(32)
    gamma = _derive_gamma(h1, m)

    if accel is not None:
        C, _ = accel.fold_public_tensor(n, m, seed_a, y, gamma)
    else:
        C, _ = _fold_public_tensor(n, m, seed_a, y, gamma)

    V_ext = _assemble_ext_vector(v_planes, L_ext)
    V_wit = V_ext[:L]

    u_star0 = 0
    v_star0 = 0
    u_star1 = 0
    v_star1 = 0
    for s in range(32):
        u_star0 ^= SHIFT_EMB[s][u0_nibbles[L + s]]
        v_star0 ^= _gf2_128_mul_z_pow(V_ext[L + s], s)
        u_star1 ^= SHIFT_EMB[s][u0_nibbles[L + 32 + s]]
        v_star1 ^= _gf2_128_mul_z_pow(V_ext[L + 32 + s], s)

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

    # Fiat-Shamir H2 -> challenge Delta with w_grind + One-Tree T_open check
    h2 = hashlib.shake_256(b"TRSD-ZK2-H2" + h1 + A0_b + A1_b + A2_b).digest(32)
    ctr, _, delta_indices, revealed_nodes = _derive_delta_bavc_with_grind(h2, prof)

    # Fixed-length One-Tree opening: revealed seeds (padded with 0 to T_open) + tau hidden coms
    bavc_nodes_bytes = bytearray()
    for u in revealed_nodes:
        bavc_nodes_bytes.extend(tree_nodes[u])
    pad_nodes = prof.t_open - len(revealed_nodes)
    if pad_nodes > 0:
        bavc_nodes_bytes.extend(b"\x00" * (pad_nodes * SEED_LEN))

    hid_coms_bytes = bytearray()
    for i, hid_j in enumerate(delta_indices):
        hid_coms_bytes.extend(leaf_coms[i][hid_j])

    header = TZK2_HEADER_STRUCT.pack(TZK2_MAGIC, prof.profile_id, salt_bytes, ctr, A1_b, A2_b, h2)
    return header + d_bytes + bytes(corrs) + bytes(bavc_nodes_bytes) + bytes(hid_coms_bytes)


def parse_proof_v2(proof: bytes, n: int, R: int) -> Dict[str, object]:
    """Parse and validate structural lengths of a serialized TZK2 proof."""
    if len(proof) < TZK2_HEADER_STRUCT.size:
        raise ValueError("TZK2 proof truncated before header")
    magic, prof_id, salt_bytes, ctr, a1_b, a2_b, h2 = TZK2_HEADER_STRUCT.unpack_from(proof, 0)
    if magic != TZK2_MAGIC:
        raise ValueError("invalid TZK2 proof magic")
    if prof_id not in TZK2_PROFILES_BY_ID:
        raise ValueError(f"unknown TZK2 profile_id {prof_id}")
    prof = TZK2_PROFILES_BY_ID[prof_id]
    L = 3 * R * n
    L_ext = L + 64
    wit_bytes = (L + 1) // 2
    tape_bytes = (L_ext + 1) // 2
    corr_len = (prof.tau - 1) * tape_bytes
    bavc_nodes_len = prof.t_open * SEED_LEN
    hid_coms_len = prof.tau * COM_LEN
    expected_len = TZK2_HEADER_STRUCT.size + wit_bytes + corr_len + bavc_nodes_len + hid_coms_len
    if len(proof) != expected_len:
        raise ValueError(f"TZK2 proof length mismatch: got {len(proof)}, expected {expected_len}")

    pos = TZK2_HEADER_STRUCT.size
    d_bytes = proof[pos : pos + wit_bytes]
    pos += wit_bytes
    corrs_bytes = proof[pos : pos + corr_len]
    pos += corr_len
    bavc_nodes_bytes = proof[pos : pos + bavc_nodes_len]
    pos += bavc_nodes_len
    hid_coms_bytes = proof[pos:]
    return {
        "profile": prof,
        "salt": salt_bytes,
        "ctr": ctr,
        "A1_tilde": int.from_bytes(a1_b, "little"),
        "A2_tilde": int.from_bytes(a2_b, "little"),
        "A1_bytes": a1_b,
        "A2_bytes": a2_b,
        "h2": h2,
        "d_bytes": d_bytes,
        "corrs_bytes": corrs_bytes,
        "bavc_nodes_bytes": bavc_nodes_bytes,
        "hid_coms_bytes": hid_coms_bytes,
        "total_bytes": len(proof),
        "header_bytes": TZK2_HEADER_STRUCT.size,
        "wit_bytes": wit_bytes,
        "corr_bytes": corr_len,
        "bavc_nodes_len": bavc_nodes_len,
        "hid_coms_len": hid_coms_len,
    }


def verify_trsd_v02_gf16_v2(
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
    Verify a TZK2 (Interleaved One-Tree BAVC + Direct Degree-3 VOLEitH) NIZK proof
    for TRSD v0.2 over GF(16).
    """
    try:
        parsed = parse_proof_v2(proof, n, R)
    except ValueError:
        return False

    prof: TZK2Profile = parsed["profile"]  # type: ignore[assignment]
    salt_bytes: bytes = parsed["salt"]  # type: ignore[assignment]
    ctr: int = parsed["ctr"]  # type: ignore[assignment]
    a1_tilde: int = parsed["A1_tilde"]  # type: ignore[assignment]
    a2_tilde: int = parsed["A2_tilde"]  # type: ignore[assignment]
    a1_b: bytes = parsed["A1_bytes"]  # type: ignore[assignment]
    a2_b: bytes = parsed["A2_bytes"]  # type: ignore[assignment]
    h2: bytes = parsed["h2"]  # type: ignore[assignment]
    d_bytes: bytes = parsed["d_bytes"]  # type: ignore[assignment]
    corrs_bytes: bytes = parsed["corrs_bytes"]  # type: ignore[assignment]
    bavc_nodes_bytes: bytes = parsed["bavc_nodes_bytes"]  # type: ignore[assignment]
    hid_coms_bytes: bytes = parsed["hid_coms_bytes"]  # type: ignore[assignment]

    # 1. Verify grinding and One-Tree opening size <= T_open
    chal = _check_delta_bavc_from_ctr(h2, ctr, prof)
    if chal is None:
        return False
    delta_int, delta_indices, revealed_nodes = chal

    # Enforce canonical zero-padding on unused BAVC node slots (prevents malleability)
    used_bytes = len(revealed_nodes) * SEED_LEN
    if any(bavc_nodes_bytes[used_bytes:]):
        return False

    L = 3 * R * n
    L_ext = L + 64
    tape_bytes = (L_ext + 1) // 2
    L_tot = prof.total_leaves

    # 2. Reconstruct all-but-tau leaves from the single One-Tree opening
    leaves = _bavc_reconstruct_leaves(revealed_nodes, bavc_nodes_bytes, L_tot, salt_bytes)

    q_planes: List[int] = []
    tree_com_hashes = bytearray()
    for i, depth in enumerate(prof.depths):
        hid = delta_indices[i]
        hid_com = hid_coms_bytes[i * COM_LEN : (i + 1) * COM_LEN]
        corr_i = (
            0
            if i == 0
            else int.from_bytes(corrs_bytes[(i - 1) * tape_bytes : i * tape_bytes], "little")
        )
        q_i = [0] * depth
        tree_hasher = hashlib.shake_256(b"TRSD-ZK2-TCOM" + salt_bytes + bytes((i,)))
        num_leaves = 1 << depth
        for j in range(num_leaves):
            pos = bavc_leaf_pos(prof, i, j)
            leaf_sd = leaves[pos]
            if j == hid:
                if leaf_sd is not None:
                    return False
                tree_hasher.update(hid_com)
                continue
            if leaf_sd is None:
                return False
            com_ij, tape_int = _bavc_leaf_commit_and_tape(leaf_sd, salt_bytes, i, j, tape_bytes)
            tree_hasher.update(com_ij)
            diff = j ^ hid
            b = 0
            while diff:
                if diff & 1:
                    q_i[b] ^= tape_int
                diff >>= 1
                b += 1

        if i > 0:
            for b in range(depth):
                if (hid >> b) & 1:
                    q_i[b] ^= corr_i

        tree_com_hashes.extend(tree_hasher.digest(32))
        q_planes.extend(q_i)

    com_root = hashlib.shake_256(b"TRSD-ZK2-CROOT" + bytes(tree_com_hashes)).digest(32)
    inst_hash = _instance_digest(n, R, m, seed_a, y)

    # 3. Recompute Fiat-Shamir H1 and derive gamma
    h1 = hashlib.shake_256(
        b"TRSD-ZK2-H1" + inst_hash + message + salt_bytes + com_root + corrs_bytes + d_bytes
    ).digest(32)
    gamma = _derive_gamma(h1, m)

    if accel is not None:
        C, y_tilde = accel.fold_public_tensor(n, m, seed_a, y, gamma)
    else:
        C, y_tilde = _fold_public_tensor(n, m, seed_a, y, gamma)

    # 4. Assemble Q_wit, Q*_0, Q*_1 and recover A^_0
    Q_ext = _assemble_ext_vector(q_planes, L_ext)
    d_nibbles = _unpack_nibbles(d_bytes, L)
    delta_tbl = _gf16_mul_table_for(delta_int)
    Q_wit = [Q_ext[t] ^ delta_tbl[d_nibbles[t]] for t in range(L)]

    Q_star0 = 0
    Q_star1 = 0
    for s in range(32):
        Q_star0 ^= _gf2_128_mul_z_pow(Q_ext[L + s], s)
        Q_star1 ^= _gf2_128_mul_z_pow(Q_ext[L + 32 + s], s)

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

    # 5. Check Fiat-Shamir H2
    h2_check = hashlib.shake_256(b"TRSD-ZK2-H2" + h1 + a0_b + a1_b + a2_b).digest(32)
    return h2_check == h2


def verify_trsd_v02_gf16_any(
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
    Backward-compatible unified verifier dispatching on 4-byte magic:
      - b'TZK1' -> verify_trsd_v02_gf16 (all T25/T26/T27 proofs & blind challenges)
      - b'TZK2' -> verify_trsd_v02_gf16_v2 (One-Tree BAVC proofs)
    """
    if len(proof) < 4:
        return False
    magic = proof[:4]
    if magic == TZK1_MAGIC:
        return verify_tzk1(n, R, m, seed_a, y, message, proof, accel=accel)
    if magic == TZK2_MAGIC:
        return verify_trsd_v02_gf16_v2(n, R, m, seed_a, y, message, proof, accel=accel)
    return False
