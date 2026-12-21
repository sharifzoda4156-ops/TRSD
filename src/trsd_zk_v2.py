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

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from struct import Struct
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
# 0. Pure-Python FIPS 197 AES-128 (reference fallback; C99 engine is CT/AES-NI)
# --------------------------------------------------------------------------- #

_AES_SBOX: Tuple[int, ...] = (
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
)

_AES_RCON: Tuple[int, ...] = (
    0x01000000, 0x02000000, 0x04000000, 0x08000000, 0x10000000,
    0x20000000, 0x40000000, 0x80000000, 0x1B000000, 0x36000000,
)


def _build_aes_ttables() -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    te0 = []
    te1 = []
    te2 = []
    te3 = []
    for s in _AES_SBOX:
        s2 = ((s << 1) ^ (0x1B if (s & 0x80) else 0)) & 0xFF
        s3 = s2 ^ s
        w0 = (s2 << 24) | (s << 16) | (s << 8) | s3
        te0.append(w0)
        te1.append(((w0 >> 8) | (w0 << 24)) & 0xFFFFFFFF)
        te2.append(((w0 >> 16) | (w0 << 16)) & 0xFFFFFFFF)
        te3.append(((w0 >> 24) | (w0 << 8)) & 0xFFFFFFFF)
    return tuple(te0), tuple(te1), tuple(te2), tuple(te3)


_TE0, _TE1, _TE2, _TE3 = _build_aes_ttables()
_U32_4_BE = Struct(">IIII")


def aes128_expand_key(key: bytes) -> Tuple[int, ...]:
    """Expand a 16-byte AES-128 key into 44 big-endian 32-bit round-key words (FIPS 197)."""
    if len(key) != 16:
        raise ValueError("AES-128 key must be 16 bytes")
    sbox = _AES_SBOX
    rcon = _AES_RCON
    w0, w1, w2, w3 = _U32_4_BE.unpack(key)
    rk = [w0, w1, w2, w3]
    for r in range(10):
        t = (
            (sbox[(w3 >> 16) & 0xFF] << 24)
            | (sbox[(w3 >> 8) & 0xFF] << 16)
            | (sbox[w3 & 0xFF] << 8)
            | sbox[(w3 >> 24) & 0xFF]
        ) ^ rcon[r]
        w0 ^= t
        w1 ^= w0
        w2 ^= w1
        w3 ^= w2
        rk.extend((w0, w1, w2, w3))
    return tuple(rk)


def _aes128_enc_words(
    rk: Sequence[int], s0: int, s1: int, s2: int, s3: int
) -> Tuple[int, int, int, int]:
    """Encrypt one 128-bit block given as four big-endian 32-bit words."""
    te0 = _TE0
    te1 = _TE1
    te2 = _TE2
    te3 = _TE3
    sbox = _AES_SBOX

    s0 ^= rk[0]
    s1 ^= rk[1]
    s2 ^= rk[2]
    s3 ^= rk[3]

    # Rounds 1..9 (unrolled by 2 for CPython throughput)
    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFF] ^ te2[(s2 >> 8) & 0xFF] ^ te3[s3 & 0xFF] ^ rk[4]
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFF] ^ te2[(s3 >> 8) & 0xFF] ^ te3[s0 & 0xFF] ^ rk[5]
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFF] ^ te2[(s0 >> 8) & 0xFF] ^ te3[s1 & 0xFF] ^ rk[6]
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFF] ^ te2[(s1 >> 8) & 0xFF] ^ te3[s2 & 0xFF] ^ rk[7]

    s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFF] ^ te2[(t2 >> 8) & 0xFF] ^ te3[t3 & 0xFF] ^ rk[8]
    s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFF] ^ te2[(t3 >> 8) & 0xFF] ^ te3[t0 & 0xFF] ^ rk[9]
    s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFF] ^ te2[(t0 >> 8) & 0xFF] ^ te3[t1 & 0xFF] ^ rk[10]
    s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFF] ^ te2[(t1 >> 8) & 0xFF] ^ te3[t2 & 0xFF] ^ rk[11]

    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFF] ^ te2[(s2 >> 8) & 0xFF] ^ te3[s3 & 0xFF] ^ rk[12]
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFF] ^ te2[(s3 >> 8) & 0xFF] ^ te3[s0 & 0xFF] ^ rk[13]
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFF] ^ te2[(s0 >> 8) & 0xFF] ^ te3[s1 & 0xFF] ^ rk[14]
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFF] ^ te2[(s1 >> 8) & 0xFF] ^ te3[s2 & 0xFF] ^ rk[15]

    s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFF] ^ te2[(t2 >> 8) & 0xFF] ^ te3[t3 & 0xFF] ^ rk[16]
    s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFF] ^ te2[(t3 >> 8) & 0xFF] ^ te3[t0 & 0xFF] ^ rk[17]
    s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFF] ^ te2[(t0 >> 8) & 0xFF] ^ te3[t1 & 0xFF] ^ rk[18]
    s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFF] ^ te2[(t1 >> 8) & 0xFF] ^ te3[t2 & 0xFF] ^ rk[19]

    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFF] ^ te2[(s2 >> 8) & 0xFF] ^ te3[s3 & 0xFF] ^ rk[20]
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFF] ^ te2[(s3 >> 8) & 0xFF] ^ te3[s0 & 0xFF] ^ rk[21]
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFF] ^ te2[(s0 >> 8) & 0xFF] ^ te3[s1 & 0xFF] ^ rk[22]
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFF] ^ te2[(s1 >> 8) & 0xFF] ^ te3[s2 & 0xFF] ^ rk[23]

    s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFF] ^ te2[(t2 >> 8) & 0xFF] ^ te3[t3 & 0xFF] ^ rk[24]
    s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFF] ^ te2[(t3 >> 8) & 0xFF] ^ te3[t0 & 0xFF] ^ rk[25]
    s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFF] ^ te2[(t0 >> 8) & 0xFF] ^ te3[t1 & 0xFF] ^ rk[26]
    s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFF] ^ te2[(t1 >> 8) & 0xFF] ^ te3[t2 & 0xFF] ^ rk[27]

    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFF] ^ te2[(s2 >> 8) & 0xFF] ^ te3[s3 & 0xFF] ^ rk[28]
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFF] ^ te2[(s3 >> 8) & 0xFF] ^ te3[s0 & 0xFF] ^ rk[29]
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFF] ^ te2[(s0 >> 8) & 0xFF] ^ te3[s1 & 0xFF] ^ rk[30]
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFF] ^ te2[(s1 >> 8) & 0xFF] ^ te3[s2 & 0xFF] ^ rk[31]

    s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFF] ^ te2[(t2 >> 8) & 0xFF] ^ te3[t3 & 0xFF] ^ rk[32]
    s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFF] ^ te2[(t3 >> 8) & 0xFF] ^ te3[t0 & 0xFF] ^ rk[33]
    s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFF] ^ te2[(t0 >> 8) & 0xFF] ^ te3[t1 & 0xFF] ^ rk[34]
    s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFF] ^ te2[(t1 >> 8) & 0xFF] ^ te3[t2 & 0xFF] ^ rk[35]

    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFF] ^ te2[(s2 >> 8) & 0xFF] ^ te3[s3 & 0xFF] ^ rk[36]
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFF] ^ te2[(s3 >> 8) & 0xFF] ^ te3[s0 & 0xFF] ^ rk[37]
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFF] ^ te2[(s0 >> 8) & 0xFF] ^ te3[s1 & 0xFF] ^ rk[38]
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFF] ^ te2[(s1 >> 8) & 0xFF] ^ te3[s2 & 0xFF] ^ rk[39]

    # Round 10 (no MixColumns)
    o0 = (
        (sbox[t0 >> 24] << 24)
        | (sbox[(t1 >> 16) & 0xFF] << 16)
        | (sbox[(t2 >> 8) & 0xFF] << 8)
        | sbox[t3 & 0xFF]
    ) ^ rk[40]
    o1 = (
        (sbox[t1 >> 24] << 24)
        | (sbox[(t2 >> 16) & 0xFF] << 16)
        | (sbox[(t3 >> 8) & 0xFF] << 8)
        | sbox[t0 & 0xFF]
    ) ^ rk[41]
    o2 = (
        (sbox[t2 >> 24] << 24)
        | (sbox[(t3 >> 16) & 0xFF] << 16)
        | (sbox[(t0 >> 8) & 0xFF] << 8)
        | sbox[t1 & 0xFF]
    ) ^ rk[42]
    o3 = (
        (sbox[t3 >> 24] << 24)
        | (sbox[(t0 >> 16) & 0xFF] << 16)
        | (sbox[(t1 >> 8) & 0xFF] << 8)
        | sbox[t2 & 0xFF]
    ) ^ rk[43]
    return o0, o1, o2, o3


def aes128_encrypt_block(key: bytes, block: bytes) -> bytes:
    """Encrypt a single 16-byte block with AES-128 (FIPS 197)."""
    if len(block) != 16:
        raise ValueError("AES-128 block must be 16 bytes")
    rk = aes128_expand_key(key)
    s0, s1, s2, s3 = _U32_4_BE.unpack(block)
    o0, o1, o2, o3 = _aes128_enc_words(rk, s0, s1, s2, s3)
    return _U32_4_BE.pack(o0, o1, o2, o3)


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
# 2. Interleaved One-Tree BAVC geometry & AES-128-CTR/MMO tree expansion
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


def _bavc_expand_node(node_seed: bytes, salt_w: Tuple[int, int, int, int], node_idx: int) -> Tuple[bytes, bytes]:
    """
    Expand 16-byte parent seed into two 16-byte child seeds using AES-128 in MMO mode
    with tweak `T(domain=0x01, rep_i=0, idx=node_idx, blk_ctr={0,1}) XOR salt`.
    """
    rk = aes128_expand_key(node_seed)
    sw0, sw1, sw2, sw3 = salt_w
    # bytes 0..3: domain=0x01, rep=0x00, idx[31..16]; bytes 4..7: idx[15..0], ctr[15..0]
    b0 = sw0 ^ (0x01000000 | (node_idx >> 16))
    b1_base = sw1 ^ ((node_idx & 0xFFFF) << 16)

    o0, o1, o2, o3 = _aes128_enc_words(rk, b0, b1_base, sw2, sw3)
    left = _U32_4_BE.pack(o0 ^ b0, o1 ^ b1_base, o2 ^ sw2, o3 ^ sw3)

    b1_1 = b1_base ^ 1
    o0, o1, o2, o3 = _aes128_enc_words(rk, b0, b1_1, sw2, sw3)
    right = _U32_4_BE.pack(o0 ^ b0, o1 ^ b1_1, o2 ^ sw2, o3 ^ sw3)
    return left, right


def _bavc_build_one_tree(root_seed: bytes, L_tot: int, salt: bytes) -> List[bytes]:
    """
    Build single complete binary GGM tree in 1-indexed heap array `nodes[1 .. 2*L_tot - 1]`.
    Internal nodes: `1 .. L_tot - 1`. Leaves: `L_tot .. 2*L_tot - 1`.
    """
    salt_w = _U32_4_BE.unpack(salt)
    nodes = [b""] * (2 * L_tot)
    nodes[1] = root_seed
    for u in range(1, L_tot):
        left, right = _bavc_expand_node(nodes[u], salt_w, u)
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
    salt_w = _U32_4_BE.unpack(salt)
    nodes: List[Optional[bytes]] = [None] * (2 * L_tot)
    for k, u in enumerate(revealed_nodes):
        nodes[u] = opening_bytes[k * SEED_LEN : (k + 1) * SEED_LEN]
    for u in range(1, L_tot):
        ns = nodes[u]
        if ns is not None:
            left, right = _bavc_expand_node(ns, salt_w, u)
            nodes[2 * u] = left
            nodes[2 * u + 1] = right
    return nodes[L_tot:]


def _bavc_leaf_commit_and_tape(
    leaf_seed: bytes, salt_w: Tuple[int, int, int, int], rep_i: int, leaf_j: int, tape_bytes: int
) -> Tuple[bytes, int]:
    """
    Derive 32-byte commitment (AES-128 MMO, domain=0x02) and packed tape integer
    (AES-128-CTR, domain=0x03) from a 16-byte leaf seed with a single key expansion.
    """
    rk = aes128_expand_key(leaf_seed)
    sw0, sw1, sw2, sw3 = salt_w
    rep_hi = (rep_i & 0xFF) << 16
    idx_hi = (leaf_j >> 16) & 0xFFFF
    b1_base = sw1 ^ ((leaf_j & 0xFFFF) << 16)

    # Leaf commitment: 2 MMO blocks (domain = 0x02, ctr = 0, 1)
    c_b0 = sw0 ^ (0x02000000 | rep_hi | idx_hi)
    o0, o1, o2, o3 = _aes128_enc_words(rk, c_b0, b1_base, sw2, sw3)
    com0 = _U32_4_BE.pack(o0 ^ c_b0, o1 ^ b1_base, o2 ^ sw2, o3 ^ sw3)
    b1_1 = b1_base ^ 1
    o0, o1, o2, o3 = _aes128_enc_words(rk, c_b0, b1_1, sw2, sw3)
    com1 = _U32_4_BE.pack(o0 ^ c_b0, o1 ^ b1_1, o2 ^ sw2, o3 ^ sw3)
    com = com0 + com1

    # Leaf tape: AES-128-CTR (domain = 0x03, ctr = 0 .. ceil(tape_bytes/16) - 1)
    t_b0 = sw0 ^ (0x03000000 | rep_hi | idx_hi)
    n_blocks = (tape_bytes + 15) // 16
    tape_buf = bytearray(n_blocks * 16)
    pack_into = _U32_4_BE.pack_into
    for c in range(n_blocks):
        o0, o1, o2, o3 = _aes128_enc_words(rk, t_b0, b1_base ^ c, sw2, sw3)
        pack_into(tape_buf, c * 16, o0, o1, o2, o3)
    return com, int.from_bytes(tape_buf[:tape_bytes], "little")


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
    h2: bytes, prof: TZK2Profile, max_ctr: int = 0xFFFFFFFF
) -> Tuple[int, int, Tuple[int, ...], List[int]]:
    """
    Grind 32-bit `ctr` (0 <= ctr <= max_ctr <= 0xFFFFFFFF) over ONLY the lightweight
    52-byte Fiat-Shamir hash `SHAKE256("TRSD-ZK2-CHAL" || h2 || ctr)` until:
      1. `w_grind` check bits are all zero, AND
      2. One-Tree BAVC opening node count `len(revealed) <= prof.t_open`.
    Raises RuntimeError if `max_ctr` is exhausted.
    """
    limit = min(int(max_ctr), 0xFFFFFFFF)
    if limit < 0:
        raise RuntimeError("TZK2 grinding counter exhausted (ctr > max_ctr)")
    w = prof.w_grind
    w_mask = ((1 << w) - 1) if w > 0 else 0
    delta_mask = (1 << prof.total_tree_bits) - 1
    ctr = 0
    while ctr <= limit:
        raw = hashlib.shake_256(b"TRSD-ZK2-CHAL" + h2 + ctr.to_bytes(4, "big")).digest(18)
        if w == 0 or (int.from_bytes(raw[16:18], "big") & w_mask) == 0:
            delta_int = int.from_bytes(raw[:16], "little") & delta_mask
            indices = _unpack_delta_indices(delta_int, prof)
            revealed = bavc_opening_indices(prof, indices)
            if len(revealed) <= prof.t_open:
                return ctr, delta_int, indices, revealed
        ctr += 1
    raise RuntimeError(f"TZK2 grinding counter exhausted (ctr > {limit:#x})")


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
# 4. Optional full C99 constant-time TZK2 engine (AES-NI/PCLMULQDQ or portable)
# --------------------------------------------------------------------------- #


class TZK2CEngine:
    """
    ctypes wrapper around the optional self-contained C99 constant-time TZK2 engine
    (`c_accel/trsd_tzk2.c`). Produces bit-for-bit identical proofs to pure-Python stdlib.
    """

    def __init__(self, lib_path: str) -> None:
        self.lib_path = str(lib_path)
        self._lib = ctypes.CDLL(self.lib_path)

        self._lib.trsd_tzk2_backend_info.argtypes = []
        self._lib.trsd_tzk2_backend_info.restype = ctypes.c_int

        self._lib.trsd_tzk2_aes128_block.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        self._lib.trsd_tzk2_aes128_block.restype = None

        self._lib.trsd_tzk2_prove.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.trsd_tzk2_prove.restype = ctypes.c_int

        self._lib.trsd_tzk2_verify.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.trsd_tzk2_verify.restype = ctypes.c_int

        # TZK3 entry points (T47); absent in libraries built before T47.
        self._has_tzk3 = hasattr(self._lib, "trsd_tzk3_prove")
        if self._has_tzk3:
            self._lib.trsd_tzk3_prove.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_char_p,
                ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.trsd_tzk3_prove.restype = ctypes.c_int
            self._lib.trsd_tzk3_verify.argtypes = list(self._lib.trsd_tzk2_verify.argtypes)
            self._lib.trsd_tzk3_verify.restype = ctypes.c_int

        flags = int(self._lib.trsd_tzk2_backend_info())
        self.has_aesni = bool(flags & 1)
        self.has_pclmul = bool(flags & 2)
        self.has_avx2 = bool(flags & 4)
        self.has_arm64_crypto = bool(flags & 8)
        if self.has_aesni and self.has_pclmul:
            self.backend_name = "c99-aesni-pclmul"
        elif self.has_arm64_crypto:
            self.backend_name = "c99-arm64-crypto"
        else:
            self.backend_name = "c99-portable"

        # Optional T40 CT TRSD-SIG-v1 and audit entry points
        self._has_sig_v1 = hasattr(self._lib, "trsd_sig_v1_sign")
        if self._has_sig_v1:
            self._lib.trsd_sig_v1_public_from_packed.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._lib.trsd_sig_v1_public_from_packed.restype = ctypes.c_int

            self._lib.trsd_sig_v1_keygen.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._lib.trsd_sig_v1_keygen.restype = ctypes.c_int

            self._lib.trsd_sig_v1_sign.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.trsd_sig_v1_sign.restype = ctypes.c_int

            self._lib.trsd_sig_v1_verify.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            self._lib.trsd_sig_v1_verify.restype = ctypes.c_int

            self._lib.trsd_tzk2_grind_limit_check.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._lib.trsd_tzk2_grind_limit_check.restype = ctypes.c_int

            self._lib.trsd_tzk2_dudect_measure.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_char_p,
            ]
            self._lib.trsd_tzk2_dudect_measure.restype = None

    def aes128_encrypt_block(self, key: bytes, block: bytes) -> bytes:
        if len(key) != 16 or len(block) != 16:
            raise ValueError("AES-128 key and block must be 16 bytes")
        out = ctypes.create_string_buffer(16)
        self._lib.trsd_tzk2_aes128_block(key, block, out)
        return out.raw

    def sig_v1_public_from_packed(self, seed_a: bytes, w_packed: bytes) -> Tuple[bool, bytes]:
        if not self._has_sig_v1:
            raise NotImplementedError("C99 library lacks trsd_sig_v1_public_from_packed")
        if len(seed_a) != 32 or len(w_packed) != 192:
            raise ValueError("seed_a must be 32 B and w_packed must be 192 B")
        y_out = ctypes.create_string_buffer(180)
        nz_ok = int(self._lib.trsd_sig_v1_public_from_packed(seed_a, w_packed, y_out))
        return (nz_ok == 1), y_out.raw

    def sig_v1_sign(
        self, profile: str, pk: bytes, w_packed: bytes, message: bytes, salt: bytes
    ) -> Optional[bytes]:
        if not self._has_sig_v1:
            raise NotImplementedError("C99 library lacks trsd_sig_v1_sign")
        if profile not in TZK2_PROFILES_BY_NAME:
            return None
        if len(pk) != 212 or len(w_packed) != 192 or len(salt) != 16:
            return None
        prof = TZK2_PROFILES_BY_NAME[profile]
        cap = prof.proof_size_bytes(8, 16)
        out_buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        rc = int(
            self._lib.trsd_sig_v1_sign(
                prof.profile_id,
                pk,
                w_packed,
                message,
                len(message),
                salt,
                out_buf,
                cap,
                ctypes.byref(out_len),
            )
        )
        if rc != 0:
            return None
        return out_buf.raw[: out_len.value]

    def sig_v1_verify(self, profile: str, pk: bytes, message: bytes, proof: bytes) -> bool:
        if not self._has_sig_v1:
            raise NotImplementedError("C99 library lacks trsd_sig_v1_verify")
        if profile not in TZK2_PROFILES_BY_NAME or len(pk) != 212:
            return False
        prof = TZK2_PROFILES_BY_NAME[profile]
        rc = int(
            self._lib.trsd_sig_v1_verify(
                prof.profile_id, pk, message, len(message), proof, len(proof)
            )
        )
        return rc == 1

    def grind_limit_check(self, h2: bytes, profile: str, max_ctr: int) -> Tuple[int, int]:
        if not self._has_sig_v1:
            raise NotImplementedError("C99 library lacks trsd_tzk2_grind_limit_check")
        prof = TZK2_PROFILES_BY_NAME[profile]
        ctr_out = ctypes.c_uint32(0)
        rc = int(
            self._lib.trsd_tzk2_grind_limit_check(
                h2, prof.profile_id, int(max_ctr) & 0xFFFFFFFF, ctypes.byref(ctr_out)
            )
        )
        return rc, int(ctr_out.value)

    def dudect_measure(
        self, mode: int, pub_in: bytes, sec_a: bytes, sec_b: bytes, pairs: int
    ) -> Tuple[List[int], List[int]]:
        if not self._has_sig_v1:
            raise NotImplementedError("C99 library lacks trsd_tzk2_dudect_measure")
        ta = (ctypes.c_uint64 * pairs)()
        tb = (ctypes.c_uint64 * pairs)()
        sink = ctypes.create_string_buffer(16)
        self._lib.trsd_tzk2_dudect_measure(
            int(mode), pub_in, sec_a, sec_b, int(pairs), ta, tb, sink
        )
        return list(ta), list(tb)

    def prove(
        self,
        n: int,
        R: int,
        m: int,
        seed_a: bytes,
        y: Sequence[int],
        terms: Sequence[Sequence[Sequence[int]]],
        message: bytes,
        profile: str = "tzk2-fast",
        salt: Optional[bytes] = None,
    ) -> bytes:
        if profile not in TZK2_PROFILES_BY_NAME:
            raise ValueError(
                f"unknown TZK2 profile {profile!r}; choose from {sorted(TZK2_PROFILES_BY_NAME)}"
            )
        if len(seed_a) != 32:
            raise ValueError("seed_a must be 32 bytes")
        if len(y) != m:
            raise ValueError("y length must equal m")
        prof = TZK2_PROFILES_BY_NAME[profile]
        w_flat = _flatten_witness(terms, n, R)
        if salt is None:
            salt_bytes = os.urandom(16)
        else:
            if len(salt) != 16:
                raise ValueError("salt must be 16 bytes")
            salt_bytes = salt

        y_buf = bytes(int(v) & 0xF for v in y)
        w_buf = bytes(w_flat)
        cap = prof.proof_size_bytes(n, R)
        out_buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.trsd_tzk2_prove(
            int(n),
            int(R),
            int(m),
            seed_a,
            y_buf,
            w_buf,
            message,
            len(message),
            prof.profile_id,
            salt_bytes,
            out_buf,
            cap,
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"trsd_tzk2_prove failed with error code {rc}")
        return out_buf.raw[: out_len.value]

    def verify(
        self,
        n: int,
        R: int,
        m: int,
        seed_a: bytes,
        y: Sequence[int],
        message: bytes,
        proof: bytes,
    ) -> bool:
        if len(seed_a) != 32 or len(y) != m:
            return False
        y_buf = bytes(int(v) & 0xF for v in y)
        rc = self._lib.trsd_tzk2_verify(
            int(n),
            int(R),
            int(m),
            seed_a,
            y_buf,
            message,
            len(message),
            proof,
            len(proof),
        )
        return rc == 1

    def prove3(
        self,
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
    ) -> bytes:
        """TZK3 prover (T47) through the C99 library."""
        from src.trsd_zk_v3 import TZK3_PROFILES_BY_NAME, tzk3_proof_size

        if not self._has_tzk3:
            raise NotImplementedError("C99 library lacks trsd_tzk3_prove")
        prof = TZK3_PROFILES_BY_NAME[profile]
        if len(seed_a) != 32 or len(y) != m or len(sk_prf) != 32:
            raise ValueError("bad seed_a, y or sk_prf length")
        salt_bytes = os.urandom(16) if salt is None else salt
        if len(salt_bytes) != 16:
            raise ValueError("salt must be 16 bytes")
        y_buf = bytes(int(v) & 0xF for v in y)
        w_buf = bytes(_flatten_witness(terms, n, R))
        cap = tzk3_proof_size(prof, n, R)
        out_buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.trsd_tzk3_prove(
            int(n), int(R), int(m), seed_a, y_buf, w_buf, sk_prf, message, len(message),
            prof.profile_id, salt_bytes, out_buf, cap, ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"trsd_tzk3_prove failed with error code {rc}")
        return out_buf.raw[: out_len.value]

    def verify3(
        self, n: int, R: int, m: int, seed_a: bytes, y: Sequence[int], message: bytes, proof: bytes
    ) -> bool:
        """TZK3 verifier (T47) through the C99 library."""
        if not self._has_tzk3:
            raise NotImplementedError("C99 library lacks trsd_tzk3_verify")
        if len(seed_a) != 32 or len(y) != m:
            return False
        y_buf = bytes(int(v) & 0xF for v in y)
        rc = self._lib.trsd_tzk3_verify(
            int(n), int(R), int(m), seed_a, y_buf, message, len(message), proof, len(proof)
        )
        return rc == 1



def load_tzk2_c_engine(lib_path: Optional[str] = None) -> Optional[TZK2CEngine]:
    """
    Attempt to load the optional C99 TZK2 engine shared library.
    Returns None cleanly if no binary is built, enabling transparent Python stdlib fallback.
    """
    if lib_path is not None:
        if not os.path.isfile(lib_path):
            return None
        try:
            return TZK2CEngine(lib_path)
        except OSError:
            return None

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "c_accel" / "libtrsd_tzk2_aesni.so",
        repo_root / "c_accel" / "libtrsd_tzk2_arm64.so",
        repo_root / "c_accel" / "libtrsd_tzk2.so",
        repo_root / "c_accel" / "libtrsd_tzk2_portable.so",
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                return TZK2CEngine(str(cand))
            except OSError:
                continue
    return None


def _resolve_c_engine(c_engine: Union[None, str, TZK2CEngine]) -> Optional[TZK2CEngine]:
    if c_engine is None:
        return None
    if isinstance(c_engine, TZK2CEngine):
        return c_engine
    if c_engine == "auto":
        return load_tzk2_c_engine()
    raise ValueError(f"invalid c_engine argument: {c_engine!r}")


# --------------------------------------------------------------------------- #
# 5. Public API: prove_v2, parse_proof_v2, verify_v2, verify_any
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
    c_engine: Union[None, str, TZK2CEngine] = None,
) -> bytes:
    """
    Generate a TZK2 (Interleaved One-Tree BAVC + AES-128-CTR + Direct Degree-3 VOLEitH)
    NIZK proof for TRSD v0.2 over GF(16) bound to `message`.
    """
    eng = _resolve_c_engine(c_engine)
    if eng is not None:
        return eng.prove(n, R, m, seed_a, y, terms, message, profile=profile, salt=salt)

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

    salt_w = _U32_4_BE.unpack(salt_bytes)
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
                tree_nodes[L_tot + pos], salt_w, i, j, tape_bytes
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
    c_engine: Union[None, str, TZK2CEngine] = None,
) -> bool:
    """
    Verify a TZK2 (Interleaved One-Tree BAVC + AES-128-CTR + Direct Degree-3 VOLEitH)
    NIZK proof for TRSD v0.2 over GF(16).
    """
    eng = _resolve_c_engine(c_engine)
    if eng is not None:
        return eng.verify(n, R, m, seed_a, y, message, proof)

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
    salt_w = _U32_4_BE.unpack(salt_bytes)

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
            com_ij, tape_int = _bavc_leaf_commit_and_tape(leaf_sd, salt_w, i, j, tape_bytes)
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
    c_engine: Union[None, str, TZK2CEngine] = None,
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
        return verify_trsd_v02_gf16_v2(
            n, R, m, seed_a, y, message, proof, accel=accel, c_engine=c_engine
        )
    return False
