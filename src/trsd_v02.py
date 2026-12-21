"""TRSD v0.2 reference model: GF(p) and GF(16), SHAKE-256 XOF matrix A,
pure-cubic corridor validator, and compact TRS2 public test fixtures.

No signing protocol or cryptographic parameter selection is implemented here.
Standard library only. Preserves TRSD v0.1 (src/trsd.py) untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from math import isqrt
from random import Random
from struct import Struct
from typing import Iterable, List, Sequence, Tuple


# --------------------------------------------------------------------------- #
# Field arithmetic: prime GF(p) and extension GF(16) = F_2[x] / (x^4 + x + 1)
# --------------------------------------------------------------------------- #

GF16_MODULUS = 0x13  # x^4 + x + 1


def _build_gf16_tables() -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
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
                    aa ^= GF16_MODULUS
                bb >>= 1
            mul[a][b] = res
    inv = [0] * 16
    for a in range(1, 16):
        for b in range(1, 16):
            if mul[a][b] == 1:
                inv[a] = b
                break
    return tuple(tuple(row) for row in mul), tuple(inv)


GF16_MUL, GF16_INV = _build_gf16_tables()


def is_prime(q: int) -> bool:
    if type(q) is not int or q < 2:
        return False
    return not any(q % d == 0 for d in range(2, isqrt(q) + 1))


def check_field_v02(q: int) -> None:
    """Validate q: either prime >= 2 or q == 16 (GF(16) extension field)."""
    if type(q) is not int or (q != 16 and not is_prime(q)):
        raise ValueError("v0.2 supports prime q >= 2 or q == 16 (GF(2)[x]/(x^4+x+1))")


def check_params_v02(n: int, q: int) -> None:
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    check_field_v02(q)


def field_add(a: int, b: int, q: int) -> int:
    return (a ^ b) if q == 16 else ((a + b) % q)


def field_sub(a: int, b: int, q: int) -> int:
    return (a ^ b) if q == 16 else ((a - b) % q)


def field_mul(a: int, b: int, q: int) -> int:
    return GF16_MUL[a][b] if q == 16 else ((a * b) % q)


def field_inv(a: int, q: int) -> int:
    if type(a) is not int or not 1 <= a < q:
        raise ValueError("nonzero canonical field element required")
    return GF16_INV[a] if q == 16 else pow(a, -1, q)


def _check_vector(vec: Sequence[int], size: int, q: int) -> None:
    if len(vec) != size or any(type(x) is not int or not 0 <= x < q for x in vec):
        raise ValueError("invalid length or noncanonical field element")


# --------------------------------------------------------------------------- #
# Forward tensor expansion and measurements
# --------------------------------------------------------------------------- #


def expand_v02(n: int, q: int, terms: Sequence[Sequence[Sequence[int]]]) -> List[int]:
    """Expand a list of (u, v, w) triples in (i, j, k) order, k fastest."""
    check_params_v02(n, q)
    out = [0] * (n**3)
    if q == 16:
        mul = GF16_MUL
        for triple in terms:
            if len(triple) != 3:
                raise ValueError("each term must be a triple (u, v, w)")
            u, v, w = triple
            _check_vector(u, n, 16)
            _check_vector(v, n, 16)
            _check_vector(w, n, 16)
            for i in range(n):
                ui = u[i]
                if not ui:
                    continue
                row_ui = mul[ui]
                i_off = i * n * n
                for j in range(n):
                    uivj = row_ui[v[j]]
                    if not uivj:
                        continue
                    row_uv = mul[uivj]
                    base = i_off + j * n
                    for k in range(n):
                        wk = w[k]
                        if wk:
                            out[base + k] ^= row_uv[wk]
    else:
        for triple in terms:
            if len(triple) != 3:
                raise ValueError("each term must be a triple (u, v, w)")
            u, v, w = triple
            _check_vector(u, n, q)
            _check_vector(v, n, q)
            _check_vector(w, n, q)
            for i in range(n):
                ui = u[i]
                if not ui:
                    continue
                i_off = i * n * n
                for j in range(n):
                    uivj = (ui * v[j]) % q
                    if not uivj:
                        continue
                    base = i_off + j * n
                    for k in range(n):
                        wk = w[k]
                        if wk:
                            out[base + k] = (out[base + k] + uivj * wk) % q
    return out


def _dot_v02(row: Sequence[int], tensor: Sequence[int], q: int) -> int:
    if q == 16:
        mul = GF16_MUL
        acc = 0
        for a, b in zip(row, tensor):
            if a and b:
                acc ^= mul[a][b]
        return acc
    return sum(a * b for a, b in zip(row, tensor)) % q


def measure_v02(
    n: int, q: int, rows: Sequence[Sequence[int]], tensor: Sequence[int]
) -> List[int]:
    """Apply an explicit measurement matrix A (m x n^3) to a flattened tensor."""
    check_params_v02(n, q)
    n3 = n**3
    _check_vector(tensor, n3, q)
    if not rows:
        raise ValueError("at least one measurement required")
    result: List[int] = []
    for row in rows:
        _check_vector(row, n3, q)
        result.append(_dot_v02(row, tensor, q))
    return result


# --------------------------------------------------------------------------- #
# Deterministic XOF expansion of A from a 32-byte seed (SHAKE-256)
# --------------------------------------------------------------------------- #

XOF_DOMAIN_A = b"TRSD-v0.2-A"
XOF_PREFIX_STRUCT = Struct(">BHHH")  # version=0, q, n, m
XOF_ROW_STRUCT = Struct(">H")
SEED_BYTES = 32


def _check_seed(seed_a: bytes) -> None:
    if type(seed_a) is not bytes or len(seed_a) != SEED_BYTES:
        raise ValueError(f"seed_a must be {SEED_BYTES} bytes")


def _xof_prefix(n: int, q: int, m: int, seed_a: bytes) -> bytes:
    check_params_v02(n, q)
    if type(m) is not int or not 1 <= m <= 65535:
        raise ValueError("m must be an integer in [1, 65535]")
    if q > 65535 or n > 65535:
        raise ValueError("q and n must be <= 65535 for XOF encoding")
    _check_seed(seed_a)
    return XOF_DOMAIN_A + XOF_PREFIX_STRUCT.pack(0, q, n, m) + seed_a


def expand_matrix_row_v02(n: int, q: int, m: int, seed_a: bytes, row_index: int) -> List[int]:
    """
    Deterministically expand row `row_index` (0 <= row_index < m) of A from seed_a
    using SHAKE-256:
      - q == 16: two 4-bit elements per byte (low nibble first, then high nibble).
      - prime q <= 255: rejection sampling on masked bytes (width = (q-1).bit_length()).
      - prime 256 < q <= 65535: rejection sampling on big-endian 16-bit masked words.
    """
    prefix = _xof_prefix(n, q, m, seed_a)
    if type(row_index) is not int or not 0 <= row_index < m:
        raise ValueError("row_index out of range")
    n3 = n**3
    hasher = hashlib.shake_256(prefix + XOF_ROW_STRUCT.pack(row_index))

    if q == 16:
        raw = hasher.digest((n3 + 1) // 2)
        out = [0] * n3
        pos = 0
        for b in raw:
            out[pos] = b & 0x0F
            pos += 1
            if pos < n3:
                out[pos] = b >> 4
                pos += 1
        return out

    width = (q - 1).bit_length()
    mask = (1 << width) - 1
    out_p: List[int] = []

    if q <= 255:
        # Expected acceptance ratio q / 2^width >= 0.5; pull generous initial buffer
        need = max(64, int(n3 * (1 << width) / q) + 64)
        while len(out_p) < n3:
            buf = hasher.digest(need)
            out_p = []
            for b in buf:
                val = b & mask
                if val < q:
                    out_p.append(val)
                    if len(out_p) == n3:
                        break
            if len(out_p) < n3:
                need *= 2
        return out_p

    # 256 < q <= 65535: 2-byte big-endian words
    need_words = max(64, int(n3 * (1 << width) / q) + 64)
    while len(out_p) < n3:
        buf = hasher.digest(2 * need_words)
        out_p = []
        for idx in range(0, len(buf), 2):
            val = ((buf[idx] << 8) | buf[idx + 1]) & mask
            if val < q:
                out_p.append(val)
                if len(out_p) == n3:
                    break
        if len(out_p) < n3:
            need_words *= 2
    return out_p


def iter_matrix_rows_v02(n: int, q: int, m: int, seed_a: bytes) -> Iterable[List[int]]:
    """Yield rows 0..m-1 of A deterministically without holding A in memory."""
    _xof_prefix(n, q, m, seed_a)
    for r in range(m):
        yield expand_matrix_row_v02(n, q, m, seed_a, r)


def expand_matrix_a_v02(n: int, q: int, m: int, seed_a: bytes) -> List[List[int]]:
    """Materialize the full m x n^3 measurement matrix A from seed_a."""
    return list(iter_matrix_rows_v02(n, q, m, seed_a))


def measure_from_seed_v02(
    n: int, q: int, m: int, seed_a: bytes, tensor: Sequence[int]
) -> List[int]:
    """Compute y = A * vec(T) streaming row-by-row from seed_a (O(n^3) memory)."""
    check_params_v02(n, q)
    _check_vector(tensor, n**3, q)
    return [_dot_v02(row, tensor, q) for row in iter_matrix_rows_v02(n, q, m, seed_a)]


def matches_v02(
    n: int,
    q: int,
    bound: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
) -> bool:
    """Verify a CP witness against a seeded TRSD v0.2 instance."""
    if type(bound) is not int or bound < 0:
        raise ValueError("invalid bound")
    check_params_v02(n, q)
    _check_vector(y, m, q)
    if len(terms) > bound:
        # Still validate witness syntax so malformed inputs raise ValueError
        expand_v02(n, q, terms)
        return False
    tensor = expand_v02(n, q, terms)
    actual = measure_from_seed_v02(n, q, m, seed_a, tensor)
    return actual == list(y)


# --------------------------------------------------------------------------- #
# Pure-cubic corridor validator (T13 / T15 / T17 / T18 / T19 criteria)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CorridorCheckV02:
    valid: bool
    n: int
    q: int
    R: int
    m: int
    n3: int
    dof: int
    d3_cap: int
    r_kosz_max: int
    k_dim: int
    k_min_required: int
    mitm_half_bits: float
    violations: Tuple[str, ...]


def koszul_rank_threshold(n: int) -> int:
    """Maximum rank below the Koszul flattening K_p(T) threshold at p = floor((n-1)/2)."""
    if n < 3:
        return 0
    p = (n - 1) // 2
    nrows = math.comb(n, p) * n
    ncols = math.comb(n, p + 1) * n
    step = math.comb(n - 1, p)
    return (min(nrows, ncols) - 1) // step


def check_corridor_v02(
    n: int,
    q: int,
    R: int,
    m: int,
    sec_bits: int = 128,
    quantum_kernel: bool = True,
    strict_d3: bool = False,
) -> CorridorCheckV02:
    """
    Validate all four TRSD v0.2 pure-cubic corridor requirements:
      1. Overcomplete and above Koszul threshold: n >= 8, 2n <= R < n^2 / 3, R > r_kosz_max(n).
      2. Non-underdetermined witness: m >= dof = R * (3n - 2).
      3. Pure-cubic (zero gauge-induced quadrics, T17): m <= D_3 = (n - 1)^2 * n
         (or strictly m < D_3 when strict_d3=True to exclude degree-(R+3) boundary syzygies).
      4. Kernel enumeration & MITM floor (T13/T15/T18):
           K = n^3 - m >= ceil(c * sec_bits / log2(q))  (c=2 if quantum_kernel else 1),
           ceil(R / 2) * (3n - 2) * log2(q) >= sec_bits.
    """
    check_params_v02(n, q)
    n3 = n**3
    dof = R * (3 * n - 2)
    d3 = (n - 1) ** 2 * n
    r_kosz = koszul_rank_threshold(n)
    k_dim = n3 - m
    mult = 2 if quantum_kernel else 1
    k_min = math.ceil(mult * sec_bits / math.log2(q))
    mitm_bits = ((R + 1) // 2) * (3 * n - 2) * math.log2(q)

    violations: List[str] = []
    if n < 8:
        violations.append(f"n={n} < 8 (pure-cubic window requires n >= 8)")
    if R < 2 * n:
        violations.append(f"R={R} < 2n={2 * n}")
    if 3 * R >= n * n:
        violations.append(f"R={R} >= n^2/3={n * n / 3:.2f}")
    if R <= r_kosz:
        violations.append(f"R={R} <= r_kosz_max={r_kosz}")
    if m < dof:
        violations.append(f"m={m} < dof={dof}")
    if strict_d3:
        if m >= d3:
            violations.append(
                f"m={m} >= D_3={d3} (strict_d3=True excludes boundary syzygies at m == D_3)"
            )
    elif m > d3:
        violations.append(f"m={m} > D_3={d3} (produces {m - d3} gauge-induced quadrics)")
    if k_dim < k_min:
        violations.append(f"K={k_dim} < K_min={k_min}")
    if mitm_bits < sec_bits:
        violations.append(f"mitm_half_bits={mitm_bits:.1f} < {sec_bits}")

    return CorridorCheckV02(
        valid=(len(violations) == 0),
        n=n,
        q=q,
        R=R,
        m=m,
        n3=n3,
        dof=dof,
        d3_cap=d3,
        r_kosz_max=r_kosz,
        k_dim=k_dim,
        k_min_required=k_min,
        mitm_half_bits=round(mitm_bits, 2),
        violations=tuple(violations),
    )


# --------------------------------------------------------------------------- #
# Synthetic public instance generator (for open reproducible tests only)
# --------------------------------------------------------------------------- #


def sample_instance_v02(
    n: int, q: int, R: int, m: int, seed_a: bytes, witness_seed: int
) -> Tuple[List[List[List[int]]], List[int], List[int]]:
    """
    Sample a public synthetic witness (R triples of uniform nonzero vectors in F_q^n),
    compute tensor T and measurements y = A(seed_a) * vec(T).
    Returns (terms, tensor, y).
    """
    check_params_v02(n, q)
    _xof_prefix(n, q, m, seed_a)
    rng = Random(witness_seed)

    def sample_nz() -> List[int]:
        while True:
            vec = [rng.randrange(q) for _ in range(n)]
            if any(vec):
                return vec

    terms = [[sample_nz(), sample_nz(), sample_nz()] for _ in range(R)]
    tensor = expand_v02(n, q, terms)
    y = measure_from_seed_v02(n, q, m, seed_a, tensor)
    return terms, tensor, y


# --------------------------------------------------------------------------- #
# Compact portable public test fixture format: TRS2 (stores seed_A, not full A)
# --------------------------------------------------------------------------- #

MAGIC_TRS2 = b"TRS2"
HEADER_TRS2 = Struct(">4sHHHHH32s")  # magic, q, n, m, bound, count, seed_a (46 bytes)
MAX_TRS2_ELEMENTS = 1_000_000


def _trs2_layout(n: int, q: int, m: int, bound: int, count: int) -> Tuple[int, int]:
    for val, lo, hi in (
        (q, 2, 65535),
        (n, 1, 65535),
        (m, 1, 65535),
        (bound, 0, 65535),
        (count, 0, 65535),
    ):
        if type(val) is not int or not lo <= val <= hi:
            raise ValueError("TRS2 header parameter out of range")
    check_params_v02(n, q)
    if count > bound:
        raise ValueError("too many terms in TRS2 fixture")
    total_elems = m + 3 * n * count
    if total_elems > MAX_TRS2_ELEMENTS:
        raise ValueError("TRS2 fixture exceeds element limit")
    width = (q - 1).bit_length()
    return width, total_elems


def _pack_elements(values: Iterable[int], width: int, q: int) -> bytes:
    out = bytearray()
    acc = 0
    used = 0
    for v in values:
        if type(v) is not int or not 0 <= v < q:
            raise ValueError("invalid field element")
        acc = (acc << width) | v
        used += width
        while used >= 8:
            used -= 8
            out.append((acc >> used) & 0xFF)
            acc &= (1 << used) - 1
    if used:
        out.append((acc << (8 - used)) & 0xFF)
    return bytes(out)


def encode_trs2(
    n: int,
    q: int,
    bound: int,
    m: int,
    seed_a: bytes,
    y: Sequence[int],
    terms: Sequence[Sequence[Sequence[int]]],
) -> bytes:
    """Encode a public synthetic TRSD v0.2 instance + witness in compact TRS2 bytes."""
    _check_seed(seed_a)
    if len(y) != m:
        raise ValueError("y length does not match m")
    count = len(terms)
    width, _ = _trs2_layout(n, q, m, bound, count)

    def values() -> Iterable[int]:
        yield from y
        for triple in terms:
            if len(triple) != 3:
                raise ValueError("each term must be a triple")
            for vec in triple:
                if len(vec) != n:
                    raise ValueError("invalid factor vector length")
                yield from vec

    return HEADER_TRS2.pack(MAGIC_TRS2, q, n, m, bound, count, seed_a) + _pack_elements(
        values(), width, q
    )


def decode_trs2(blob: bytes) -> dict:
    """Decode canonical TRS2 bytes. Arithmetic verification is separate."""
    if type(blob) is not bytes or len(blob) < HEADER_TRS2.size:
        raise ValueError("incomplete TRS2 header or invalid type")
    magic, q, n, m, bound, count, seed_a = HEADER_TRS2.unpack_from(blob)
    if magic != MAGIC_TRS2:
        raise ValueError("unknown TRS2 fixture magic")
    width, total_elems = _trs2_layout(n, q, m, bound, count)
    total_bits = width * total_elems
    expected_len = HEADER_TRS2.size + (total_bits + 7) // 8
    if len(blob) != expected_len:
        raise ValueError("incorrect TRS2 payload length")
    pad_bits = (-total_bits) % 8
    if pad_bits and (blob[-1] & ((1 << pad_bits) - 1)):
        raise ValueError("nonzero padding bits in TRS2 payload")

    def stream() -> Iterable[int]:
        acc = 0
        used = 0
        emitted = 0
        for b in memoryview(blob)[HEADER_TRS2.size :]:
            acc = (acc << 8) | b
            used += 8
            while used >= width and emitted < total_elems:
                used -= width
                x = acc >> used
                acc &= (1 << used) - 1
                if x >= q:
                    raise ValueError("noncanonical field element in TRS2")
                emitted += 1
                yield x

    it = iter(stream())
    y = [next(it) for _ in range(m)]
    terms = [[[next(it) for _ in range(n)] for _ in range(3)] for _ in range(count)]
    return {
        "n": n,
        "q": q,
        "bound": bound,
        "m": m,
        "seed_a": seed_a,
        "y": y,
        "terms": terms,
    }


def verify_trs2(blob: bytes) -> bool:
    """Decode a TRS2 fixture and verify its witness against seed_A and y."""
    return matches_v02(**decode_trs2(blob))
