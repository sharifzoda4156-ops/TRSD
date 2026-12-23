"""SAMODEL-128: a home-made toy block cipher (T53).

Russian name "Самодел" means "home-made". The cipher was designed from scratch
for fun and learning. It has had no external cryptanalysis and must not be
used to protect real data.

Parameters
    block  128 bits (four 32-bit little-endian words a, b, c, d)
    key    256 bits
    rounds 24

Round i (0 <= i < 24):
    state ^= round_key[i]
    state  = S(state)          # our 4-bit S-box, bitsliced over the 4 words
    state  = L(state)          # our rotate-xor mixing layer
Final whitening: state ^= round_key[24].

Bitsliced S-box: bit j of a, b, c, d forms the nibble
x = a_j | b_j << 1 | c_j << 2 | d_j << 3, which is replaced by SBOX[x].
The S-box and the rotation amounts were found by the search in
experiments/t53_samodel_design.py; see docs/T53.md for the criteria.

Key schedule: the key is split into two 128-bit halves (P, Q). For each
round, round_key[i] = P, then (P, Q) = (Q ^ G_i(P), P), where
G_i(x) = L(S(x ^ RC_i)) is one unkeyed cipher round with round constant RC_i.
The schedule is a Feistel network built from the cipher's own round.

Only the Python standard library is used.
"""

from __future__ import annotations

import os
from typing import Iterator, List, Sequence, Tuple

__all__ = [
    "SBOX",
    "SBOX_INV",
    "ROTATIONS",
    "ROUNDS",
    "Samodel",
    "ctr_crypt",
    "encrypt_message",
    "decrypt_message",
]

MASK32 = 0xFFFFFFFF
ROUNDS = 24
BLOCK_BYTES = 16
KEY_BYTES = 32

# Found by experiments/t53_samodel_design.py (home-made generator seeded with
# the UTF-8 bytes of "Самодел"). Differential uniformity 4, linearity 8,
# algebraic degree 3, no fixed points.
SBOX: Tuple[int, ...] = (7, 2, 14, 5, 8, 15, 11, 12, 13, 1, 0, 3, 10, 4, 6, 9)
SBOX_INV: Tuple[int, ...] = tuple(SBOX.index(y) for y in range(16))

# Rotation amounts of the mixing layer L, found by the same script:
#   a ^= rotl(d, r0); b ^= rotl(a, r1); c ^= rotl(b, r2); d ^= rotl(c, r3)
ROTATIONS: Tuple[int, int, int, int] = (3, 31, 25, 20)

State = List[int]


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & MASK32


def _anf(table: Sequence[int]) -> List[List[int]]:
    """Algebraic normal form of each output bit, as lists of monomial masks."""
    out = []
    for bit in range(4):
        f = [(table[x] >> bit) & 1 for x in range(16)]
        for i in range(4):
            for x in range(16):
                if (x >> i) & 1:
                    f[x] ^= f[x ^ (1 << i)]
        out.append([u for u in range(16) if f[u]])
    return out


def _bitsliced(table: Sequence[int]):
    """Compile a 4-bit S-box into a function on four 32-bit words."""
    anf = _anf(table)

    def apply(a: int, b: int, c: int, d: int) -> Tuple[int, int, int, int]:
        mono = [MASK32, a, b, a & b, c, a & c, b & c, 0, d, a & d, b & d, 0, c & d, 0, 0, 0]
        mono[7] = mono[3] & c
        mono[11] = mono[3] & d
        mono[13] = mono[5] & d
        mono[14] = mono[6] & d
        mono[15] = mono[7] & d
        res = []
        for terms in anf:
            v = 0
            for u in terms:
                v ^= mono[u]
            res.append(v)
        return res[0], res[1], res[2], res[3]

    return apply


_sub = _bitsliced(SBOX)
_sub_inv = _bitsliced(SBOX_INV)


def _mix(s: State) -> State:
    a, b, c, d = s
    r0, r1, r2, r3 = ROTATIONS
    a ^= _rotl(d, r0)
    b ^= _rotl(a, r1)
    c ^= _rotl(b, r2)
    d ^= _rotl(c, r3)
    return [a, b, c, d]


def _mix_inv(s: State) -> State:
    a, b, c, d = s
    r0, r1, r2, r3 = ROTATIONS
    d ^= _rotl(c, r3)
    c ^= _rotl(b, r2)
    b ^= _rotl(a, r1)
    a ^= _rotl(d, r0)
    return [a, b, c, d]


def _round_constants(n: int) -> List[State]:
    """Round constants from a tiny home-made generator seeded with the name."""
    s = int.from_bytes("Самодел".encode("utf-8"), "little") & ((1 << 64) - 1)
    out = []
    for _ in range(n):
        words = []
        for _ in range(4):
            s ^= (s << 13) & ((1 << 64) - 1)
            s ^= s >> 7
            s ^= (s << 17) & ((1 << 64) - 1)
            words.append(((s * 0x2545F4914F6CDD1D) >> 32) & MASK32)
        out.append(words)
    return out


_RC = _round_constants(ROUNDS + 1)


def _words(block: bytes) -> State:
    return [int.from_bytes(block[4 * i : 4 * i + 4], "little") for i in range(4)]


def _bytes(s: Sequence[int]) -> bytes:
    return b"".join(w.to_bytes(4, "little") for w in s)


class Samodel:
    """SAMODEL-128 with a 256-bit key. ``rounds`` < 24 is for cryptanalysis only."""

    def __init__(self, key: bytes, rounds: int = ROUNDS):
        if len(key) != KEY_BYTES:
            raise ValueError("SAMODEL key must be 32 bytes")
        if not 1 <= rounds <= ROUNDS:
            raise ValueError("rounds must be between 1 and %d" % ROUNDS)
        self.rounds = rounds
        p, q = _words(key[:16]), _words(key[16:])
        keys = []
        for i in range(rounds + 1):
            keys.append(list(p))
            g = [x ^ k for x, k in zip(p, _RC[i])]
            g = _mix(list(_sub(*g)))
            p, q = [x ^ y for x, y in zip(q, g)], p
        self.round_keys = keys

    def encrypt_block(self, block: bytes) -> bytes:
        if len(block) != BLOCK_BYTES:
            raise ValueError("block must be 16 bytes")
        s = _words(block)
        rk = self.round_keys
        for i in range(self.rounds):
            k = rk[i]
            s = _mix(list(_sub(s[0] ^ k[0], s[1] ^ k[1], s[2] ^ k[2], s[3] ^ k[3])))
        k = rk[self.rounds]
        return _bytes([s[j] ^ k[j] for j in range(4)])

    def decrypt_block(self, block: bytes) -> bytes:
        if len(block) != BLOCK_BYTES:
            raise ValueError("block must be 16 bytes")
        s = _words(block)
        rk = self.round_keys
        k = rk[self.rounds]
        s = [s[j] ^ k[j] for j in range(4)]
        for i in range(self.rounds - 1, -1, -1):
            k = rk[i]
            a, b, c, d = _sub_inv(*_mix_inv(s))
            s = [a ^ k[0], b ^ k[1], c ^ k[2], d ^ k[3]]
        return _bytes(s)


def _keystream(cipher: Samodel, nonce: bytes) -> Iterator[int]:
    if len(nonce) != 12:
        raise ValueError("nonce must be 12 bytes")
    counter = 0
    while True:
        if counter > MASK32:
            raise OverflowError("CTR counter exhausted")
        yield from cipher.encrypt_block(nonce + counter.to_bytes(4, "big"))
        counter += 1


def ctr_crypt(key: bytes, nonce: bytes, data: bytes) -> bytes:
    """Counter mode: the same call encrypts and decrypts. Never reuse a nonce."""
    ks = _keystream(Samodel(key), nonce)
    return bytes(x ^ y for x, y in zip(data, ks))


def encrypt_message(key: bytes, plaintext: bytes) -> bytes:
    """Random 12-byte nonce followed by the CTR ciphertext. No integrity check."""
    nonce = os.urandom(12)
    return nonce + ctr_crypt(key, nonce, plaintext)


def decrypt_message(key: bytes, message: bytes) -> bytes:
    if len(message) < 12:
        raise ValueError("message too short")
    return ctr_crypt(key, message[:12], message[12:])


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="python3 -m src.samodel",
        description="SAMODEL-128 toy cipher (CTR mode). Not for real secrets.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen", help="print a random 256-bit key in hex")
    for name in ("encrypt", "decrypt"):
        p = sub.add_parser(name, help="%s text with a hex key" % name)
        p.add_argument("key", help="64 hex characters")
        p.add_argument("text", help="plaintext (encrypt) or hex message (decrypt)")
    args = ap.parse_args(argv)
    if args.cmd == "keygen":
        print(os.urandom(KEY_BYTES).hex())
        return 0
    key = bytes.fromhex(args.key)
    if args.cmd == "encrypt":
        print(encrypt_message(key, args.text.encode("utf-8")).hex())
    else:
        sys.stdout.write(decrypt_message(key, bytes.fromhex(args.text)).decode("utf-8", "replace") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
