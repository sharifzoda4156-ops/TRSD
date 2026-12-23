"""T53: trying to break SAMODEL-128 (our own cipher) on reduced rounds.

    python3 -m experiments.t53_samodel_attacks          # about 1-2 minutes

Generator: random.Random(2026) for keys, plaintexts and cube positions.

Sections
    1. avalanche by number of rounds;
    2. integral (zero-sum) distinguishers on 3 and 4 rounds;
    3. full 256-bit key recovery on 4 rounds from chosen plaintexts.
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Sequence

from src import samodel
from src.samodel import Samodel, _bytes, _mix, _mix_inv, _sub, _sub_inv, _words

MASK128 = (1 << 128) - 1


def _int(b: bytes) -> int:
    return int.from_bytes(b, "little")


def _blk(x: int) -> bytes:
    return x.to_bytes(16, "little")


def nibble_bits(j: int) -> List[int]:
    """The 4 plaintext bits that enter S-box j in the first round (bit j of a, b, c, d)."""
    return [j, 32 + j, 64 + j, 96 + j]


def cube_values(base: int, bits: Sequence[int]) -> List[int]:
    for b in bits:
        base &= ~(1 << b)
    vals = [base]
    for b in bits:
        vals += [v | (1 << b) for v in vals]
    return vals


# 1. Avalanche ---------------------------------------------------------------

def avalanche(rounds: int, samples: int, rng: random.Random) -> float:
    total = 0
    for _ in range(samples):
        c = Samodel(rng.randbytes(32), rounds)
        p = rng.randbytes(16)
        q = _blk(_int(p) ^ (1 << rng.randrange(128)))
        total += bin(_int(c.encrypt_block(p)) ^ _int(c.encrypt_block(q))).count("1")
    return total / samples


# 2. Integral distinguishers -------------------------------------------------

def zero_sum_mask(cipher: Samodel, plaintexts: Sequence[int]) -> int:
    acc = 0
    for v in plaintexts:
        acc ^= _int(cipher.encrypt_block(_blk(v)))
    return acc


def always_zero_bits(rounds: int, bits: Sequence[int], keys: int, rng: random.Random) -> int:
    """Number of output bits whose XOR over the cube was 0 for every key tried."""
    seen = 0
    for _ in range(keys):
        c = Samodel(rng.randbytes(32), rounds)
        seen |= zero_sum_mask(c, cube_values(_int(rng.randbytes(16)), bits))
    return 128 - bin(seen).count("1")


# 3. Key recovery on 4 rounds ------------------------------------------------

def _nibble(state: Sequence[int], j: int) -> int:
    return sum(((state[w] >> j) & 1) << w for w in range(4))


def recover_last_key(data: List[List[List[int]]]) -> List[int]:
    """Recover K = round key that is XORed after the last S, L layer.

    Each element of ``data`` is one cube: a list of states X = L(S(Z)) ^ K,
    where the XOR of Z over the cube is zero. Writing X' = L^-1(X) and
    K' = L^-1(K), nibble j of Z is SBOX_INV[x'_j ^ k'_j], so each nibble of
    K' can be guessed separately (16 guesses) and checked against the
    zero-sum. Returns K, or raises if some nibble stays ambiguous.
    """
    inv = samodel.SBOX_INV
    pre = [[_mix_inv(list(x)) for x in cube] for cube in data]
    kp = [0, 0, 0, 0]
    for j in range(32):
        good = []
        for g in range(16):
            ok = True
            for cube in pre:
                acc = 0
                for x in cube:
                    acc ^= inv[_nibble(x, j) ^ g]
                if acc:
                    ok = False
                    break
            if ok:
                good.append(g)
        if len(good) != 1:
            raise RuntimeError("nibble %d: %d candidates" % (j, len(good)))
        for w in range(4):
            kp[w] |= ((good[0] >> w) & 1) << j
    return _mix(kp)


def invert_schedule(rk_prev: Sequence[int], rk_last: Sequence[int], last: int) -> bytes:
    """Master key from two consecutive round keys rk[last-1], rk[last]."""
    p, q = list(rk_last), list(rk_prev)
    for i in range(last - 1, -1, -1):
        p_i = q
        g = [x ^ k for x, k in zip(p_i, samodel._RC[i])]
        g = _mix(list(_sub(*g)))
        q = [x ^ y for x, y in zip(p, g)]
        p = p_i
    return _bytes(p) + _bytes(q)


def attack_4_rounds(cipher: Samodel, rng: random.Random, cubes: int = 6) -> Dict[str, object]:
    """Chosen-plaintext key recovery. ``cipher`` is used only as an encryption oracle."""
    queries = 0

    def oracle(v: int) -> List[int]:
        nonlocal queries
        queries += 1
        return _words(cipher.encrypt_block(_blk(v)))

    # A wrong nibble guess can pass a few cubes, so cubes are added until
    # every nibble has exactly one candidate.
    # Stage 1: 3-round zero-sum with 3 full nibbles (12 bits) -> rk[4].
    # (Up to 20 cubes; if still ambiguous, recover_last_key raises.)
    cts: List[List[List[int]]] = []
    while True:
        while len(cts) < cubes:
            t = len(cts)
            bits = sum((nibble_bits((5 * t + k) % 32) for k in range(3)), [])
            cts.append([oracle(v) for v in cube_values(_int(rng.randbytes(16)), bits)])
        try:
            rk4 = recover_last_key(cts)
            break
        except RuntimeError:
            if cubes >= 20:
                raise
            cubes += 2
    # Stage 2: peel round 3. A cube of one full nibble (4 bits) sums to zero
    # after 2 rounds but not after 3, so wrong guesses are filtered -> rk[3].
    peeled: List[List[List[int]]] = []
    cubes2 = 8
    while True:
        while len(peeled) < cubes2:
            bits = nibble_bits(len(peeled) % 32)
            cube = []
            for v in cube_values(_int(rng.randbytes(16)), bits):
                x = [a ^ b for a, b in zip(oracle(v), rk4)]
                cube.append(list(_sub_inv(*_mix_inv(x))))
            peeled.append(cube)
        try:
            rk3 = recover_last_key(peeled)
            break
        except RuntimeError:
            if cubes2 >= 64:
                raise
            cubes2 += 8
    return {"key": invert_schedule(rk3, rk4, 4), "queries": queries}


def main() -> None:
    rng = random.Random(2026)
    print("SAMODEL-128 reduced-round analysis, random.Random(2026)")
    print("\n1. Avalanche: mean output bits flipped by one input bit (ideal 64)")
    for r in (1, 2, 3, 4, 6, 24):
        print("   rounds=%2d  %.1f" % (r, avalanche(r, 200, rng)))

    print("\n2. Integral distinguishers (count of always-zero output bits; random ~ 128/2^keys)")
    for r, bits, label, keys in (
        (3, rng.sample(range(128), 10), "10 random bits", 8),
        (3, sum((nibble_bits(j) for j in (0, 1, 2)), []), "nibbles 0-2 (12 bits)", 8),
        (4, sum((nibble_bits(j) for j in (0, 1, 2, 3)), []), "nibbles 0-3 (16 bits)", 8),
    ):
        t0 = time.time()
        z = always_zero_bits(r, bits, keys, rng)
        print("   rounds=%d cube=%s keys=%d: %d/128 bits always zero (%.0f s)" % (r, label, keys, z, time.time() - t0))

    print("\n3. Full key recovery on 4 rounds")
    ok = 0
    trials = 5
    for t in range(trials):
        key = rng.randbytes(32)
        t0 = time.time()
        res = attack_4_rounds(Samodel(key, 4), rng)
        hit = res["key"] == key
        ok += hit
        print("   trial %d: key recovered=%s, chosen plaintexts=%d, %.1f s" % (t, hit, res["queries"], time.time() - t0))
    print("   %d/%d keys recovered" % (ok, trials))


if __name__ == "__main__":
    main()
