"""T53: reproduce the design search of the SAMODEL-128 S-box and rotations.

    python3 -m experiments.t53_samodel_design

Both searches use a tiny home-made xorshift-multiply generator, so the result
does not depend on the Python version. Run time is about 10 seconds.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

MASK32 = 0xFFFFFFFF
MASK64 = (1 << 64) - 1


class HomeRng:
    """64-bit xorshift state with a multiplicative output step."""

    def __init__(self, seed: int):
        self.s = (seed & MASK64) or 1

    def next(self) -> int:
        s = self.s
        s ^= (s << 13) & MASK64
        s ^= s >> 7
        s ^= (s << 17) & MASK64
        self.s = s
        return (s * 0x2545F4914F6CDD1D) & MASK64

    def below(self, n: int) -> int:
        return self.next() % n


NAME_SEED = int.from_bytes("Самодел".encode("utf-8"), "little") & MASK64


def ddt_max(s: Sequence[int]) -> int:
    best = 0
    for a in range(1, 16):
        cnt = [0] * 16
        for x in range(16):
            cnt[s[x] ^ s[x ^ a]] += 1
        best = max(best, max(cnt))
    return best


def lat_max(s: Sequence[int]) -> int:
    best = 0
    for a in range(16):
        for b in range(1, 16):
            t = sum(1 if (bin(x & a).count("1") + bin(s[x] & b).count("1")) % 2 == 0 else -1 for x in range(16))
            best = max(best, abs(t))
    return best


def degree(s: Sequence[int]) -> int:
    d = 0
    for bit in range(4):
        f = [(s[x] >> bit) & 1 for x in range(16)]
        for i in range(4):
            for x in range(16):
                if (x >> i) & 1:
                    f[x] ^= f[x ^ (1 << i)]
        d = max(d, max(bin(u).count("1") for u in range(16) if f[u]))
    return d


def single_bit_transitions(s: Sequence[int]) -> int:
    """Number of (x, i, o) with S(x) ^ S(x ^ 2^i) == 2^o (counted per ordered x)."""
    return sum(
        1
        for i in range(4)
        for o in range(4)
        for x in range(16)
        if s[x] ^ s[x ^ (1 << i)] == 1 << o
    )


def search_sbox() -> Tuple[int, List[int]]:
    """First random permutation meeting every criterion; returns (tries, sbox)."""
    rng = HomeRng(NAME_SEED)
    tries = 0
    while True:
        tries += 1
        s = list(range(16))
        for i in range(15, 0, -1):
            j = rng.below(i + 1)
            s[i], s[j] = s[j], s[i]
        if any(s[x] == x for x in range(16)):
            continue
        if single_bit_transitions(s) > 4:
            continue
        if ddt_max(s) != 4 or lat_max(s) != 8 or degree(s) != 3:
            continue
        return tries, s


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & MASK32


def diffusion_rounds(rot: Sequence[int], inverse: bool = False) -> Tuple[int, int]:
    """Rounds until one input bit can reach every state bit, and the 2-round spread.

    Dependencies are tracked as OR-masks: an S-box makes its whole nibble
    depend on any dependent input bit, and x ^= rotl(y, r) adds y's
    dependencies to x. Rotations commute with this, so one start bit per word
    covers all 128 start bits.
    """
    order = [(0, 3, rot[0]), (1, 0, rot[1]), (2, 1, rot[2]), (3, 2, rot[3])]
    if inverse:
        order = order[::-1]
    worst, spread = 0, 0
    for w in range(4):
        st = [0, 0, 0, 0]
        st[w] = 1
        n = 0
        while True:
            n += 1
            u = st[0] | st[1] | st[2] | st[3]
            st = [u, u, u, u]
            for x, y, r in order:
                st[x] |= _rotl(st[y], r)
            if n == 2:
                spread += sum(bin(v).count("1") for v in st)
            if all(v == MASK32 for v in st) or n > 40:
                break
        worst = max(worst, n)
    return worst, spread


def search_rotations(samples: int = 20000) -> Tuple[Tuple[int, ...], int, int]:
    rng = HomeRng(12346)
    best = None
    for _ in range(samples):
        rot = tuple(1 + rng.below(31) for _ in range(4))
        f, g1 = diffusion_rounds(rot)
        b, g2 = diffusion_rounds(rot, inverse=True)
        key = (max(f, b), f + b, -(g1 + g2))
        if best is None or key < best[0]:
            best = (key, rot, f, b)
    return best[1], best[2], best[3]


def main() -> None:
    tries, s = search_sbox()
    print("S-box after %d tries: %s" % (tries, s))
    print("  ddt_max=%d lat_max=%d degree=%d single-bit transitions=%d" % (ddt_max(s), lat_max(s), degree(s), single_bit_transitions(s)))
    rot, f, b = search_rotations()
    print("rotations %s: full diffusion after %d rounds forward, %d backward" % (rot, f, b))


if __name__ == "__main__":
    main()
