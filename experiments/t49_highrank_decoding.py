"""T49: decoding tensor rank beyond n/2 with a designed parity check, and why it is not a trapdoor.

Run:  python3 -m experiments.t49_highrank_decoding  [--quick]

E1  owner-side success of the mode-1 sketch decoder (src/tensor_sketch_decoder.py)
    for R = n/2, n-1, n, n+1 over F_251;
E2  linear-algebra attack: from H_pub = S H (A1 (x) A2 (x) A3) find the sketch
    subspace and decode with it;
E3  small fields: the eigenvalue step needs R distinct ratios in F_p.

Generator: random.Random(2026).  Standard library only.
"""

from __future__ import annotations

import platform
import random
import sys
import time

from src import tensor_sketch_decoder as tsd


def e1(rng: random.Random, quick: bool) -> None:
    print("E1. Owner decoding, p = 251, k = 2 sketch slices, g = nR + 4 extra rows, up to 3 randomised attempts")
    print("| n | R | worst-case radius floor((n-1)/2) | m = k n^2 + nR + 4 | n^3 | R(3n-2) | success | s/trial |")
    print("|---|---|---|---|---|---|---|")
    sizes = [(6, 10), (8, 10)] if quick else [(6, 20), (8, 20), (10, 5)]
    for n, trials in sizes:
        for R in sorted({n // 2, n - 1, n, n + 1}):
            key = tsd.keygen(n, R, 2, 251, rng)
            ok = 0
            t0 = time.time()
            for _ in range(trials):
                _, _, _, e = tsd.random_rank_r(n, R, 251, rng)
                ok += tsd.decode(key, tsd.syndrome(key["H"], e, 251), rng) == e
            dt = (time.time() - t0) / trials
            m = len(key["H"])
            print(f"| {n} | {R} | {(n - 1) // 2} | {m} | {n ** 3} | {R * (3 * n - 2)} | {ok}/{trials} | {dt:.2f} |")
    print()


def e2(rng: random.Random, quick: bool) -> None:
    print("E2. Attack on the masked key (p = 251, R = n): find X with X (x) F^n (x) F^n in rowspace(H_pub)")
    print("| n | keys | dim X found = k | attacker decodes | s/key |")
    print("|---|---|---|---|---|")
    sizes = [(6, 5)] if quick else [(6, 5), (8, 5)]
    for n, keys in sizes:
        R = n
        found = 0
        dec_ok = 0
        dec_total = 0
        t0 = time.time()
        for _ in range(keys):
            key = tsd.keygen(n, R, 2, 251, rng)
            H_pub, _ = tsd.mask_public(key, rng)
            X = tsd.find_full_mode_sketch(n, H_pub, 251)
            found += len(X) == 2
            C, targets = tsd.attacker_rows(n, H_pub, X, 251)
            rows = targets + H_pub
            for _ in range(3):
                _, _, _, e = tsd.random_rank_r(n, R, 251, rng)
                s_pub = tsd.syndrome(H_pub, e, 251)
                syn = tsd.matvec(C, s_pub, 251) + s_pub
                dec_total += 1
                dec_ok += tsd.decode(key, syn, rng, sketch_basis=X, rows=rows) == e
        dt = (time.time() - t0) / keys
        print(f"| {n} | {keys} | {found}/{keys} | {dec_ok}/{dec_total} | {dt:.2f} |")
    print()


def e3(rng: random.Random, quick: bool) -> None:
    print("E3. Small prime fields, n = 6, k = 2 (eigenvalue collisions)")
    print("| p | R | success |")
    print("|---|---|---|")
    trials = 10 if quick else 20
    for p in (7, 31, 251):
        for R in (3, 6):
            key = tsd.keygen(6, R, 2, p, rng)
            ok = 0
            for _ in range(trials):
                _, _, _, e = tsd.random_rank_r(6, R, p, rng)
                ok += tsd.decode(key, tsd.syndrome(key["H"], e, p), rng) == e
            print(f"| {p} | {R} | {ok}/{trials} |")
    print()


def main() -> None:
    quick = "--quick" in sys.argv
    print(f"T49 high-rank decoding experiments; Python {platform.python_version()}; random.Random(2026)")
    print()
    rng = random.Random(2026)
    e1(rng, quick)
    e2(rng, quick)
    e3(rng, quick)


if __name__ == "__main__":
    main()
