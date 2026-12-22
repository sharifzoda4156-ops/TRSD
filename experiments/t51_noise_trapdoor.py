"""T51: noise + secret tool for encryption on TRSD (docs/T51.md).

Run:  python3 -m experiments.t51_noise_trapdoor  [--quick]

E1  Proposition B: Pr[<e, T> = 0] = 1/p + bias(T)^rho (1 - 1/p) for e of tensor
    rank rho with uniform factors; exact formula vs Monte Carlo.
E2  bias(T) and analytic rank for keys of different structure, including the
    TRSD regime R >= 2n: decryption advantage of inner-product schemes.
E3  toy Alekhnovich-type scheme with a slice-rank-1 key T = x (x) M over F_2:
    owner decryption, and the weak-key attack (any slice-rank-1 tensor in C).
E4  HQC/ROLLO shape: products in B (x) B (x) B, B = F_p[X]/(f); flattening ranks
    and Koszul-flattening lower bounds of the noise x * r.

Generator: random.Random(2026).  Standard library only.
"""

from __future__ import annotations

import math
import platform
import random
import sys
import time

from src import tensor_noise_trapdoor as tnt


def e1(rng: random.Random, samples: int) -> None:
    print(f"E1. Proposition B: exact Pr[<e,T>=0] vs Monte Carlo ({samples} samples per row), n = 3")
    print("| p | rank T | bias(T) | rho | formula | measured |")
    print("|---|---|---|---|---|---|")
    n = 3
    for p in (2, 3, 5):
        for R in (1, 2, 3):
            T = tnt.random_rank(n, R, p, rng)
            if not any(T):
                continue
            d = tnt.bias(T, n, p)
            for rho in (1, 2, 3):
                pr = tnt.zero_probability(d, rho, p)
                hit = sum(tnt.inner(T, tnt.random_rank(n, rho, p, rng), p) == 0 for _ in range(samples))
                print(f"| {p} | {R} | {float(d):.4f} | {rho} | {float(pr):.4f} | {hit / samples:.4f} |")
    print()


def e2(rng: random.Random, quick: bool) -> None:
    print("E2. bias(T) = Pr[T(alpha,beta,.) = 0] and analytic rank a = -log_p bias (exact enumeration)")
    print("| p | n | key | bias | a = arank | advantage for rho = 1 | for rho = 2 |")
    print("|---|---|---|---|---|---|---|")
    cases = [(2, 6), (2, 8), (3, 6), (5, 5)] if not quick else [(2, 6), (3, 5)]
    for p, n in cases:
        keys = [("x (x) M, slice rank 1", tnt.slice_rank_one_key(n, p, rng)[0])]
        for R in (1, 2, n, 2 * n):
            keys.append((f"random, rank {R}", tnt.random_rank(n, R, p, rng)))
        for name, T in keys:
            d = tnt.bias(T, n, p)
            a = -math.log(float(d), p)
            adv1 = float(d) * (1 - 1 / p)
            adv2 = float(d) ** 2 * (1 - 1 / p)
            print(f"| {p} | {n} | {name} | {float(d):.3e} | {a:.2f} | {adv1:.2e} | {adv2:.2e} |")
    print()


def e3(rng: random.Random, quick: bool) -> None:
    p = 2
    keys = 3 if quick else 5
    cts = 100 if quick else 400
    print(f"E3. Toy Alekhnovich-type scheme over F_2, key T = x (x) M, codim C = n^2 + n + 4;"
          f" {keys} keys, {cts} ciphertexts per bit value per key")
    print("| n | rho | owner: Pr[dec=0 / bit 0] | owner: Pr[dec=0 / bit 1] | formula bit 0 |"
          " attack found T' | T' = T | attacker: Pr[dec=0 / bit 0] | s/attack |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in ((5, 6) if quick else (5, 6, 7)):
        for rho in (1, 2):
            own0 = own1 = att0 = 0
            found = same = 0
            secs = 0.0
            formula = 0.0
            for _ in range(keys):
                pk = tnt.alek_keygen(n, n * n + n + 4, p, rng)
                T = pk["T"]
                formula = float(tnt.zero_probability(tnt.bias(T, n, p), rho, p))
                t0 = time.time()
                Tp = tnt.weak_key_attack(pk)
                secs += time.time() - t0
                if Tp is not None:
                    found += 1
                    same += Tp == T
                for _ in range(cts):
                    c0 = tnt.alek_encrypt(pk, 0, rho, rng)
                    c1 = tnt.alek_encrypt(pk, 1, rho, rng)
                    own0 += tnt.alek_decrypt(T, c0, p) == 0
                    own1 += tnt.alek_decrypt(T, c1, p) == 0
                    if Tp is not None:
                        att0 += tnt.alek_decrypt(Tp, c0, p) == 0
            tot = keys * cts
            print(f"| {n} | {rho} | {own0 / tot:.3f} | {own1 / tot:.3f} | {formula:.3f} | {found}/{keys} |"
                  f" {same}/{keys} | {att0 / tot:.3f} | {secs / keys:.2f} |")
    print()


def e4(rng: random.Random, quick: bool) -> None:
    p = 251
    trials = 2 if quick else 3
    print(f"E4. Noise x * r in B (x) B (x) B over F_{p}, B = F_p[X]/(f), f irreducible; {trials} trials per row")
    print("| n | rank x | rank r | flattening ranks of x*r (min over trials) | Koszul lower bound (min / max) | Koszul maximum |")
    print("|---|---|---|---|---|---|")
    for n in ((5,) if quick else (5, 7)):
        f = tnt.find_irreducible(n, p, rng)
        ell = (n - 1) // 2
        kmax = -(-min(math.comb(n, ell), math.comb(n, ell + 1)) * n // math.comb(n - 1, ell))
        for w, wr in ((1, 1), (2, 1), (n, 1), (2, 2), (3, 2), (n, 2), (n, n)):
            fl, kb = [], []
            for _ in range(trials):
                x = tnt.random_rank(n, w, p, rng)
                r = tnt.random_rank(n, wr, p, rng)
                z = tnt.algebra_mul(x, r, n, f, p)
                fl.append(min(tnt.flattening_rank(z, n, m, p) for m in range(3)))
                kb.append(tnt.koszul_lower_bound(z, n, p, ell)[0])
            print(f"| {n} | {w} | {wr} | {min(fl)} | {min(kb)} / {max(kb)} | {kmax} |")
    print()


def main() -> None:
    quick = "--quick" in sys.argv
    rng = random.Random(2026)
    print(f"T51 noise-trapdoor experiments; Python {platform.python_version()}; random.Random(2026); quick={quick}")
    print()
    t0 = time.time()
    e1(rng, 4000 if quick else 20000)
    e2(rng, quick)
    e3(rng, quick)
    e4(rng, quick)
    print(f"Total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
