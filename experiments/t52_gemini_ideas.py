"""T52: three further encryption ideas on TRSD (docs/T52.md).

Run:  python3 -m experiments.t52_gemini_ideas  [--quick]

E1  Idea 3, Theorem D: products on cubes -- rank-1 preservation, the decryption
    identity (h y) r = (h r) y, injectivity of y -> mu(h, y) for the field product,
    the twisted product and an unbalanced right-commutative product.
E2  Idea 3, Proposition D2: generic support-guessing key recovery from
    s = x + mu(h, y) over F_2 for the field product, the twisted product and a
    random linear map (no algebra at all).
E3  Idea 3, corner regime (x, r1 of rank n-1; y, r2 of rank 1): Koszul lower bound
    of the decryption noise over F_251, and key recovery over F_2 by guessing the
    hyperplane of x and the mode-1 vector of y.
E4  Idea 1, Proposition E: toy layered cubic encryption over F_7 (k = 12, layers
    3+3+3+3), owner decryption, and the derivative/peeling attack from the public key.
E5  Idea 2, Theorem F: Diffie-Hellman with the torus (K*)^3 acting on cubes,
    plain (n = 4, F_31) and conjugated by a secret P (n = 3, F_31); linear
    decomposition attack.

Generator: random.Random(2026).  Standard library only.
"""

from __future__ import annotations

import platform
import random
import sys
import time

from src import t52_tools as t
from src import tensor_noise_trapdoor as tnt
from src import tensor_sketch_decoder as tsd


def e1(rng: random.Random) -> None:
    print("E1. Theorem D checks over F_7, n = 4 (5 random triples h, y, r per row)")
    print("| product | rank-1 x rank-1 has rank <= 1 | (hy)r = (hr)y | rank of y -> mu(h,y) (of 64) |")
    print("|---|---|---|---|")
    n, p = 4, 7
    alg = t.CubeAlgebra(n, p, rng)
    prods = [("field B(x)B(x)B", alg.mul),
             ("twisted, axes (2,3,1)", alg.twisted_mul),
             ("unbalanced (a1 b1 b2)(x)(a2 b3)(x)a3", lambda x, y: t.unbalanced_product(x, y, alg))]
    for name, mul in prods:
        r1_ok = ident_ok = 0
        ranks = []
        for _ in range(5):
            a = tnt.random_rank(n, 1, p, rng)
            b = tnt.random_rank(n, 1, p, rng)
            ab = mul(a, b)
            r1_ok += all(t.mode_rank(ab, n, m, p) <= 1 for m in range(3))
            h = [rng.randrange(p) for _ in range(n ** 3)]
            y = [rng.randrange(p) for _ in range(n ** 3)]
            r = [rng.randrange(p) for _ in range(n ** 3)]
            ident_ok += mul(mul(h, y), r) == mul(mul(h, r), y)
            cols = []
            for idx in range(n ** 3):
                e = [0] * (n ** 3)
                e[idx] = 1
                cols.append(mul(h, e))
            ranks.append(tsd.rank(cols, p))
        print(f"| {name} | {r1_ok}/5 | {ident_ok}/5 | {min(ranks)}..{max(ranks)} |")
    print()


def e2(rng: random.Random, quick: bool) -> None:
    print("E2. Proposition D2 over F_2: guess W_x, W_y (dims d_x + d_y = n - 1), solve s = x + L y")
    print("| n | product | w_x | w_y | d_x, d_y | predicted trials 1/Pr | measured trials (mean) | recovered (x, y) | s/key |")
    print("|---|---|---|---|---|---|---|---|---|")
    cases = [(6, 1, 1), (6, 2, 1)] if quick else [(6, 1, 1), (6, 2, 1), (7, 1, 1), (7, 2, 1)]
    keys = 2 if quick else 3
    for n, wx, wy in cases:
        alg = t.CubeAlgebra(n, 2, rng)
        best = None
        for dx in range(wx, n):
            dy = n - 1 - dx
            if dy < wy:
                continue
            pr = t.contain_probability(n, wx, dx, 2) * t.contain_probability(n, wy, dy, 2)
            if best is None or pr > best[0]:
                best = (pr, dx, dy)
        for name in ("field", "twisted", "random linear"):
            tot_trials, ok, tot_time = 0, 0, 0.0
            for _ in range(keys):
                h = [rng.randrange(2) for _ in range(n ** 3)]
                if name == "random linear":
                    cols = [rng.getrandbits(n ** 3) for _ in range(n ** 3)]
                else:
                    cols = [t.to_mask(c) for c in alg.left_matrix_columns(h, twisted=(name == "twisted"))]
                x = t.secret_with_mode_rank(n, wx, 2, rng)
                y = t.secret_with_mode_rank(n, wy, 2, rng)
                s = t.to_mask(x) ^ t.apply_linear_mask(cols, t.to_mask(y))
                t0 = time.time()
                res, tr = t.d2_attack_gf2(n, cols, s, wx, wy, best[1], best[2], rng, int(40 / best[0]))
                tot_time += time.time() - t0
                tot_trials += tr
                ok += res is not None and res[0] == x and res[1] == y
            print(f"| {n} | {name} | {wx} | {wy} | {best[1]}, {best[2]} | {1 / best[0]:.0f} | "
                  f"{tot_trials / keys:.0f} | {ok}/{keys} | {tot_time / keys:.1f} |")
    print()


def e3(rng: random.Random, quick: bool) -> None:
    print("E3a. Corner regime: noise x*r2 - r1*y (+ e) over F_251, rk x = rk r1 = n-1, rk y = rk r2 = 1;")
    print("     Koszul lower bound (3 repetitions); 2n-2 = upper bound for e = 0, 2n-1 = maximum of the bound")
    print("| n | product | e | Koszul bound (min/max) | 2n-2 | 2n-1 |")
    print("|---|---|---|---|---|---|")
    p = 251
    for n in ((5,) if quick else (5, 7)):
        alg = t.CubeAlgebra(n, p, rng)
        for name, mul in (("field", alg.mul), ("twisted", alg.twisted_mul)):
            for erank in (0, 1):
                bounds = []
                for _ in range(3):
                    x = tnt.random_rank(n, n - 1, p, rng)
                    y = tnt.random_rank(n, 1, p, rng)
                    r1 = tnt.random_rank(n, n - 1, p, rng)
                    r2 = tnt.random_rank(n, 1, p, rng)
                    a, b = mul(x, r2), mul(r1, y)
                    noise = [(u - v) % p for u, v in zip(a, b)]
                    if erank:
                        e = tnt.random_rank(n, erank, p, rng)
                        noise = [(u + v) % p for u, v in zip(noise, e)]
                    bounds.append(tnt.koszul_lower_bound(noise, n, p)[0])
                print(f"| {n} | {name} | rank {erank} | {min(bounds)} / {max(bounds)} | {2 * n - 2} | {2 * n - 1} |")
    print()
    print("E3b. Corner regime key recovery over F_2, field product: guess the hyperplane W of x")
    print("     (mode 1) and the mode-1 vector of y; square linear system of n^3 unknowns")
    print("| n | keys | guesses (all) | keys recovered | wrong-guess false positives | s/key |")
    print("|---|---|---|---|---|---|")
    n = 5
    keys = 2 if quick else 4
    alg = t.CubeAlgebra(n, 2, rng)
    from itertools import product as iprod
    vecs = [list(v) for v in iprod(range(2), repeat=n) if any(v)]
    # hyperplanes = kernels of nonzero functionals
    hyper = []
    for phi in vecs:
        H = tsd.nullspace([phi], n, 2)
        hyper.append(H)
    rec, fp, tot = 0, 0, 0.0
    for _ in range(keys):
        h = [rng.randrange(2) for _ in range(n ** 3)]
        cols = [t.to_mask(c) for c in alg.left_matrix_columns(h)]
        x = t.secret_with_mode_rank(n, n - 1, 2, rng)
        y = tnt.random_rank(n, 1, 2, rng)
        while not any(y):
            y = tnt.random_rank(n, 1, 2, rng)
        s = t.to_mask(x) ^ t.apply_linear_mask(cols, t.to_mask(y))
        t0 = time.time()
        found = []
        for W in hyper:
            bx = t.mode_basis_masks(W, n, 0)
            for y1 in vecs:
                ybasis = t.mode_basis_masks([y1], n, 0)
                by = [t.apply_linear_mask(cols, m) for m in ybasis]
                res = t.solve_gf2(bx + by, s, n ** 3)
                if res is None or res[1] != 0:
                    continue
                sol = res[0]
                ym = 0
                for j, m in enumerate(ybasis):
                    if sol >> (len(bx) + j) & 1:
                        ym ^= m
                yy = t.from_mask(ym, n ** 3)
                if any(yy) and all(t.mode_rank(yy, n, m, 2) <= 1 for m in range(3)):
                    found.append(yy)
        tot += time.time() - t0
        rec += y in found
        fp += sum(1 for f in found if f != y)
    print(f"| {n} | {keys} | {len(hyper) * len(vecs)} | {rec}/{keys} | {fp} | {tot / keys:.1f} |")
    print()


def e4(rng: random.Random, quick: bool) -> None:
    print("E4. Layered cubic encryption over F_7, k = 12, layers 3+3+3+3 (each + 2 equations, m = 20)")
    print("| key | owner: decrypted | owner s/ct | attack: sampled vectors | flag dims (L_i, K_i) | attack s | attacker decrypted |")
    print("|---|---|---|---|---|---|---|")
    p, layers = 7, [3, 3, 3, 3]
    keys = 1 if quick else 3
    cts = 5 if quick else 10
    for kk in range(keys):
        key = t.layered_keygen(p, layers, rng, extra=2)
        msgs = [[rng.randrange(p) for _ in range(key["k"])] for _ in range(cts)]
        cs = [t.encrypt_layered(key, x) for x in msgs]
        t0 = time.time()
        own = sum(t.owner_decrypt(key, c) == x for c, x in zip(cs, msgs))
        own_t = (time.time() - t0) / cts
        t0 = time.time()
        fl = t.peel_attack(key["P"], key["k"], p, rng, level_trials=3000)
        at_t = time.time() - t0
        dims = ", ".join(f"({len(f['L'])},{len(f['K'])})" for f in fl["flags"]) if fl else "-"
        att = sum(t.attacker_decrypt(key["P"], fl, key["k"], p, c) == x for c, x in zip(cs, msgs)) if fl else 0
        print(f"| {kk + 1} | {own}/{cts} | {own_t:.3f} | {fl['trials'] if fl else '-'} | {dims} | {at_t:.1f} | {att}/{cts} |")
    print()


def e5(rng: random.Random, quick: bool) -> None:
    print("E5. Commutative torus action (K*)^3 on cubes, K = F_{p^n}; linear decomposition attack")
    print("| variant | n | p | exchanges | Alice = Bob | attacker key correct | X = g_A | s/attack |")
    print("|---|---|---|---|---|---|---|---|")
    p = 31
    reps = 3 if quick else 10
    # plain
    n = 4
    f = tnt.find_irreducible(n, p, rng)
    tab = tnt._reduce_table(n, f, p)
    agree = ok = same = 0
    tt = 0.0
    for _ in range(reps):
        T0 = [rng.randrange(p) for _ in range(n ** 3)]
        gA = t.random_torus_element(n, f, p, tab, rng)
        gB = t.random_torus_element(n, f, p, tab, rng)
        TA, TB = tsd.matvec(gA, T0, p), tsd.matvec(gB, T0, p)
        KA, KB = tsd.matvec(gA, TB, p), tsd.matvec(gB, TA, p)
        agree += KA == KB
        t0 = time.time()
        samples = [t.random_torus_element(n, f, p, tab, rng) for _ in range(n ** 3 + 6)]
        guess = t.linear_decomposition_attack(samples, T0, TA, TB, p)
        tt += time.time() - t0
        ok += guess == KA
        # X itself (recompute) vs g_A
        imgs = tsd.transpose([tsd.matvec(g, T0, p) for g in samples])
        c = tsd.solve(imgs, TA, p)[0]
        X = [[0] * (n ** 3) for _ in range(n ** 3)]
        for ci, g in zip(c, samples):
            if ci:
                X = [[(a + ci * b) % p for a, b in zip(r1, r2)] for r1, r2 in zip(X, g)]
        same += X == gA
    print(f"| plain | {n} | {p} | {reps} | {agree}/{reps} | {ok}/{reps} | {same}/{reps} | {tt / reps:.2f} |")
    # conjugated by a secret P, public generators, secrets = products of powers
    n = 3
    f = tnt.find_irreducible(n, p, rng)
    tab = tnt._reduce_table(n, f, p)
    N = n ** 3
    Pm = tsd.random_invertible(N, p, rng)
    Pinv = tsd.inverse(Pm, p)
    gens = [tsd.matmul(tsd.matmul(Pm, t.random_torus_element(n, f, p, tab, rng), p), Pinv, p)
            for _ in range(6)]

    def sample():
        g = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
        for G in gens:
            g = tsd.matmul(g, t.matpow(G, rng.randrange(1, p ** n), p), p)
        return g
    agree = ok = 0
    tt = 0.0
    for _ in range(reps):
        T0 = [rng.randrange(p) for _ in range(N)]
        gA, gB = sample(), sample()
        TA, TB = tsd.matvec(gA, T0, p), tsd.matvec(gB, T0, p)
        KA, KB = tsd.matvec(gA, TB, p), tsd.matvec(gB, TA, p)
        agree += KA == KB
        t0 = time.time()
        samples = [sample() for _ in range(N + 6)]
        ok += t.linear_decomposition_attack(samples, T0, TA, TB, p) == KA
        tt += time.time() - t0
    print(f"| conjugated by secret P, 6 public generators | {n} | {p} | {reps} | {agree}/{reps} | {ok}/{reps} | - | {tt / reps:.2f} |")
    print()


def main() -> None:
    quick = "--quick" in sys.argv
    print(f"T52 experiments; Python {platform.python_version()}; random.Random(2026); quick={quick}")
    print()
    rng = random.Random(2026)
    start = time.time()
    e1(rng)
    e2(rng, quick)
    e3(rng, quick)
    e4(rng, quick)
    e5(rng, quick)
    print(f"Total time: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
