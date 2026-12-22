"""T50: hypothesis H1 of T49 -- Koszul-flattening decoding of q x n x n sketches beyond R = n.

Run:  python3 -m experiments.t50_h1_koszul_sketch  [--quick | --extra]

E0  predicted limits R/n of the KMW-type algorithm for q = 3..15 (best ell),
    and the size of the Koszul matrix;
E1  decomposition of random q x n x n tensors of rank R over F_65521 at the
    predicted limit and one above it (src/koszul_sketch_decoder.py);
E2  the same over F_251 (the TRSD v0.2 prime): eigenvalue collisions;
E3  end-to-end decoding with the T49 code H = [P (x) I (x) I ; G], q = 5;
E4  attacker: masked H_pub, sketch found by T49 Theorem 3, same decoder.

Generator: random.Random(2026).  Standard library only.
"""

from __future__ import annotations

import platform
import random
import sys
import time
from math import comb

from src import koszul_sketch_decoder as ksd
from src import tensor_sketch_decoder as tsd


def e0() -> None:
    print("E0. Predicted limits (Lemmas 1-2 of docs/T50.md): R <= floor(f * n)")
    print("| q | best ell | f = min(Koszul, intersection) | Koszul limit | intersection limit | Koszul matrix rows x cols (per n) |")
    print("|---|---|---|---|---|---|")
    for q in range(3, 16, 2):
        ell, f = ksd.best_ell(q)
        print(f"| {q} | {ell} | {f:.3f} | {ksd.koszul_limit(q, ell):.3f} | "
              f"{ksd.intersection_limit(q, ell):.3f} | {comb(q, ell)} x {comb(q, ell + 1)} |")
    print()


def e1(rng: random.Random, p: int, cases, trials: int, label: str) -> None:
    print(f"{label}. Decomposition of random q x n x n tensors of rank R over F_{p}, {trials} trials per row")
    print("| q | ell | n | R | floor(f n) | dim col(M) | dim cap (want R) | dim sym. kernel (want R) | success | s/trial |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for q, ell, n, Rs in cases:
        lim = int(ksd.thresholds(q, ell) * n + 1e-9)
        for R in Rs:
            ok = 0
            stats_seen = {}
            t0 = time.time()
            for _ in range(trials):
                _, _, _, T = ksd.random_cp(q, n, R, p, rng)
                st = {}
                ok += ksd.decompose(T, R, ell, p, rng, st) is not None
                for k_, v in st.items():
                    stats_seen.setdefault(k_, set()).add(v)
            dt = (time.time() - t0) / trials

            def fmt(k_):
                vals = stats_seen.get(k_)
                return "/".join(str(v) for v in sorted(vals)) if vals else "-"
            print(f"| {q} | {ell} | {n} | {R} | {lim} | {fmt('col_dim_B')} | {fmt('cap_dim_B')} | "
                  f"{fmt('sym_ker_B')} | {ok}/{trials} | {dt:.2f} |")
    print()


def e3(rng: random.Random, trials: int, ps) -> None:
    print(f"E3. End-to-end decoding, T49 code with q = 5 sketch slices (ell = 2), g = nR + 4, {trials} ciphertexts per row")
    print("| p | n | R | floor(1.4 n) | m | n^3 | success | s/ciphertext |")
    print("|---|---|---|---|---|---|---|---|")
    n, q, ell = 8, 5, 2
    for p in ps:
        for R in (9, 11, 12):
            key = tsd.keygen(n, R, q, p, rng)
            ok = 0
            t0 = time.time()
            for _ in range(trials):
                _, _, _, e = tsd.random_rank_r(n, R, p, rng)
                ok += ksd.decode(key, tsd.syndrome(key["H"], e, p), rng, ell) == e
            dt = (time.time() - t0) / trials
            print(f"| {p} | {n} | {R} | {int(1.4 * n)} | {len(key['H'])} | {n ** 3} | {ok}/{trials} | {dt:.1f} |")
    print()


def e4(rng: random.Random, keys: int, per_key: int) -> None:
    p, n, R, q, ell = 65521, 8, 11, 5, 2
    print(f"E4. Attacker on H_pub = S H (A1 x A2 x A3), p = {p}, n = {n}, R = {R}, q = {q}; "
          f"{keys} keys x {per_key} ciphertexts")
    found = dec = 0
    t0 = time.time()
    for _ in range(keys):
        key = tsd.keygen(n, R, q, p, rng)
        H_pub, _ = tsd.mask_public(key, rng)
        X = tsd.find_full_mode_sketch(n, H_pub, p)
        if len(X) != q:
            continue
        found += 1
        C, targets = tsd.attacker_rows(n, H_pub, X, p)
        for _ in range(per_key):
            _, _, _, e = tsd.random_rank_r(n, R, p, rng)
            s_pub = tsd.syndrome(H_pub, e, p)
            syn = tsd.matvec(C, s_pub, p) + s_pub
            dec += ksd.decode(key, syn, rng, ell, sketch_rows_count=q, rows=targets + H_pub) == e
    print(f"sketch subspace X' (dim {q}) found: {found}/{keys}; attacker decoded: {dec}/{keys * per_key}; "
          f"{(time.time() - t0) / keys:.1f} s/key")
    print()


def extra(rng: random.Random) -> None:
    """Slow or small-field rows, run with --extra (about 6 minutes)."""
    e1(rng, 65521, [(9, 4, 8, [14, 15])], 2, "E1b")
    e1(rng, 17, [(5, 2, 8, [8, 11])], 10, "E2b")
    e1(rng, 31, [(5, 2, 8, [8, 11])], 10, "E2c")


def main() -> None:
    quick = "--quick" in sys.argv
    if "--extra" in sys.argv:
        rng = random.Random(2027)
        print(f"T50 H1 extra rows; Python {platform.python_version()}; random.Random(2027)")
        print()
        extra(rng)
        return
    rng = random.Random(2026)
    print(f"T50 H1 experiments; Python {platform.python_version()}; random.Random(2026); quick={quick}")
    print()
    e0()
    big = 65521
    if quick:
        cases = [(3, 1, 6, [6, 7]), (5, 2, 8, [11, 12])]
        e1(rng, big, cases, 3, "E1")
        e1(rng, 251, [(5, 2, 8, [11])], 3, "E2")
        e3(rng, 1, [big])
        return
    cases = [
        (3, 1, 8, [8, 9]),
        (5, 2, 6, [6, 8, 9]),
        (5, 2, 8, [8, 10, 11, 12]),
        (5, 2, 10, [12, 14, 15]),
        (5, 2, 12, [14, 16, 17]),
        (7, 3, 8, [12, 13, 14]),
        (7, 3, 10, [14, 16, 17]),
    ]
    e1(rng, big, cases, 10, "E1")
    e1(rng, 251, [(5, 2, 8, [8, 11]), (7, 3, 8, [13])], 10, "E2")
    e3(rng, 5, [big, 251])
    e4(rng, 3, 2)


if __name__ == "__main__":
    main()
