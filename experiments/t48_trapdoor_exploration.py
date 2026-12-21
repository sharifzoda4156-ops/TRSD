"""T48: toy tensor-rank HQC/RQC encryption, flattening attack, parameter scan.

Usage:
    python3 -m experiments.t48_trapdoor_exploration            # full run
    python3 -m experiments.t48_trapdoor_exploration --quick    # n <= 7

Writes results/t48_trapdoor_exploration.txt (full run only).
Generator: random.Random(2026); repetitions are printed with each line.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
from pathlib import Path

from src.tensor_hqc_toy import FlatteningKeyRecovery, TensorHQC, gf2_rank

SEED = 2026


def correctness(lines, rng, trials):
    lines.append("## E1. Decryption correctness (q = 2, toy sizes)")
    lines.append("n k w wr we | noise_bound t | trials ok | mean_flat_rank(noise)  max")
    for (n, k, w, wr, we) in [(6, 2, 1, 1, 0), (8, 2, 1, 1, 1), (8, 2, 2, 1, 1),
                              (8, 2, 2, 2, 2), (10, 2, 1, 1, 1), (10, 2, 1, 1, 2)]:
        S = TensorHQC(n, k, w, wr, we)
        ok, ranks = 0, []
        for _ in range(trials):
            pk, (x, y) = S.keygen(rng)
            m = S.random_message(rng)
            ct = S.encrypt(pk, m, rng)
            noisy = S.noise(ct, y)
            cw = S.A.from_slices(S.code.encode(m))
            ranks.append(S.A.flat_rank(S.A.add(noisy, cw)))
            ok += S.decrypt(y, ct) == m
        lines.append(f"{n} {k} {w} {wr} {we} | {S.noise_bound} {S.code.t} | {trials} {ok} | "
                     f"{sum(ranks) / len(ranks):.2f} {max(ranks)}")
    lines.append("")


def attack(lines, rng, ns, reps):
    lines.append("## E2. Flattening key recovery (w = 1, enumeration of mode-1 column spaces)")
    lines.append("Each attack is followed by 3 encryptions decrypted with the recovered key (x', y').")
    lines.append("n | reps | guesses (mean / max) | (2^n-1)^2 | sec/attack | relaxed key decrypts | "
                 "x'==x and y'==y")
    for n in ns:
        k = 2 if n >= 6 else 1
        we = 1 if (n - k) // 2 >= 3 else 0  # keep the honest scheme decodable
        S = TensorHQC(n, k, 1, 1, we)
        g_list, t_list, dec_ok, same = [], [], 0, 0
        for _ in range(reps):
            pk, (x, y) = S.keygen(rng)
            t0 = time.time()
            atk = FlatteningKeyRecovery(S.A, pk[0])
            res = atk.run(pk[1], rng)
            t_list.append(time.time() - t0)
            assert res is not None, "attack must succeed for w = 1"
            x2, y2, g = res
            g_list.append(g)
            assert S.A.flat_rank(x2) <= 1 and S.A.flat_rank(y2) <= 1
            assert S.A.add(x2, S.A.mul(pk[0], y2)) == pk[1]
            same += (x2 == x and y2 == y)
            good = True
            for _ in range(3):
                m = S.random_message(rng)
                ct = S.encrypt(pk, m, rng)
                good &= S.decrypt(y2, ct) == m
            dec_ok += good
        lines.append(f"{n} | {reps} | {sum(g_list) / reps:.0f} / {max(g_list)} | {(2 ** n - 1) ** 2} | "
                     f"{sum(t_list) / reps:.2f} | {dec_ok}/{reps} | {same}/{reps}")
    lines.append("")


def log2_binom(a, b):
    if b < 0 or b > a:
        return -math.inf
    return (math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)) / math.log(2)


def maxminors_cost(nc, kc, m, r, logq, omega=2.81):
    """log2 cost of the hybrid MaxMinors attack, Bardet et al. (Asiacrypt 2020), eq. (17):
    q^{a r} * m * C(nc-kc-1, r) * C(nc-a, r)^(omega-1), with the smallest a such that
    m * C(nc-kc-1, r) >= C(nc-a, r) - 1."""
    lhs = math.log2(m) + log2_binom(nc - kc - 1, r)
    for a in range(0, nc - r + 1):
        rhs = log2_binom(nc - a, r)
        if lhs >= rhs or rhs < 1:  # C(nc-a, r) - 1 <= m C(...)
            return a * r * logq + lhs + (omega - 1) * rhs, a
    return math.inf, None


def combinatorial_cost(nc, kc, m, r, logq):
    """log2 cost of the combinatorial attack of Aragon, Gaborit, Hauteville, Tillich
    (ISIT 2018): (nc-kc)^3 m^3 q^{r * ceil((kc+1) m / nc) - m}."""
    e = r * math.ceil((kc + 1) * m / nc) - m
    return max(e, 0) * logq + 3 * math.log2((nc - kc) * m)


def param_scan(lines):
    lines.append("## E3. Parameter scan: decodability vs. MaxMinors cost on the flattened instance")
    lines.append("Flattened key-recovery instance: rank decoding in F_{q^n}, code [2n^2, n^2], rank 2w.")
    lines.append("Decryption requires 2*w*wr + we <= (n-k)//2; here wr = we = w, k = 1.")
    lines.append("Costs are upper estimates of the best known attack: min(MaxMinors hybrid, AGHT).")
    lines.append("q | n | w_max(decodable) | log2 MaxMinors (a) | log2 AGHT | min | |ct| = 2 n^3 log2 q bytes")
    for q in (2, 16):
        lq = math.log2(q)
        first128 = None
        for n in list(range(8, 33)) + list(range(36, 129, 4)):
            t = (n - 1) // 2
            w = 0
            while 2 * (w + 1) ** 2 + (w + 1) <= t:
                w += 1
            if w == 0:
                lines.append(f"{q} | {n} | 0 | - | -")
                continue
            mm, a = maxminors_cost(2 * n * n, n * n, n, 2 * w, lq)
            cb = combinatorial_cost(2 * n * n, n * n, n, 2 * w, lq)
            cost = min(mm, cb)
            ct = 2 * n ** 3 * lq / 8
            if n <= 32 or n % 16 == 0 or (first128 is None and cost >= 128):
                lines.append(f"{q} | {n} | {w} | {mm:.1f} (a={a}) | {cb:.1f} | {cost:.1f} | {ct:.0f}")
            if first128 is None and cost >= 128:
                first128 = (n, w, cost, ct)
        if first128:
            n, w, cost, ct = first128
            lines.append(f"q={q}: first n with estimate >= 128: n={n}, w={w}, "
                         f"log2 cost {cost:.1f}, ciphertext {ct / 1024:.1f} KiB")
        else:
            lines.append(f"q={q}: no n <= 128 reaches 128 bits")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rng = random.Random(SEED)
    lines = ["# T48 trapdoor exploration", f"python {platform.python_version()}, "
             f"random.Random({SEED})", ""]
    correctness(lines, rng, 5 if args.quick else 20)
    attack(lines, rng, [5, 6, 7] if args.quick else [5, 6, 7, 8, 9],
           2 if args.quick else 5)
    param_scan(lines)
    text = "\n".join(lines)
    print(text)
    if not args.quick:
        out = Path("results/t48_trapdoor_exploration.txt")
        out.write_text(text + "\n", encoding="utf-8")
        print(f"written {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
