"""
T16: measured solving degree of the direct cubic system for n = 3, 4, 5.

Object (model v0.1, docs/model.md).  Given A (m x n^3) and y = A vec(T), with
T = sum_{a<R} u_a (x) v_a (x) w_a, the direct cubic system is

    sum_a sum_{ijk} A[r,(ij)k] u_{a,i} v_{a,j} w_{a,k} = y_r,   r = 0..m-1.

The scalings (u_a, v_a, w_a) -> (s u_a, t v_a, (st)^-1 w_a) leave T unchanged,
so the gauge u_{a,0} = v_{a,0} = 1 is fixed (this assumes those coordinates are
non-zero).  The number of unknowns is N = R(3n-2), the same count as the lower end
of the window m in [R(3n-2), n^3] used in the project.  Permutations of the R terms
are not removed: the solution set is finite only up to R! symmetric copies.

What is measured.  msolve (F4) is run on the gauge-fixed system over a prime field
with a planted solution.  The verbose log lists the degree of every F4 round.  We
report

    d_F4  = largest degree of a pair-selection round (the "solving degree" of this
            run; it depends on msolve's selection strategy and is NOT the
            Hilbert-series degree of regularity);
    d_new = largest degree at which a round still produced new basis elements;
    the largest matrix (rows x columns).

Reference value.  d_Bardet(N, m) = the least d such that the coefficient of z^d in
(1 - z^3)^m / (1 - z)^N is <= 0 (semi-regular heuristic of Bardet-Faugere-Salvy for
m >= N; it is not proved for this system, which has trilinear structure).

Only the Python standard library is needed for generation and parsing.  Running
requires an msolve binary (tested with msolve 0.10.1, installed from the PyPI wheel
passagemath-msolve; see docs/T16.md).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import time
from typing import Sequence

DEFAULT_Q = 32003
DEFAULT_SEED = 2026

ROW_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+) x (\d+)\s+[\d.]+%\s+(\d+) new\s+(\d+) zero")


# --------------------------------------------------------------------------
# Reference heuristic
# --------------------------------------------------------------------------


def bardet_dreg(nvars: int, neqs: int, degree: int = 3, limit: int = 400) -> int | None:
    """First non-positive coefficient of (1 - z^degree)^neqs / (1 - z)^nvars.

    Series are truncated at `limit`; returns None if no such coefficient exists
    below the truncation (as happens for neqs < nvars).
    """
    coeffs = [0] * (limit + 1)
    coeffs[0] = 1
    for _ in range(neqs):
        for d in range(limit, degree - 1, -1):
            coeffs[d] -= coeffs[d - degree]
    for _ in range(nvars):
        for d in range(1, limit + 1):
            coeffs[d] += coeffs[d - 1]
    for d, c in enumerate(coeffs):
        if c <= 0:
            return d
    return None


# --------------------------------------------------------------------------
# Instance generation
# --------------------------------------------------------------------------


def make_instance(n: int, rank: int, m: int, q: int, seed: int):
    """Return (variable names, polynomial strings, planted assignment, A, y)."""
    rng = random.Random(seed)
    names: list[str] = []
    u = [[None] * n for _ in range(rank)]
    v = [[None] * n for _ in range(rank)]
    w = [[None] * n for _ in range(rank)]
    for a in range(rank):
        for i in range(1, n):
            u[a][i] = f"u{a}_{i}"
            names.append(u[a][i])
        for i in range(1, n):
            v[a][i] = f"v{a}_{i}"
            names.append(v[a][i])
        for i in range(n):
            w[a][i] = f"w{a}_{i}"
            names.append(w[a][i])
    sol = {name: rng.randrange(q) for name in names}

    def val(name):
        return 1 if name is None else sol[name]

    tensor = [0] * (n ** 3)
    for a in range(rank):
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    idx = (i * n + j) * n + k
                    tensor[idx] = (tensor[idx] + val(u[a][i]) * val(v[a][j]) * val(w[a][k])) % q
    matrix = [[rng.randrange(q) for _ in range(n ** 3)] for _ in range(m)]
    y = [sum(c * t for c, t in zip(row, tensor)) % q for row in matrix]

    polys: list[str] = []
    for r in range(m):
        terms: dict[tuple, int] = {}
        for a in range(rank):
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        c = matrix[r][(i * n + j) * n + k]
                        mon = tuple(sorted(x for x in (u[a][i], v[a][j], w[a][k]) if x is not None))
                        terms[mon] = (terms.get(mon, 0) + c) % q
        parts = [
            str(c) + ("*" + "*".join(mon) if mon else "")
            for mon, c in terms.items()
            if c
        ]
        const = (-y[r]) % q
        if const:
            parts.append(str(const))
        polys.append("+".join(parts) if parts else "0")
    return names, polys, sol, matrix, y


def evaluate_instance(polys: Sequence[str], sol: dict[str, int], q: int) -> list[int]:
    """Evaluate msolve-format polynomials at the planted point (for self-checks)."""
    out = []
    for poly in polys:
        total = 0
        for term in poly.split("+"):
            factors = term.split("*")
            value = int(factors[0])
            for f in factors[1:]:
                value = value * sol[f] % q
            total = (total + value) % q
        out.append(total)
    return out


def write_msolve_input(path: str, names: Sequence[str], polys: Sequence[str], q: int) -> None:
    with open(path, "w") as fh:
        fh.write(",".join(names) + "\n" + str(q) + "\n" + ",\n".join(polys) + "\n")


# --------------------------------------------------------------------------
# msolve log parsing and execution
# --------------------------------------------------------------------------


def parse_f4_log(text: str) -> dict:
    """Extract per-round degrees and matrix sizes from `msolve -v 2` output."""
    rounds = []
    for line in text.splitlines():
        mt = ROW_RE.match(line)
        if mt:
            deg, sel, pairs, rows, cols, new, zero = map(int, mt.groups())
            rounds.append(
                {"deg": deg, "sel": sel, "rows": rows, "cols": cols, "new": new, "zero": zero}
            )
    if not rounds:
        return {"rounds": 0, "d_f4": None, "d_new": None, "max_rows": None, "max_cols": None}
    with_new = [r["deg"] for r in rounds if r["new"] > 0]
    big = max(rounds, key=lambda r: r["rows"] * r["cols"])
    return {
        "rounds": len(rounds),
        "d_f4": max(r["deg"] for r in rounds),
        "d_new": max(with_new) if with_new else None,
        "max_rows": big["rows"],
        "max_cols": big["cols"],
    }


def run_msolve(msolve: str, names, polys, q: int, timeout: float, threads: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        inp = os.path.join(tmp, "in.ms")
        out = os.path.join(tmp, "out.ms")
        log = os.path.join(tmp, "log.txt")
        write_msolve_input(inp, names, polys, q)
        start = time.time()
        timed_out = False
        with open(log, "w") as logfh:
            proc = subprocess.Popen(
                [msolve, "-f", inp, "-o", out, "-g", "2", "-t", str(threads), "-v", "2"],
                stdout=logfh,
                stderr=subprocess.STDOUT,
            )
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                timed_out = True
        elapsed = time.time() - start
        with open(log) as fh:
            info = parse_f4_log(fh.read())
        basis_len = None
        if not timed_out and os.path.exists(out):
            with open(out) as fh:
                for line in fh:
                    mt = re.match(r"#length of basis:\s+(\d+)", line)
                    if mt:
                        basis_len = int(mt.group(1))
        info.update({"timed_out": timed_out, "seconds": round(elapsed, 1), "basis_len": basis_len})
        return info


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

DEFAULT_GRID = [
    (3, 2, [14, 18, 22, 27]),
    (3, 3, [21, 24, 27]),
    (4, 2, [20, 28, 40, 64]),
    (4, 3, [30, 45, 64]),
    (5, 2, [26, 40, 60, 125]),
    (5, 3, [39, 70, 125]),
]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--msolve", required=True, help="path to the msolve binary")
    ap.add_argument("--out", default="results/t16_cubic_dreg.json")
    ap.add_argument("--q", type=int, default=DEFAULT_Q)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--timeout", type=float, default=150.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", help="comma list n:R:m, replaces the default grid")
    args = ap.parse_args(argv)

    if args.only:
        points = []
        for item in args.only.split(","):
            n, rank, m = map(int, item.split(":"))
            points.append((n, rank, m))
    else:
        points = [(n, rank, m) for n, rank, ms in DEFAULT_GRID for m in ms]

    results = []
    for n, rank, m in points:
        names, polys, sol, _, _ = make_instance(n, rank, m, args.q, args.seed)
        assert all(x == 0 for x in evaluate_instance(polys, sol, args.q))
        nvars = len(names)
        row = {
            "n": n, "R": rank, "m": m, "q": args.q, "seed": args.seed, "N": nvars,
            "d_bardet": bardet_dreg(nvars, m),
        }
        row.update(run_msolve(args.msolve, names, polys, args.q, args.timeout, args.threads))
        results.append(row)
        print(json.dumps(row), flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
