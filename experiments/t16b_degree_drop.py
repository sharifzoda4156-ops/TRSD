"""
T16b: why the measured F4 degree of the direct cubic system is below the dense
Bardet estimate, and where the Hilbert series of the trilinear system departs from
the semi-regular one.

Continues T16 (experiments/t16_cubic_dreg.py).  Three independent tools:

  msolve    structured system (gauge u_{a,0} = v_{a,0} = 1, as in T16) versus a
            random dense cubic control with the same (number of variables N, m, q)
            and a planted solution.  Reports the largest F4 round degree.
  dim       Singular: dimension of the ideal of the gauge-fixed system (a zero
            dimension means the scaling symmetries are removed; the R! term
            permutations remain and give R! copies of every solution).
  hilbert   Singular: Hilbert function of the top-degree homogeneous part
            (the cubic form sum_a sum_{i,j>=1,k} A u_{a,i} v_{a,j} w_{a,k}) in degrees
            d <= dmax, computed from a degree-bounded Groebner basis, compared with
            the semi-regular series (1 - z^3)^m / (1 - z)^N.  Reports the first
            degree where the two differ (extra syzygies).

Only the Python standard library is needed to generate inputs and parse output.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import subprocess
import tempfile
from typing import Sequence

from experiments.t16_cubic_dreg import (
    DEFAULT_Q, bardet_dreg, evaluate_instance, make_instance, run_msolve,
)


# --------------------------------------------------------------------------
# Dense control system
# --------------------------------------------------------------------------


def make_dense_control(nvars: int, m: int, q: int, seed: int):
    """Random dense cubic system in `nvars` variables with a planted solution.

    Every monomial of degree <= 3 gets a uniform random coefficient; the constant
    term of each equation is then fixed so that the planted point is a root.
    Returns (names, msolve-format polynomials, planted assignment).
    """
    rng = random.Random(seed)
    names = [f"x{i}" for i in range(nvars)]
    sol = {name: rng.randrange(q) for name in names}
    monos = []
    for deg in (1, 2, 3):
        monos.extend(itertools.combinations_with_replacement(names, deg))
    mono_vals = []
    for mon in monos:
        val = 1
        for x in mon:
            val = val * sol[x] % q
        mono_vals.append(val)
    polys = []
    for _ in range(m):
        coeffs = [rng.randrange(q) for _ in monos]
        const = -sum(c * v for c, v in zip(coeffs, mono_vals)) % q
        parts = [str(c) + "*" + "*".join(mon) for c, mon in zip(coeffs, monos) if c]
        if const:
            parts.append(str(const))
        polys.append("+".join(parts) if parts else "0")
    return names, polys, sol


# --------------------------------------------------------------------------
# Semi-regular series
# --------------------------------------------------------------------------


def semiregular_series(nvars: int, neqs: int, degree: int, dmax: int) -> list[int]:
    """Coefficients of (1 - z^degree)^neqs / (1 - z)^nvars up to z^dmax, clipped.

    Semi-regular Hilbert function: the series is cut at its first non-positive
    coefficient (that coefficient and all later ones are replaced by 0).
    """
    coeffs = [0] * (dmax + 1)
    coeffs[0] = 1
    for _ in range(neqs):
        for d in range(dmax, degree - 1, -1):
            coeffs[d] -= coeffs[d - degree]
    for _ in range(nvars):
        for d in range(1, dmax + 1):
            coeffs[d] += coeffs[d - 1]
    out = []
    cut = False
    for c in coeffs:
        if cut or c <= 0:
            cut = True
            out.append(0)
        else:
            out.append(c)
    return out


def first_divergence(measured: Sequence[int], expected: Sequence[int]) -> int | None:
    """First index where the two Hilbert functions differ, or None."""
    for d, (a, b) in enumerate(zip(measured, expected)):
        if a != b:
            return d
    return None


# --------------------------------------------------------------------------
# Singular
# --------------------------------------------------------------------------


def _singular_poly(poly: str) -> str:
    return poly.replace("*", "*")


def top_degree_polys(n: int, rank: int, m: int, q: int, seed: int):
    """Top-degree (cubic, in the non-constant variables) part of the T16 system."""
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
    polys = []
    for _ in range(m):
        terms = []
        for a in range(rank):
            for i in range(1, n):
                for j in range(1, n):
                    for k in range(n):
                        c = rng.randrange(1, q)
                        terms.append(f"{c}*{u[a][i]}*{v[a][j]}*{w[a][k]}")
        polys.append("+".join(terms))
    return names, polys


def singular_script(names, polys, q: int, dmax: int | None, mode: str) -> str:
    lines = [
        "option(redSB);",
        f"ring r = {q},({','.join(names)}),dp;",
        "ideal I =",
        ",\n".join(polys) + ";",
    ]
    if mode == "dim":
        lines += ["ideal G = std(I);", 'print("DIM=" + string(dim(G)));',
                  'print("VDIM=" + string(vdim(G)));', "quit;"]
    else:
        lines += [
            f"degBound = {dmax};",
            "ideal G = std(I);",
            "degBound = 0;",
            "ideal L = lead(G);",
            "int d; ideal K;",
            f"for (d = 0; d <= {dmax}; d++) {{",
            "  K = kbase(L, d);",
            '  print("HF " + string(d) + " " + string(size(K) - (K[1]==0)));',
            "}",
            "quit;",
        ]
    return "\n".join(lines) + "\n"


def run_singular(singular: str, script: str, timeout: float) -> tuple[str, bool]:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.sing")
        with open(path, "w") as fh:
            fh.write(script)
        try:
            proc = subprocess.run([singular, "-q", path], capture_output=True, text=True,
                                  timeout=timeout)
            return proc.stdout + proc.stderr, False
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return out, True


def parse_hilbert_output(text: str) -> list[int]:
    hf: dict[int, int] = {}
    for mt in re.finditer(r"^HF (\d+) (\d+)\s*$", text, re.M):
        hf[int(mt.group(1))] = int(mt.group(2))
    return [hf[d] for d in range(len(hf))] if hf and sorted(hf) == list(range(len(hf))) else []


def parse_dim_output(text: str) -> dict:
    out = {}
    for key in ("DIM", "VDIM"):
        mt = re.search(rf"^{key}=(-?\d+)", text, re.M)
        out[key.lower()] = int(mt.group(1)) if mt else None
    return out


# --------------------------------------------------------------------------
# Drivers
# --------------------------------------------------------------------------


def cmd_msolve(args) -> int:
    results = []
    for item in args.points.split(","):
        n, rank, m = map(int, item.split(":"))
        names, polys, sol, _, _ = make_instance(n, rank, m, args.q, args.seed)
        nvars = len(names)
        for kind in ("structured", "dense"):
            if kind == "dense":
                names_k, polys_k, sol_k = make_dense_control(nvars, m, args.q, args.seed)
                assert all(x == 0 for x in evaluate_instance(polys_k, sol_k, args.q))
            else:
                names_k, polys_k = names, polys
            row = {"kind": kind, "n": n, "R": rank, "m": m, "q": args.q, "seed": args.seed,
                   "N": nvars, "d_bardet": bardet_dreg(nvars, m)}
            limit = args.dense_timeout if kind == "dense" else args.timeout
            row.update(run_msolve(args.msolve, names_k, polys_k, args.q, limit, args.threads))
            row["time_limit"] = limit
            results.append(row)
            print(json.dumps(row), flush=True)
            _dump(args.out, results)
    return 0


def cmd_dim(args) -> int:
    results = []
    for item in args.points.split(","):
        n, rank, m = map(int, item.split(":"))
        names, polys, _, _, _ = make_instance(n, rank, m, args.q, args.seed)
        out, timed_out = run_singular(args.singular, singular_script(names, polys, args.q, None, "dim"),
                                      args.timeout)
        row = {"n": n, "R": rank, "m": m, "N": len(names), "timed_out": timed_out,
               "expected_copies": _factorial(rank)}
        row.update(parse_dim_output(out))
        results.append(row)
        print(json.dumps(row), flush=True)
        _dump(args.out, results)
    return 0


def cmd_hilbert(args) -> int:
    results = []
    for item in args.points.split(","):
        n, rank, m = map(int, item.split(":"))
        names, polys = top_degree_polys(n, rank, m, args.q, args.seed)
        nvars = len(names)
        out, timed_out = run_singular(args.singular,
                                      singular_script(names, polys, args.q, args.dmax, "hilbert"),
                                      args.timeout)
        hf = parse_hilbert_output(out)
        expected = semiregular_series(nvars, m, 3, len(hf) - 1) if hf else []
        row = {"n": n, "R": rank, "m": m, "N": nvars, "q": args.q, "seed": args.seed,
               "dmax_requested": args.dmax, "timed_out": timed_out, "hilbert": hf,
               "semiregular": expected,
               "first_divergence": first_divergence(hf, expected) if hf else None}
        results.append(row)
        print(json.dumps(row), flush=True)
        _dump(args.out, results)
    return 0


def _factorial(k: int) -> int:
    out = 1
    for i in range(2, k + 1):
        out *= i
    return out


def _dump(path: str, results) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("msolve", "dim", "hilbert"):
        p = sub.add_parser(name)
        p.add_argument("--points", required=True, help="comma list n:R:m")
        p.add_argument("--out", required=True)
        p.add_argument("--q", type=int, default=DEFAULT_Q)
        p.add_argument("--seed", type=int, default=2026)
        p.add_argument("--timeout", type=float, default=600.0)
        if name == "msolve":
            p.add_argument("--msolve", required=True)
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--dense-timeout", type=float, default=300.0,
                           help="time limit for the dense control (it is much heavier)")
        else:
            p.add_argument("--singular", required=True)
        if name == "hilbert":
            p.add_argument("--dmax", type=int, default=6)
    args = ap.parse_args(argv)
    return {"msolve": cmd_msolve, "dim": cmd_dim, "hilbert": cmd_hilbert}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
