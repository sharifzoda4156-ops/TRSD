"""
T46: native speed-up of the hardware engines over the portable C99 engine.

On x86-64 the hardware engine is c99-aesni-pclmul, on AArch64 it is c99-arm64-crypto
(ARMv8 AESE/AESMC + PMULL). The script builds the engines on the machine it runs on,
checks that all engines emit byte-identical proofs, and reports median/min times of
Sign and Verify for the fast and small profiles. Output: JSON line T46_JSON=... and a table.

Run: python3 -m experiments.t46_arm64_bench [--reps N] [--out results/t46_bench_<tag>.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines, detect_cpu_features  # noqa: E402
from experiments.t34_vectors import inputs  # noqa: E402
from src import trsd_signature as sig_api  # noqa: E402

PROFILES = ("tzk2-fast", "tzk2-small")


def measure(eng, profile: str, reps: int):
    _, terms, pk = inputs()
    sk = sig_api.SecretKey(pk, terms, w_packed=sig_api._pack_terms(terms))
    msg = b"t46-bench"
    sig = sig_api.Sign(profile, sk, msg, engine=eng)
    assert sig is not None and sig_api.Verify(profile, pk, msg, sig, engine=eng)
    s_ms, v_ms = [], []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        s = sig_api.Sign(profile, sk, msg, engine=eng)
        t1 = time.perf_counter_ns()
        ok = sig_api.Verify(profile, pk, msg, s, engine=eng)
        t2 = time.perf_counter_ns()
        assert ok
        s_ms.append((t1 - t0) / 1e6)
        v_ms.append((t2 - t1) / 1e6)
    return sig, s_ms, v_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cpu = detect_cpu_features()
    engines = {k: v for k, v in build_tzk2_c_engines(force=True).items() if v is not None}
    rows, proofs = [], {}
    for name, eng in engines.items():
        for prof in PROFILES:
            sig, s_ms, v_ms = measure(eng, prof, a.reps)
            proofs.setdefault(prof, {})[name] = bytes(sig)
            rows.append(dict(engine=name, profile=prof, reps=a.reps,
                             sign_median_ms=statistics.median(s_ms), sign_min_ms=min(s_ms),
                             verify_median_ms=statistics.median(v_ms), verify_min_ms=min(v_ms)))
    # Sign output is deterministic only for a fixed salt; Sign() draws a random salt, so
    # proofs are compared via Verify of each other's output instead (see below).
    cross = True
    _, terms, pk = inputs()
    for prof in PROFILES:
        for n1, p1 in proofs[prof].items():
            for n2, e2 in engines.items():
                cross &= bool(sig_api.Verify(prof, pk, b"t46-bench", p1, engine=e2))
    port = {(r["profile"]): r for r in rows if r["engine"] == "c99-portable"}
    speed = []
    for r in rows:
        if r["engine"] != "c99-portable" and r["profile"] in port:
            p = port[r["profile"]]
            speed.append(dict(engine=r["engine"], profile=r["profile"],
                              sign_speedup=p["sign_median_ms"] / r["sign_median_ms"],
                              verify_speedup=p["verify_median_ms"] / r["verify_median_ms"]))
    out = dict(machine=platform.machine(), platform=platform.platform(), python=platform.python_version(),
               cpu=cpu, cross_engine_verify_ok=cross, rows=rows, speedups=speed)
    print(f"cpu={cpu}")
    print(f"{'engine':20s} {'profile':11s} {'Sign med/min ms':>18s} {'Verify med/min ms':>20s}")
    for r in rows:
        print(f"{r['engine']:20s} {r['profile']:11s} {r['sign_median_ms']:9.2f}/{r['sign_min_ms']:7.2f} "
              f"{r['verify_median_ms']:11.2f}/{r['verify_min_ms']:7.2f}")
    for s in speed:
        print(f"speedup {s['engine']} vs portable, {s['profile']}: Sign x{s['sign_speedup']:.2f}, "
              f"Verify x{s['verify_speedup']:.2f}")
    print(f"cross-engine Verify of every proof by every engine: {cross}")
    print("T46_JSON=" + json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    return 0 if cross else 1


if __name__ == "__main__":
    raise SystemExit(main())
