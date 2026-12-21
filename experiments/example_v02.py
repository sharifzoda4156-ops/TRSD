"""
T20: TRSD v0.2 open synthetic examples, TRS2 serialization, and forward timing benchmarks
in the pure-cubic corridor (n = 8, 9, 10 over GF(16) and GF(251)).

Requirements: Python >= 3.10 standard library only.

Run:
    python3 -m experiments.example_v02
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Dict, List, Tuple

from src.trsd_v02 import (
    check_corridor_v02,
    decode_trs2,
    encode_trs2,
    expand_v02,
    matches_v02,
    measure_from_seed_v02,
    sample_instance_v02,
    verify_trs2,
)


CORRIDOR_BENCH_POINTS: List[Tuple[int, int, int, int]] = [
    (16, 8, 16, 360),
    (251, 8, 16, 360),
    (16, 9, 18, 459),
    (251, 9, 18, 459),
    (16, 10, 20, 570),
    (251, 10, 20, 570),
]


def deterministic_seed_a(label: str) -> bytes:
    """Public synthetic 32-byte seed_A derived from a readable label."""
    return hashlib.sha256(label.encode("ascii")).digest()


def build_public_fixture_record(
    n: int, q: int, R: int, m: int, label: str, witness_seed: int
) -> Dict[str, object]:
    seed_a = deterministic_seed_a(label)
    terms, tensor, y = sample_instance_v02(n, q, R, m, seed_a, witness_seed)
    blob = encode_trs2(n, q, R, m, seed_a, y, terms)
    assert verify_trs2(blob)
    check = check_corridor_v02(n, q, R, m) if n >= 8 else None
    return {
        "model": "TRSD-v0.2",
        "note": "Public synthetic test vector only (includes witness).",
        "label": label,
        "q": q,
        "n": n,
        "R": R,
        "m": m,
        "witness_seed": witness_seed,
        "seed_a_hex": seed_a.hex(),
        "corridor_valid": check.valid if check is not None else False,
        "y": y,
        "terms": terms,
        "tensor_sha256": hashlib.sha256(bytes(tensor) if q <= 255 else str(tensor).encode()).hexdigest(),
        "trs2_bytes": len(blob),
        "trs2_hex": blob.hex(),
    }


def benchmark_corridor(repeats: int = 3) -> Tuple[str, List[Dict[str, object]]]:
    lines: List[str] = []
    lines.append("T20: TRSD v0.2 Pure-Cubic Corridor Benchmarks (stdlib SHAKE-256 XOF + TRS2)")
    lines.append("=" * 96)
    hdr = (
        f"{'q':>3} {'n':>2} {'R':>2} {'m':>3} {'valid':<5} | "
        f"{'instB':>5} {'witB':>4} {'TRS2B':>5} {'A_KB':>6} | "
        f"{'expand_ms':>9} {'meas_ms':>8} {'verify_ms':>9}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    rows: List[Dict[str, object]] = []
    for q, n, R, m in CORRIDOR_BENCH_POINTS:
        chk = check_corridor_v02(n, q, R, m, sec_bits=128, quantum_kernel=True)
        assert chk.valid, f"Corridor point failed check: {chk.violations}"
        seed_a = deterministic_seed_a(f"TRSD-v0.2-public-{q}-{n}-{R}-{m}")
        terms, tensor, y = sample_instance_v02(n, q, R, m, seed_a, witness_seed=2026)
        blob = encode_trs2(n, q, R, m, seed_a, y, terms)
        assert matches_v02(n, q, R, m, seed_a, y, terms)
        assert decode_trs2(blob)["y"] == y

        t0 = time.perf_counter()
        for _ in range(repeats):
            t_exp = expand_v02(n, q, terms)
        expand_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        assert t_exp == tensor

        t0 = time.perf_counter()
        for _ in range(repeats):
            y_chk = measure_from_seed_v02(n, q, m, seed_a, tensor)
        meas_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        assert y_chk == y

        t0 = time.perf_counter()
        for _ in range(repeats):
            ok = verify_trs2(blob)
        verify_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        assert ok

        w_bits = (q - 1).bit_length()
        inst_b = 32 + math.ceil(m * w_bits / 8)
        wit_b = math.ceil(3 * R * n * w_bits / 8)
        a_kb = math.ceil(m * (n**3) * w_bits / 8) / 1024.0

        lines.append(
            f"{q:>3} {n:>2} {R:>2} {m:>3} {str(chk.valid):<5} | "
            f"{inst_b:>5d} {wit_b:>4d} {len(blob):>5d} {a_kb:>6.1f} | "
            f"{expand_ms:>9.2f} {meas_ms:>8.2f} {verify_ms:>9.2f}"
        )
        rows.append(
            {
                "q": q,
                "n": n,
                "R": R,
                "m": m,
                "valid": chk.valid,
                "inst_bytes": inst_b,
                "witness_bytes": wit_b,
                "trs2_bytes": len(blob),
                "explicit_a_kb": round(a_kb, 1),
                "expand_ms": round(expand_ms, 2),
                "measure_ms": round(meas_ms, 2),
                "verify_ms": round(verify_ms, 2),
            }
        )
    return "\n".join(lines) + "\n", rows


def write_open_fixtures() -> None:
    os.makedirs("results", exist_ok=True)
    # Minimal n=8 corridor open vectors (GF(16) and GF(251)) plus tiny cross-check vectors
    gf16_small = build_public_fixture_record(2, 16, 2, 3, "TRSD-v0.2-small-gf16", witness_seed=2026)
    gf16_corr = build_public_fixture_record(8, 16, 16, 360, "TRSD-v0.2-public-16-8-16-360", witness_seed=2026)
    with open("results/example_v02_gf16.json", "w") as fh:
        json.dump({"small_cross_check": gf16_small, "corridor_n8": gf16_corr}, fh, indent=1)

    gf251_small = build_public_fixture_record(2, 251, 2, 3, "TRSD-v0.2-small-gf251", witness_seed=2026)
    gf251_corr = build_public_fixture_record(8, 251, 16, 360, "TRSD-v0.2-public-251-8-16-360", witness_seed=2026)
    with open("results/example_v02_gf251.json", "w") as fh:
        json.dump({"small_cross_check": gf251_small, "corridor_n8": gf251_corr}, fh, indent=1)


def main() -> int:
    report, _ = benchmark_corridor(repeats=3)
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
