"""
T25: Benchmarks and end-to-end verification of the stdlib Direct Degree-3 VOLEitH
NIZK prototype (`src/trsd_zk_proto.py`) on open TRSD v0.2 GF(16) fixtures.

Measures real serialized proof bytes (header, masked witness, VOLE corrections,
GGM co-paths + leaf commitments), prove/verify wall-clock time on pure Python 3.12,
and negative tamper/soundness checks.

Run:
    python3 -m experiments.t25_zk_prototype_bench
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import List

from src.trsd_zk_proto import (
    parse_proof,
    prove_trsd_v02_gf16,
    verify_trsd_v02_gf16,
)


def format_report() -> str:
    root = Path(__file__).resolve().parent.parent
    doc = json.loads((root / "results" / "example_v02_gf16.json").read_text(encoding="utf-8"))
    msg = b"TRSD-v0.2 Stage 5 T25 open synthetic benchmark message"
    salt = bytes(range(16))

    lines: List[str] = []
    lines.append("T25: Direct Degree-3 VOLEitH Prototype (TZK1) Benchmarks on TRSD v0.2 GF(16)")
    lines.append("=" * 94)
    hdr = (
        f"{'Fixture':<20} {'Prof':<6} | {'Total_B':>7} {'Hdr':>4} {'Wit':>4} {'Corr':>5} {'GGM':>5} | "
        f"{'Prove_ms':>9} {'Verify_ms':>9} | {'OK':<5}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for label, key in [("small (n=2,R=2,m=3)", "small_cross_check"), ("corridor (8,16,360)", "corridor_n8")]:
        e = doc[key]
        seed_a = bytes.fromhex(e["seed_a_hex"])
        for prof in ("fast", "small"):
            t0 = time.perf_counter()
            proof = prove_trsd_v02_gf16(
                e["n"], e["R"], e["m"], seed_a, e["y"], e["terms"], msg, profile=prof, salt=salt
            )
            t_prove = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            ok = verify_trsd_v02_gf16(e["n"], e["R"], e["m"], seed_a, e["y"], msg, proof)
            t_verify = (time.perf_counter() - t1) * 1000.0

            info = parse_proof(proof, e["n"], e["R"])
            lines.append(
                f"{label:<20} {prof:<6} | {info['total_bytes']:>7} {info['header_bytes']:>4} "
                f"{info['wit_bytes']:>4} {info['corr_bytes']:>5} {info['openings_bytes_len']:>5} | "
                f"{t_prove:>9.1f} {t_verify:>9.1f} | {str(ok):<5}"
            )

    # Negative tamper & invalid-witness sanity checks on corridor_n8 (fast profile)
    c = doc["corridor_n8"]
    seed_a = bytes.fromhex(c["seed_a_hex"])
    proof = prove_trsd_v02_gf16(
        c["n"], c["R"], c["m"], seed_a, c["y"], c["terms"], msg, profile="fast", salt=salt
    )
    bad_msg = verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg + b"!", proof)
    bad_y = list(c["y"])
    bad_y[0] ^= 1
    bad_y_ok = verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, bad_y, msg, proof)
    bad_proof = bytearray(proof)
    bad_proof[125] ^= 0x01
    bad_proof_ok = verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, bytes(bad_proof))
    bad_terms = [[list(v) for v in tr] for tr in c["terms"]]
    bad_terms[0][0][0] ^= 1
    forged = prove_trsd_v02_gf16(
        c["n"], c["R"], c["m"], seed_a, c["y"], bad_terms, msg, profile="fast", salt=salt
    )
    forged_ok = verify_trsd_v02_gf16(c["n"], c["R"], c["m"], seed_a, c["y"], msg, forged)

    lines.append("\nNegative checks on corridor (n=8, R=16, m=360, profile=fast):")
    lines.append(f"  wrong message accepted : {bad_msg}")
    lines.append(f"  tampered y accepted    : {bad_y_ok}")
    lines.append(f"  1-bit proof flip ok    : {bad_proof_ok}")
    lines.append(f"  invalid witness proof  : {forged_ok}")
    return "\n".join(lines) + "\n"


def main() -> int:
    print(format_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
