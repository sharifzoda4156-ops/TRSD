"""
Stage 7 (T31): Reproducible Multi-Backend Benchmarks for TRSD v0.2 TZK2
across `python-stdlib`, `c99-portable` (bitsliced CT), and `c99-aesni-pclmul` (AES-NI + PCLMULQDQ + AVX2)
for all three TZK2 profiles (`tzk2-fast`, `tzk2-small`, `tzk2-compact`) on `(GF(16), n=8, R=16, m=360)`.

Run:
    python3 -m experiments.t31_stage7_benchmarks
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Dict, List

from experiments.t29_tzk2_one_tree_bavc import load_gf16_fixtures
from experiments.t30_c99_aesni_ct_engine import (
    build_tzk2_c_engines,
    detect_cpu_features,
    static_constant_time_audit,
)
from src.trsd_zk_v2 import (
    TZK2_PROFILE_COMPACT,
    TZK2_PROFILE_FAST,
    TZK2_PROFILE_SMALL,
    parse_proof_v2,
    prove_trsd_v02_gf16_v2,
    verify_trsd_v02_gf16_v2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_TXT = REPO_ROOT / "results" / "t31_stage7_benchmarks.txt"
OUT_JSON = REPO_ROOT / "results" / "t31_stage7_benchmarks.json"


def _salt_for(run_idx: int) -> bytes:
    """Deterministic public salt schedule (reproducible across runs/machines)."""
    return bytes(((run_idx * 37 + j * 13 + 7) & 0xFF) for j in range(16))


def run_t31_benchmarks() -> str:
    cpu = detect_cpu_features()
    gcc = shutil.which("gcc")
    gcc_ver = "not installed"
    if gcc:
        gcc_ver = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0].strip()

    engines = build_tzk2_c_engines(force=False)
    eng_port = engines["c99-portable"]
    eng_hw = engines["c99-aesni-pclmul"]

    fixtures = load_gf16_fixtures()
    cor = fixtures["corridor_n8"]
    n, R, m = cor["n"], cor["R"], cor["m"]
    seed_a = bytes.fromhex(cor["seed_a_hex"])
    y = cor["y"]
    terms = cor["terms"]
    msg = b"TRSD-v0.2-T31-STAGE7-BENCHMARK"
    salt0 = _salt_for(0)

    profiles = [
        (TZK2_PROFILE_FAST, 1, 5, 30),
        (TZK2_PROFILE_SMALL, 1, 3, 15),
        (TZK2_PROFILE_COMPACT, 1, 2, 5),
    ]

    summary_rows: List[Dict[str, object]] = []
    lines: List[str] = []
    lines.append("=" * 96)
    lines.append("TRSD v0.2 — Stage 7 (T31): Final Reproducible Multi-Backend Benchmarks for TZK2")
    lines.append("=" * 96)
    lines.append(f"Fixture:  corridor_n8 (GF(16), n={n}, R={R}, m={m}, pk=212 B, wit=192 B)")
    lines.append(f"Python:   {sys.version.splitlines()[0]}")
    lines.append(f"GCC:      {gcc_ver}")
    lines.append(
        f"CPU:      {cpu['model']} ({cpu['arch']}; "
        f"aes={cpu['has_aes']}, pclmulqdq={cpu['has_pclmul']}, avx2={cpu['has_avx2']})"
    )
    lines.append("Salt schedule: deterministic `_salt_for(r)` = [(r*37 + j*13 + 7) & 0xFF for j in 0..15]")
    lines.append("")
    lines.append(
        f"{'Profile':13s} | {'Size':>6s} | {'ROM/QROM':>13s} | {'python-stdlib':>18s} | "
        f"{'c99-portable (CT)':>18s} | {'c99-aesni-pclmul':>18s} | {'3-way==' :>7s}"
    )
    lines.append("-" * 96)

    for prof, reps_py, reps_pt, reps_hw in profiles:
        sb = prof.soundness_bits()
        print(f"[T31] Benchmarking {prof.name} (L_tot={prof.total_leaves})...", flush=True)

        # 1. Pure Python stdlib (1 exact run on salt0; for compact run prove and cross-verify in C99
        # to keep total single-script runtime comfortably under 8 minutes)
        py_p_list: List[float] = []
        py_v_list: List[float] = []
        pf_py = b""
        run_py_verify = prof.name != "tzk2-compact"
        for r in range(reps_py):
            sr = _salt_for(r)
            t0 = time.perf_counter()
            pf = prove_trsd_v02_gf16_v2(n, R, m, seed_a, y, terms, msg, profile=prof.name, salt=sr)
            t1 = time.perf_counter()
            if r == 0:
                pf_py = pf
            py_p_list.append(1000.0 * (t1 - t0))
            if run_py_verify:
                ok = verify_trsd_v02_gf16_v2(n, R, m, seed_a, y, msg, pf)
                t2 = time.perf_counter()
                assert ok
                py_v_list.append(1000.0 * (t2 - t1))

        # 2. C99 portable (bitsliced constant-time)
        pt_p_list: List[float] = []
        pt_v_list: List[float] = []
        pf_pt = b""
        if eng_port is not None:
            for r in range(reps_pt):
                sr = _salt_for(r)
                t0 = time.perf_counter()
                pf = eng_port.prove(n, R, m, seed_a, y, terms, msg, profile=prof.name, salt=sr)
                t1 = time.perf_counter()
                ok = eng_port.verify(n, R, m, seed_a, y, msg, pf)
                t2 = time.perf_counter()
                assert ok
                if r == 0:
                    pf_pt = pf
                pt_p_list.append(1000.0 * (t1 - t0))
                pt_v_list.append(1000.0 * (t2 - t1))

        # 3. C99 AES-NI + PCLMULQDQ + AVX2
        hw_p_list: List[float] = []
        hw_v_list: List[float] = []
        ctrs_hw: List[int] = []
        pf_hw = b""
        if eng_hw is not None:
            _ = eng_hw.prove(n, R, m, seed_a, y, terms, msg, profile=prof.name, salt=salt0)
            for r in range(reps_hw):
                sr = _salt_for(r)
                t0 = time.perf_counter()
                pf = eng_hw.prove(n, R, m, seed_a, y, terms, msg, profile=prof.name, salt=sr)
                t1 = time.perf_counter()
                ok = eng_hw.verify(n, R, m, seed_a, y, msg, pf)
                t2 = time.perf_counter()
                assert ok
                if r == 0:
                    pf_hw = pf
                ctrs_hw.append(int(parse_proof_v2(pf, n, R)["ctr"]))
                hw_p_list.append(1000.0 * (t1 - t0))
                hw_v_list.append(1000.0 * (t2 - t1))

        bit_exact_3way = (
            (pf_pt == pf_py if eng_port is not None else True)
            and (pf_hw == pf_py if eng_hw is not None else True)
        )
        assert bit_exact_3way, f"3-way bit-exact mismatch on {prof.name}"

        py_p_med = statistics.median(py_p_list)
        py_v_med = statistics.median(py_v_list) if py_v_list else None
        pt_p_med = statistics.median(pt_p_list) if pt_p_list else None
        pt_v_med = statistics.median(pt_v_list) if pt_v_list else None
        hw_p_med = statistics.median(hw_p_list) if hw_p_list else None
        hw_v_med = statistics.median(hw_v_list) if hw_v_list else None
        hw_p_min = min(hw_p_list) if hw_p_list else None
        hw_v_min = min(hw_v_list) if hw_v_list else None

        py_s = f"{py_p_med:7.1f}/{py_v_med:7.1f}" if py_v_med is not None else f"{py_p_med:7.1f}/ (C-ver)"
        pt_s = f"{pt_p_med:7.2f}/{pt_v_med:7.2f}" if pt_p_med is not None and pt_v_med is not None else "N/A"
        hw_s = f"{hw_p_med:7.2f}/{hw_v_med:7.2f}" if hw_p_med is not None and hw_v_med is not None else "N/A"
        row_line = (
            f"{prof.name:13s} | {len(pf_py):5d}B | "
            f"{sb['round2_delta_rom_bits']:5.2f}/{sb['round2_delta_qrom_bits']:5.2f}b | "
            f"{py_s:>15s} ms | {pt_s:>15s} ms | {hw_s:>15s} ms | {str(bit_exact_3way):>7s}"
        )
        lines.append(row_line)
        print(f"  done: {row_line}", flush=True)

        summary_rows.append(
            {
                "profile": prof.name,
                "profile_id": prof.profile_id,
                "tau": prof.tau,
                "depths": list(prof.depths),
                "w_grind": prof.w_grind,
                "t_open": prof.t_open,
                "total_leaves": prof.total_leaves,
                "proof_bytes": len(pf_py),
                "pk_bytes": 212,
                "pk_plus_sig_bytes": 212 + len(pf_py),
                "soundness_bits": sb,
                "bit_exact_3way": bit_exact_3way,
                "reps": {"python_stdlib": reps_py, "c99_portable": reps_pt, "c99_aesni_pclmul": reps_hw},
                "python_stdlib_ms": {
                    "prove_median": round(py_p_med, 2),
                    "verify_median": round(py_v_med, 2) if py_v_med is not None else None,
                },
                "c99_portable_ms": (
                    {"prove_median": round(pt_p_med, 2), "verify_median": round(pt_v_med, 2)}
                    if pt_p_med is not None and pt_v_med is not None
                    else None
                ),
                "c99_aesni_pclmul_ms": (
                    {
                        "prove_min": round(hw_p_min, 2),
                        "prove_median": round(hw_p_med, 2),
                        "verify_min": round(hw_v_min, 2),
                        "verify_median": round(hw_v_med, 2),
                        "ctr_median": statistics.median(ctrs_hw),
                    }
                    if hw_p_med is not None and hw_v_med is not None and hw_p_min is not None and hw_v_min is not None
                    else None
                ),
            }
        )

    lines.append("")
    lines.append("Detailed c99-aesni-pclmul min/median & speedup vs python-stdlib:")
    for row in summary_rows:
        hw = row["c99_aesni_pclmul_ms"]
        py = row["python_stdlib_ms"]
        if hw:
            sp_p = py["prove_median"] / hw["prove_median"]
            sp_v_str = (
                f"{py['verify_median'] / hw['verify_median']:6.0f}x vs py"
                if py["verify_median"] is not None
                else "  C99 cross-ver"
            )
            lines.append(
                f"  {row['profile']:13s} ({row['reps']['c99_aesni_pclmul']:2d} salts): "
                f"prove min={hw['prove_min']:6.2f} med={hw['prove_median']:6.2f} ms ({sp_p:6.0f}x vs py) | "
                f"verify min={hw['verify_min']:6.2f} med={hw['verify_median']:6.2f} ms ({sp_v_str}) | "
                f"ctr_med={hw['ctr_median']:.0f}"
            )

    audit = static_constant_time_audit()
    assert audit["all_passed"]
    lines.append("")
    lines.append(f"Static constant-time audit (`c_accel/trsd_tzk2.c`): ALL PASS ({len(audit['checks'])}/{len(audit['checks'])})")

    report = "\n".join(lines) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "python": sys.version.splitlines()[0],
                "gcc": gcc_ver,
                "cpu": cpu,
                "fixture": {"name": "corridor_n8", "q": 16, "n": n, "R": R, "m": m, "pk_bytes": 212},
                "ct_static_audit": audit,
                "profiles": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(run_t31_benchmarks(), end="")
