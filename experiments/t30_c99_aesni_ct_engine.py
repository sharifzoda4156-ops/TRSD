"""
Stage 7 (T30): Full C99 Constant-Time TZK2 Engine (AES-128-CTR/MMO + AES-NI/PCLMULQDQ/AVX2),
Bit-for-Bit Cross-Backend Verification, Speed Benchmarks, and Basic Constant-Time Audit.

Run:
    python3 -m experiments.t30_c99_aesni_ct_engine
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from experiments.t29_tzk2_one_tree_bavc import load_gf16_fixtures
from src.trsd_v02 import sample_instance_v02
from src.trsd_zk_v2 import (
    TZK2CEngine,
    TZK2_PROFILE_COMPACT,
    TZK2_PROFILE_FAST,
    TZK2_PROFILE_SMALL,
    aes128_encrypt_block,
    load_tzk2_c_engine,
    prove_trsd_v02_gf16_v2,
    verify_trsd_v02_gf16_v2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
C_SRC = REPO_ROOT / "c_accel" / "trsd_tzk2.c"
SO_PORTABLE = REPO_ROOT / "c_accel" / "libtrsd_tzk2_portable.so"
SO_AESNI = REPO_ROOT / "c_accel" / "libtrsd_tzk2_aesni.so"
SO_ARM64 = REPO_ROOT / "c_accel" / "libtrsd_tzk2_arm64.so"
RESULT_PATH = REPO_ROOT / "results" / "t30_c99_aesni_ct_engine.txt"

FIPS197_KATS: Tuple[Tuple[str, str, str], ...] = (
    # FIPS 197 Appendix B
    (
        "2b7e151628aed2a6abf7158809cf4f3c",
        "3243f6a8885a308d313198a2e0370734",
        "3925841d02dc09fbdc118597196a0b32",
    ),
    # FIPS 197 Appendix C.1
    (
        "000102030405060708090a0b0c0d0e0f",
        "00112233445566778899aabbccddeeff",
        "69c4e0d86a7b0430d8cdb78070b4c55a",
    ),
)


def detect_cpu_features() -> Dict[str, object]:
    arch = platform.machine()
    flags: set[str] = set()
    model = platform.processor() or arch
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            low = line.lower()
            if low.startswith("model name") and ":" in line:
                model = line.split(":", 1)[1].strip()
            if (low.startswith("flags") or low.startswith("features")) and ":" in line:
                flags.update(line.split(":", 1)[1].strip().split())
    return {
        "arch": arch,
        "model": model,
        "has_aes": "aes" in flags,
        "has_pclmul": "pclmulqdq" in flags,
        "has_avx2": "avx2" in flags,
        "has_arm64_crypto": (arch in ("aarch64", "arm64") and "aes" in flags and "pmull" in flags),
    }


def build_tzk2_c_engines(force: bool = False) -> Dict[str, Optional[TZK2CEngine]]:
    """
    Build optional C99 portable, x86_64 AES-NI/PCLMULQDQ/AVX2, and ARM64 Crypto shared libraries.
    Returns None entries cleanly if `gcc` is absent or CPU flags are unavailable.
    """
    out: Dict[str, Optional[TZK2CEngine]] = {
        "c99-portable": None,
        "c99-aesni-pclmul": None,
        "c99-arm64-crypto": None,
    }
    gcc = shutil.which("gcc")
    if gcc is None or not C_SRC.is_file():
        return out

    cpu = detect_cpu_features()
    portable_flags: List[str] = []
    if cpu["arch"] in ("aarch64", "arm64"):
        portable_flags.append("-march=armv8-a+nocrypto")

    if force or not SO_PORTABLE.is_file() or SO_PORTABLE.stat().st_mtime < C_SRC.stat().st_mtime:
        subprocess.check_call(
            [
                gcc,
                "-O3",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                *portable_flags,
                "-shared",
                "-fPIC",
                str(C_SRC),
                "-o",
                str(SO_PORTABLE),
            ]
        )
    out["c99-portable"] = load_tzk2_c_engine(str(SO_PORTABLE))

    if cpu["arch"] in ("x86_64", "AMD64") and cpu["has_aes"] and cpu["has_pclmul"]:
        extra = ["-maes", "-mpclmul", "-msse4.1"]
        if cpu["has_avx2"]:
            extra.append("-mavx2")
        if force or not SO_AESNI.is_file() or SO_AESNI.stat().st_mtime < C_SRC.stat().st_mtime:
            subprocess.check_call(
                [
                    gcc,
                    "-O3",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *extra,
                    "-shared",
                    "-fPIC",
                    str(C_SRC),
                    "-o",
                    str(SO_AESNI),
                ]
            )
        out["c99-aesni-pclmul"] = load_tzk2_c_engine(str(SO_AESNI))

    if cpu["has_arm64_crypto"]:
        if force or not SO_ARM64.is_file() or SO_ARM64.stat().st_mtime < C_SRC.stat().st_mtime:
            subprocess.check_call(
                [
                    gcc,
                    "-O3",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-march=armv8-a+crypto",
                    "-shared",
                    "-fPIC",
                    str(C_SRC),
                    "-o",
                    str(SO_ARM64),
                ]
            )
        out["c99-arm64-crypto"] = load_tzk2_c_engine(str(SO_ARM64))

    return out


def static_constant_time_audit(c_source_path: Path = C_SRC) -> Dict[str, object]:
    """
    Static source-level audit of `c_accel/trsd_tzk2.c` checking absence of S-box/T-tables,
    presence of bitsliced CT AES-128, branchless GF(16) embedding, unconditional deg-3
    prover contraction, and volatile zeroization of secret buffers.
    """
    src = c_source_path.read_text(encoding="utf-8")

    # Extract prover_deg3_coeffs_ct body to verify absence of early zero-skip branches
    m_deg3 = re.search(
        r"static int prover_deg3_coeffs_ct\b.*?^\}",
        src,
        flags=re.MULTILINE | re.DOTALL,
    )
    deg3_body = m_deg3.group(0) if m_deg3 else ""
    # Strip allocation check `if (!M_V ...)` when counting conditional branches in math loops
    deg3_math = deg3_body.split("gf128_t A0 =", 1)[-1] if "gf128_t A0 =" in deg3_body else ""
    deg3_has_if = bool(re.search(r"\bif\s*\(", deg3_math))

    # Extract assemble_ext_vector_ct body
    m_asm = re.search(
        r"static void assemble_ext_vector_ct\b.*?^\}",
        src,
        flags=re.MULTILINE | re.DOTALL,
    )
    asm_body = m_asm.group(0) if m_asm else ""
    asm_has_if = bool(re.search(r"\bif\s*\(", asm_body))

    # Verify zero static/const 256-entry S-box / T-table lookup arrays in C source
    has_256_table = bool(re.search(r"\b(static|const)\b[^;{}\n]*\[\s*256\s*\]", src))
    has_sbox_array = bool(re.search(r"(SBOX|sbox_tbl|TE0|TD0)\s*\[", src, flags=re.IGNORECASE))

    checks = {
        "zero_256_byte_lookup_tables": not has_256_table,
        "zero_sbox_or_ttable_arrays": not has_sbox_array,
        "has_bitsliced_boyar_peralta_sbox": "static void bs_sbox(" in src,
        "has_ct_subword_in_key_schedule": "bs_subword_ct(" in src,
        "has_branchless_ct_gf16_emb": "static inline gf128_t ct_gf16_emb(" in src,
        "has_branchless_assemble_ext_vector": bool(asm_body) and not asm_has_if,
        "has_unconditional_prover_deg3": bool(deg3_body) and not deg3_has_if,
        "has_volatile_ct_memzero": "volatile uint64_t *pw" in src and "ct_memzero(root_seed" in src,
        "zeroizes_tree_and_vole_buffers": (
            "ct_memzero(tree_nodes" in src
            and "ct_memzero(v_planes" in src
            and "ct_memzero(V_ext" in src
            and "ct_memzero(aes_ctxs" in src
        ),
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
    }


def runtime_timing_uniformity_check(
    eng: TZK2CEngine, n: int = 8, R: int = 16, m: int = 360, trials: int = 20
) -> Dict[str, object]:
    """
    Basic runtime timing sanity check comparing sparse (low-weight) vs dense random witnesses.
    NOTE: Grinding depends on public h2 (exponentially distributed ctr), which adds natural
    variance independent of the secret witness. This check verifies that no gross witness-
    sparsity timing gap exists; formal leakage verification still requires dudect/valgrind.
    """
    seed_a = bytes(range(32))
    terms_dense, _, y_dense = sample_instance_v02(n, 16, R, m, seed_a, 7701)
    # Sparse valid witness: zero tensor (terms = all zeros => x = 0, y = 0)
    terms_zero = [[[0] * n, [0] * n, [0] * n] for _ in range(R)]
    y_zero = [0] * m
    msg = b"TRSD-v0.2-T30-CT-SANITY"

    t_dense: List[float] = []
    t_zero: List[float] = []
    for k in range(trials):
        salt = bytes([(k * 29 + j * 7) & 0xFF for j in range(16)])
        # Interleave runs to mitigate thermal/frequency drift
        t0 = time.perf_counter()
        pf_d = eng.prove(n, R, m, seed_a, y_dense, terms_dense, msg, profile="tzk2-fast", salt=salt)
        t1 = time.perf_counter()
        pf_z = eng.prove(n, R, m, seed_a, y_zero, terms_zero, msg, profile="tzk2-fast", salt=salt)
        t2 = time.perf_counter()
        assert eng.verify(n, R, m, seed_a, y_dense, msg, pf_d)
        assert eng.verify(n, R, m, seed_a, y_zero, msg, pf_z)
        t_dense.append(1000.0 * (t1 - t0))
        t_zero.append(1000.0 * (t2 - t1))

    med_dense = statistics.median(t_dense)
    med_zero = statistics.median(t_zero)
    rel_diff = abs(med_dense - med_zero) / max(med_dense, med_zero)
    return {
        "trials": trials,
        "median_dense_ms": med_dense,
        "median_zero_ms": med_zero,
        "relative_median_diff": rel_diff,
    }


def run_t30() -> str:
    cpu = detect_cpu_features()
    gcc = shutil.which("gcc")
    gcc_ver = "not installed"
    if gcc:
        gcc_ver = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0].strip()

    engines = build_tzk2_c_engines(force=True)
    eng_port = engines["c99-portable"]
    eng_hw = engines["c99-aesni-pclmul"]

    lines: List[str] = []
    lines.append("=" * 84)
    lines.append("TRSD v0.2 — Stage 7 (T30): Full Constant-Time C99 TZK2 Engine (AES-CTR/AES-NI)")
    lines.append("=" * 84)
    lines.append(f"Python:   {sys.version.splitlines()[0]}")
    lines.append(f"GCC:      {gcc_ver}")
    lines.append(
        f"CPU:      {cpu['model']} ({cpu['arch']}; "
        f"aes={cpu['has_aes']}, pclmulqdq={cpu['has_pclmul']}, avx2={cpu['has_avx2']})"
    )
    lines.append("")

    # 1. FIPS 197 AES-128 KATs
    lines.append("1. FIPS 197 AES-128 Known-Answer Tests (Appendix B & C.1)")
    lines.append("-" * 84)
    for idx, (k_hex, p_hex, exp_hex) in enumerate(FIPS197_KATS, start=1):
        k_b = bytes.fromhex(k_hex)
        p_b = bytes.fromhex(p_hex)
        py_ct = aes128_encrypt_block(k_b, p_b).hex()
        assert py_ct == exp_hex, f"Python KAT{idx} mismatch"
        pt_ok = eng_port.aes128_encrypt_block(k_b, p_b).hex() == exp_hex if eng_port else None
        hw_ok = eng_hw.aes128_encrypt_block(k_b, p_b).hex() == exp_hex if eng_hw else None
        assert pt_ok in (True, None) and hw_ok in (True, None)
        lines.append(
            f"  KAT-{idx}: python-stdlib=OK | c99-portable={pt_ok} | c99-aesni-pclmul={hw_ok}"
        )
    lines.append("")

    # 2. Bit-for-bit identity across all 3 backends
    fixtures = load_gf16_fixtures()
    cor = fixtures["corridor_n8"]
    small = fixtures["small_cross_check"]
    seed_a = bytes.fromhex(cor["seed_a_hex"])
    seed_s = bytes.fromhex(small["seed_a_hex"])
    salt = bytes(range(16))
    msg = b"TRSD-v0.2-T30-BIT-EXACT"

    lines.append("2. Cross-Backend Bit-for-Bit Proof Identity (same salt)")
    lines.append("-" * 84)
    # Small instance: 3-way check on tzk2-fast
    pf_s_py = prove_trsd_v02_gf16_v2(
        small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
        profile="tzk2-fast", salt=salt,
    )
    pf_s_pt = eng_port.prove(
        small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
        profile="tzk2-fast", salt=salt,
    ) if eng_port else None
    pf_s_hw = eng_hw.prove(
        small["n"], small["R"], small["m"], seed_s, small["y"], small["terms"], msg,
        profile="tzk2-fast", salt=salt,
    ) if eng_hw else None
    if pf_s_pt is not None:
        assert pf_s_py == pf_s_pt
    if pf_s_hw is not None:
        assert pf_s_py == pf_s_hw
    lines.append(
        f"  small_cross_check (4,4,36) tzk2-fast ({len(pf_s_py)} B): "
        f"py==port={pf_s_py == pf_s_pt}, py==aesni={pf_s_py == pf_s_hw}"
    )

    # Corridor (8,16,360): 3-way on tzk2-fast; port==aesni on all 3 profiles
    t0_py = time.perf_counter()
    pf_c_py = prove_trsd_v02_gf16_v2(
        cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
        profile="tzk2-fast", salt=salt,
    )
    t1_py = time.perf_counter()
    ok_c_py = verify_trsd_v02_gf16_v2(
        cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, pf_c_py
    )
    t2_py = time.perf_counter()
    assert ok_c_py
    py_fast_p_ms = 1000.0 * (t1_py - t0_py)
    py_fast_v_ms = 1000.0 * (t2_py - t1_py)

    for prof in (TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL, TZK2_PROFILE_COMPACT):
        pf_pt = eng_port.prove(
            cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
            profile=prof.name, salt=salt,
        ) if eng_port else None
        pf_hw = eng_hw.prove(
            cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
            profile=prof.name, salt=salt,
        ) if eng_hw else None
        if pf_pt is not None and pf_hw is not None:
            assert pf_pt == pf_hw
            assert eng_port.verify(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, pf_hw)
            assert eng_hw.verify(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, pf_pt)
        if prof.name == "tzk2-fast":
            if pf_pt is not None:
                assert pf_c_py == pf_pt
            if pf_hw is not None:
                assert pf_c_py == pf_hw
            lines.append(
                f"  corridor_n8 (8,16,360) {prof.name:12s} ({len(pf_c_py)} B): "
                f"py==port={pf_c_py == pf_pt}, py==aesni={pf_c_py == pf_hw}"
            )
        else:
            sz = len(pf_hw) if pf_hw is not None else prof.proof_size_bytes(8, 16)
            lines.append(
                f"  corridor_n8 (8,16,360) {prof.name:12s} ({sz} B): "
                f"port==aesni={pf_pt == pf_hw} (cross-verified OK)"
            )
    lines.append("")

    # 3. Performance benchmarks on corridor (GF(16), 8, 16, 360)
    lines.append("3. Corridor (GF(16), n=8, R=16, m=360) Benchmarks (median over multi-salt runs)")
    lines.append("-" * 84)
    lines.append(
        f"{'Profile':13s} | {'Size':>6s} | {'Python stdlib':>18s} | "
        f"{'C99 portable (CT)':>18s} | {'C99 AES-NI+PCLMUL':>20s}"
    )
    lines.append("-" * 84)

    for prof in (TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL, TZK2_PROFILE_COMPACT):
        sz = prof.proof_size_bytes(8, 16)
        py_col = f"{py_fast_p_ms:6.0f}/{py_fast_v_ms:6.0f} ms" if prof.name == "tzk2-fast" else "  (deferred T31)"

        port_col = "N/A"
        if eng_port is not None:
            reps_p = 3 if prof.name == "tzk2-fast" else (2 if prof.name == "tzk2-small" else 1)
            tp_p, tv_p = [], []
            for r in range(reps_p):
                s_r = bytes([(r * 31 + k) & 0xFF for k in range(16)])
                t0 = time.perf_counter()
                pf = eng_port.prove(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg, profile=prof.name, salt=s_r)
                t1 = time.perf_counter()
                assert eng_port.verify(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, pf)
                t2 = time.perf_counter()
                tp_p.append(1000.0 * (t1 - t0))
                tv_p.append(1000.0 * (t2 - t1))
            port_col = f"{statistics.median(tp_p):6.2f}/{statistics.median(tv_p):6.2f} ms"

        hw_col = "N/A"
        if eng_hw is not None:
            reps_h = 25 if prof.name == "tzk2-fast" else (11 if prof.name == "tzk2-small" else 5)
            tp_h, tv_h = [], []
            for r in range(reps_h):
                s_r = bytes([(r * 19 + k * 3) & 0xFF for k in range(16)])
                t0 = time.perf_counter()
                pf = eng_hw.prove(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg, profile=prof.name, salt=s_r)
                t1 = time.perf_counter()
                assert eng_hw.verify(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, pf)
                t2 = time.perf_counter()
                tp_h.append(1000.0 * (t1 - t0))
                tv_h.append(1000.0 * (t2 - t1))
            hw_col = f"{statistics.median(tp_h):6.2f}/{statistics.median(tv_h):6.2f} ms"

        lines.append(f"{prof.name:13s} | {sz:5d}B | {py_col:>18s} | {port_col:>18s} | {hw_col:>20s}")
    lines.append("")

    # 4. Constant-Time Audit (Static + Basic Runtime Sanity Check)
    lines.append("4. Constant-Time Audit (`c_accel/trsd_tzk2.c`)")
    lines.append("-" * 84)
    audit = static_constant_time_audit()
    for name, passed in audit["checks"].items():
        lines.append(f"  [static]  {name:40s}: {'PASS' if passed else 'FAIL'}")
    assert audit["all_passed"]

    if eng_hw is not None:
        rt = runtime_timing_uniformity_check(eng_hw, trials=20)
        lines.append(
            f"  [runtime] sparse vs dense witness ({rt['trials']} interleaved salts, tzk2-fast):"
        )
        lines.append(
            f"            dense median={rt['median_dense_ms']:.2f} ms, "
            f"zero-witness median={rt['median_zero_ms']:.2f} ms, "
            f"rel_diff={100.0 * rt['relative_median_diff']:.1f}%"
        )
        lines.append(
            "  [caveat]  Basic timing check only (grinding ctr adds public variance); formal "
            "side-channel evaluation (dudect / ctgrind / power SCA) remains out of scope."
        )

    report = "\n".join(lines) + "\n"
    RESULT_PATH.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(run_t30(), end="")
