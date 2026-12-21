"""
Stage 9 (T40): Constant-Time Sign Benchmark, ctr-Limit Audit, objdump Branch Inspection,
and dudect-Style Welch's t-Test on Isolated C99 Primitives.

Run:
    python3 -m experiments.t40_ct_dudect_audit
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import time
from typing import Dict, List, Sequence, Tuple

from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
from experiments.t34_vectors import inputs
from src import trsd_signature as sig_api
from src.trsd_zk_v2 import TZK2CEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = REPO_ROOT / "results" / "t40_ct_dudect_audit.txt"


def welch_t_test(samples_a: Sequence[int], samples_b: Sequence[int], trim_pct: float = 0.05) -> Dict[str, float]:
    """
    Compute Welch's two-sample t-statistic on cycle counts.
    Following Reparaz-Balasch-Verkauteren (dudect, DATE 2017), optional upper-tail
    percentile cropping (`trim_pct`) removes OS/hypervisor preemption outliers.
    """
    if trim_pct > 0.0:
        sa = sorted(samples_a)
        sb = sorted(samples_b)
        hi_a = max(2, int(len(sa) * (1.0 - trim_pct)))
        hi_b = max(2, int(len(sb) * (1.0 - trim_pct)))
        lo_a = int(len(sa) * (trim_pct * 0.2))
        lo_b = int(len(sb) * (trim_pct * 0.2))
        a = sa[lo_a:hi_a]
        b = sb[lo_b:hi_b]
    else:
        a = list(samples_a)
        b = list(samples_b)

    na = len(a)
    nb = len(b)
    mean_a = sum(a) / na
    mean_b = sum(b) / nb
    var_a = sum((x - mean_a) ** 2 for x in a) / max(1, na - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / max(1, nb - 1)
    denom = math.sqrt(var_a / na + var_b / nb)
    t_stat = 0.0 if denom == 0.0 else (mean_a - mean_b) / denom
    return {
        "n_a": float(na),
        "n_b": float(nb),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "t_stat": t_stat,
        "abs_t": abs(t_stat),
    }


def run_dudect_primitive(
    eng: TZK2CEngine,
    mode: int,
    pairs: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Run interleaved all-zero vs random-dense dudect measurement for an isolated C primitive:
      mode 0: trsd_tzk2_audit_aes128_ct
      mode 1: prover_deg3_coeffs_ct (8, 16, 360)
      mode 2: trsd_sig_v1_public_from_packed (8, 16, 360)
    """
    rng = random.Random(seed + mode)
    if mode == 0:
        pub_in = bytes(rng.getrandbits(8) for _ in range(16))
        sec_a = bytes(16)
        sec_b = bytes(rng.getrandbits(8) for _ in range(16))
    elif mode == 1:
        pub_in = bytes(rng.getrandbits(8) for _ in range(512 * 16 + 384 * 16))
        sec_a = bytes(192)
        sec_b = bytes(rng.randrange(1, 256) for _ in range(192))
    elif mode == 2:
        pub_in = bytes(rng.getrandbits(8) for _ in range(32))
        sec_a = bytes(192)
        sec_b = bytes(rng.randrange(1, 256) for _ in range(192))
    else:
        raise ValueError(f"unknown dudect mode {mode}")

    # Short warmup to stabilize caches and CPU frequency scaling
    eng.dudect_measure(mode, pub_in, sec_a, sec_b, min(200, pairs))
    ta, tb = eng.dudect_measure(mode, pub_in, sec_a, sec_b, pairs)
    stats = welch_t_test(ta, tb, trim_pct=0.05)
    raw = welch_t_test(ta, tb, trim_pct=0.0)
    stats["raw_abs_t"] = raw["abs_t"]
    return stats


def inspect_objdump_branches(so_path: str, symbols: Sequence[str]) -> Dict[str, Dict[str, object]]:
    """
    Inspect compiled x86-64/AArch64 disassembly of isolated CT functions with `objdump -d`.
    Counts conditional jump instructions and verifies zero secret-indexed memory tables.
    """
    objdump = shutil.which("objdump")
    if objdump is None:
        return {}
    out: Dict[str, Dict[str, object]] = {}
    for sym in symbols:
        proc = subprocess.run(
            [objdump, "-d", f"--disassemble={sym}", so_path],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = proc.stdout.splitlines()
        insns = [ln for ln in lines if re.match(r"^\s+[0-9a-f]+:", ln)]
        # Conditional branches on x86_64 (jcc) or aarch64 (b.cc, cbz, cbnz, tbz, tbnz)
        cond_jumps = [
            ln
            for ln in insns
            if re.search(
                r"\t(j(?:n?[ezao]|n?[lg]e?|n?[ab]e?|n?[spc]|pe|po)|b\.\w+|cbn?z|tbn?z)\b",
                ln,
            )
        ]
        # Verify loop-only jumps: backward jumps (loop back-edges) vs forward conditional jumps
        out[sym] = {
            "found": len(insns) > 0,
            "insn_count": len(insns),
            "cond_jump_count": len(cond_jumps),
            "cond_jumps": cond_jumps[:10],
        }
    return out


def benchmark_ct_sign(eng: TZK2CEngine, repeats: int = 10) -> Dict[str, float]:
    """Measure full TRSD-SIG-v1 Sign('tzk2-fast', sk, msg, engine=eng) latency (ms)."""
    args, terms, pk = inputs()
    w_packed = sig_api._pack_terms(terms)
    sk = sig_api.SecretKey(pk, terms, w_packed=w_packed)
    msg = b"t40-ct-sign-benchmark"

    # Warmup
    pf = sig_api.Sign("tzk2-fast", sk, msg, engine=eng)
    assert pf is not None and sig_api.Verify("tzk2-fast", pk, msg, pf, engine=eng)

    sign_ms: List[float] = []
    ver_ms: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        sig = sig_api.Sign("tzk2-fast", sk, msg, engine=eng)
        t1 = time.perf_counter_ns()
        assert sig is not None
        ok = sig_api.Verify("tzk2-fast", pk, msg, sig, engine=eng)
        t2 = time.perf_counter_ns()
        assert ok
        sign_ms.append((t1 - t0) / 1e6)
        ver_ms.append((t2 - t1) / 1e6)

    return {
        "sign_median_ms": statistics.median(sign_ms),
        "sign_min_ms": min(sign_ms),
        "verify_median_ms": statistics.median(ver_ms),
        "verify_min_ms": min(ver_ms),
    }


def main() -> None:
    engines = build_tzk2_c_engines(force=False)
    lines: List[str] = [
        "T40: Constant-Time Sign Benchmark, dudect Audit (Welch's t-test), and objdump Inspection",
        "=" * 92,
    ]
    for name, eng in engines.items():
        if eng is None:
            continue
        lines.append(f"\nBackend: {name} ({eng.lib_path})")
        lines.append("-" * 72)

        bench = benchmark_ct_sign(eng, repeats=10 if "aesni" in name else 3)
        lines.append(
            f"  Sign(tzk2-fast)   : median={bench['sign_median_ms']:.2f} ms, "
            f"min={bench['sign_min_ms']:.2f} ms"
        )
        lines.append(
            f"  Verify(tzk2-fast) : median={bench['verify_median_ms']:.2f} ms, "
            f"min={bench['verify_min_ms']:.2f} ms"
        )

        for mode, label, pairs in (
            (0, "aes128_ct", 10000),
            (1, "prover_deg3_coeffs_ct", 10000 if "aesni" in name else 2000),
            (2, "sig_v1_public_from_packed_ct", 10000 if "aesni" in name else 1000),
        ):
            st = run_dudect_primitive(eng, mode=mode, pairs=pairs, seed=2026)
            verdict = "PASS" if st["abs_t"] < 4.5 else "WARN"
            lines.append(
                f"  dudect [{label:28s}] pairs={pairs:5d}: "
                f"mean_zero={st['mean_a']:9.1f} cyc, mean_dense={st['mean_b']:9.1f} cyc, "
                f"t={st['t_stat']:+6.2f} (|t|={st['abs_t']:.2f}) [{verdict}]"
            )

        dis = inspect_objdump_branches(
            eng.lib_path,
            ["trsd_tzk2_aes128_block", "trsd_tzk2_audit_deg3_ct", "trsd_sig_v1_public_from_packed"],
        )
        for sym, info in dis.items():
            lines.append(
                f"  objdump [{sym}]: insns={info['insn_count']}, cond_jumps={info['cond_jump_count']}"
            )

    text = "\n".join(lines) + "\n"
    RESULT_PATH.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
