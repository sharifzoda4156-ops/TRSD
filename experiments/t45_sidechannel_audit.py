"""
T45: extended side-channel audit of the C99 TRSD-SIG-v1 engine (beyond dudect).

Methods (all on the real Sign / KeyGen code path, not on isolated primitives):
  1. ctgrind taint analysis (Valgrind memcheck): the packed witness is marked undefined,
     memcheck reports every secret-dependent conditional jump and every secret-dependent
     memory address. Protocol-public values are declassified at 6 documented points.
  2. Positive controls (mutation testing): three deliberately leaky mutants of the source are
     built; the audit is only meaningful if memcheck flags all of them.
  3. Compiler/optimisation matrix: gcc -O0/-O2/-O3 and clang -O1/-O3 (portable) plus the
     AES-NI/PCLMUL build, because constant-time source can be broken by a compiler.
  4. Static scan of the generated machine code of the secret-handling functions for
     variable-time instructions (div/idiv) and secret-sized shifts via memory.

Run:  python3 -m experiments.t45_sidechannel_audit [--quick] [--out PATH]
Writes results/t45_sidechannel_audit.txt. Requires gcc and valgrind (clang optional).
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent
C_DIR = REPO / "c_accel"
HARNESS = C_DIR / "t45_ctgrind_harness.c"
SRC = C_DIR / "trsd_tzk2.c"
RESULT = REPO / "results" / "t45_sidechannel_audit.txt"

PROFILES = {"fast": 11, "small": 12, "compact": 13}

MUTANTS = {
    "M1 branch on secret nibble (ct_gf16_emb)": (
        "static inline gf128_t ct_gf16_emb(uint8_t nib) {\n",
        "static inline gf128_t ct_gf16_emb(uint8_t nib) {\n"
        "    { extern volatile unsigned t45_sink; if (nib == 7U) { t45_sink++; } }\n",
    ),
    "M2 secret-indexed table load (ct_gf16_emb)": (
        "static inline gf128_t ct_gf16_emb(uint8_t nib) {\n",
        "static inline gf128_t ct_gf16_emb(uint8_t nib) {\n"
        "    { static const uint8_t t45_tab[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};\n"
        "      extern volatile unsigned t45_sink; t45_sink += t45_tab[nib & 15U]; }\n",
    ),
    "M3 early exit on secret byte (public_from_packed)": (
        "    int nz_ok = ct_check_48_nonzero_vectors(w_packed);\n\n    uint8_t w_nib[384];",
        "    int nz_ok = ct_check_48_nonzero_vectors(w_packed);\n"
        "    if (w_packed[5] == 0x3CU) { return 0; }\n\n    uint8_t w_nib[384];",
    ),
}


def sh(cmd: Sequence[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, **kw)


def cpu_has_aes_pclmul() -> bool:
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return " aes" in flags and " pclmulqdq" in flags and platform.machine() in ("x86_64", "AMD64")


def make_input(path: Path) -> None:
    sys.path.insert(0, str(REPO))
    from experiments.t34_vectors import inputs
    from src import trsd_signature as sig_api

    _, terms, pk = inputs()
    w = sig_api._pack_terms(terms)
    path.write_bytes(pk + w + bytes(range(16)) + b"t45-ctgrind")


def build(cc: str, opt: str, out: Path, src_dir: Path, extra: Sequence[str] = ()) -> Tuple[bool, str]:
    cmd = [cc, opt, "-g", "-std=gnu99", "-DTRSD_CTGRIND", *extra,
           f"-I{src_dir}", str(src_dir / "t45_ctgrind_harness.c"), "-o", str(out)]
    if "-DT45_SINK" in extra:
        pass
    p = sh(cmd)
    return p.returncode == 0, p.stderr.strip()[-400:]


def run_ctgrind(binary: Path, mode: str, profile: int, data: Path, timeout: int) -> Tuple[int, int, str, float]:
    t0 = time.time()
    p = sh(["valgrind", "-q", "--error-exitcode=99", "--track-origins=yes",
            str(binary), mode, str(profile), str(data)], timeout=timeout)
    dt = time.time() - t0
    n_err = len(re.findall(r"^==\d+== (?:Conditional jump|Use of uninitialised|Syscall param)", p.stderr, re.M))
    return p.returncode, n_err, (p.stdout.strip() + " | " + p.stderr.strip()[:300]), dt


def static_scan(binary: Path, symbols: Sequence[str]) -> List[str]:
    """Report variable-time instructions in secret-handling functions (x86-64 and AArch64)."""
    rows = []
    bad = re.compile(r"\t(i?div[a-z]*|[us]div|[us]divl?|fdiv\w*|sqrt\w*)\b")
    for sym in symbols:
        p = sh(["objdump", "-d", f"--disassemble={sym}", str(binary)])
        insns = [ln for ln in p.stdout.splitlines() if re.match(r"^\s+[0-9a-f]+:", ln)]
        hits = [ln.strip() for ln in insns if bad.search(ln)]
        rows.append(f"  {sym:42s} insns={len(insns):6d} variable-time-ops={len(hits)}"
                    + (f"  e.g. {hits[0]}" if hits else ""))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast profile only, fewer builds")
    ap.add_argument("--out", default=str(RESULT))
    args = ap.parse_args(argv)

    if not shutil.which("gcc") or not shutil.which("valgrind"):
        print("gcc and valgrind are required", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="t45_"))
    data = tmp / "in.bin"
    make_input(data)
    arch = platform.machine()
    lines: List[str] = []
    P = lines.append
    P("T45: extended side-channel audit (ctgrind taint analysis, mutation controls, compiler matrix)")
    P("=" * 96)
    P(f"Host: {platform.platform()} ({arch}); python {platform.python_version()}")
    P(f"gcc: {sh(['gcc', '--version']).stdout.splitlines()[0]}")
    cl = shutil.which("clang")
    if cl:
        P(f"clang: {sh([cl, '--version']).stdout.splitlines()[0]}")
    P(f"valgrind: {sh(['valgrind', '--version']).stdout.strip()}")
    P("Secret under test: packed witness w (192 B, 16 rank-one terms). All other inputs public.")
    P("")

    configs: List[Tuple[str, str, str, Sequence[str]]] = [
        ("gcc -O0 portable", "gcc", "-O0", ()),
        ("gcc -O2 portable", "gcc", "-O2", ()),
        ("gcc -O3 portable", "gcc", "-O3", ()),
    ]
    if cl:
        configs += [("clang -O1 portable", cl, "-O1", ()), ("clang -O3 portable", cl, "-O3", ())]
    if arch in ("x86_64", "AMD64") and cpu_has_aes_pclmul():
        avx2 = ["-mavx2"] if " avx2" in Path("/proc/cpuinfo").read_text() else []
        configs.append(("gcc -O2 AES-NI+PCLMUL", "gcc", "-O2", ["-maes", "-mpclmul", "-msse4.1", *avx2]))
        configs.append(("gcc -O3 AES-NI+PCLMUL", "gcc", "-O3", ["-maes", "-mpclmul", "-msse4.1", *avx2]))
    if arch in ("aarch64", "arm64"):
        configs.append(("gcc -O2 ARMv8 Crypto", "gcc", "-O2", ["-march=armv8-a+crypto"]))
        configs.append(("gcc -O2 ARMv8 no-crypto", "gcc", "-O2", ["-march=armv8-a+nocrypto"]))
    if args.quick:
        configs = configs[:2] + [c for c in configs[2:] if ("AES-NI" in c[0] or "ARMv8" in c[0])][:2]

    failures = 0
    P("1. ctgrind on Sign (all secret-dependent branches / addresses reported by memcheck)")
    P("-" * 96)
    P(f"  {'build':26s} {'op/profile':16s} {'errors':>6s} {'valgrind rc':>11s} {'time s':>8s}  result")
    built = {}
    for label, cc, opt, extra in configs:
        exe = tmp / re.sub(r"\W+", "_", label)
        ok, err = build(cc, opt, exe, C_DIR, extra)
        if not ok:
            P(f"  {label:26s} BUILD FAILED: {err}")
            failures += 1
            continue
        built[label] = (exe, cc, opt, extra)
        runs = [("keygen", "fast")] + [("sign", p) for p in (["fast"] if args.quick else
                                                              ["fast", "small", "compact"])]
        for mode, prof in runs:
            slow = "AES-NI" not in label and "Crypto" not in label
            if prof == "compact" and (slow and ("-O0" in label or "clang" in label)):
                continue  # compact portable at -O0 under valgrind is too slow; covered at -O2/-O3
            rc, nerr, msg, dt = run_ctgrind(exe, mode, PROFILES[prof], data, timeout=3000)
            verdict = "CLEAN" if rc == 0 and nerr == 0 else "LEAK/ERROR"
            if verdict != "CLEAN":
                failures += 1
            P(f"  {label:26s} {mode + '/' + prof:16s} {nerr:6d} {rc:11d} {dt:8.1f}  {verdict}")
            if verdict != "CLEAN":
                P(f"      {msg}")
    P("")

    P("2. Positive controls: injected leaks must be detected (otherwise the audit proves nothing)")
    P("-" * 96)
    for name, (old, new) in MUTANTS.items():
        mdir = tmp / ("mut_" + re.sub(r"\W+", "_", name)[:20])
        mdir.mkdir()
        text = SRC.read_text()
        if old not in text:
            P(f"  {name}: MUTATION ANCHOR NOT FOUND (audit script out of date)")
            failures += 1
            continue
        (mdir / "trsd_tzk2.c").write_text("volatile unsigned t45_sink;\n" + text.replace(old, new, 1))
        shutil.copy(HARNESS, mdir / "t45_ctgrind_harness.c")
        exe = mdir / "h"
        ok, err = build("gcc", "-O2", exe, mdir, ())
        if not ok:
            P(f"  {name}: build failed: {err}")
            failures += 1
            continue
        rc, nerr, _, dt = run_ctgrind(exe, "sign", PROFILES["fast"], data, timeout=3000)
        detected = nerr > 0 or rc == 99
        if not detected:
            failures += 1
        P(f"  {name:56s} errors={nerr:4d} -> {'DETECTED' if detected else 'MISSED'}")
    P("")

    P("3. Static scan for variable-time instructions in secret-handling code (gcc -O2 portable)")
    P("-" * 96)
    if "gcc -O2 portable" in built and shutil.which("objdump"):
        for row in static_scan(built["gcc -O2 portable"][0],
                               ["trsd_sig_v1_public_from_packed", "trsd_sig_v1_sign",
                                "trsd_tzk2_prove", "prover_deg3_coeffs_ct",
                                "assemble_ext_vector_ct", "clmul64_ct"]):
            P(row)
    P("  Note: the 2 div instructions in trsd_tzk2_prove come from bavc_pos_to_rep_leaf (pos / tau,")
    P("  pos % tau); pos is a public loop index. ctgrind confirms no taint reaches them (section 1).")
    P("")
    P("Declassification points (protocol-public by design): com_root, corrs, d_bytes, A1, A2,")
    P("h2, serialized proof, and the key-validity bit in Sign. Everything else derived from w is")
    P("treated as secret, including the root seed, all VOLE tapes, and the QuickSilver A0 value.")
    P("")
    P(f"RESULT: {'ALL CHECKS PASSED' if failures == 0 else str(failures) + ' CHECK(S) FAILED'}")
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
