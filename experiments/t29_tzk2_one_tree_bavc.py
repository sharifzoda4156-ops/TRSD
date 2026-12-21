"""
T29 experiment: TZK2 (Interleaved One-Tree BAVC + strict ROM & QROM >= 128 bits)
verification, size/soundness audit, end-to-end corridor benchmarks, and TZK1
backward-compatibility check against all 9 published T26 blind challenges.

Run from repository root:
    python3 -m experiments.t29_tzk2_one_tree_bavc
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Dict, List

from src.trsd_zk_v2 import (
    TZK2_PROFILE_COMPACT,
    TZK2_PROFILE_FAST,
    TZK2_PROFILE_SMALL,
    TZK2Profile,
    bavc_leaf_pos,
    bavc_opening_indices,
    bavc_pos_to_rep_leaf,
    parse_proof_v2,
    prove_trsd_v02_gf16_v2,
    verify_trsd_v02_gf16_any,
    verify_trsd_v02_gf16_v2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_gf16_fixtures() -> Dict[str, dict]:
    with (REPO_ROOT / "results" / "example_v02_gf16.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def estimate_bavc_open_prob(prof: TZK2Profile, trials: int = 5000, seed: int = 2026) -> Dict[str, float]:
    rng = random.Random(seed)
    ok = 0
    total_nodes = 0
    for _ in range(trials):
        indices = tuple(rng.randrange(1 << d) for d in prof.depths)
        cnt = len(bavc_opening_indices(prof, indices))
        total_nodes += cnt
        if cnt <= prof.t_open:
            ok += 1
    p_open = ok / trials
    exp_ctr = (1 << prof.w_grind) / p_open if p_open > 0 else float("inf")
    return {
        "trials": float(trials),
        "mean_nodes": total_nodes / trials,
        "p_open": p_open,
        "expected_ctr": exp_ctr,
    }


def check_t26_backward_compat() -> Dict[str, int]:
    ch_dir = REPO_ROOT / "results" / "t26_challenges"
    manifest = json.loads((ch_dir / "manifest.json").read_text(encoding="utf-8"))
    total = 0
    tzk1_checked = 0
    tzk1_ok = 0
    for entry in manifest["challenges"]:
        total += 1
        data = json.loads((ch_dir / entry["file"]).read_text(encoding="utf-8"))
        proof_hex = data.get("existence_proof_tzk1_hex")
        if proof_hex is not None:
            tzk1_checked += 1
            msg = f"TRSD-v0.2-CHALLENGE-EXISTENCE:{data['level_id']}".encode("utf-8")
            ok = verify_trsd_v02_gf16_any(
                data["n"],
                data["R"],
                data["m"],
                bytes.fromhex(data["seed_a_hex"]),
                data["y"],
                msg,
                bytes.fromhex(proof_hex),
            )
            if ok:
                tzk1_ok += 1
    return {"total_challenges": total, "tzk1_checked": tzk1_checked, "tzk1_ok": tzk1_ok}


def run_t29_report(include_compact_corridor: bool = True) -> str:
    fixtures = load_gf16_fixtures()
    cor = fixtures["corridor_n8"]
    seed_a = bytes.fromhex(cor["seed_a_hex"])
    msg = b"TRSD-v0.2-T29-TZK2-ONE-TREE-BAVC"
    salt = bytes.fromhex("00112233445566778899aabbccddeeff")

    profiles = [TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL, TZK2_PROFILE_COMPACT]
    lines: List[str] = []
    lines.append("T29: TZK2 One-Tree (BAVC) Protocol, Strict QROM >= 128b Audit, and Corridor Benchmarks")
    lines.append("=" * 98)
    lines.append("1. Parameter & Soundness Table (corridor: GF(16), n=8, R=16, m=360, pk=212 B)")
    lines.append(
        f"{'Profile':<13} {'tau':>3} {'B':>3} {'w':>2} {'T_open':>6} {'L_tot':>7} | "
        f"{'R1_b':>6} {'R2_ROM':>7} {'R2_QROM':>7} {'MinQROM':>7} | {'Size_B':>6} {'p_open':>7} {'ExpCtr':>7}"
    )
    lines.append("-" * 98)
    for prof in profiles:
        sb = prof.soundness_bits()
        st = estimate_bavc_open_prob(prof, trials=3000, seed=2026)
        sz = prof.proof_size_bytes(cor["n"], cor["R"])
        lines.append(
            f"{prof.name:<13} {prof.tau:>3} {prof.total_tree_bits:>3} {prof.w_grind:>2} "
            f"{prof.t_open:>6} {prof.total_leaves:>7} | "
            f"{sb['round1_gamma_bits']:>6.2f} {sb['round2_delta_rom_bits']:>7.2f} "
            f"{sb['round2_delta_qrom_bits']:>7.2f} {sb['min_qrom_bits']:>7.2f} | "
            f"{sz:>6} {st['p_open']:>7.4f} {st['expected_ctr']:>7.0f}"
        )

    lines.append("")
    lines.append("2. End-to-End Corridor Benchmarks (pure Python stdlib SHAKE-256 BAVC; fixed salt)")
    lines.append(
        f"{'Profile':<13} {'Bytes':>6} {'vs TZK1':>9} {'ctr':>7} {'OpenNodes':>9} "
        f"{'Prove_ms':>10} {'Verify_ms':>10} {'VerifyOK':>8}"
    )
    lines.append("-" * 82)
    tzk1_ref = {"tzk2-fast": 6233, "tzk2-small": 4953, "tzk2-compact": 4569}
    run_profiles = profiles if include_compact_corridor else [TZK2_PROFILE_FAST, TZK2_PROFILE_SMALL]
    for prof in run_profiles:
        t0 = time.perf_counter()
        proof = prove_trsd_v02_gf16_v2(
            cor["n"], cor["R"], cor["m"], seed_a, cor["y"], cor["terms"], msg,
            profile=prof.name, salt=salt,
        )
        t_prove = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ok = verify_trsd_v02_gf16_v2(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, proof)
        t_ver = (time.perf_counter() - t1) * 1000.0
        ok_any = verify_trsd_v02_gf16_any(cor["n"], cor["R"], cor["m"], seed_a, cor["y"], msg, proof)

        parsed = parse_proof_v2(proof, cor["n"], cor["R"])
        # Recompute actual revealed node count for diagnostics
        ctr = int(parsed["ctr"])  # type: ignore[arg-type]
        from src.trsd_zk_v2 import _check_delta_bavc_from_ctr
        chal = _check_delta_bavc_from_ctr(parsed["h2"], ctr, prof)  # type: ignore[arg-type]
        assert chal is not None
        open_nodes = len(chal[2])
        delta_b = len(proof) - tzk1_ref[prof.name]
        lines.append(
            f"{prof.name:<13} {len(proof):>6} {delta_b:>+8}B {ctr:>7} {open_nodes:>5}/{prof.t_open:<3} "
            f"{t_prove:>10.1f} {t_ver:>10.1f} {str(ok and ok_any):>8}"
        )

    lines.append("")
    compat = check_t26_backward_compat()
    lines.append("3. Backward Compatibility with TZK1 (T26 Blind Challenge Ladder)")
    lines.append(
        f"  Total T26 challenges: {compat['total_challenges']}, "
        f"TZK1 proofs checked via verify_trsd_v02_gf16_any: {compat['tzk1_ok']}/{compat['tzk1_checked']} OK"
    )
    return "\n".join(lines)


def main() -> None:
    report = run_t29_report(include_compact_corridor=True)
    print(report)
    out_path = REPO_ROOT / "results" / "t29_tzk2_one_tree_bavc.txt"
    out_path.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
