"""
T26: Public Blind Challenge Ladder for TRSD v0.2 with Cryptographic Existence Proofs (TZK1)
and Solution Verifier.

Generates a progressive ladder of TRSD v0.2 instances from n = 3 up to the pure-cubic
v0.2 corridor (n = 8, 9) over GF(16) and GF(251):
  - Public matrix seed `seed_a` is nothing-up-my-sleeve: SHAKE-256("TRSD-v0.2-CHALLENGE-A" || id || q).
  - Secret witness `terms` is sampled from OS cryptographic randomness (`os.urandom`) in blind
    mode and discarded immediately after generating `(y, tensor_sha3_256, existence_proof_tzk1)`.
  - For every GF(16) challenge, a real `TZK1` Direct Degree-3 VOLEitH NIZK proof is attached,
    proving mathematically that a valid rank-<=R witness exists without revealing it.
  - The public verifier `verify_challenge_solution(challenge, terms)` distinguishes between:
      (1) finding ANY valid witness (`witness_valid`), and
      (2) recovering the ORIGINAL planted tensor (`matches_planted_tensor` via SHA3-256).

Requirements: Python >= 3.10 standard library only.

Run verification of published challenges:
    python3 -m experiments.t26_challenge_ladder --verify-dir results/t26_challenges

Generate fresh blind challenges (WARNING: overwrites output directory):
    python3 -m experiments.t26_challenge_ladder --generate-blind results/t26_challenges
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from struct import Struct
from typing import Dict, List, Optional, Sequence, Tuple

from src.trsd_v02 import (
    check_corridor_v02,
    expand_v02,
    measure_from_seed_v02,
)
from src.trsd_zk_proto import (
    prove_trsd_v02_gf16,
    verify_trsd_v02_gf16,
)


CHALLENGE_FORMAT = "TRSD-v0.2-CHALLENGE-1"
TENSOR_HASH_STRUCT = Struct(">HH")


@dataclass(frozen=True)
class ChallengeSpec:
    level_id: str
    q: int
    n: int
    R: int
    m: int
    tier: str
    attach_tzk1: bool


# Monotone ladder: all points satisfy m > R*n (defeating naive T15 linearization) and
# m <= D_3 = (n-1)^2 * n (zero gauge-induced quadrics from T17). From small-4 upward,
# R = 2n > r_kosz_max(n). corridor-8 and corridor-9 satisfy full check_corridor_v02.
LADDER_SPECS: Tuple[ChallengeSpec, ...] = (
    ChallengeSpec("gf16_l0_toy_n3", 16, 3, 3, 12, "toy", True),
    ChallengeSpec("gf16_l1_small_n4", 16, 4, 8, 36, "small", True),
    ChallengeSpec("gf16_l2_small_n5", 16, 5, 10, 76, "small", True),
    ChallengeSpec("gf16_l3_mid_n6", 16, 6, 12, 144, "mid", True),
    ChallengeSpec("gf16_l4_mid_n7", 16, 7, 14, 244, "mid", True),
    ChallengeSpec("gf16_l5_corridor_n8", 16, 8, 16, 360, "corridor", True),
    ChallengeSpec("gf16_l6_corridor_n9", 16, 9, 18, 459, "corridor", True),
    ChallengeSpec("gf251_l5_corridor_n8", 251, 8, 16, 360, "corridor", False),
    ChallengeSpec("gf251_l6_corridor_n9", 251, 9, 18, 459, "corridor", False),
)


def derive_nums_seed_a(level_id: str, q: int) -> bytes:
    """Nothing-up-my-sleeve 32-byte matrix seed from domain string, level_id, and field q."""
    return hashlib.shake_256(
        b"TRSD-v0.2-CHALLENGE-A|" + level_id.encode("ascii") + b"|" + str(q).encode("ascii")
    ).digest(32)


def pack_tensor_canonical(n: int, q: int, tensor: Sequence[int]) -> bytes:
    """Canonical byte encoding of a flattened n^3 tensor over F_q."""
    if len(tensor) != n**3:
        raise ValueError("tensor length must equal n^3")
    if q == 16:
        out = bytearray((len(tensor) + 1) // 2)
        for idx, val in enumerate(tensor):
            if idx & 1:
                out[idx >> 1] |= (val & 0xF) << 4
            else:
                out[idx >> 1] = val & 0xF
        return bytes(out)
    if q <= 255:
        return bytes(val % q for val in tensor)
    out = bytearray()
    for val in tensor:
        out.extend((val % q).to_bytes(2, "big"))
    return bytes(out)


def tensor_digest_sha3_256(n: int, q: int, tensor: Sequence[int]) -> str:
    """SHA3-256 hex digest committing to the exact flattened tensor T."""
    raw = b"TRSD-v0.2-TENSOR" + TENSOR_HASH_STRUCT.pack(q, n) + pack_tensor_canonical(n, q, tensor)
    return hashlib.sha3_256(raw).hexdigest()


def existence_proof_message(level_id: str) -> bytes:
    return b"TRSD-v0.2-CHALLENGE-EXISTENCE:" + level_id.encode("ascii")


def _sample_os_witness(n: int, q: int, R: int) -> List[List[List[int]]]:
    """Sample a blind witness using OS CSPRNG (os.urandom), never persisting any seed."""
    # Seed a fresh SystemRandom-backed generator? Better: draw directly via os.urandom rejection.
    if q == 16:
        def rand_elem() -> int:
            return os.urandom(1)[0] & 0x0F
    elif q <= 255:
        mask = (1 << (q - 1).bit_length()) - 1

        def rand_elem() -> int:
            while True:
                v = os.urandom(1)[0] & mask
                if v < q:
                    return v
    else:
        mask = (1 << (q - 1).bit_length()) - 1

        def rand_elem() -> int:
            while True:
                v = int.from_bytes(os.urandom(2), "big") & mask
                if v < q:
                    return v

    terms: List[List[List[int]]] = []
    for _ in range(R):
        triple: List[List[int]] = []
        for _ in range(3):
            while True:
                vec = [rand_elem() for _ in range(n)]
                if any(vec):
                    triple.append(vec)
                    break
        terms.append(triple)
    return terms


def _sample_det_witness(n: int, q: int, R: int, seed: int) -> List[List[List[int]]]:
    """Deterministic witness sampler for unit tests / calibration ONLY (never for blind challenges)."""
    rng = Random(seed)
    terms: List[List[List[int]]] = []
    for _ in range(R):
        triple: List[List[int]] = []
        for _ in range(3):
            while True:
                vec = [rng.randrange(q) for _ in range(n)]
                if any(vec):
                    triple.append(vec)
                    break
        terms.append(triple)
    return terms


def build_challenge(
    spec: ChallengeSpec,
    blind: bool = True,
    deterministic_seed: Optional[int] = None,
    zk_profile: str = "fast",
) -> Tuple[Dict[str, object], Optional[List[List[List[int]]]]]:
    """
    Create a challenge JSON dictionary.
    In `blind=True` mode, samples witness from `os.urandom` and returns `(challenge, None)`.
    In `blind=False` mode (for unit tests/calibration only), uses `deterministic_seed` and
    returns `(challenge, terms)`.
    """
    seed_a = derive_nums_seed_a(spec.level_id, spec.q)
    if blind:
        if deterministic_seed is not None:
            raise ValueError("cannot specify deterministic_seed when blind=True")
        terms = _sample_os_witness(spec.n, spec.q, spec.R)
        salt = os.urandom(16)
    else:
        seed = 2026 if deterministic_seed is None else deterministic_seed
        terms = _sample_det_witness(spec.n, spec.q, spec.R, seed=seed)
        salt = hashlib.shake_256(f"salt:{spec.level_id}:{seed}".encode("ascii")).digest(16)

    tensor = expand_v02(spec.n, spec.q, terms)
    y = measure_from_seed_v02(spec.n, spec.q, spec.m, seed_a, tensor)
    t_hash = tensor_digest_sha3_256(spec.n, spec.q, tensor)
    corridor = check_corridor_v02(spec.n, spec.q, spec.R, spec.m)

    proof_hex: Optional[str] = None
    proof_bytes_len: Optional[int] = None
    if spec.attach_tzk1:
        if spec.q != 16:
            raise ValueError("TZK1 existence proof is only defined for q=16")
        msg = existence_proof_message(spec.level_id)
        proof = prove_trsd_v02_gf16(
            spec.n, spec.R, spec.m, seed_a, y, terms, msg, profile=zk_profile, salt=salt
        )
        assert verify_trsd_v02_gf16(spec.n, spec.R, spec.m, seed_a, y, msg, proof)
        proof_hex = proof.hex()
        proof_bytes_len = len(proof)

    n3 = spec.n**3
    d3 = ((spec.n - 1) ** 2) * spec.n
    K = n3 - spec.m
    challenge: Dict[str, object] = {
        "format": CHALLENGE_FORMAT,
        "level_id": spec.level_id,
        "tier": spec.tier,
        "blind_os_entropy": blind,
        "q": spec.q,
        "n": spec.n,
        "R": spec.R,
        "m": spec.m,
        "D3": d3,
        "K": K,
        "kernel_bits": round(K * math.log2(spec.q), 1),
        "corridor_v02_valid": corridor.valid,
        "seed_a_derivation": f"SHAKE256('TRSD-v0.2-CHALLENGE-A|{spec.level_id}|{spec.q}', 32)",
        "seed_a_hex": seed_a.hex(),
        "y": y,
        "tensor_sha3_256": t_hash,
        "existence_proof_tzk1_profile": zk_profile if spec.attach_tzk1 else None,
        "existence_proof_tzk1_bytes": proof_bytes_len,
        "existence_proof_tzk1_hex": proof_hex,
    }
    return challenge, (None if blind else terms)


def verify_challenge_integrity(challenge: Dict[str, object]) -> Dict[str, object]:
    """
    Verify public challenge integrity without knowing the witness:
      - format, nothing-up-my-sleeve `seed_a_hex`, parameter consistency (m <= D_3, m > R*n);
      - if `existence_proof_tzk1_hex` is present, cryptographically verify the TZK1 NIZK proof.
    """
    if challenge.get("format") != CHALLENGE_FORMAT:
        return {"ok": False, "reason": "bad format"}
    level_id = str(challenge["level_id"])
    q = int(challenge["q"])
    n = int(challenge["n"])
    R = int(challenge["R"])
    m = int(challenge["m"])
    y = list(challenge["y"])
    seed_a = bytes.fromhex(str(challenge["seed_a_hex"]))
    expected_seed = derive_nums_seed_a(level_id, q)
    if seed_a != expected_seed:
        return {"ok": False, "reason": "seed_a does not match nothing-up-my-sleeve derivation"}
    if len(y) != m:
        return {"ok": False, "reason": "y length mismatch"}
    if not (R * n < m <= ((n - 1) ** 2) * n):
        return {"ok": False, "reason": "m outside (R*n, D_3]"}

    proof_hex = challenge.get("existence_proof_tzk1_hex")
    tzk1_ok: Optional[bool] = None
    if proof_hex is not None:
        proof = bytes.fromhex(str(proof_hex))
        msg = existence_proof_message(level_id)
        tzk1_ok = verify_trsd_v02_gf16(n, R, m, seed_a, y, msg, proof)
        if not tzk1_ok:
            return {"ok": False, "reason": "TZK1 existence proof failed verification", "tzk1_ok": False}

    return {"ok": True, "level_id": level_id, "tzk1_ok": tzk1_ok}


def verify_challenge_solution(
    challenge: Dict[str, object], terms: Sequence[Sequence[Sequence[int]]]
) -> Dict[str, object]:
    """
    Verify a candidate solution `terms` against a public challenge.
    Strictly distinguishes:
      - `witness_valid`: A * vec(expand(terms)) == y with len(terms) <= R;
      - `matches_planted_tensor`: SHA3-256(expand(terms)) == challenge["tensor_sha3_256"].
    """
    q = int(challenge["q"])
    n = int(challenge["n"])
    R = int(challenge["R"])
    m = int(challenge["m"])
    y = list(challenge["y"])
    seed_a = bytes.fromhex(str(challenge["seed_a_hex"]))
    if len(terms) > R:
        return {"witness_valid": False, "matches_planted_tensor": False, "reason": "rank exceeds R"}
    tensor = expand_v02(n, q, terms)
    y_got = measure_from_seed_v02(n, q, m, seed_a, tensor)
    valid = y_got == y
    same_t = tensor_digest_sha3_256(n, q, tensor) == challenge["tensor_sha3_256"]
    return {
        "witness_valid": valid,
        "matches_planted_tensor": bool(valid and same_t),
    }


def demonstrate_any_witness_vs_original_tensor(seed: int = 2026) -> Dict[str, object]:
    """
    Synthetic calibration demo on n=2, q=5, R=2, m=2 (K=6, many solutions in A^{-1}(y)):
    verifies that `verify_challenge_solution` cleanly distinguishes:
      (a) recovering the original planted tensor (matches_planted_tensor=True), vs
      (b) finding a distinct valid witness with the same syndrome y (matches_planted_tensor=False).
    """
    spec = ChallengeSpec("cal_n2_q5", 5, 2, 2, 2, "calibration", False)
    chal, planted = build_challenge(spec, blind=False, deterministic_seed=seed)
    assert planted is not None
    orig_check = verify_challenge_solution(chal, planted)

    rng = Random(seed + 1)
    alt_check = None
    attempts = 0
    for _ in range(5000):
        attempts += 1
        cand = [
            [[rng.randrange(5) for _ in range(2)] for _ in range(3)] for _ in range(2)
        ]
        res = verify_challenge_solution(chal, cand)
        if res["witness_valid"] and not res["matches_planted_tensor"]:
            alt_check = res
            break
    return {
        "orig_check": orig_check,
        "alt_check": alt_check,
        "alt_found_in_attempts": attempts,
    }


def generate_blind_ladder(out_dir: Path) -> List[Dict[str, object]]:
    """Generate all 9 blind challenges in `LADDER_SPECS` and save them to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []
    for spec in LADDER_SPECS:
        chal, wit = build_challenge(spec, blind=True, zk_profile="fast")
        assert wit is None
        check = verify_challenge_integrity(chal)
        assert check["ok"], f"integrity check failed for {spec.level_id}: {check}"
        out_path = out_dir / f"{spec.level_id}.json"
        out_path.write_text(json.dumps(chal, indent=1) + "\n", encoding="utf-8")
        manifest.append(
            {
                "level_id": spec.level_id,
                "file": out_path.name,
                "q": spec.q,
                "n": spec.n,
                "R": spec.R,
                "m": spec.m,
                "D3": chal["D3"],
                "K": chal["K"],
                "kernel_bits": chal["kernel_bits"],
                "corridor_v02_valid": chal["corridor_v02_valid"],
                "tzk1_bytes": chal["existence_proof_tzk1_bytes"],
                "tzk1_verified": check["tzk1_ok"],
            }
        )
    (out_dir / "manifest.json").write_text(
        json.dumps({"format": CHALLENGE_FORMAT, "challenges": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_directory(chal_dir: Path) -> str:
    manifest_path = chal_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lines: List[str] = []
    lines.append("T26: TRSD v0.2 Blind Challenge Ladder Verification")
    lines.append("=" * 94)
    hdr = (
        f"{'Level ID':<22} {'q':>3} {'n':>2} {'R':>2} {'m':>3} {'D3':>3} {'K':>3} "
        f"{'Ker_b':>6} {'v02':<5} | {'TZK1_B':>6} {'TZK1':<5} {'OK':<4}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for item in manifest["challenges"]:
        path = chal_dir / item["file"]
        chal = json.loads(path.read_text(encoding="utf-8"))
        res = verify_challenge_integrity(chal)
        assert res["ok"], f"failed: {item['level_id']}: {res}"
        tzk_b = "-" if chal["existence_proof_tzk1_bytes"] is None else str(chal["existence_proof_tzk1_bytes"])
        tzk_ok = "-" if res["tzk1_ok"] is None else str(res["tzk1_ok"])
        lines.append(
            f"{chal['level_id']:<22} {chal['q']:>3} {chal['n']:>2} {chal['R']:>2} "
            f"{chal['m']:>3} {chal['D3']:>3} {chal['K']:>3} {chal['kernel_bits']:>6.1f} "
            f"{str(chal['corridor_v02_valid']):<5} | {tzk_b:>6} {tzk_ok:<5} {str(res['ok']):<4}"
        )

    demo = demonstrate_any_witness_vs_original_tensor(seed=2026)
    lines.append("\nCalibration check (distinguishing any-witness vs original-tensor):")
    lines.append(f"  planted witness : {demo['orig_check']}")
    lines.append(
        f"  distinct witness: {demo['alt_check']} (found in {demo['alt_found_in_attempts']} trials)"
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T26 TRSD v0.2 blind challenge ladder")
    parser.add_argument("--generate-blind", type=Path, help="Generate fresh blind challenges into dir")
    parser.add_argument(
        "--verify-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "t26_challenges",
        help="Verify all challenges in dir",
    )
    args = parser.parse_args(argv)
    if args.generate_blind:
        generate_blind_ladder(args.generate_blind)
        print(verify_directory(args.generate_blind), end="")
        return 0
    print(verify_directory(args.verify_dir), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
