"""Experimental TRSD-SIG-v2 API (T47): TZK3 proofs with VOLE consistency check.

Differences from TRSD-SIG-v1 (src/trsd_signature.py):
  * proofs use TZK3 (profile ids 21-23, magic b"TZK3"), see src/trsd_zk_v3.py;
  * the secret key carries an independent 32-byte PRF key sk_prf; the BAVC root seed is
    SHAKE256("TRSD-ZK3-ROOT" || sk_prf || salt || inst || B) and no longer hashes W;
  * the bound message B uses the prefix b"TRSD-SIG-v2\\x00".
The public key format (212 bytes: seed_A || packed y) is unchanged.
Public synthetic data only. No security claim beyond docs/T47.md.
"""

from dataclasses import dataclass, field
from secrets import token_bytes

from src.trsd_signature import _draw_vector, _public, _unpack, _valid_terms
from src.trsd_zk_v3 import prove_trsd_v02_gf16_v3, verify_trsd_v02_gf16_v3

PROFILES_V2 = {"tzk3-fast": (21, 5057), "tzk3-small": (22, 4541), "tzk3-compact": (23, 3993)}


@dataclass(frozen=True)
class SecretKeyV2:
    pk: bytes
    terms: tuple = field(repr=False)
    sk_prf: bytes = field(repr=False)


def bound_v2(pid, pk, message):
    return b"TRSD-SIG-v2\x00" + bytes([pid]) + pk + len(message).to_bytes(8, "big") + message


def KeyGen(profile):
    """Return (pk, sk) or None. sk includes a fresh 32-byte PRF key."""
    try:
        if profile not in PROFILES_V2:
            return None
        seed = token_bytes(32)
        terms = tuple(tuple(_draw_vector() for _ in range(3)) for _ in range(16))
        pk = _public(seed, terms)
        return pk, SecretKeyV2(pk, terms, token_bytes(32))
    except Exception:
        return None


def Sign(profile, sk, message, *, engine=None):
    """Return a self-verified TZK3 proof, or None."""
    try:
        pid, _ = PROFILES_V2[profile]
        if type(sk) is not SecretKeyV2 or type(message) is not bytes:
            return None
        pk = sk.pk
        if type(pk) is not bytes or len(pk) != 212 or len(sk.sk_prf) != 32:
            return None
        if not _valid_terms(sk.terms) or _public(pk[:32], sk.terms) != pk:
            return None
        proof = prove_trsd_v02_gf16_v3(
            8, 16, 360, pk[:32], _unpack(pk[32:]), sk.terms, bound_v2(pid, pk, message),
            sk.sk_prf, profile=profile, salt=token_bytes(16), c_engine=engine,
        )
        return proof if Verify(profile, pk, message, proof, engine=engine) else None
    except Exception:
        return None


def Verify(profile, pk, message, proof, *, engine=None):
    try:
        pid, size = PROFILES_V2[profile]
        if type(pk) is not bytes or len(pk) != 212 or type(message) is not bytes:
            return False
        if type(proof) is not bytes or len(proof) != size or proof[:5] != b"TZK3" + bytes([pid]):
            return False
        return verify_trsd_v02_gf16_v3(
            8, 16, 360, pk[:32], _unpack(pk[32:]), bound_v2(pid, pk, message), proof,
            c_engine=engine,
        )
    except Exception:
        return False
