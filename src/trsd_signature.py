"""Experimental T32 API. Public synthetic data only. No security claim."""

from dataclasses import dataclass, field
from secrets import token_bytes

from src.trsd_v02 import expand_v02, measure_from_seed_v02
from src.trsd_zk_v2 import prove_trsd_v02_gf16_v2, verify_trsd_v02_gf16_v2

_PROFILES = {"tzk2-fast": (11, 4841), "tzk2-small": (12, 4361), "tzk2-compact": (13, 3849)}


@dataclass(frozen=True)
class SecretKey:
    pk: bytes
    terms: tuple = field(repr=False)
    w_packed: bytes | None = field(default=None, repr=False, compare=False)


def _unpack(data):
    return tuple(v for b in data for v in (b & 15, b >> 4))


def _pack_terms(terms):
    flat = [x for triple in terms for v in triple for x in v]
    return bytes(a | (b << 4) for a, b in zip(flat[::2], flat[1::2]))


def _draw_vector():
    while True:
        v = _unpack(token_bytes(4))
        if any(v):
            return v


def _public(seed, terms):
    y = measure_from_seed_v02(8, 16, 360, seed, expand_v02(8, 16, terms))
    return seed + bytes(a | (b << 4) for a, b in zip(y[::2], y[1::2]))


def _bound(pid, pk, message):
    return (b"TRSD-SIG-v1\x00" + bytes([pid]) + pk
            + len(message).to_bytes(8, "big") + message)


def _valid_terms(terms):
    return (type(terms) is tuple and len(terms) == 16
            and all(type(triple) is tuple and len(triple) == 3
                    and all(type(v) is tuple and len(v) == 8
                            and all(type(x) is int and 0 <= x < 16 for x in v)
                            and any(v) for v in triple) for triple in terms))


def KeyGen(profile, *, engine=None):
    """Return (pk, sk), or None on failure. No caller-supplied randomness."""
    try:
        if profile not in _PROFILES:
            return None
        seed = token_bytes(32)
        terms = tuple(tuple(_draw_vector() for _ in range(3)) for _ in range(16))
        w_packed = _pack_terms(terms)
        if engine is not None and getattr(engine, "_has_sig_v1", False):
            nz_ok, y_packed = engine.sig_v1_public_from_packed(seed, w_packed)
            if not nz_ok:
                return None
            pk = seed + y_packed
        else:
            pk = _public(seed, terms)
        return pk, SecretKey(pk, terms, w_packed=w_packed)
    except Exception:
        # T32 maps failures to bottom without logging secret values.
        return None


def Sign(profile, sk, message, *, engine=None):
    """Return a self-verified proof, or None. The default engine is Python."""
    try:
        pid, _ = _PROFILES[profile]
        if type(sk) is not SecretKey or type(message) is not bytes:
            return None
        pk = sk.pk
        if type(pk) is not bytes or len(pk) != 212:
            return None
        if engine is not None and getattr(engine, "_has_sig_v1", False):
            w_packed = sk.w_packed
            if w_packed is None:
                if not _valid_terms(sk.terms):
                    return None
                w_packed = _pack_terms(sk.terms)
            elif type(w_packed) is not bytes or len(w_packed) != 192:
                return None
            # Constant-time C99 path: checks 48 nonzero vectors + y == pk[32:],
            # proves, and self-verifies without calling Python expand_v02/_public.
            return engine.sig_v1_sign(profile, pk, w_packed, message, token_bytes(16))
        if not _valid_terms(sk.terms):
            return None
        if _public(pk[:32], sk.terms) != pk:
            return None
        proof = prove_trsd_v02_gf16_v2(
            8, 16, 360, pk[:32], _unpack(pk[32:]), sk.terms, _bound(pid, pk, message),
            profile=profile, salt=token_bytes(16), c_engine=engine,
        )
        return proof if Verify(profile, pk, message, proof, engine=engine) else None
    except Exception:
        return None


def Verify(profile, pk, message, proof, *, engine=None):
    """Verify an original message using an independently selected profile."""
    try:
        pid, size = _PROFILES[profile]
        if type(pk) is not bytes or len(pk) != 212 or type(message) is not bytes:
            return False
        if type(proof) is not bytes or len(proof) != size or proof[:5] != b"TZK2" + bytes([pid]):
            return False
        if engine is not None and getattr(engine, "_has_sig_v1", False):
            return engine.sig_v1_verify(profile, pk, message, proof)
        return verify_trsd_v02_gf16_v2(
            8, 16, 360, pk[:32], _unpack(pk[32:]), _bound(pid, pk, message), proof,
            c_engine=engine,
        )
    except Exception:
        return False
