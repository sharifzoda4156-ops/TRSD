"""Public TRSD-SIG-v2/TZK3 interoperability vectors (T47). Never reuse these salts or keys."""

import json
from pathlib import Path

from experiments.t34_vectors import inputs
from src.trsd_signature_v2 import bound_v2
from src.trsd_zk_v3 import prove_trsd_v02_gf16_v3, verify_trsd_v02_gf16_v3

VECTORS = Path(__file__).resolve().parents[1] / "results" / "t47_vectors.json"
CASES = (
    ("tzk3-fast", 21, 5057, b"\x00\xff"),
    ("tzk3-small", 22, 4541, b""),
    ("tzk3-compact", 23, 3993, b"TRSD\x00v2"),
)
# Public test PRF key: bytes 0x80..0x9f. Never use it for signing.
SK_PRF = bytes(range(0x80, 0xA0))


def generate(engine=None):
    args, terms, pk = inputs()
    rows = []
    for i, (name, pid, size, message) in enumerate(CASES):
        salt = bytes(range(16 * i, 16 * (i + 1)))
        bound = bound_v2(pid, pk, message)
        proof = prove_trsd_v02_gf16_v3(
            *args, terms, bound, SK_PRF, profile=name, salt=salt, c_engine=engine
        )
        if len(proof) != size or not verify_trsd_v02_gf16_v3(*args, bound, proof, c_engine=engine):
            raise ValueError(name)
        rows.append(dict(profile=name, id=pid, message=message.hex(), salt=salt.hex(),
                         bound=bound.hex(), proof=proof.hex()))
    return dict(format="TRSD-SIG-v2/TZK3", fixture="example_v02_gf16.json#corridor_n8",
                pk=pk.hex(), sk_prf=SK_PRF.hex(), vectors=rows)


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
