"""Public T32/TZK2 interoperability vectors. Never use these salts for signing."""

import json
from pathlib import Path

from experiments.t29_tzk2_one_tree_bavc import load_gf16_fixtures
from src.trsd_v02 import expand_v02, measure_from_seed_v02
from src.trsd_zk_v2 import prove_trsd_v02_gf16_v2, verify_trsd_v02_gf16_v2

VECTORS = Path(__file__).resolve().parents[1] / "results" / "t34_vectors.json"
CASES = (
    ("tzk2-fast", 11, 4841, b"\x00\xff"),
    ("tzk2-small", 12, 4361, b""),
    ("tzk2-compact", 13, 3849, b"TRSD\x00v1"),
)


def inputs():
    fixture = load_gf16_fixtures()["corridor_n8"]
    seed = bytes.fromhex(fixture["seed_a_hex"])
    terms = fixture["terms"]
    y = measure_from_seed_v02(8, 16, 360, seed, expand_v02(8, 16, terms))
    if y != fixture["y"]:
        raise ValueError("fixture measurements differ")
    pk = seed + bytes(lo | (hi << 4) for lo, hi in zip(y[::2], y[1::2]))
    return (8, 16, 360, seed, y), terms, pk


def bind(pid, pk, message):
    return (b"TRSD-SIG-v1\x00" + bytes([pid]) + pk
            + len(message).to_bytes(8, "big") + message)


def generate(engine=None):
    args, terms, pk = inputs()
    rows = []
    for i, (name, pid, size, message) in enumerate(CASES):
        salt = bytes(range(16 * i, 16 * (i + 1)))
        bound = bind(pid, pk, message)
        proof = prove_trsd_v02_gf16_v2(
            *args, terms, bound, profile=name, salt=salt, c_engine=engine
        )
        if len(proof) != size or not verify_trsd_v02_gf16_v2(
            *args, bound, proof, c_engine=engine
        ):
            raise ValueError(name)
        rows.append(dict(profile=name, id=pid, message=message.hex(),
                         salt=salt.hex(), bound=bound.hex(), proof=proof.hex()))
    return dict(format="TRSD-SIG-v1/TZK2", fixture="example_v02_gf16.json#corridor_n8",
                pk=pk.hex(), vectors=rows)


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
