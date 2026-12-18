"""Cross-check a public fixture using integer lifts and optional SageMath."""
import json
from pathlib import Path
import sys

from src.trsd import expand, measure

DATA = json.loads((Path(__file__).resolve().parents[1] / "results/example.json").read_text())


def reference(q):
    # Independent integer lifts, then canonical map from Z to the field.
    # In GF(16), integer literals map into its prime subfield.
    p = 2 if q == 16 else q
    tensor = [x % p for x in [3, 1, 0, 0, 8, 6, 2, 4]]
    target = [x % p for x in [3, 4, 24]]
    if q == 5 and (tensor != DATA["tensor"] or target != DATA["y"]):
        raise ValueError("JSON and integer lifts disagree")
    return tensor, target


def check(q, sage=False):
    p = 2 if q == 16 else q
    terms = [[[x % p for x in v] for v in term] for term in DATA["terms"]]
    if sage:
        from sage.all import GF, matrix, vector
        field = GF(q, "a")
        flat = vector(field, [0]*8)
        for u, v, w in terms:
            row = matrix(field, [u]).tensor_product(matrix(field, [v]))
            flat += row.tensor_product(matrix(field, [w])).row(0)
        out = matrix(field, DATA["rows"]) * flat
        t, y = reference(q)
        if flat != vector(field, t) or out != vector(field, y):
            raise ValueError(f"Sage mismatch in GF({q})")
        if q == 16:
            a = field.gen()
            # A second example involving elements outside GF(2).
            u = matrix(field, [[a, 1]])
            v = matrix(field, [[a**-1, 1]])
            w = matrix(field, [[1, a]])
            f = u.tensor_product(v).tensor_product(w).row(0)
            expected = vector(field, [1, a, a, a*a, 1/a, 1, 1, a])
            if a**2 == a or f != expected or sum(f) != a*a + 1/a + a + 1:
                raise ValueError("extension-field mismatch")
        return t, y
    if q == 16:
        raise ValueError("GF(16) requires SageMath")
    t = expand(2, q, terms)
    y = measure(2, q, DATA["rows"], t)
    if (t, y) != reference(q):
        raise ValueError(f"Python mismatch in GF({q})")
    return t, y


if __name__ == "__main__":
    use_sage = "--sage" in sys.argv
    if use_sage:
        from sage.env import SAGE_VERSION
        print("SageMath", SAGE_VERSION)
    else:
        print("Python", sys.version.split()[0])
    for q in ([2, 3, 5, 16, 251] if use_sage else [2, 3, 5, 251]):
        print(q, *check(q, use_sage))
