"""Forward controls for GF(16) and GF(251), separate from the prime-field API."""
from functools import reduce
from itertools import product
import json
from operator import xor
from random import Random

from experiments.extension_example import mul
from src.trsd import expand, measure

TABLE = [[mul(i, j) for j in range(16)] for i in range(16)]


def extension(terms, rows, n):
    t = [0]*n**3
    for u, v, w in terms:
        for i, (a, b, c) in enumerate(product(u, v, w)):
            t[i] ^= TABLE[TABLE[a][b]][c]
    return t, [reduce(xor, (TABLE[a][b] for a, b in zip(row, t)), 0) for row in rows]


def trial(n, q, repeats, seed):
    if q not in (16, 251):
        raise ValueError("unsupported field")
    rng = Random(seed)
    def vector():
        while True:
            result = [rng.randrange(q) for _ in range(n)]
            if any(result):
                return result

    counts = {m: {"empty": 0, "fixed": 0} for m in ((2, 4, 8, 16) if q == 16 else (1, 2, 8, 16))}
    zero = 0
    for _ in range(repeats):
        terms = [(vector(), vector(), vector()) for _ in range(n+1)]
        rows = [[rng.randrange(q) for _ in range(n**3)] for _ in range(16)]
        if q == 16:
            t, y = extension(terms, rows, n)
        else:
            t = expand(n, q, terms)
            y = measure(n, q, rows, t)
        zero += int(not any(t))
        first = [row[0] for row in rows]
        for m, record in counts.items():
            record["empty"] += int(not any(y[:m]))
            record["fixed"] += int(y[:m] == first[:m])
    return dict(n=n, q=q, R=n+1, seed=seed, trials=repeats,
                zero_tensor=zero, accepted_by_m=counts)


if __name__ == "__main__":
    print(json.dumps([trial(n, q, 4096, 2026121800+1000*n+q)
                      for n in (4, 5) for q in (16, 251)], indent=2))
