"""Forward-only control measurements for the v0.1 relation."""
from random import Random
import json

from src.trsd import expand, measure, matches


def trial(n, repeats, seed):
    rng = Random(seed)
    bound = 2 if n == 2 else n + 1
    def nonzero():
        x = rng.randrange(1, 2**n)
        return [(x >> i) & 1 for i in range(n)]

    counts = {m: {"empty": 0, "fixed": 0} for m in (8, 16)}
    zero = 0
    e = [1] + [0]*(n-1)
    fixed = [(e, e, e)]
    for _ in range(repeats):
        terms = [(nonzero(), nonzero(), nonzero()) for _ in range(bound)]
        t = expand(n, 2, terms)
        zero += int(not any(t))
        rows = [list(map(int, format(rng.getrandbits(n**3), f"0{n**3}b")))
                for _ in range(16)]
        y = measure(n, 2, rows, t)
        if not matches(n, 2, bound, rows, y, terms):
            raise AssertionError("generated witness rejected")
        for m, record in counts.items():
            for name, witness in (("empty", []), ("fixed", fixed)):
                accepted = matches(n, 2, bound, rows[:m], y[:m], witness)
                expected = not any(y[:m]) if name == "empty" else all(
                    row[0] == val for row, val in zip(rows[:m], y[:m]))
                if accepted != expected:
                    raise AssertionError("control disagrees with direct evaluation")
                record[name] += int(accepted)
    return dict(n=n, q=2, R=bound, seed=seed, trials=repeats,
                zero_tensor=zero, accepted_by_m=counts)


if __name__ == "__main__":
    print(json.dumps([trial(n, 4096, 2026121800+n) for n in (2, 4, 5, 6, 7)], indent=2))
