"""Forward distribution audit for the small prime-field examples in TRSD v0.1."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform
from random import Random
import shutil
import subprocess
import sys
import time
import tracemalloc

from src.trsd import expand, measure

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261218, 20261219, 20261220, 20261221)
N, R, M, REPEATS = 2, 2, 3, 4096
EVENTS = ("rank0", "rank1", "rank2", "same_tensor", "same_output", "distinct_same_output")


def exact(q):
    """Count all ordered pairs of simple tensors, preserving factor multiplicity."""
    vectors = [v for v in product(range(q), repeat=N) if any(v)]
    singles = Counter(tuple(expand(N, q, [triple])) for triple in product(vectors, repeat=3))
    pairs = Counter()
    for a, aw in singles.items():
        for b, bw in singles.items():
            pairs[tuple((x+y) % q for x, y in zip(a, b))] += aw*bw
    zero = (0,)*(N**3)
    support = sorted(set(pairs) | set(singles) | {zero})
    ranks = {t: 0 if t == zero else 1 if t in singles else 2 for t in support}
    return pairs, ranks


def probabilities(weights, ranks, q):
    total = sum(weights.values())
    ps = [Fraction(sum(weights[t] for t in ranks if ranks[t] == k), total) for k in range(3)]
    same = Fraction(sum(w*w for w in weights.values()), total**2)
    extra = (1-same) / q**M
    return dict(zip(EVENTS, ps+[same, same+extra, extra]))


def draw(rng, q):
    def nonzero():
        while True:
            v = tuple(rng.randrange(q) for _ in range(N))
            if any(v):
                return v
    terms = [(nonzero(), nonzero(), nonzero()) for _ in range(R)]
    return tuple(expand(N, q, terms))


def sample(q, ranks, law, seed, repeats):
    # Separate streams for A and both draws. Each pair shares a fresh A.
    streams = [Random(f"{seed}/{q}/{law}/{role}") for role in ("A", "X", "Y")]
    arng, xrng, yrng = streams
    support = sorted(ranks)
    counts = dict.fromkeys(EVENTS, 0)
    for _ in range(repeats):
        rows = [[arng.randrange(q) for _ in range(N**3)] for _ in range(M)]
        if law == "factors":
            x, y = draw(xrng, q), draw(yrng, q)
        elif law == "uniform":
            x, y = xrng.choice(support), yrng.choice(support)
        else:
            raise ValueError(law)
        hit = measure(N, q, rows, x) == measure(N, q, rows, y)
        counts[f"rank{ranks[x]}"] += 1
        counts["same_tensor"] += x == y
        counts["same_output"] += hit
        counts["distinct_same_output"] += hit and x != y
    return counts


def wilson(hits, trials):
    if not 0 <= hits <= trials or trials <= 0:
        raise ValueError("invalid counts")
    z = 1.959963984540054
    p = hits / trials
    den = 1 + z*z/trials
    mid = (p + z*z/(2*trials)) / den
    half = z*sqrt((p*(1-p)+z*z/(4*trials))/trials) / den
    return (0.0 if hits == 0 else mid-half, 1.0 if hits == trials else mid+half)


def save(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def version(tool):
    exe = shutil.which(tool)
    if not exe:
        return "not installed on PATH"
    try:
        p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
        return (p.stdout or p.stderr).strip().splitlines()[0] if not p.returncode else "probe failed"
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return "probe failed"


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    records, estimates, classes, timings = [], [], [], []
    for q in (2, 3):
        pairs, ranks = exact(q)
        hist = Counter((ranks[t], pairs[t]) for t in ranks)
        for (rank, multiplicity), size in sorted(hist.items()):
            classes.append(dict(q=q, rank=rank, factor_tuples=multiplicity, tensors=size))
        for law, weights in (("factors", pairs), ("uniform", dict.fromkeys(ranks, 1))):
            targets = probabilities(weights, ranks, q)
            total = Counter()
            for seed in SEEDS:
                tracemalloc.start()
                start = time.perf_counter()
                counts = sample(q, ranks, law, seed, REPEATS)
                duration = time.perf_counter()-start
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                info = dict(n=N, q=q, R=R, m=M, law=law, seed=seed, pairs=REPEATS)
                records.append(dict(**info, **counts))
                timings.append(dict(**info, seconds=round(duration, 6), peak_python_bytes=peak))
                total.update(counts)
            trials = REPEATS*len(SEEDS)
            for event, prob in targets.items():
                lo, hi = wilson(total[event], trials)
                estimates.append(dict(q=q, law=law, event=event, hits=total[event], pairs=trials,
                                      fraction=str(prob), exact=float(prob), observed=total[event]/trials,
                                      wilson_low=lo, wilson_high=hi))
    for name, rows in (("runs", records), ("summary", estimates), ("classes", classes), ("resources", timings)):
        save(out / (name+".csv"), rows)
    paths = ["src/trsd.py", "experiments/repro.py"]
    meta = dict(python=sys.version.split()[0], implementation=platform.python_implementation(),
                system=platform.system(), machine=platform.machine(), sage=version("sage"),
                singular=version("Singular"), clock="perf_counter", memory="tracemalloc sampling peak",
                rng="random.Random, version 2 string seeds", seeds=SEEDS,
                code_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                data_sha256={p: sha256((out/p).read_bytes()).hexdigest()
                             for p in ("runs.csv", "classes.csv", "summary.csv")})
    (out/"environment.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"results/local/repro")
    run(parser.parse_args().out)
