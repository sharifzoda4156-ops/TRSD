"""Measure dense public examples, not signature sizes or security levels."""
import argparse
import csv
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc

from src.fixture import HEADER, encode, decode, verify
from src.trsd import expand, measure, matches


def sample(n, q, m, r, seed):
    rng = Random(seed)
    rows = [[rng.randrange(q) for _ in range(n**3)] for _ in range(m)]
    def vector():
        while True:
            v = [rng.randrange(q) for _ in range(n)]
            if any(v):
                return v
    terms = [[vector() for _ in range(3)] for _ in range(r)]
    return dict(n=n, q=q, bound=r, rows=rows, y=measure(n,q,rows,expand(n,q,terms)), terms=terms)


def bench(n, q, m, r, seed):
    obj = sample(n, q, m, r, seed)
    blob = encode(**obj)
    if decode(blob) != obj or not verify(blob):
        raise AssertionError("round trip failed")
    json_size = len(json.dumps(obj, separators=(",", ":")).encode())
    width = (q-1).bit_length()
    row = dict(n=n, q=q, m=m, R=r, seed=seed, header_bytes=HEADER.size,
               A_bits=m*n**3*width, y_bits=m*width, terms_bits=3*n*r*width,
               binary_bytes=len(blob), compact_json_bytes=json_size)
    for name, operation in (("check", lambda: matches(**obj)),
                            ("decode_check", lambda: verify(blob))):
        samples = []
        for _ in range(9):
            start = perf_counter_ns()
            for _ in range(10):
                if not operation():
                    raise AssertionError("verification failed")
            samples.append((perf_counter_ns()-start)/10000)
        row[name+"_median_us"] = round(median(samples), 2)
        tracemalloc.start()
        operation()
        row[name+"_peak_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return row


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    records = [bench(n,q,16,n+1,20261218+n*1000+q)
               for q in (2,3,251) for n in (4,5,7)]
    with (out/"sizes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    obj = json.loads(Path(__file__).resolve().parents[1].joinpath("results/example.json").read_text())
    obj.pop("tensor")
    (out/"example.hex").write_text(encode(**obj).hex()+"\n")
    print(platform.python_implementation(), platform.python_version(), platform.system(),
          platform.machine(), len(records), "cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/local/t12"))
    main(parser.parse_args().out)
