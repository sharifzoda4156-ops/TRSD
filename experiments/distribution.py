"""Exact forward counts for the 2 x 2 x 2 binary example. No sampling."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json

from src.trsd import expand


def summary():
    vectors = ((0, 1), (1, 0), (1, 1))
    terms = list(product(vectors, repeat=3))
    zero = (0,) * 8
    singles = {tuple(expand(2, 2, [term])) for term in terms}
    counts = Counter(tuple(expand(2, 2, pair)) for pair in product(terms, repeat=2))
    support = {zero} | singles | set(counts)
    histogram = Counter((0 if t == zero else 1 if t in singles else 2, counts[t])
                        for t in support)
    total = sum(counts.values())
    distance = sum(abs(Fraction(counts[t], total) - Fraction(1, len(support)))
                   for t in support) / 2
    return {
        "field": 2, "dimension": 2, "terms": 2,
        "ordered_pairs": total, "distinct_tensors": len(support),
        "total_variation": str(distance),
        "classes": [{"rank": rank, "pairs_per_tensor": weight, "tensors": size}
                    for (rank, weight), size in sorted(histogram.items())],
    }


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
