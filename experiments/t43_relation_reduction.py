"""
Stage 9 (T43): Constructive Witness Padding / Equivalence Reduction (R_{<=R} -> R_{nz})
over GF(16) (characteristic 2, |GF(16)^*| = 15 >= 3).

Maps any witness W in R_{<=R}(pk, .) with y != 0 (allowing 0..R-1 degenerate triples
containing zero vectors) deterministically in O(R*n) time to a witness W' in R_{nz}(pk, .)
having all 3*R vectors strictly nonzero and identical tensor T(W') == T(W).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from src.trsd_v02 import GF16_MUL


def _is_nonzero_vec(v: Sequence[int]) -> bool:
    return any((int(x) & 0xF) != 0 for x in v)


def _is_active_triple(triple: Sequence[Sequence[int]]) -> bool:
    return all(_is_nonzero_vec(v) for v in triple)


def pad_witness_to_nonzero(
    terms: Sequence[Sequence[Sequence[int]]],
    n: int = 8,
    R: int = 16,
    split_scalar: int = 2,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    """
    Deterministic O(R*n) witness padding reduction R_{<=R} -> R_{nz} over GF(16).

    Preconditions:
      - `terms` has length `R`, each triple has 3 vectors of length `n` in 0..15.
      - At least one triple is active (all three vectors nonzero), which is guaranteed
        whenever T(W) != 0 (in particular whenever y = A * vec(T(W)) != 0).
      - `split_scalar` in GF(16) \\ {0, 1} (default 2 = x, so 1 ^ 2 = 3).

    Postconditions:
      - Returned witness W' has all 3*R vectors strictly nonzero.
      - T(W') == T(W) identically over GF(16).
    """
    if len(terms) != R:
        raise ValueError(f"expected R={R} triples, got {len(terms)}")
    lam = int(split_scalar) & 0xF
    if lam in (0, 1):
        raise ValueError("split_scalar must lie in GF(16) \\ {0, 1}")
    lam_comp = 1 ^ lam  # 1 + lam in char 2

    active_idx = None
    degenerate: List[int] = []
    out: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []

    for idx, triple in enumerate(terms):
        if len(triple) != 3 or any(len(v) != n for v in triple):
            raise ValueError(f"malformed triple at index {idx}")
        norm = tuple(tuple(int(x) & 0xF for x in v) for v in triple)
        out.append(norm)  # type: ignore[arg-type]
        if _is_active_triple(norm):
            if active_idx is None:
                active_idx = idx
        else:
            degenerate.append(idx)

    if active_idx is None:
        raise ValueError("witness has no active nonzero triple (T(W) == 0, impossible when y != 0)")

    # Fixed nonzero cancellation triple (e_0, e_0, e_0) for pairs in characteristic 2
    e0 = (1,) + (0,) * (n - 1)
    cancel_triple = (e0, e0, e0)

    # Replace pairs of degenerate triples with (e0, e0, e0) + (e0, e0, e0) == 0 in char 2
    k = 0
    while k + 1 < len(degenerate):
        out[degenerate[k]] = cancel_triple
        out[degenerate[k + 1]] = cancel_triple
        k += 2

    # If an odd number of degenerate triples existed, split the active triple
    # (u*, v*, w*) -> (u*, v*, lam * w*) + (u*, v*, (1 ^ lam) * w*)
    if k < len(degenerate):
        u_star, v_star, w_star = out[active_idx]
        w_a = tuple(GF16_MUL[lam][x] for x in w_star)
        w_b = tuple(GF16_MUL[lam_comp][x] for x in w_star)
        out[active_idx] = (u_star, v_star, w_a)
        out[degenerate[k]] = (u_star, v_star, w_b)

    return tuple(out)
