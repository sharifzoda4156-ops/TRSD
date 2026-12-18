"""Portable, public test fixtures for TRSD v0.1. Never serialize private keys here."""
from struct import Struct

from src.trsd import _check, matches

HEADER = Struct(">4sBHHHH")  # magic, q, n, m, bound, number of terms
MAGIC = b"TRS1"
MAX_ELEMENTS = 1_000_000


def _layout(n, q, m, bound, count):
    for value, low, high in ((q, 2, 255), (n, 1, 65535), (m, 1, 65535),
                             (bound, 0, 65535), (count, 0, 65535)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("fixture parameter out of range")
    _check(n, q)
    if count > bound:
        raise ValueError("too many terms")
    public = m * (n**3 + 1)
    witness = 3*n*count
    if public + witness > MAX_ELEMENTS:
        raise ValueError("fixture exceeds the element limit")
    width = (q-1).bit_length()
    return width, public, witness


def _seq(value, size=None):
    if type(value) not in (tuple, list) or (size is not None and len(value) != size):
        raise ValueError("invalid sequence or dimension")
    return value


def _pack(values, width, q):
    out = bytearray()
    acc = used = 0
    for v in values:
        if type(v) is not int or not 0 <= v < q:
            raise ValueError("invalid field element")
        acc = (acc << width) | v
        used += width
        if used >= 8:
            used -= 8
            out.append(acc >> used)
            acc &= (1 << used)-1
    if used:
        out.append(acc << (8-used))
    return bytes(out)


def encode(n, q, bound, rows, y, terms):
    """Encode the statement and the supplied public example witness."""
    m, count = len(_seq(rows)), len(_seq(terms))
    width, _, _ = _layout(n, q, m, bound, count)
    def values():
        for row in rows:
            yield from _seq(row, n**3)
        yield from _seq(y, m)
        for term in terms:
            for v in _seq(term, 3):
                yield from _seq(v, n)
    return HEADER.pack(MAGIC, q, n, m, bound, count) + _pack(values(), width, q)


def decode(blob):
    """Decode canonical bytes. The arithmetic relation is checked separately."""
    if type(blob) is not bytes or len(blob) < HEADER.size:
        raise ValueError("incomplete header or invalid type")
    magic, q, n, m, bound, count = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError("unknown fixture version")
    width, public, witness = _layout(n, q, m, bound, count)
    bits = width * (public + witness)
    if len(blob) != HEADER.size + (bits+7)//8:
        raise ValueError("incorrect payload length")
    if blob[-1] & ((1 << (-bits % 8))-1):
        raise ValueError("nonzero padding")
    def values():
        acc = used = 0
        for b in memoryview(blob)[HEADER.size:]:
            acc = (acc << 8) | b
            used += 8
            while used >= width:
                used -= width
                x = acc >> used
                acc &= (1 << used)-1
                if x >= q:
                    raise ValueError("noncanonical field element")
                yield x
    stream = values()
    def take(size):
        return [next(stream) for _ in range(size)]
    return dict(n=n, q=q, bound=bound, rows=[take(n**3) for _ in range(m)],
                y=take(m), terms=[[take(n) for _ in range(3)] for _ in range(count)])


def verify(blob):
    """Raise ValueError for malformed bytes, return False for a wrong witness."""
    return matches(**decode(blob))
