"""Исполняемая игра EUF-CMA (T33 §1) для TRSD-SIG-v1 и набор противников.

Челленджер: KeyGen, оракул подписи Sign (каждый запрос, включая отказ, попадает
в список Q), победа при Verify(M*, sigma*) = true и M* не из Q. Игра классическая
(квантовые запросы в QROM здесь не моделируются). Выигрыш любого противника
из набора считается провалом: набор нужен как регрессионный контроль, а не как
доказательство стойкости.

Запуск: python -m experiments.euf_cma_game [--profile tzk2-fast] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from typing import Callable, List, Optional, Tuple

from src.trsd_signature import KeyGen, Sign, Verify

Forgery = Optional[Tuple[bytes, bytes]]


class Challenger:
    def __init__(self, profile: str, max_queries: int = 4, engine=None):
        self.profile = profile
        self.engine = engine
        pair = KeyGen(profile, engine=engine)
        if pair is None:
            raise RuntimeError("KeyGen failed")
        self.pk, self._sk = pair
        self.queries: List[bytes] = []
        self.max_queries = max_queries

    def sign(self, message: bytes) -> Optional[bytes]:
        if len(self.queries) >= self.max_queries:
            raise RuntimeError("query budget exhausted")
        self.queries.append(message)  # включая возможный отказ
        return Sign(self.profile, self._sk, message, engine=self.engine)

    def finish(self, forgery: Forgery) -> bool:
        if forgery is None:
            return False
        m, s = forgery
        return m not in self.queries and Verify(self.profile, self.pk, m, s, engine=self.engine)


# ---- противники: каждый получает челленджера и возвращает (M*, sigma*) ----

def adv_replay_new_message(ch: Challenger, rng) -> Forgery:
    s = ch.sign(b"m0")
    return (b"m1", s) if s else None


def adv_message_extension(ch: Challenger, rng) -> Forgery:
    s = ch.sign(b"m0")
    return (b"m0" + b"\x00", s) if s else None


def adv_bitflip_signature(ch: Challenger, rng) -> Forgery:
    s = ch.sign(b"m0")
    if not s:
        return None
    t = bytearray(s)
    t[rng.randrange(5, len(t))] ^= 1 << rng.randrange(8)
    return b"m1", bytes(t)


def adv_splice_two_signatures(ch: Challenger, rng) -> Forgery:
    a, b = ch.sign(b"a"), ch.sign(b"b")
    if not (a and b):
        return None
    cut = rng.randrange(89, len(a))
    return b"c", a[:cut] + b[cut:]


def adv_random_signature(ch: Challenger, rng) -> Forgery:
    return b"fresh", b"TZK2" + bytes([11 if ch.profile == "tzk2-fast" else 12 if ch.profile == "tzk2-small" else 13]) + rng.randbytes(4841 - 5)


def adv_zero_padding_malleability(ch: Challenger, rng) -> Forgery:
    """Подпись на ранее запрошенном сообщении с изменённым заполнением: M* в Q, победы быть не должно."""
    s = ch.sign(b"m0")
    return (b"m1", s[:-1] + bytes([s[-1] ^ 1])) if s else None


ADVERSARIES: List[Tuple[str, Callable]] = [
    ("replay_on_new_message", adv_replay_new_message),
    ("message_extension", adv_message_extension),
    ("bitflip_signature", adv_bitflip_signature),
    ("splice_two_signatures", adv_splice_two_signatures),
    ("random_signature", adv_random_signature),
    ("padding_tamper", adv_zero_padding_malleability),
]


def play(profile: str, rounds: int, seed: int, engine=None):
    rows = []
    for name, adv in ADVERSARIES:
        wins, t0 = 0, time.time()
        for r in range(rounds):
            ch = Challenger(profile, engine=engine)
            rng = random.Random(seed * 1000 + r)
            try:
                wins += ch.finish(adv(ch, rng))
            except Exception:
                pass
        rows.append({"adversary": name, "rounds": rounds, "wins": wins, "sec": round(time.time() - t0, 1)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="tzk2-fast")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json")
    ap.add_argument("--engine", choices=["auto", "python"], default="auto",
                    help="auto: C99 (AES-NI или portable), иначе Python")
    a = ap.parse_args(argv)
    engine, name = None, "python"
    if a.engine == "auto":
        from experiments.t30_c99_aesni_ct_engine import build_tzk2_c_engines
        eng = build_tzk2_c_engines()
        for key in ("c99-aesni-pclmul", "c99-arm64-crypto", "c99-portable"):
            if eng.get(key) is not None:
                engine, name = eng[key], key
                break
    print("engine:", name)
    rows = play(a.profile, a.rounds, a.seed, engine)
    print(f"{'adversary':28} rounds wins  sec")
    for r in rows:
        print(f"{r['adversary']:28} {r['rounds']:6} {r['wins']:4} {r['sec']:5}")
    total = sum(r["wins"] for r in rows)
    print("RESULT:", "no forgeries" if total == 0 else f"FORGERY FOUND ({total})")
    if a.json:
        json.dump({"profile": a.profile, "engine": name, "rows": rows, "forgeries": total}, open(a.json, "w"), indent=1)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
