"""
T14, шаг 2: измеренный ранг как замена критерия A_b (перебор n = 3, 4).

Первый шаг T14 (experiments/t14_exact_linearization_rank.py) показал на отдельных точках,
что критерий T13 «система линеаризуется при степени b, если A_b >= C_b - 1» не является
мерой ранга: A_b даёт ложные «нет» и бывает отрицательным. Здесь это измерение пройдено
систематически по малым конфигурациям n = 3, 4 и проверено, чем именно можно заменить A_b.

## Объект (соглашение T13, дословно)

Пучок M(x) = M_0 + sum_{i=1}^{K} x_i M_i размера m x n' над простым F_q.
Неизвестные — по одному плюккерову r-минору на каждый r-набор столбцов прокола,
умноженному на моном степени <= b от x:

    C_b = C(n', r) * C(K + b, b).

Уравнения — линейные по плюккеровым переменным тождества Support Minors степени b:
разложение det M[R, T] = 0 по столбцу для (r+1)-набора столбцов T и (r+1)-набора строк R,
умноженное на все мономы степени <= b-1 (переменные — x, коэффициенты — M).

## Что измеряется (без формулы)

  rank_b     — ранг матрицы коэффициентов (метод Гаусса над F_q);
  rank_{b-1} — ранг подсистемы из тождеств степеней <= b-1;
  content_b  = rank_b - rank_{b-1} — сколько НОВЫХ уравнений приносит степень b;
  n_eqs_b    — число строк (тождеств) степени <= b; это верхняя граница ранга;
  A_b        — формула T13 (включения-исключения) — только для сравнения.

Вердикты «линеаризация при степени b»:
  heuristic_ok = A_b >= C_b - 1       (T13 как есть);
  exact_ok     = rank_b >= C_b - 1    (измеренный ранг);
  content_ok   = content_b >= C_b - 1 (измеренный прирост);
  bound_ok     = n_eqs_b >= C_b - 1   (необходимое условие по числу строк).

## Что получается (числа — из прогона run_tables, q=101, seed=2026)

1. **Ранг линеаризации различает «есть точка ранга r» и «нет» на посаженной точке.**
   Если у пучка есть точка x* ранга r (rank M(x*) = r, это проверяется прямым рангом
   M(x*)), то rank_b = C_b - 1: ядро одномерно, плюккеров вектор читается. У случайного
   пучка той же формы (решения нет) rank_b = C_b — ядро тривиально.
   См. planted_check: 4x4 r=2 → 17 против 18; 5x5 r=2 → 19 против 20; 6x6 r=3 → 39 против 40.

2. **На случайном пучке ранг равен C_b почти всегда.** По всей сетке (n = 3, 4 — 52
   конфигурации) ни одного провала до C_b - 1: rank_b = C_b. Значит критерий
   «rank_b >= C_b - 1» сам по себе ничего не отличает — пустое ядро даёт «да» точно так
   же, как одномерное. Замена A_b на одно число rank_b не годится: нужен именно факт
   падения ранга на 1 (rank_b = C_b - 1) или проверка посадки.

3. **Формула A_b — плохая замена рангу.** На той же сетке 10 из 52 конфигураций —
   расхождения, и все они ложные «нет» T13: A_b < C_b - 1, тогда как измеренный ранг
   равен C_b. A_b также бывает отрицательной (2 случая: −45 и −4158).

4. **Независимое необходимое условие без замеров** — число строк:
   rank_b <= n_eqs_b = C(n', r+1) * C(m, r+1) * C(K + b - 1, b - 1),
   поэтому rank_b >= C_b - 1 невозможно при n_eqs_b < C_b - 1. В переборе оно
   согласуется с измеренным рангом во всех 52 случаях и не требует вычисления матрицы.
   Для коридорной точки (n = 7, r = 240, K = 70) оно выполняется при b = 1
   (n_eqs = 2.1e16 >> C_1 - 1 = 5.0e11), то есть коридор этим условием не закрывается,
   и точный ранг там по-прежнему не измерен (C_1 ~ 5e11 столбцов).

Запуск:
    python3 -m experiments.t14_criterion_replacement
"""

from dataclasses import dataclass
import math
import random
from typing import Sequence

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree
from experiments.t14_exact_linearization_rank import (
    _monomials_at_most,
    column_minor_identities,
    formula_A_b,
    generic_pencil,
    rank_mod,
)


# --------------------------------------------------------------------------
# Измерение
# --------------------------------------------------------------------------


def rank_profile(
    pencil: Sequence[Sequence[Sequence[int]]],
    r: int,
    b: int,
    q: int,
    n_prime: int,
) -> tuple[int, int, int]:
    """(число уравнений степени <= b, число столбцов C_b, точный ранг)."""
    K = len(pencil) - 1
    m_mat = len(pencil[0])
    identities, col_sets = column_minor_identities(pencil, r, n_prime, m_mat, q)
    n_minors = len(col_sets)
    monos = _monomials_at_most(K, b)
    mults = _monomials_at_most(K, b - 1)
    mono_index = {mono: mi for mi, mono in enumerate(monos)}
    n_cols = n_minors * len(monos)
    equations: list[list[int]] = []
    for terms in identities:
        for mult in mults:
            row = [0] * n_cols
            nz = False
            for coeff, ci in terms:
                for mono, coef in coeff.items():
                    full = tuple(sorted(mono + mult))
                    mi = mono_index.get(full)
                    if mi is None:
                        continue
                    col = ci * len(monos) + mi
                    row[col] = (row[col] + coef) % q
                    nz = True
            if nz:
                equations.append(row)
    rank = rank_mod(equations, q) if equations else 0
    return len(equations), n_cols, rank


def n_equations_bound(m_mat: int, n_prime: int, r: int, K: int, b: int) -> int:
    """
    Число строк линеаризации степени b — и тем самым верхняя граница её ранга.

    Столбцовое тождество Support Minors строится так: (r+1)-набор столбцов T,
    r-набор строк Rs и дополнительная строка, не входящая в Rs. Таких тождеств
    C(n', r+1) * C(m, r) * (m - r) = C(n', r+1) * C(m, r+1) * (r + 1) штук
    (каждый (r+1)-набор строк даёт r+1 разных разложения), и каждое умножено на все
    мономы степени <= b - 1 от K переменных x, их C(K + b - 1, b - 1).

    Пересчёт через (r+1)-наборы строк: C(m, r) * (m - r) = C(m, r+1) * (r + 1).
    """
    if b < 1 or K < 0 or r + 1 > min(m_mat, n_prime):
        return 0
    return (
        math.comb(n_prime, r + 1)
        * math.comb(m_mat, r + 1)
        * (r + 1)
        * math.comb(K + b - 1, b - 1)
    )


# --------------------------------------------------------------------------
# Вердикты
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CriterionRow:
    n: int
    m_mat: int
    n_prime: int
    r: int
    K: int
    b: int
    planted: bool
    C_b: int
    n_eqs: int
    rank_b: int
    rank_lower: int
    formula_A_b: int

    @property
    def content(self) -> int:
        return self.rank_b - self.rank_lower

    @property
    def heuristic_ok(self) -> bool:
        return self.formula_A_b >= self.C_b - 1

    @property
    def exact_ok(self) -> bool:
        return self.rank_b >= self.C_b - 1

    @property
    def content_ok(self) -> bool:
        return self.content >= self.C_b - 1

    @property
    def bound_ok(self) -> bool:
        return self.n_eqs >= self.C_b - 1

    @property
    def kernel_dim(self) -> int:
        return self.C_b - self.rank_b

    def as_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "m_mat": self.m_mat,
            "n_prime": self.n_prime,
            "r": self.r,
            "K": self.K,
            "b": self.b,
            "planted": self.planted,
            "C_b": self.C_b,
            "n_eqs": self.n_eqs,
            "rank_b": self.rank_b,
            "rank_lower": self.rank_lower,
            "content": self.content,
            "kernel_dim": self.kernel_dim,
            "formula_A_b": self.formula_A_b,
            "heuristic_ok": self.heuristic_ok,
            "exact_ok": self.exact_ok,
            "content_ok": self.content_ok,
            "bound_ok": self.bound_ok,
        }


def planted_rank_r_pencil(
    q: int, m_mat: int, n_mat: int, r: int, K: int, seed: int
) -> list[list[list[int]]]:
    """Пучок M(x) = M_0 + sum x_i M_i с rank M(x*) = r в известной точке x*."""
    return planted_rank_r_pencil_with_point(q, m_mat, n_mat, r, K, seed)[0]


def planted_rank_r_pencil_with_point(
    q: int, m_mat: int, n_mat: int, r: int, K: int, seed: int
) -> tuple[list[list[list[int]]], list[int]]:
    """То же, что planted_rank_r_pencil, но вместе с точкой x*, где ранг равен r."""
    rng = random.Random(seed)
    mats = [[[rng.randrange(q) for _ in range(n_mat)] for _ in range(m_mat)] for _ in range(K)]
    target = [[0] * n_mat for _ in range(m_mat)]
    for t in range(r):
        target[t][t] = rng.randrange(1, q)
    xstar = [rng.randrange(1, q) for _ in range(K)]
    m0 = [
        [
            (target[i][j] - sum(xstar[t] * mats[t][i][j] for t in range(K))) % q
            for j in range(n_mat)
        ]
        for i in range(m_mat)
    ]
    return [m0] + mats, xstar


def pencil_value(
    pencil: Sequence[Sequence[Sequence[int]]], x: Sequence[int], q: int
) -> list[list[int]]:
    """M(x) — матрица пучка в точке x."""
    K = len(pencil) - 1
    m_mat = len(pencil[0])
    n_mat = len(pencil[0][0])
    return [
        [
            (pencil[0][i][j] + sum(x[t] * pencil[t + 1][i][j] for t in range(K))) % q
            for j in range(n_mat)
        ]
        for i in range(m_mat)
    ]


def planted_check(
    q: int, m_mat: int, n_mat: int, r: int, K: int, b: int, seed: int = 11
) -> dict[str, int]:
    """
    Контроль корректности «посаженного» пучка: ранг M(x*) равен ровно r, ранг
    линеаризации равен C_b - 1 (ядро одномерно), тогда как у случайного пучка
    той же формы ранг линеаризации равен C_b (ядро тривиально).
    """
    pencil, xstar = planted_rank_r_pencil_with_point(q, m_mat, n_mat, r, K, seed)
    # проверяем, что в посаженной точке ранг M(x*) равен ровно r
    at_point = rank_mod(pencil_value(pencil, xstar, q), q)
    n_eqs, n_cols, rank_b = rank_profile(pencil, r, b, q, n_mat)
    gen = generic_pencil(random.Random(seed + 7), m_mat, n_mat, K, q)
    _, _, rank_gen = rank_profile(gen, r, b, q, n_mat)
    return {
        "rank_at_some_x": at_point,
        "rank_planted": rank_b,
        "rank_generic": rank_gen,
        "C_b": n_cols,
        "n_eqs": n_eqs,
    }


def criterion_row(
    n: int,
    m_mat: int,
    n_prime: int,
    r: int,
    K: int,
    b: int,
    seed: int = 2026,
    q: int = 101,
    planted: bool = False,
) -> CriterionRow:
    """Все вердикты для одной системы (случайный пучок или пучок с точкой ранга r)."""
    if planted:
        pencil = planted_rank_r_pencil(q, m_mat, n_prime, r, K, seed + 101)
    else:
        pencil = generic_pencil(random.Random(seed), m_mat, n_prime, K, q)
    n_eqs, n_cols, rank_b = rank_profile(pencil, r, b, q, n_prime)
    rank_lower = 0
    if b >= 2:
        _, _, rank_lower = rank_profile(pencil, r, b - 1, q, n_prime)
    return CriterionRow(
        n=n,
        m_mat=m_mat,
        n_prime=n_prime,
        r=r,
        K=K,
        b=b,
        planted=planted,
        C_b=n_cols,
        n_eqs=n_eqs,
        rank_b=rank_b,
        rank_lower=rank_lower,
        formula_A_b=formula_A_b(m_mat, n_prime, K, r, b),
    )


# --------------------------------------------------------------------------
# Сетка n = 3, 4
# --------------------------------------------------------------------------


def enumeration_grid(
    n_values: Sequence[int] = (3, 4),
    b_values: Sequence[int] = (1, 2),
    K_values: Sequence[int] = (1, 2),
    max_cols: int = 130,
    max_eqs: int = 20000,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    (n, m, n', r, K, b) для n = 3, 4 в пределах бюджета замера: C_b <= max_cols,
    число уравнений <= max_eqs.

    m = min(nrows, ncols) — меньшая сторона K_p(T); n' — проколы T13: n' = m и
    n' = r + extra (extra = 1, 2, 3 — столько столбцов оставляет r_extra_ker);
    r идёт от r_kosz_max вниз на 1..2. Бюджет технический: ранг матрицы C_b x C_b
    методом Гаусса при C_b ~ 10^3 занимает уже десятки секунд.
    """
    grid: list[tuple[int, int, int, int, int, int]] = []
    for n in n_values:
        spec = koszul_spec(n)
        m = min(spec.nrows, spec.ncols)
        for r in sorted(
            {spec.r_kosz_max, max(1, spec.r_kosz_max - 1), max(1, spec.r_kosz_max - 2)}
        ):
            if r <= 0 or r >= m:
                continue
            nprimes = {m}
            for extra in (1, 2, 3):
                if r + extra < m:
                    nprimes.add(r + extra)
            for n_prime in sorted(nprimes):
                for K in K_values:
                    for b in b_values:
                        n_cols = math.comb(n_prime, r) * math.comb(K + b, b)
                        n_eqs = n_equations_bound(m, n_prime, r, K, b)
                        if n_cols <= max_cols and n_eqs <= max_eqs:
                            grid.append((n, m, n_prime, r, K, b))
    return grid


def criterion_rows(
    grid: Sequence[tuple[int, int, int, int, int, int]] | None = None,
    seed: int = 2026,
    q: int = 101,
) -> list[CriterionRow]:
    """По одной строке на конфигурацию сетки: случайный пучок."""
    if grid is None:
        grid = enumeration_grid()
    return [criterion_row(*case, seed=seed, q=q) for case in grid]


def summarise(rows: Sequence[CriterionRow]) -> dict[str, int]:
    return {
        "total": len(rows),
        "heuristic_mismatch": sum(1 for x in rows if x.heuristic_ok != x.exact_ok),
        "bound_mismatch": sum(1 for x in rows if x.bound_ok != x.exact_ok),
        "heuristic_false_yes": sum(1 for x in rows if x.heuristic_ok and not x.exact_ok),
        "heuristic_false_no": sum(1 for x in rows if x.exact_ok and not x.heuristic_ok),
        "bound_false_yes": sum(1 for x in rows if x.bound_ok and not x.exact_ok),
        "bound_false_no": sum(1 for x in rows if x.exact_ok and not x.bound_ok),
        "negative_A_b": sum(1 for x in rows if x.formula_A_b < 0),
        "rank_equals_C_b": sum(1 for x in rows if x.rank_b == x.C_b),
        "rank_equals_C_b_minus_1": sum(1 for x in rows if x.rank_b == x.C_b - 1),
        "rank_below_C_b_minus_1": sum(1 for x in rows if x.rank_b < x.C_b - 1),
    }


def _print_table(rows: Sequence[CriterionRow]) -> None:
    print(
        f"{'n':<2} | {'m x n\'':<7} | {'r':<3} | {'K':<2} | {'b':<2} | {'C_b':<6} | {'строк':<7} | "
        f"{'ранг':<6} | {'ранг<':<5} | {'прирост':<7} | {'A_b':<7} | эвр | точн| гр."
    )
    print("-" * 96)
    for x in rows:
        print(
            f"{x.n:<2} | {x.m_mat}x{x.n_prime:<5} | {x.r:<3} | {x.K:<2} | {x.b:<2} | {x.C_b:<6} | "
            f"{x.n_eqs:<7} | {x.rank_b:<6} | {x.rank_lower:<5} | {x.content:<7} | "
            f"{x.formula_A_b:<7} | {'да ' if x.heuristic_ok else 'нет':<3} | "
            f"{'да ' if x.exact_ok else 'нет':<4}| {'да' if x.bound_ok else 'нет'}"
        )


def run_tables(seed: int = 2026, q: int = 101) -> None:
    print("T14 (шаг 2): измеренный ранг как замена критерия A_b")
    print(f"Генератор: random.Random({seed}); поле F_{q}")
    print("эвр = T13 (A_b >= C_b-1); точн = измеренный ранг >= C_b-1;")
    print("гр. = необходимое условие по числу строк (rank <= число строк);")
    print("прирост = rank_b - rank_{b-1}.")

    print("\n--- Контроль: посаженная точка ранга r против случайного пучка ---")
    for m_mat, n_mat, r, K, b in ((4, 4, 2, 2, 1), (5, 5, 2, 1, 1), (6, 6, 3, 1, 1)):
        chk = planted_check(q, m_mat, n_mat, r, K, b)
        print(
            f"{m_mat}x{n_mat} r={r} K={K} b={b}: ранг M(x)={chk['rank_at_some_x']} "
            f"(должно {r}); ранг линеаризации: посаженный={chk['rank_planted']} "
            f"случайный={chk['rank_generic']} при C_b={chk['C_b']} (ядро "
            f"{chk['C_b'] - chk['rank_planted']} vs {chk['C_b'] - chk['rank_generic']})"
        )

    rows = criterion_rows(seed=seed, q=q)
    print("\n--- Перебор n=3,4 (случайные пучки): измеренный ранг против формулы A_b ---")
    _print_table(rows)

    stats = summarise(rows)
    print("\nИтог по сетке:")
    for key, value in stats.items():
        print(f"  {key:<26} {value}")

    print("\n--- Расхождения T13 с измеренным рангом ---")
    disagree = [x for x in rows if x.heuristic_ok != x.exact_ok]
    if not disagree:
        print("  нет")
    for x in disagree:
        kind = "ложное «да»" if x.heuristic_ok else "ложное «нет»"
        print(
            f"  n={x.n} {x.m_mat}x{x.n_prime} r={x.r} K={x.K} b={x.b}: {kind} T13 "
            f"(A_b={x.formula_A_b}, C_b-1={x.C_b - 1}), измеренный ранг {x.rank_b}"
        )

    print("\n--- Коридорная точка T13: критерий по числу строк вместо A_b ---")
    spec = koszul_spec(7)
    m = min(spec.nrows, spec.ncols)
    r_res, K = 240, 70
    c1 = math.comb(m, r_res) * math.comb(K + 1, 1)
    b1 = n_equations_bound(m, m, r_res, K, 1)
    print(f"n=7, K_p(T): {spec.nrows}x{spec.ncols}, r_res={r_res}, K={K}")
    print(f"C_b(b=1) = {c1}")
    print(f"необходимое условие (строк b=1): {b1} >= {c1 - 1} ? {b1 >= c1 - 1}")
    print(f"A_b(b=1) = {formula_A_b(m, m, K, r_res, 1)}")
    print(
        f"sm_linearization_degree(max_b=12) = "
        f"{sm_linearization_degree(m, m, K, r_res, max_b=12)}"
    )


if __name__ == "__main__":
    run_tables()
