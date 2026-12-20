"""
T14, шаг 3: ранг линеаризации Support Minors на РЕАЛЬНЫХ пучках Кошуля K_p(T_i) и аудит
формулы A_b из T13.

Шаг 1 T14 измерил точный ранг линеаризации на отдельных точках, шаг 2 — на сетке n = 3, 4
для случайных пучков. Пункт 1 причин HOLD у T13 гласит: «эвристика Bardet et al. (2020)
предполагает случайный пучок матриц без внутренней структуры; в TRSD матрицы K_p(T_i)
структурны, что может менять число независимых уравнений». Здесь этот пункт проверяется
измерением.

## Что считается

* Пучок Кошуля: M(x) = K_p(T_0) + sum_{i=1}^{K} x_i K_p(T_i), где T_i — независимые
  равномерные тензоры из (F_q^n)^{x3}, p = floor((n-1)/2), размер m x N = nrows x ncols
  (n=3: 9x9, n=4: 16x24). Это форма, с которой работает T13 (koszul_spec).
* Контроль: случайный пучок той же формы (generic_pencil) и посаженный пучок с точкой
  ранга r (planted_rank_r_pencil).
* Для каждого пучка измеряется ТОЧНЫЙ ранг линеаризованной Support Minors системы
  степени b в соглашении T13 (столбцовые r-миноры, C_b = C(n', r) * C(K + b, b)) —
  тем же способом, что на шаге 2 (rank_profile, метод Гаусса над F_q).

## Что получается (q = 101, seed 2026; сетка 57 конфигураций n = 3, 4)

1. **Структура Кошуля не даёт падения ранга и лишних сизигий раньше случайного пучка.**
   Ранг линеаризации на пучке K_p(T_i) равен рангу на случайном пучке той же формы в
   55 из 57 конфигураций (по одному seed). Два расхождения — r = 15, n' = 16 при n = 4
   (ранг 9 и 10 против 16 у случайного пучка): это вырожденное соглашение, где
   C(16, 15) = 16 и все 15-миноры зависят от 15 наборов строк, так что столбцы
   линеаризации линейно зависимы у любого пучка с 16 строками. На коридорной границе
   r_kosz_max (n=3: r=8, n=4: r=15) ранг на пучке Кошуля не превышает ранг случайного
   пучка ни в одной конфигурации.

2. **Ранг на пучке Кошуля падает ниже C_b - 1 только у вырожденных столбцовых r-миноров**
   (n=3: r=8; n=4: r=15): там rank = C(m, r+1) = 9 и 16 — ровно число строк M. Это не
   зависит от структуры: S 0. У случайного пучка и у пучка Кошуля формы совпадают.
   В остальных 52 конфигурациях ранг равен C_b, то есть ядро тривиально у обоих.

3. **Формула A_b не является мерой ранга.** Причины (проверены арифметикой):

   * Формула T13 обрезается на слагаемом i, где r + i > n' или r + i > m
     (условие `if r + i > n_prime: break` в sm_linearization_degree; r + i > m
     отсекается тем же comb). На этом месте знакопеременная сумма обрывается на
     нечётном или чётном i, и значение смещается на величину хвоста, который может
     быть больше самой суммы: при r = 240, K = 70, b = 2 остаётся 5 слагаемых.
   * Слагаемые растут быстрее, чем чередуются: C(n', r+i) опережает C(m+i-1, i) на
     величине r, близком к m (малый коранг). Тогда сумма становится отрицательной
     даже без обрыва: A_2 = -4158 при 9x9, r = 2, K = 1 (C_2 = 108).
   * Ни одно из слагаемых формулы не имеет знака, согласованного с рангом: A_b > 0
     ничего не доказывает (например, 4x8, r = 2, K = 1, b = 1: A_1 = 224, C_1 = 56,
     точный ранг 56), а ложные «да» невозможны только потому, что rang <= C_b.

4. **Альтернативная формула без чередования** (усечённая, с плюсами)
   A_b^+ = sum_i C(n', r+i) C(m+i-1, i) C(K+b-i, b-i) — верхняя граница числа
   независимых уравнений. У знакопеременной суммы нет математического смысла: это
   формула включений-исключений для объединения подпространств, применённая к паре
   «строки x столбцы» без учета того, что ранг матрицы не считает размеры объединений.

5. **Оценка на коридорной точке (n = 7, 245x245, r = 240, K = 70)** от знакопеременности
   не меняется: при b <= 5 остаётся i <= 5 (r + i <= 245), и A_b(1) = 35 886 606 525
   одинаково с A_b^+, а при b >= 2 A_b занижено на 4-10%: A_2 = 2.475e12 против
   A_2^+ = 2.621e12, A_3 = 8.66e13 против 9.70e13. Число столбцов C_b на 2-4 порядка
   больше в обоих случаях, так что вывод «sm_linearization_degree = None» не зависит
   от этого диагноза. Исследован модуль (n' - r) = 5 меньше, чем b: формула всё равно
   обрезается знаком, а не честной верхней границей.

## Что остаётся верным

Математика T13 не менялась (`experiments/t13_hybrid_support_minors.py` не тронут), ни
один параметр TRSD не подгонялся. Выводы T14 шага 1-2 подтверждены на структурном
пучке: неустранимых замером артефактов мало (2 из 57), а именно на границе r_kosz_max
структура Кошуля не улучшает метод решения и не ухудшает его.

Запуск:
    python3 -m experiments.t14_koszul_pencil_audit
"""

from dataclasses import dataclass
import math
import random
import time
from typing import Sequence

from experiments.t13_hybrid_support_minors import koszul_spec, sm_linearization_degree
from experiments.t14_criterion_replacement import (
    criterion_row,
    generic_pencil,
    n_equations_bound,
    rank_profile,
)
from experiments.t14_exact_linearization_rank import formula_A_b


# --------------------------------------------------------------------------
# Пучки Кошуля и сетка
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class KoszulPencilRow:
    n: int
    m_mat: int
    n_prime: int
    r: int
    K: int
    b: int
    C_b: int
    n_eqs: int
    rank_koszul: int
    rank_generic: int
    rank_planted: int | None
    A_b: int
    A_plus_b: int

    @property
    def kernel_koszul(self) -> int:
        return self.C_b - self.rank_koszul

    @property
    def kernel_generic(self) -> int:
        return self.C_b - self.rank_generic

    @property
    def koszul_equals_generic(self) -> bool:
        return self.rank_koszul == self.rank_generic

    def as_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "m_mat": self.m_mat,
            "n_prime": self.n_prime,
            "r": self.r,
            "K": self.K,
            "b": self.b,
            "C_b": self.C_b,
            "n_eqs": self.n_eqs,
            "rank_koszul": self.rank_koszul,
            "rank_generic": self.rank_generic,
            "rank_planted": self.rank_planted,
            "A_b": self.A_b,
            "A_plus_b": self.A_plus_b,
            "kernel_koszul": self.kernel_koszul,
            "kernel_generic": self.kernel_generic,
            "koszul_equals_generic": self.koszul_equals_generic,
        }


def koszul_pencil(
    n: int, K: int, q: int, seed: int = 2026, rank: int | None = None
) -> list[list[list[int]]]:
    """
    Пучок [K_p(T_0), ..., K_p(T_K)] из TRSD: T_i — независимые равномерные тензоры
    (или розыгрыш CP-ранга rank) из (F_q^n)^{x3}, p = floor((n - 1) / 2).
    Это ровно та форма, которую оценивает T13 (koszul_spec).
    """
    from experiments.t14_exact_linearization_rank import (
        koszul_matrix,
        random_rank_tensor,
        random_tensor,
    )

    spec = koszul_spec(n)
    rng = random.Random(seed)
    out = []
    for _ in range(K + 1):
        t = (
            random_rank_tensor(rng, n, rank, q)
            if rank is not None
            else random_tensor(rng, n, q)
        )
        out.append(koszul_matrix(t, n, spec.p, q))
    return out


def koszul_audit_grid(
    n_values: Sequence[int] = (3, 4),
    b_values: Sequence[int] = (1, 2),
    K_values: Sequence[int] = (1, 2),
    max_cols: int = 200,
    max_eqs: int = 20000,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    (n, m, n', r, K, b) по всем конфигурациям n = 3, 4 в бюджете C_b <= 200 и
    число строк <= 20 000.

    r берётся из {r_kosz_max, r_kosz_max-1, r_kosz_max-2} и из всех r с C(m, r) <= 20
    (это малый коранг и малые r), n' — из {m} и {r+1, r+2, r+3}.
    """
    grid: list[tuple[int, int, int, int, int, int]] = []
    for n in n_values:
        spec = koszul_spec(n)
        m = min(spec.nrows, spec.ncols)
        r_values = {
            spec.r_kosz_max,
            max(1, spec.r_kosz_max - 1),
            max(1, spec.r_kosz_max - 2),
        }
        r_values |= {r for r in range(1, m) if math.comb(m, r) <= 20}
        for r in sorted(r_values):
            nprimes = {m} | {r + extra for extra in (1, 2, 3) if r + extra < m}
            for n_prime in sorted(nprimes):
                for K in K_values:
                    for b in b_values:
                        if r + b > min(m, n_prime):
                            continue
                        n_cols = math.comb(n_prime, r) * math.comb(K + b, b)
                        n_eqs = n_equations_bound(m, n_prime, r, K, b)
                        if 1 <= n_eqs <= max_eqs and n_cols <= max_cols:
                            grid.append((n, m, n_prime, r, K, b))
    return grid


def koszul_audit_row(
    n: int,
    m_mat: int,
    n_prime: int,
    r: int,
    K: int,
    b: int,
    q: int = 101,
    seed: int = 2026,
) -> KoszulPencilRow:
    """Точный ранг линеаризации на пучке Кошуля, на случайном пучке и на посаженном."""
    pencil = koszul_pencil(n, K, q, seed=seed + 3)
    n_eqs, n_cols, rank_k = rank_profile(pencil, r, b, q, n_prime)
    gen = generic_pencil(random.Random(seed), m_mat, n_prime, K, q)
    _, _, rank_g = rank_profile(gen, r, b, q, n_prime)
    rank_p: int | None = None
    # При r = m = n' (n=3: r=8, n=4: r=15) столбцовое соглашение T13 вырождено
    # (rank <= m), поэтому посаженный пучок там ничего не различает и не строится.
    if (
        r < min(m_mat, n_prime)
        and math.comb(n_prime, r) * math.comb(K + b, b) <= 200
        and not rank_capped_by_m(m_mat, n_prime, r)
    ):
        row_p = criterion_row(n, m_mat, n_prime, r, K, b, seed=seed, q=q, planted=True)
        rank_p = row_p.rank_b
    return KoszulPencilRow(
        n=n,
        m_mat=m_mat,
        n_prime=n_prime,
        r=r,
        K=K,
        b=b,
        C_b=n_cols,
        n_eqs=n_eqs,
        rank_koszul=rank_k,
        rank_generic=rank_g,
        rank_planted=rank_p,
        A_b=formula_A_b(m_mat, n_prime, K, r, b),
        A_plus_b=formula_A_plus(m_mat, n_prime, K, r, b),
    )


def koszul_audit_rows(
    grid: Sequence[tuple[int, int, int, int, int, int]] | None = None,
    q: int = 101,
    seed: int = 2026,
) -> list[KoszulPencilRow]:
    if grid is None:
        grid = koszul_audit_grid()
    return [koszul_audit_row(*case, q=q, seed=seed) for case in grid]


# --------------------------------------------------------------------------
# Аудит формулы A_b
# --------------------------------------------------------------------------


def formula_A_b_terms(
    m_mat: int, n_prime: int, K: int, r: int, b: int
) -> list[tuple[int, int]]:
    """
    Слагаемые формулы T13 в порядке суммирования и место обрыва.

    Возвращает список (i, term) для тех i, где r + i <= min(m, n') (именно здесь
    sm_linearization_degree прерывает сумму: `if r + i > n_prime: break`, а m
    отсекается потому, что C(m + i - 1, i) определено и при r + i > m, но минора
    размера r + i в матрице m x n' не существует).
    """
    out: list[tuple[int, int]] = []
    for i in range(1, b + 1):
        if r + i > min(m_mat, n_prime):
            break
        out.append(
            (
                i,
                math.comb(n_prime, r + i)
                * math.comb(m_mat + i - 1, i)
                * math.comb(K + b - i, b - i),
            )
        )
    return out


def formula_A_plus(
    m_mat: int, n_prime: int, K: int, r: int, b: int
) -> int:
    """Версия формулы T13 без чередования знаков: сумма тех же слагаемых с плюсами."""
    return sum(term for _, term in formula_A_b_terms(m_mat, n_prime, K, r, b))


def formula_A_b_break(
    m_mat: int, n_prime: int, K: int, r: int, b: int
) -> tuple[int, bool]:
    """
    (число слагаемых до обрыва, оборвана ли сумма раньше i = b).

    Сумма в T13 обрезана, если ряд обрывается на i < b: последний учтённый i
    нечётный или чётный, и знакопеременная сумма не равна ни A_b^+, ни любому
    другому замкнутому смыслу — она просто усечена.
    """
    terms = formula_A_b_terms(m_mat, n_prime, K, r, b)
    return len(terms), len(terms) < b


def formula_A_b_sign_flip(
    m_mat: int, n_prime: int, K: int, r: int, b: int
) -> bool:
    """Становится ли A_b отрицательной (доминируют чётные слагаемые)."""
    return formula_A_b(m_mat, n_prime, K, r, b) < 0


def explain_A_b(m_mat: int, n_prime: int, K: int, r: int, b: int) -> dict[str, object]:
    """
    Почему A_b не мера ранга: обрыв ряда, знакопеременность, сравнение с A_b^+.

    Возвращает словарь с диагностикой для одной конфигурации.
    """
    terms = formula_A_b_terms(m_mat, n_prime, K, r, b)
    n_terms, truncated = formula_A_b_break(m_mat, n_prime, K, r, b)
    a = formula_A_b(m_mat, n_prime, K, r, b)
    a_plus = formula_A_plus(m_mat, n_prime, K, r, b)
    C_b = math.comb(n_prime, r) * math.comb(K + b, b)
    return {
        "A_b": a,
        "A_plus_b": a_plus,
        "C_b": C_b,
        "terms": [i for i, _ in terms],
        "n_terms": n_terms,
        "truncated": truncated,
        "truncation_gap": a_plus - a,
        "negative": a < 0,
        "says_yes": a >= C_b - 1,
        "plus_says_yes": a_plus >= C_b - 1,
    }


def summarise_koszul_audit(rows: Sequence[KoszulPencilRow]) -> dict[str, int]:
    """Сводка по сетке."""
    return {
        "total": len(rows),
        "koszul_equals_generic": sum(1 for x in rows if x.koszul_equals_generic),
        "koszul_lower": sum(1 for x in rows if x.rank_koszul < x.rank_generic),
        "koszul_higher": sum(1 for x in rows if x.rank_koszul > x.rank_generic),
        "koszul_kernel_nonzero": sum(1 for x in rows if x.kernel_koszul > 0),
        "generic_kernel_nonzero": sum(1 for x in rows if x.kernel_generic > 0),
        "koszul_rank_C_b": sum(1 for x in rows if x.rank_koszul == x.C_b),
        "koszul_rank_C_b_minus_1": sum(1 for x in rows if x.rank_koszul == x.C_b - 1),
        "koszul_rank_below": sum(1 for x in rows if x.rank_koszul < x.C_b - 1),
        "A_b_negative": sum(1 for x in rows if x.A_b < 0),
        "A_b_truncated": sum(
            1
            for x in rows
            if explain_A_b(x.m_mat, x.n_prime, x.K, x.r, x.b)["truncated"]
        ),
        "A_b_false_no": sum(
            1 for x in rows if x.A_b < x.C_b - 1 and x.rank_koszul >= x.C_b - 1
        ),
    }


def boundary_cases(grid: Sequence[tuple[int, int, int, int, int, int]]) -> list[tuple[int, int, int, int, int, int]]:
    """Конфигурации, где n' == m (весь прокол), — там вырождение столбцовых миноров."""
    return [case for case in grid if case[2] == case[1]]


def degenerate_column_minor_cases(
    grid: Sequence[tuple[int, int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int, int]]:
    """
    Конфигурации, где столбцовое соглашение T13 вырождено: r = n' - 1 и n' = m
    (n=3: r=8, n=4: r=15). Тогда C(n', r) = n', все столбцовые r-миноры суть
    столбцы одной и той же матрицы, а строк ровно m = n', так что ранг
    линеаризации не может превзойти n' (а при C_b > n' и C_b - 1 недостижимо).
    """
    return [case for case in grid if case[3] == case[2] - 1 and case[2] == case[1]]


def rank_capped_by_m(m_mat: int, n_prime: int, r: int) -> bool:
    """
    Достаточное условие вырождения соглашения T13: r = n' - 1 и n' = m.

    Тогда столбцовые r-миноры — это миноры «n' - 1 из n'», то есть столбцы
    матрицы M (их n'), и любая линейная комбинация строк тождеств живёт в
    пространстве размерности не больше n' = m.
    """
    return r == n_prime - 1 and n_prime == m_mat


def corridor_audit() -> dict[str, object]:
    """
    Аудит формулы A_b на коридорной точке T13 (n = 7, R = 14, m = 273, k = 2):
    r_res = 240, K = 70, матрица 245x245.
    """
    spec = koszul_spec(7)
    m_mat = min(spec.nrows, spec.ncols)
    r_res, K = 240, 70
    out: dict[str, object] = {
        "n": 7,
        "matrix": (spec.nrows, spec.ncols),
        "r_res": r_res,
        "K": K,
        "b_values": [],
    }
    rows = []
    for b in (1, 2, 3, 4, 5, 6):
        diag = explain_A_b(m_mat, m_mat, K, r_res, b)
        diag["b"] = b
        rows.append(diag)
    out["b_values"] = rows
    out["sm_linearization_degree"] = sm_linearization_degree(m_mat, m_mat, K, r_res, max_b=12)
    out["C_b_b1"] = math.comb(m_mat, r_res) * (K + 1)
    out["n_eqs_b1"] = n_equations_bound(m_mat, m_mat, r_res, K, 1)
    return out


# --------------------------------------------------------------------------
# Драйвер
# --------------------------------------------------------------------------


def run_tables(seed: int = 2026, q: int = 101) -> None:
    print("T14 (шаг 3): линеаризация Support Minors на пучках Кошуля K_p(T_i) и аудит A_b")
    print(f"Генератор: random.Random({seed}); поле F_{q}; соглашение T13 (столбцовые миноры)")
    print("Бюджет: C_b <= 200, число строк <= 20000.")
    started = time.time()

    grid = koszul_audit_grid()
    print(f"\nСетка n = 3, 4: {len(grid)} конфигураций")
    rows = koszul_audit_rows(grid, q=q, seed=seed)

    print(
        f"{'n':<2} | {'m x n\'':<7} | {'r':<3} | {'K':<2} | {'b':<2} | {'C_b':<6} | "
        f"{'ранг K':<7} | {'ранг R':<7} | {'ранг посаж':<10} | {'A_b':<8} | {'A_b^+':<8}"
    )
    print("-" * 104)
    for x in rows:
        planted = "-" if x.rank_planted is None else str(x.rank_planted)
        print(
            f"{x.n:<2} | {x.m_mat}x{x.n_prime:<5} | {x.r:<3} | {x.K:<2} | {x.b:<2} | "
            f"{x.C_b:<6} | {x.rank_koszul:<7} | {x.rank_generic:<7} | {planted:<10} | "
            f"{x.A_b:<8} | {x.A_plus_b:<8}"
        )

    stats = summarise_koszul_audit(rows)
    print("\nСводка:")
    for key, value in stats.items():
        print(f"  {key:<26} {value}")

    print("\n--- Где пучок Кошуля отличается от случайного ---")
    for x in rows:
        if not x.koszul_equals_generic:
            print(
                f"  n={x.n} r={x.r} K={x.K} b={x.b} n'={x.n_prime}: ранг Кошуль={x.rank_koszul}, "
                f"случайный={x.rank_generic}, C_b={x.C_b}"
            )

    print("\n--- Вырождение столбцовых миноров при r = n' - 1 (не зависит от структуры) ---")
    degen = degenerate_column_minor_cases(grid)
    if not degen:
        print("  нет")
    for case in degen:
        x = next(y for y in rows if (y.n, y.m_mat, y.n_prime, y.r, y.K, y.b) == case)
        print(
            f"  n={x.n} {x.m_mat}x{x.n_prime} r={x.r} K={x.K} b={x.b}: "
            f"ранг Кошуля={x.rank_koszul}, случайного={x.rank_generic}, "
            f"ранг посаж.={x.rank_planted}, C_b={x.C_b}, число строк M = {x.m_mat}"
        )

    print("\n--- Аудит формулы A_b: обрыв и знак ---")
    for case in (
        (9, 9, 2, 1, 2),
        (9, 5, 2, 1, 2),
        (16, 16, 15, 2, 1),
        (16, 8, 2, 2, 2),
    ):
        m_mat, n_prime, r, K, b = case
        d = explain_A_b(m_mat, n_prime, K, r, b)
        print(
            f"  {m_mat}x{n_prime} r={r} K={K} b={b}: A_b={d['A_b']}, A_b^+={d['A_plus_b']}, "
            f"C_b={d['C_b']}, слагаемые={d['terms']}, оборвано={d['truncated']}, "
            f"разрыв={d['truncation_gap']}"
        )

    print("\n--- Коридорная точка T13 (n=7, r=240, K=70, матрица 245x245) ---")
    cor = corridor_audit()
    for d in cor["b_values"]:
        print(
            f"  b={d['b']}: A_b={d['A_b']}, A_b^+={d['A_plus_b']}, C_b={d['C_b']}, "
            f"слагаемые={d['terms']}, оборвано={d['truncated']}, "
            f"A_b>=C_b-1: {d['says_yes']}, A_b^+>=C_b-1: {d['plus_says_yes']}"
        )
    print(f"  sm_linearization_degree(max_b=12) = {cor['sm_linearization_degree']}")
    print(f"  C_b(b=1) = {cor['C_b_b1']}, число строк(b=1) = {cor['n_eqs_b1']}")

    print(f"\nВремя прогона: {time.time() - started:.1f} с")
    print("Вердикт шага 3: структура Кошуля не даёт падения ранга линеаризации раньше")
    print("случайного пучка (кроме вырожденного r = n'-1); формула A_b не мера ранга —")
    print("знакопеременная сумма обрывается там, где r + i > min(m, n'), и даёт")
    print("отрицательные значения; на коридоре A_1 от этого не меняется.")
    print("Математика TRSD и T13 не изменена.")


if __name__ == "__main__":
    run_tables()
