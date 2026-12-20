"""
T14: Точный ранг линеаризованной системы Support Minors.

T13 оценивал линеаризацию Support Minors (Bardet et al., ASIACRYPT 2020) по эвристике
A_b >= C_b - 1, где A_b — формула включений-исключений для числа независимых уравнений
степени b, а C_b — число столбцов (плюккеровых неизвестных) степени b.
Эта эвристика предполагает случайный пучок. Здесь мы считаем ТОЧНЫЙ ранг матрицы
коэффициентов линеаризации над F_q для малых n, где это вычислительно возможно,
и сравниваем его с формулой A_b, а также измеряем ранг самого уплощения Кошуля K_p(T).

Определения (используются дословно):

* Уплощение Кошуля K_p(T) тензора T in (F_q^n)^{x3}: матрица размера
  C(n,p)*n x C(n,p+1)*n. Строки нумеруются парами (I, i) с |I| = p, столбцы — (J, j)
  с |J| = p+1. Вход равен знаку перестановки, умноженному на элемент T[d, i, j],
  где d — единственный элемент J \\ I (аддитивная формула Кошуля). Форма матрицы
  совпадает с koszul_spec из T13 при p = floor((n-1)/2).

* Пучок в ker(A): M(x) = K_p(T_0) + sum_{i=1}^{K} x_i K_p(T_i), где T_0,...,T_K —
  базис ядра измерений (размерность K = n^3 - m). Целевой ранг r = R * step.

* Support Minors степени b. Линейные тождества Support Minors — разложения
  (r+1)-минора det M[Rs, Ts] = 0 по столбцу: каждое такое тождество линейно по
  r-минорам M («плюккеровым переменным»). Умножая тождества на все мономы
  степени <= b-1 от K переменных x и беря неизвестные «r-минор x моном степени <= b»,
  получаем однородную линейную систему. Измеряется ТОЧНЫЙ ранг её матрицы коэффициентов
  (методом Гаусса над F_q), без формулы включений-исключений A_b.

  Две согласованности по неизвестным:

  1) column_linearization_reports — соглашение T13: неизвестные — только столбцовые
     r-миноры, их C(n', r) штук, так что число столбцов буквально равно
     C_b = C(n', r) * C(K+b, b) из T13. Это и есть объект, с которым сравнивается
     формула A_b.

  2) linearization_reports — полная модель: r-минор индексируется парой
     (набор r строк, набор r столбцов), столбцов C(m,r)*C(n',r)*C(K+b,b).

Критерий «система линеаризуется при степени b»: ранг матрицы коэффициентов равен
C_b - 1 (ядро одномерно, плюккеров вектор определён с точностью до масштаба и решение
читается). Ранг C_b означает тривиальное ядро — в пучке нет точки нужного ранга
(для сравнимых пучков это ожидаемо для случайного пучка и НЕ ожидаемо для посаженного).
T13 проверяет вместо ранга неравенство A_b >= C_b - 1.

Поле: простое F_q (q = 101 или 251) — арифметика по модулю q.
Генератор: random.Random(seed) (детерминированно, seed в отчёте).

Запуск:
    python3 -m experiments.t14_exact_linearization_rank
"""

from dataclasses import dataclass
from itertools import combinations
import math
import random
from typing import Sequence

from experiments.t13_hybrid_support_minors import koszul_spec


# --------------------------------------------------------------------------
# Линейная алгебра над простым полем F_p
# --------------------------------------------------------------------------


def rank_mod(rows: Sequence[Sequence[int]], p: int) -> int:
    """Ранг матрицы над F_p методом Гаусса с выбором ведущего элемента."""
    a = [list(row) for row in rows]
    nrows = len(a)
    if nrows == 0:
        return 0
    ncols = len(a[0])
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if a[i][c] % p:
                piv = i
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv = pow(a[r][c] % p, p - 2, p)
        ar = [(x * inv) % p for x in a[r]]
        a[r] = ar
        for i in range(nrows):
            if i != r and a[i][c] % p:
                f = a[i][c] % p
                ai = a[i]
                for j in range(c, ncols):
                    ai[j] = (ai[j] - f * ar[j]) % p
        r += 1
        if r == nrows:
            break
    return r


def nullspace_mod(rows: Sequence[Sequence[int]], p: int) -> list[list[int]]:
    """Базис ядра матрицы над F_p (строки — уравнения, переменные — столбцы)."""
    a = [list(row) for row in rows]
    nrows = len(a)
    ncols = len(a[0]) if nrows else 0
    pivots: list[int] = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if a[i][c] % p:
                piv = i
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv = pow(a[r][c] % p, p - 2, p)
        a[r] = [(x * inv) % p for x in a[r]]
        for i in range(nrows):
            if i != r and a[i][c] % p:
                f = a[i][c] % p
                for j in range(c, ncols):
                    a[i][j] = (a[i][j] - f * a[r][j]) % p
        pivots.append(c)
        r += 1
        if r == nrows:
            break
    free = [c for c in range(ncols) if c not in set(pivots)]
    basis = []
    for f in free:
        v = [0] * ncols
        v[f] = 1
        for i, pc in enumerate(pivots):
            v[pc] = (-a[i][f]) % p
        basis.append(v)
    return basis


# --------------------------------------------------------------------------
# Уплощение Кошуля K_p(T)
# --------------------------------------------------------------------------


def koszul_rows(n: int, p: int) -> list[tuple[tuple[int, ...], int]]:
    return [(I, i) for I in combinations(range(n), p) for i in range(n)]


def koszul_cols(n: int, p: int) -> list[tuple[tuple[int, ...], int]]:
    return [(J, j) for J in combinations(range(n), p + 1) for j in range(n)]


def _sign_of_insertion(subset: tuple[int, ...], element: int) -> tuple[tuple[int, ...], int]:
    """Вставить element в отсортированный subset; вернуть (новое множество, знак)."""
    pos = 0
    while pos < len(subset) and subset[pos] < element:
        pos += 1
    sign = -1 if (len(subset) - pos) % 2 else 1
    return subset[:pos] + (element,) + subset[pos:], sign


def koszul_matrix(tensor: Sequence[int], n: int, p: int, q: int) -> list[list[int]]:
    """
    K_p(T) размера C(n,p)*n x C(n,p+1)*n над F_q.

    Вход ((I, i), (J, j)) равен +/- T[d, i, j], где d — единственный элемент J \\ I
    (0, если I содержит d или J не содержит J \\ I ровно один раз).
    """
    rows = koszul_rows(n, p)
    cols = koszul_cols(n, p)
    col_index = {key: idx for idx, key in enumerate(cols)}
    out = [[0] * len(cols) for _ in range(len(rows))]
    for ri, (I, i) in enumerate(rows):
        iset = set(I)
        for d in range(n):
            if d in iset:
                continue
            J, sign = _sign_of_insertion(I, d)
            jset = set(J)
            for j in range(n):
                key = (J, j)
                ci = col_index.get(key)
                if ci is None:
                    continue
                val = tensor[(d * n + i) * n + j] % q
                if val:
                    out[ri][ci] = (sign * val) % q
    return out


def koszul_rank(tensor: Sequence[int], n: int, p: int, q: int) -> int:
    return rank_mod(koszul_matrix(tensor, n, p, q), q)


# --------------------------------------------------------------------------
# Генераторы: тензор ранга 1 и пучок Кошуля / случайный пучок
# --------------------------------------------------------------------------


def rank1_tensor(u: Sequence[int], v: Sequence[int], w: Sequence[int], q: int) -> list[int]:
    n = len(u)
    out = [0] * (n**3)
    for i in range(n):
        for j in range(n):
            uv = (u[i] * v[j]) % q
            for k in range(n):
                out[(i * n + j) * n + k] = (uv * w[k]) % q
    return out


def random_tensor(rng: random.Random, n: int, q: int) -> list[int]:
    return [rng.randrange(q) for _ in range(n**3)]


def random_rank_tensor(rng: random.Random, n: int, r: int, q: int) -> list[int]:
    out = [0] * (n**3)
    nz = list(range(1, q))
    for _ in range(r):
        t = rank1_tensor(
            [rng.choice(nz) for _ in range(n)],
            [rng.choice(nz) for _ in range(n)],
            [rng.choice(nz) for _ in range(n)],
            q,
        )
        out = [(a + b) % q for a, b in zip(out, t)]
    return out


def trsd_pencil(
    rng: random.Random, n: int, p: int, K: int, q: int, rank: int | None = None
) -> list[list[list[int]]]:
    """Пучок [K_p(T_0), ..., K_p(T_K)]: T_i — независимые тензоры (или розыгрыш ранга rank)."""
    out = []
    for _ in range(K + 1):
        t = random_rank_tensor(rng, n, rank, q) if rank else random_tensor(rng, n, q)
        out.append(koszul_matrix(t, n, p, q))
    return out


def generic_pencil(
    rng: random.Random, m_mat: int, n_mat: int, K: int, q: int
) -> list[list[list[int]]]:
    """Случайный пучок без внутренней структуры — контроль для эвристики Bardet."""
    return [
        [[rng.randrange(q) for _ in range(n_mat)] for _ in range(m_mat)] for _ in range(K + 1)
    ]


# --------------------------------------------------------------------------
# Точный ранг линеаризованной Support Minors системы
# --------------------------------------------------------------------------


def _monomials(variables: int, degree: int) -> list[tuple[int, ...]]:
    """Все мономы степени degree от variables переменных (с повторениями)."""
    if variables == 0:
        return [()] if degree == 0 else []
    out: list[tuple[int, ...]] = []

    def rec(start: int, left: int, acc: tuple[int, ...]) -> None:
        if left == 0:
            out.append(acc)
            return
        for i in range(start, variables):
            rec(i, left - 1, acc + (i,))

    rec(0, degree, ())
    return out


@dataclass(frozen=True)
class LinearizationReport:
    b: int
    n_rows_eq: int
    n_cols: int
    exact_rank: int
    formula_A_b: int
    full_column_rank: bool

    def as_tuple(self) -> tuple[int, int, int, int, int, bool]:
        return (self.b, self.n_rows_eq, self.n_cols, self.exact_rank, self.formula_A_b, self.full_column_rank)


def formula_A_b(m_mat: int, n_prime: int, K: int, r: int, b: int) -> int:
    """Формула включений-исключений T13 (эвристическое число независимых уравнений)."""
    total = 0
    for i in range(1, b + 1):
        if r + i > n_prime:
            break
        term = math.comb(n_prime, r + i) * math.comb(m_mat + i - 1, i) * math.comb(K + b - i, b - i)
        total += term if i % 2 == 1 else -term
    return total


def _monomials_at_most(variables: int, degree: int) -> list[tuple[int, ...]]:
    """Все мономы суммарной степени <= degree от variables переменных."""
    out: list[tuple[int, ...]] = []
    for d in range(degree + 1):
        out.extend(_monomials(variables, d))
    return out


def _cell_polynomial(
    pencil: Sequence[Sequence[Sequence[int]]], row: int, col: int, q: int
) -> dict[tuple[int, ...], int]:
    """M[row, col] как многочлен в x: {(): M_0[row, col]} + {(i-1,): M_i[row, col]}."""
    K = len(pencil) - 1
    coeff: dict[tuple[int, ...], int] = {}
    if pencil[0][row][col]:
        coeff[()] = pencil[0][row][col] % q
    for i in range(1, K + 1):
        if pencil[i][row][col]:
            coeff[(i - 1,)] = pencil[i][row][col] % q
    return coeff


def r_minor_sets(
    m_mat: int, n_prime: int, r: int
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Все r-миноры прокола: (набор строк |Rs| = r, набор столбцов |Ts| = r)."""
    rows = list(combinations(range(m_mat), r))
    cols = list(combinations(range(n_prime), r))
    return [(rs, cs) for rs in rows for cs in cols]


def minor_identities(
    pencil: Sequence[Sequence[Sequence[int]]],
    r: int,
    n_prime: int,
    m_mat: int,
    q: int,
) -> tuple[list[list[tuple[dict[tuple[int, ...], int], int]]], list[tuple[tuple[int, ...], tuple[int, ...]]]]:
    """
    Линейные по r-минорам тождества Support Minors для прокола из n_prime столбцов.

    Для каждого (r+1)-набора столбцов Ts и (r+1)-набора строк Rs разложение
    det M[Rs, Ts] по столбцу t даёт
        sum_t (-1)^t M[Rs_t, Ts_t] * (r-минор M[Rs \\ {Rs_t}, Ts \\ {Ts_t}]) = 0,
    каждое слагаемое — многочлен первой степени по x, умноженный на плюккерову
    переменную (r-минор). Возвращает список тождеств и нумерацию r-миноров.
    """
    pairs = r_minor_sets(m_mat, n_prime, r)
    pair_index = {key: idx for idx, key in enumerate(pairs)}
    identities: list[list[tuple[dict[tuple[int, ...], int], int]]] = []
    for big_cols in combinations(range(n_prime), r + 1):
        for big_rows in combinations(range(m_mat), r + 1):
            terms = []
            for t in range(r + 1):
                sub_rows = tuple(x for s, x in enumerate(big_rows) if s != t)
                sub_cols = tuple(x for s, x in enumerate(big_cols) if s != t)
                ci = pair_index.get((sub_rows, sub_cols))
                if ci is None:
                    continue
                coeff = _cell_polynomial(pencil, big_rows[t], big_cols[t], q)
                if not coeff:
                    continue
                sign = -1 if t % 2 else 1
                coeff = {m: (sign * c) % q for m, c in coeff.items()}
                terms.append((coeff, ci))
            if terms:
                identities.append(terms)
    return identities, pairs


def linearization_reports(
    pencil: Sequence[Sequence[Sequence[int]]],
    r: int,
    b_values: Sequence[int],
    q: int,
    n_prime: int | None = None,
) -> list[LinearizationReport]:
    """
    Точные ранги линеаризованной Support Minors системы для степеней b из b_values.

    Неизвестные (как в формуле C_b у T13): плюккерова переменная для каждого r-минора
    прокола (C(m_mat, r) * C(n_prime, r) штук) x моном степени <= b от K переменных x.
    Итого C_b = C(m_mat, r) * C(n_prime, r) * C(K + b, b).

    Уравнения: каждое линейное тождество Support Minors умножается на все мономы
    степени <= b - 1. Точный ранг этой матрицы коэффициентов и есть измеряемое A_b.
    """
    K = len(pencil) - 1
    m_mat = len(pencil[0])
    n_mat = len(pencil[0][0])
    n_prime = n_mat if n_prime is None else n_prime
    if r <= 0 or r >= n_prime or r >= m_mat:
        return []

    identities, pairs = minor_identities(pencil, r, n_prime, m_mat, q)
    n_minors = len(pairs)

    reports = []
    for b in b_values:
        monos_unknown = _monomials_at_most(K, b)
        monos_mult = _monomials_at_most(K, b - 1)
        mono_index = {mono: mi for mi, mono in enumerate(monos_unknown)}
        n_cols = n_minors * len(monos_unknown)
        equations: list[list[int]] = []
        for terms in identities:
            for mult in monos_mult:
                row = [0] * n_cols
                nonzero = False
                for coeff, ci in terms:
                    for mono, coef in coeff.items():
                        full = tuple(sorted(mono + mult))
                        mi = mono_index.get(full)
                        if mi is None:
                            continue
                        col = ci * len(monos_unknown) + mi
                        row[col] = (row[col] + coef) % q
                        nonzero = True
                if nonzero:
                    equations.append(row)
        exact = rank_mod(equations, q) if equations else 0
        reports.append(
            LinearizationReport(
                b=b,
                n_rows_eq=len(equations),
                n_cols=n_cols,
                exact_rank=exact,
                formula_A_b=formula_A_b(m_mat, n_prime, K, r, b),
                full_column_rank=bool(n_cols) and exact == n_cols,
            )
        )
    return reports


def column_minor_identities(
    pencil: Sequence[Sequence[Sequence[int]]],
    r: int,
    n_prime: int,
    m_mat: int,
    q: int,
) -> tuple[list[list[tuple[dict[tuple[int, ...], int], int]]], list[tuple[int, ...]]]:
    """
    Тождества Support Minors в соглашении T13: неизвестные — только C(n_prime, r)
    столбцовых r-миноров (наборы столбцов), без индексации по наборам строк.

    Для (r+1)-набора столбцов Ts и r-набора строк Rs разложение
    det M[Rs [+ {row}], Ts] = 0 даёт линейное тождество вида
        sum_t +/- M[row_t, col_t] * (столбцовый r-минор Ts \\ {col_t}) = 0,
    где дополнительная строка row пробегает все m_mat строк, а знак и строки внутри
    минора t зависят от конкретного выбора: при фиксированном r-наборе строк Rs
    минор без столбца t есть минор (Rs, Ts \\ {col_t}), но при t = индекс добавленной
    строки, набор строк минора = Rs.

    Это тот же объект, что C_b в формуле T13: C_b = C(n_prime, r) * C(K + b, b).
    """
    K = len(pencil) - 1
    col_sets = list(combinations(range(n_prime), r))
    col_index = {cs: idx for idx, cs in enumerate(col_sets)}
    identities: list[list[tuple[dict[tuple[int, ...], int], int]]] = []
    for big_cols in combinations(range(n_prime), r + 1):
        for rows_idx in combinations(range(m_mat), r):
            for extra_row in range(m_mat):
                if extra_row in rows_idx:
                    continue
                big_rows = rows_idx + (extra_row,)
                terms = []
                for t in range(r + 1):
                    sub_cols = tuple(x for s, x in enumerate(big_cols) if s != t)
                    ci = col_index.get(sub_cols)
                    if ci is None:
                        continue
                    coeff = _cell_polynomial(pencil, big_rows[t], big_cols[t], q)
                    if not coeff:
                        continue
                    sign = -1 if t % 2 else 1
                    coeff = {m: (sign * c) % q for m, c in coeff.items()}
                    terms.append((coeff, ci))
                if terms:
                    identities.append(terms)
    return identities, col_sets


def column_linearization_reports(
    pencil: Sequence[Sequence[Sequence[int]]],
    r: int,
    b_values: Sequence[int],
    q: int,
    n_prime: int | None = None,
) -> list[LinearizationReport]:
    """
    То же, что linearization_reports, но в соглашении T13: неизвестные —
    столбцовые r-миноры (C(n_prime, r) штук) x мономы степени <= b,
    то есть C_b = C(n_prime, r) * C(K + b, b) — буквально как в T13.
    """
    K = len(pencil) - 1
    m_mat = len(pencil[0])
    n_mat = len(pencil[0][0])
    n_prime = n_mat if n_prime is None else n_prime
    if r <= 0 or r >= n_prime or r >= m_mat:
        return []

    identities, col_sets = column_minor_identities(pencil, r, n_prime, m_mat, q)
    n_minors = len(col_sets)
    reports = []
    for b in b_values:
        monos_unknown = _monomials_at_most(K, b)
        monos_mult = _monomials_at_most(K, b - 1)
        mono_index = {mono: mi for mi, mono in enumerate(monos_unknown)}
        n_cols = n_minors * len(monos_unknown)
        equations: list[list[int]] = []
        for terms in identities:
            for mult in monos_mult:
                row = [0] * n_cols
                nonzero = False
                for coeff, ci in terms:
                    for mono, coef in coeff.items():
                        full = tuple(sorted(mono + mult))
                        mi = mono_index.get(full)
                        if mi is None:
                            continue
                        col = ci * len(monos_unknown) + mi
                        row[col] = (row[col] + coef) % q
                        nonzero = True
                if nonzero:
                    equations.append(row)
        exact = rank_mod(equations, q) if equations else 0
        reports.append(
            LinearizationReport(
                b=b,
                n_rows_eq=len(equations),
                n_cols=n_cols,
                exact_rank=exact,
                formula_A_b=formula_A_b(m_mat, n_prime, K, r, b),
                full_column_rank=bool(n_cols) and exact == n_cols,
            )
        )
    return reports


# --------------------------------------------------------------------------
# Сверка с T13 и драйвер
# --------------------------------------------------------------------------


def model_vs_formula_table(seed: int = 2026, q: int = 101) -> list[dict[str, object]]:
    """
    Сравнить точный ранг линеаризации (соглашение T13) с формулой A_b T13.

    Критерий T13: система линеаризуется при степени b, если A_b >= C_b - 1
    (то есть ранг матрицы коэффициентов >= числа неизвестных минус один, так что
    ядро одномерно и решение читается однозначно с точностью до масштаба).
    Точный факт: ранг матрицы коэффициентов равен C_b - 1 (ядро одномерно, решение
    существует и читается) или C_b (ядро тривиально, в пучке нет точки нужного ранга).

    Случаи с «посаженной» точкой строятся явно: M(x) = M_0 + sum x_i M_i, где
    M_0 = N - sum x*_i M_i и rank(N) = r, так что rank M(x*) = r.
    """
    rows: list[dict[str, object]] = []
    # случайные пучки (без точки ранга r) — контроль: ядро должно быть тривиальным
    random_cases = [(4, 4, 2, 1), (4, 4, 2, 2), (5, 5, 2, 1), (5, 5, 2, 2), (6, 6, 3, 1)]
    for idx, (m_mat, n_mat, r, K) in enumerate(random_cases):
        rng = random.Random(seed + idx)
        pencil = generic_pencil(rng, m_mat, n_mat, K, q)
        for rep in column_linearization_reports(pencil, r, (1,), q):
            need = rep.n_cols - 1
            heur = rep.formula_A_b >= need
            real = rep.exact_rank >= need
            rows.append(
                {
                    "case": f"случайный {m_mat}x{n_mat} r={r} K={K}",
                    "b": rep.b,
                    "C_b": rep.n_cols,
                    "rank": rep.exact_rank,
                    "A_b": rep.formula_A_b,
                    "heuristic_ok": heur,
                    "exact_ok": real,
                    "disagree": heur != real,
                }
            )
    # «посаженные» пучки: в пучке есть точка ранга r, решение обязано существовать
    planted = [(4, 4, 2, 2), (4, 4, 2, 1), (5, 5, 2, 1)]
    for idx, (m_mat, n_mat, r, K) in enumerate(planted):
        rng = random.Random(seed + 100 + idx)
        mats = [
            [[rng.randrange(q) for _ in range(n_mat)] for _ in range(m_mat)] for _ in range(K)
        ]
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
        pencil = [m0] + mats
        for rep in column_linearization_reports(pencil, r, (1,), q):
            need = rep.n_cols - 1
            heur = rep.formula_A_b >= need
            real = rep.exact_rank >= need
            rows.append(
                {
                    "case": f"посаженный {m_mat}x{n_mat} r={r} K={K}",
                    "b": rep.b,
                    "C_b": rep.n_cols,
                    "rank": rep.exact_rank,
                    "A_b": rep.formula_A_b,
                    "heuristic_ok": heur,
                    "exact_ok": real,
                    "disagree": heur != real,
                }
            )
    return rows


def koszul_spec_consistency() -> list[tuple[int, tuple[int, int], int]]:
    """Проверить, что форма K_p(T) совпадает с koszul_spec из T13."""
    out = []
    for n in range(3, 9):
        spec = koszul_spec(n)
        rows = len(koszul_rows(n, spec.p))
        cols = len(koszul_cols(n, spec.p))
        out.append((n, (rows, cols), spec.step))
    return out


def run_tables(seed: int = 2026) -> None:
    print("T14: точный ранг линеаризованной Support Minors системы")
    print(f"Генератор: random.Random({seed}); поля: простые F_q")
    print("Определение A_b: точный ранг столбцов матрицы коэффициентов линеаризации степени b.")

    print("\n--- Форма K_p(T) и koszul_spec T13 ---")
    for n, shape, step in koszul_spec_consistency():
        print(f"n={n}: {shape[0]}x{shape[1]}, step={step}")

    # 1) ранг K_p на тензоре ранга r: должно быть r * step
    print("\n--- Ранг K_p(T) на случайном тензоре известного ранга (n=3, p=1, q=251) ---")
    rng = random.Random(seed)
    for r in (1, 2, 3):
        ranks = []
        for _ in range(3):
            t = random_rank_tensor(rng, 3, r, 251)
            ranks.append(koszul_rank(t, 3, 1, 251))
        print(f"r={r}: ранги K_1 = {ranks}, ожидание r*step = {r * koszul_spec(3).step}")

    # 2) соглашение T13: неизвестные — столбцовые r-миноры, C_b = C(n',r)*C(K+b,b)
    print("\n--- Точный ранг против формулы A_b соглашения T13 (q=101) ---")
    table = model_vs_formula_table(seed)
    print(
        f"{'случай':<22} | {'b':<2} | {'C_b':<6} | {'ранг':<6} | {'A_b':<7} | "
        f"{'эвристика':<10} | {'точный факт'}"
    )
    print("-" * 84)
    for row in table:
        print(
            f"{row['case']:<22} | {row['b']:<2} | {row['C_b']:<6} | {row['rank']:<6} | "
            f"{row['A_b']:<7} | {str(row['heuristic_ok']):<10} | {row['exact_ok']} "
            f"{'  <-- расхождение' if row['disagree'] else ''}"
        )

    # 3) коридорная точка n=7: арифметика формулы T13 и оценка масштаба точного замера
    print("\n--- Коридорная точка T13 (n=7, R=14, m=273 -> k=2, r=240, K=70) ---")
    spec = koszul_spec(7)
    m_mat = min(spec.nrows, spec.ncols)
    c1 = math.comb(m_mat, 240) * 71
    print(f"матрица {spec.nrows}x{spec.ncols}, r_res=240, K=70")
    print(f"A_b(b=1)={formula_A_b(m_mat, m_mat, 70, 240, 1)}, C_b(b=1)={c1}")
    for b in (1, 2, 3, 12):
        print(f"b={b}: A_b={formula_A_b(m_mat, m_mat, 70, 240, b)}")
    print(f"C_b(b=1) = C(245,240)*C(71,1) = {c1} (~5.0e11) столбцов; при b=2 и выше")
    print("число столбцов растёт как C(70+b, b). Точный ранг такой матрицы этим")
    print("скриптом не считается. Поэтому вывод о коридорной точке остаётся оценкой,")
    print("а не измерением; измерены только малые n (таблица выше).")


if __name__ == "__main__":
    run_tables()
