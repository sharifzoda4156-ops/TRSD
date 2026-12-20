"""
T15: Оценка сложности поиска свидетеля методом встречи посередине (meet in the middle)
и проверка применимости обобщённого дня рождения (Wagner, k-tree) к TRSD v0.1.

Точка шага: в T13 оценивались только Koszul + Support Minors и прямой перебор ядра
ker(A). Разбиение суммы R слагаемых на две половины там не рассматривалось, хотя для
задач вида «сумма R простых объектов с заданным синдромом» это стандартный приём.

Требования: Python >= 3.8 (стандартная библиотека, без внешних пакетов).

Запуск:
    python3 -m experiments.t15_meet_in_the_middle
"""

from dataclasses import dataclass
from itertools import product
import math
from random import Random
from typing import Dict, List, Optional, Tuple

from src.trsd import expand, matches, measure
from experiments.t13_hybrid_support_minors import (
    guess_rank1_terms_bits,
    rank1_space_size,
    witness_dof,
)

OMEGA_NOTE = "Все стоимости выражены в числе перечисленных элементов, без констант."


# --------------------------------------------------------------------------- #
# Демонстрация нижней границы m: при m <= Rn свидетель находится линейной алгеброй
# --------------------------------------------------------------------------- #


def _solve_mod_p(matrix: List[List[int]], rhs: List[int], q: int) -> Optional[List[int]]:
    """Решение системы над F_q методом Гаусса. None, если система несовместна."""
    rows = [row[:] + [value] for row, value in zip(matrix, rhs)]
    width = len(matrix[0]) if matrix else 0
    pivots: List[Tuple[int, int]] = []
    r = 0
    for c in range(width):
        pivot = next((i for i in range(r, len(rows)) if rows[i][c] % q), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        inverse = pow(rows[r][c], -1, q)
        rows[r] = [(value * inverse) % q for value in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] % q:
                factor = rows[i][c]
                rows[i] = [(a - factor * b) % q for a, b in zip(rows[i], rows[r])]
        pivots.append((r, c))
        r += 1
        if r == len(rows):
            break
    for row in rows[r:]:
        if all(value % q == 0 for value in row[:-1]) and row[-1] % q:
            return None
    solution = [0] * width
    for row_index, column in pivots:
        solution[column] = rows[row_index][-1] % q
    return solution


def solve_with_fixed_outer_factors(
    n: int, q: int, R: int, rows: List[List[int]], y: List[int], seed_vectors: List[Tuple[List[int], List[int]]]
) -> Optional[List[Tuple[List[int], List[int], List[int]]]]:
    """
    Поиск свидетеля при заранее зафиксированных факторах u_a и v_a.

    При фиксированных u и v тензор T = sum_a u_a (x) v_a (x) w_a линеен по Rn неизвестным
    координатам векторов w_a, поэтому измерения дают систему m x Rn над F_q. При m <= Rn
    система почти всегда совместна и свидетель находится за полиномиальное время.
    Возвращает список троек или None, если система несовместна.
    """
    if len(seed_vectors) != R:
        raise ValueError("expected R pairs of outer factors")
    columns = []
    for u, v in seed_vectors:
        for k in range(n):
            column = []
            for row in rows:
                total = 0
                for i in range(n):
                    if not u[i]:
                        continue
                    for j in range(n):
                        if v[j]:
                            total += row[(i * n + j) * n + k] * u[i] * v[j]
                column.append(total % q)
            columns.append(column)
    matrix = [[columns[c][r] for c in range(len(columns))] for r in range(len(rows))]
    solution = _solve_mod_p(matrix, list(y), q)
    if solution is None:
        return None
    terms = []
    for index, (u, v) in enumerate(seed_vectors):
        terms.append((list(u), list(v), solution[index * n : (index + 1) * n]))
    return terms


# --------------------------------------------------------------------------- #
# Размер множества тензоров CP-ранга не выше h
# --------------------------------------------------------------------------- #


def dimension_estimate_bits(n: int, q: int, h: int) -> float:
    """
    Эвристическая оценка log2 числа различных тензоров CP-ранга <= h: размерность
    многообразия ранга <= h равна h(3n-2) при h ниже порога заполнения, поэтому
    число точек над F_q имеет порядок q^{h(3n-2)}. Значение ограничено сверху
    полным пространством q^{n^3}.
    """
    if h < 0:
        raise ValueError("h must be nonnegative")
    bits = h * (3 * n - 2) * math.log2(q)
    return min(bits, n**3 * math.log2(q))


def multiset_bound_bits(n: int, q: int, h: int) -> float:
    """
    Строгая верхняя граница log2 числа различных тензоров CP-ранга <= h: такой тензор
    задаётся мультимножеством из не более чем h ненулевых слагаемых ранга 1, поэтому
    их не больше C(S_1 + h, h), и не больше q^{n^3}.
    """
    if h < 0:
        raise ValueError("h must be nonnegative")
    s1 = rank1_space_size(n, q)
    bits = math.log2(math.comb(s1 + h, h))
    return min(bits, n**3 * math.log2(q))


def rank_le_counts_exact(n: int, q: int, max_h: int) -> List[int]:
    """
    Точное число различных тензоров CP-ранга <= h для h = 1..max_h прямым перечислением.
    Допустимо только для крошечных параметров: число тензоров равно q^{n^3}.
    """
    if q**(n**3) > 10**5:
        raise ValueError("exact enumeration is limited to tiny parameters")
    vectors = [v for v in product(range(q), repeat=n) if any(v)]
    rank_one = {
        tuple((a * b * c) % q for a in u for b in v for c in w)
        for u in vectors
        for v in vectors
        for w in vectors
    }
    reached = {tuple([0] * n**3)}
    counts = []
    for _ in range(max_h):
        reached = reached | {
            tuple((a + b) % q for a, b in zip(point, term))
            for point in reached
            for term in rank_one
        }
        counts.append(len(reached))
    return counts


# --------------------------------------------------------------------------- #
# Встреча посередине
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MeetInTheMiddleCost:
    total_bits: float
    guess_k_bits: float
    list_bits: float
    false_pairs_bits: float
    memory_bits: float
    k_terms: int
    h_low: int
    h_high: int


def meet_in_the_middle_bits(n: int, q: int, R: int, m: int, k: int = 0) -> MeetInTheMiddleCost:
    """
    Стоимость поиска свидетеля разбиением остатка R - k слагаемых на две половины.

    Половина ранга h даёт список из N_h = q^{h(3n-2)} различных тензоров (оценка
    dimension_estimate_bits). Обе половины перечисляются, синдром A vec(.) линеен,
    поэтому пара половин с нужной суммой находится сортировкой или хеш-таблицей.
    Время и память определяются большей половиной; число ложных пар равно
    N_{h1} N_{h2} q^{-m}.

    Параметр k задаёт число заранее угаданных слагаемых ранга 1 (как в T13); при k = 0
    угадывание не используется.
    """
    if not 0 <= k <= R:
        raise ValueError("k must satisfy 0 <= k <= R")
    if m < 1:
        raise ValueError("m must be positive")
    rest = R - k
    h_low, h_high = rest // 2, rest - rest // 2
    low_bits = dimension_estimate_bits(n, q, h_low)
    high_bits = dimension_estimate_bits(n, q, h_high)
    list_bits = max(low_bits, high_bits)
    false_pairs_bits = low_bits + high_bits - m * math.log2(q)
    guess_bits = guess_rank1_terms_bits(n, q, R, k)
    work_bits = max(list_bits, false_pairs_bits)
    return MeetInTheMiddleCost(
        total_bits=guess_bits + work_bits,
        guess_k_bits=guess_bits,
        list_bits=list_bits,
        false_pairs_bits=false_pairs_bits,
        memory_bits=list_bits,
        k_terms=k,
        h_low=h_low,
        h_high=h_high,
    )


def best_meet_in_the_middle(n: int, q: int, R: int, m: int) -> MeetInTheMiddleCost:
    """Минимум стоимости встречи посередине по числу заранее угаданных слагаемых k."""
    return min(
        (meet_in_the_middle_bits(n, q, R, m, k) for k in range(R + 1)),
        key=lambda cost: cost.total_bits,
    )


def kernel_enumeration_bits(n: int, q: int, m: int) -> float:
    """Стоимость прямого перебора ядра ker(A) размерности K = n^3 - m: q^K элементов."""
    if m > n**3:
        raise ValueError("m exceeds the number of coordinates")
    return (n**3 - m) * math.log2(q)


# --------------------------------------------------------------------------- #
# Применимость обобщённого дня рождения
# --------------------------------------------------------------------------- #


def expected_solutions_bits(n: int, q: int, R: int, m: int) -> float:
    """
    log2 ожидаемого числа тензоров CP-ранга <= R, согласованных с измерениями:
    число точек многообразия, делённое на объём пространства синдромов.
    """
    return dimension_estimate_bits(n, q, R) - m * math.log2(q)


def k_tree_requirement_bits(q: int, m: int, k_lists: int) -> float:
    """
    Размер списка, нужный алгоритму k-tree (Wagner, 2002) при k = 2^a списках:
    q^{m / (1 + log2 k)} элементов.
    """
    if k_lists < 2 or (k_lists & (k_lists - 1)) != 0:
        raise ValueError("k_lists must be a power of two")
    return m * math.log2(q) / (1 + math.log2(k_lists))


def k_tree_applicable(n: int, q: int, R: int, m: int, k_lists: int) -> Dict[str, object]:
    """
    Проверка двух условий применимости k-tree: достаточно ли решений в задаче
    и хватает ли размера списков половин для сведения синдрома.

    k-tree ищет одно из множества решений и требует плотного пространства решений.
    При m >= dof ожидаемое число согласованных тензоров не растёт с q, поэтому
    условие плотности нарушается.
    """
    parts = max(1, k_lists)
    h = max(1, R // parts)
    available = dimension_estimate_bits(n, q, h)
    required = k_tree_requirement_bits(q, m, k_lists)
    solutions = expected_solutions_bits(n, q, R, m)
    return {
        "k_lists": k_lists,
        "terms_per_list": h,
        "list_bits": available,
        "required_bits": required,
        "solutions_bits": solutions,
        "lists_large_enough": available >= required,
        "solution_space_dense": solutions > 0.0,
        "applicable": available >= required and solutions > 0.0,
    }


# --------------------------------------------------------------------------- #
# Окно числа измерений
# --------------------------------------------------------------------------- #


def measurement_window(n: int, q: int, R: int, lam: int) -> Dict[str, object]:
    """
    Допустимое окно m с учётом трёх условий:

    1. m >= dof = R(3n-2): иначе свидетель находится решением линейной системы
       при произвольно зафиксированных факторах одного направления.
    2. K = n^3 - m >= lam / log2 q: иначе дешевле перебрать ядро ker(A).
    3. ceil(R/2)(3n-2) log2 q >= lam: иначе дешевле встреча посередине. Условие
       не зависит от m и либо выполнено для пары (n, R), либо нет.
    """
    dof = witness_dof(n, R)
    bits_per_element = math.log2(q)
    k_min = math.ceil(lam / bits_per_element)
    m_min, m_max = dof, n**3 - k_min
    mitm_bits = dimension_estimate_bits(n, q, R - R // 2)
    return {
        "dof": dof,
        "k_min": k_min,
        "m_min": m_min,
        "m_max": m_max,
        "nonempty": m_min <= m_max,
        "mitm_bits": mitm_bits,
        "mitm_ok": mitm_bits >= lam,
    }


# --------------------------------------------------------------------------- #
# Отчёт
# --------------------------------------------------------------------------- #

CORRIDOR: Tuple[Tuple[int, int], ...] = ((7, 14), (7, 15), (7, 16), (8, 16), (8, 20), (9, 18), (10, 20))
FIELDS: Tuple[int, ...] = (16, 251)


def corridor_rows(fields=FIELDS, corridor=CORRIDOR) -> List[Dict[str, object]]:
    """Сводка по точкам коридора при m = dof + n, как в таблицах T13."""
    rows = []
    for q in fields:
        for n, R in corridor:
            dof = witness_dof(n, R)
            m = dof + n
            mitm = best_meet_in_the_middle(n, q, R, m)
            kernel = kernel_enumeration_bits(n, q, m)
            rows.append(
                {
                    "q": q,
                    "n": n,
                    "R": R,
                    "m": m,
                    "K": n**3 - m,
                    "dof": dof,
                    "mitm_bits": mitm.total_bits,
                    "mitm_k": mitm.k_terms,
                    "mitm_memory_bits": mitm.memory_bits,
                    "kernel_bits": kernel,
                    "cheapest": "MITM" if mitm.total_bits < kernel else "Ker",
                    "min_bits": min(mitm.total_bits, kernel),
                }
            )
    return rows


def fixed_outer_factor_trials(
    n: int, q: int, R: int, m: int, trials: int, seed: int
) -> Dict[str, object]:
    """
    Прогон генератора v0.1 с последующим поиском свидетеля при случайно выбранных u и v.
    Успехом считается только свидетель, принятый функцией matches из src.trsd.
    """
    rng = Random(seed)

    def vector() -> List[int]:
        while True:
            candidate = [rng.randrange(q) for _ in range(n)]
            if any(candidate):
                return candidate

    accepted = 0
    inconsistent = 0
    for _ in range(trials):
        rows = [[rng.randrange(q) for _ in range(n**3)] for _ in range(m)]
        planted = [(vector(), vector(), vector()) for _ in range(R)]
        y = measure(n, q, rows, expand(n, q, planted))
        terms = solve_with_fixed_outer_factors(
            n, q, R, rows, y, [(vector(), vector()) for _ in range(R)]
        )
        if terms is None:
            inconsistent += 1
        elif matches(n, q, R, rows, y, terms):
            accepted += 1
    return {
        "n": n,
        "q": q,
        "R": R,
        "m": m,
        "unknowns": R * n,
        "trials": trials,
        "seed": seed,
        "accepted": accepted,
        "inconsistent": inconsistent,
    }


def _fmt(value: float) -> str:
    return f"2^{value:.1f}"


def report() -> str:
    lines: List[str] = []
    add = lines.append
    add("T15 · Встреча посередине и обобщённый день рождения для TRSD v0.1")
    add(OMEGA_NOTE)
    add("")

    add("0. Нижняя граница m: при m <= Rn свидетель находится линейной алгеброй")
    add("   q | n | R | m | Rn | принято matches | несовместных | из попыток")
    for q, n, R, m in ((251, 4, 5, 16), (251, 4, 5, 20), (251, 4, 5, 21), (101, 5, 6, 24), (101, 5, 6, 31)):
        info = fixed_outer_factor_trials(n, q, R, m, trials=20, seed=2026)
        add(
            f"   {info['q']} | {info['n']} | {info['R']} | {info['m']} | {info['unknowns']}"
            f" | {info['accepted']} | {info['inconsistent']} | {info['trials']}"
        )
    add("")

    add("1. Точность оценки размера списка на крошечных параметрах")
    add("   h | точно | q^{h(3n-2)} | C(S_1+h,h)")
    for n, q in ((2, 2), (2, 3)):
        exact = rank_le_counts_exact(n, q, 2)
        add(f"   n={n}, q={q}, S_1={rank1_space_size(n, q)}, q^(n^3)={q ** (n ** 3)}")
        for h, value in enumerate(exact, start=1):
            add(
                f"     {h} | {value} | {2 ** dimension_estimate_bits(n, q, h):.0f}"
                f" | {2 ** multiset_bound_bits(n, q, h):.0f}"
            )
    add("   Сходимость S_1 / q^(3n-2) при n=7:")
    for q in (2, 16, 251):
        ratio = rank1_space_size(7, q) / q ** (3 * 7 - 2)
        add(f"     q={q}: {ratio:.6f}")
    add("")

    add("2. Стоимость по точкам коридора при m = dof + n")
    add("   q | n | R | m | K | dof | MITM (k) | память MITM | Ker | дешевле")
    for row in corridor_rows():
        add(
            f"   {row['q']} | {row['n']} | {row['R']} | {row['m']} | {row['K']} | {row['dof']}"
            f" | {_fmt(row['mitm_bits'])} (k={row['mitm_k']})"
            f" | {_fmt(row['mitm_memory_bits'])}"
            f" | {_fmt(row['kernel_bits'])} | {row['cheapest']}"
        )
    add("")

    add("3. Угадывание слагаемых перед встречей посередине невыгодно")
    for q in FIELDS:
        for k in (0, 1, 2):
            cost = meet_in_the_middle_bits(7, q, 14, witness_dof(7, 14) + 7, k)
            add(f"   q={q}, n=7, R=14, k={k}: {_fmt(cost.total_bits)}")
    add("")

    add("4. Применимость k-tree при m = dof + n")
    add("   q | n | R | k | список | требуется | решений | применим")
    for q in FIELDS:
        for n, R in ((7, 14), (8, 16)):
            m = witness_dof(n, R) + n
            for k_lists in (2, 4, 8):
                info = k_tree_applicable(n, q, R, m, k_lists)
                add(
                    f"   {q} | {n} | {R} | {k_lists} | {_fmt(info['list_bits'])}"
                    f" | {_fmt(info['required_bits'])}"
                    f" | {_fmt(info['solutions_bits'])} | {info['applicable']}"
                )
    add("")

    add("5. Окно m при lambda = 128")
    add("   q | n | R | dof | K_min | окно m | MITM | условие MITM")
    for q in FIELDS:
        for n, R in CORRIDOR:
            window = measurement_window(n, q, R, 128)
            span = f"[{window['m_min']}, {window['m_max']}]" if window["nonempty"] else "пусто"
            add(
                f"   {q} | {n} | {R} | {window['dof']} | {window['k_min']} | {span}"
                f" | {_fmt(window['mitm_bits'])} | {window['mitm_ok']}"
            )
    return "\n".join(lines)


def main() -> None:
    print(report())


if __name__ == "__main__":
    main()
