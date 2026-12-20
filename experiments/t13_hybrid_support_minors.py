"""
T13: Калькулятор стоимости гибридного метода решения (Koszul flattening + Support Minors, Bardet et al. 2020)
и анализ допустимого окна числа измерений m в рабочем коридоре TRSD (n >= 7, 2n <= R < n^2/3).

Требования: Python >= 3.8 (стандартная библиотека, без внешних зависимостей).

Запуск:
    python3 experiments/t13_hybrid_support_minors.py
"""

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class KoszulSpec:
    n: int
    p: int
    nrows: int
    ncols: int
    step: int
    r_kosz_max: int


@dataclass(frozen=True)
class SMResult:
    total_bits: float
    guess_k_bits: float
    guess_a_bits: float
    sm_bits: float
    k_terms: int
    a_ker_vars: int
    b_deg: int
    n_prime: int
    method: str
    orientation: str


def koszul_spec(n: int) -> KoszulSpec:
    """Параметры оптимального уплощения Кошуля K_p(T) при p = floor((n - 1) / 2)."""
    if n < 3:
        raise ValueError("n must be >= 3")
    p = (n - 1) // 2
    nrows = math.comb(n, p) * n
    ncols = math.comb(n, p + 1) * n
    step = math.comb(n - 1, p)
    r_kosz_max = (min(nrows, ncols) - 1) // step
    return KoszulSpec(n=n, p=p, nrows=nrows, ncols=ncols, step=step, r_kosz_max=r_kosz_max)


def witness_dof(n: int, R: int) -> int:
    """
    Число степеней свободы разложения CP-ранга R над F_q с учётом
    непрерывной симметрии масштабирования (2 скаляра на каждое слагаемое):
    dof = R * (3n - 2).
    """
    return R * (3 * n - 2)


def rank1_space_size(n: int, q: int) -> int:
    """
    Точное число различных ненулевых тензоров ранга 1 в F_q^(n x n x n):
    S_1 = (q^n - 1)^3 / (q - 1)^2.
    """
    num = (q**n - 1) ** 3
    den = (q - 1) ** 2
    assert num % den == 0
    return num // den


def guess_rank1_terms_bits(n: int, q: int, R: int, k: int) -> float:
    """
    Оценка log2 ожидаемого числа попыток угадать k различных слагаемых ранга 1
    из посаженной суммы R слагаемых: log2(C(S_1, k) / C(R, k)).
    """
    if k < 0 or k > R:
        raise ValueError("k must satisfy 0 <= k <= R")
    if k == 0:
        return 0.0
    S1 = rank1_space_size(n, q)
    if k > S1:
        raise ValueError("k exceeds rank-1 space size")
    bits = 0.0
    for j in range(k):
        bits += math.log2(S1 - j) - math.log2(R - j)
    return bits


def sm_linearization_degree(
    m_mat: int, n_prime: int, K_eff: int, r: int, max_b: int = 12
) -> Optional[tuple[int, int]]:
    """
    Наименьшая степень b в [1, max_b], при которой система Support Minors
    (Bardet et al., ASIACRYPT 2020, Sec. 3.3) линеаризуется: A_b >= C_b - 1.

    Для аффинного пучка M_0 + sum_{i=1}^{K_eff} x_i M_i размера m_mat x n_prime
    целевого ранга r < min(m_mat, n_prime):
      C_b = C(n_prime, r) * C(K_eff + b, b)
      A_b = sum_{i=1}^b (-1)^(i+1) * C(n_prime, r + i) * C(m_mat + i - 1, i) * C(K_eff + b - i, b - i)

    При K_eff == 0 матрица константна (проверка ранга напрямую, b=0).
    """
    if r < 0 or r >= m_mat or r >= n_prime:
        return None
    if K_eff <= 0:
        return (0, 1)

    c_minors = math.comb(n_prime, r)
    for b in range(1, max_b + 1):
        C_b = c_minors * math.comb(K_eff + b, b)
        A_b = 0
        for i in range(1, b + 1):
            if r + i > n_prime:
                break
            term = (
                math.comb(n_prime, r + i)
                * math.comb(m_mat + i - 1, i)
                * math.comb(K_eff + b - i, b - i)
            )
            A_b += term if (i % 2 == 1) else -term
        if A_b >= C_b - 1:
            return (b, C_b)
    return None


def hybrid_support_minors_for_fixed_k(
    spec: KoszulSpec,
    R: int,
    m: int,
    q: int,
    k_terms: int,
    omega: float = 2.807,
    max_b: int = 10,
) -> Optional[SMResult]:
    """
    Оценка сложности для фиксированного числа угаданных слагаемых ранга 1 (k_terms):
      1) Угадываем k_terms слагаемых ранга 1 -> остаток имеет ранг <= R - k_terms.
      2) Условие дефицита в K_p: r_res = (R - k_terms) * step < min(nrows, ncols).
      3) Для остаточного MinRank в аффинном пространстве ker(A) размерности K = n^3 - m
         оптимизируем число угаданных переменных ядра a in [0, K], ориентацию матрицы
         и число проколотых столбцов n_prime in [r_res + 1, n_mat].
    """
    K = spec.n**3 - m
    if K <= 0:
        raise ValueError("m must be < n^3")
    r_res = (R - k_terms) * spec.step
    if r_res >= min(spec.nrows, spec.ncols):
        return None

    g_k_bits = guess_rank1_terms_bits(spec.n, q, R, k_terms)
    log_q = math.log2(q)

    # Базовый ориентир: полный перебор K переменных ker(A) + проверка ранга K_p
    rank_check_bits = omega * math.log2(min(spec.nrows, spec.ncols))
    best = SMResult(
        total_bits=g_k_bits + K * log_q + rank_check_bits,
        guess_k_bits=g_k_bits,
        guess_a_bits=K * log_q,
        sm_bits=rank_check_bits,
        k_terms=k_terms,
        a_ker_vars=K,
        b_deg=0,
        n_prime=min(spec.nrows, spec.ncols),
        method="BruteKer",
        orientation=f"{spec.nrows}x{spec.ncols}",
    )

    orientations = list(dict.fromkeys([(spec.nrows, spec.ncols), (spec.ncols, spec.nrows)]))
    for m_mat, n_mat in orientations:
        if r_res >= m_mat or r_res >= n_mat:
            continue
        cands = sorted(
            set(
                list(range(r_res + 1, min(n_mat, r_res + 8) + 1))
                + [min(n_mat, r_res + 15), n_mat]
            )
        )
        for n_prime in cands:
            codim = (m_mat - r_res) * (n_prime - r_res)
            if K <= 40:
                a_vals = range(0, K)
            else:
                a_set = set(range(0, min(K, 15)))
                a_set.update(range(max(0, K - codim - 10), min(K, K - codim + 15)))
                a_set.update(range(max(0, K - 20), K))
                a_vals = sorted(a_set)

            for a in a_vals:
                g_a_bits = a * log_q
                if g_k_bits + g_a_bits >= best.total_bits:
                    break
                K_eff = K - a
                lin = sm_linearization_degree(m_mat, n_prime, K_eff, r_res, max_b=max_b)
                if lin is None:
                    continue
                b_deg, C_b = lin
                log_C = math.log2(C_b)
                wied_bits = math.log2(3 * (K_eff + 1) * (r_res + 1)) + 2.0 * log_C
                dense_bits = omega * log_C
                if wied_bits <= dense_bits:
                    sm_bits, meth = wied_bits, "Wiedemann"
                else:
                    sm_bits, meth = dense_bits, f"Dense(w={omega})"
                tot = g_k_bits + g_a_bits + sm_bits
                if tot < best.total_bits:
                    best = SMResult(
                        total_bits=tot,
                        guess_k_bits=g_k_bits,
                        guess_a_bits=g_a_bits,
                        sm_bits=sm_bits,
                        k_terms=k_terms,
                        a_ker_vars=a,
                        b_deg=b_deg,
                        n_prime=n_prime,
                        method=meth,
                        orientation=f"{m_mat}x{n_mat}",
                    )
    return best


def best_hybrid_koszul_estimate(
    n: int, R: int, m: int, q: int, omega: float = 2.807, max_extra_k: int = 2
) -> SMResult:
    """
    Минимизирует стоимость по k_terms >= max(0, R - r_kosz_max)
    (проверяя k_min .. k_min + max_extra_k) и сравнивает с чистым перебором ker(A).
    """
    spec = koszul_spec(n)
    k_min = max(0, R - spec.r_kosz_max)
    best: Optional[SMResult] = None
    for k_terms in range(k_min, min(R - 1, k_min + max_extra_k) + 1):
        res = hybrid_support_minors_for_fixed_k(spec, R, m, q, k_terms, omega=omega)
        if res is not None and (best is None or res.total_bits < best.total_bits):
            best = res
    assert best is not None
    return best


def print_parameter_window(q: int, sec_bits: int = 128) -> None:
    """
    Допустимое окно числа измерений m в рабочем коридоре n >= 7, 2n <= R < n^2/3:
      m_min_unique = R * (3n - 2)  (условие определённости по числу степеней свободы)
      m_max_ker    = n^3 - ceil(sec_bits / log2(q))  (защита от перебора ker(A))
    """
    k_min_ker = math.ceil(sec_bits / math.log2(q))
    print(f"\n=== Допустимое окно m для классической границы {sec_bits} бит (q={q}, K_min={k_min_ker}) ===")
    print(
        f"{'n':<3} | {'R':<3} | {'n^3':<5} | {'dof=R(3n-2)':<11} | "
        f"{'m_max(ker)':<10} | {'Window [dof, m_max]':<21} | {'K_max=n^3-dof'}"
    )
    print("-" * 82)
    for n in [7, 8, 9, 10, 12]:
        r_hi = (n * n - 1) // 3
        for R in sorted(set([2 * n, min(r_hi, 2 * n + 2)])):
            if R < 2 * n or R > r_hi:
                continue
            n3 = n**3
            dof = witness_dof(n, R)
            m_max = n3 - k_min_ker
            win = f"[{dof}, {m_max}]" if dof <= m_max else "EMPTY"
            print(f"{n:<3} | {R:<3} | {n3:<5} | {dof:<11} | {m_max:<10} | {win:<21} | {n3 - dof}")


def run_tables() -> None:
    print("T13: Гибридная оценка Koszul + Support Minors (Bardet et al., 2020)")
    print("ВНИМАНИЕ: оценивается только класс методов Koszul-MinRank и перебор ker(A);")
    print("прямой кубический F4/XL (неизвестный d_reg) требует отдельных замеров.")

    for q in (16, 251):
        print(f"\n==================== Поле GF({q}) ====================")
        print(
            f"{'n':<2} | {'R':<2} | {'m':<4} | {'K':<3} | {'k':<2} | {'r_res/Kp':<10} | "
            f"{'guess_k':<8} | {'SM/Ker':<8} | {'TOTAL':<8} | {'Mode (a, b, n_prime)'}"
        )
        print("-" * 102)
        cases = [
            (4, 5, 54),
            (5, 8, 109),
            (7, 12, 235),
            (7, 13, 254),
            (7, 14, 273),
            (8, 16, 360),
            (9, 18, 459),
            (10, 20, 570),
        ]
        for n, R, m in cases:
            spec = koszul_spec(n)
            K = n**3 - m
            res = best_hybrid_koszul_estimate(n, R, m, q)
            r_res = (R - res.k_terms) * spec.step
            sub_bits = res.guess_a_bits + res.sm_bits
            mode = f"{res.method}(a={res.a_ker_vars}, b={res.b_deg}, n'={res.n_prime})"
            print(
                f"{n:<2} | {R:<2} | {m:<4} | {K:<3} | {res.k_terms:<2} | "
                f"{r_res:>3}/{min(spec.nrows, spec.ncols):<6} | "
                f"2^{res.guess_k_bits:<6.1f} | 2^{sub_bits:<6.1f} | "
                f"2^{res.total_bits:<6.1f} | {mode}"
            )
        print_parameter_window(q, sec_bits=128)


if __name__ == "__main__":
    run_tables()
