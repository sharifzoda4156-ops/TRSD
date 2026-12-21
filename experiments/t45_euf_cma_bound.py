"""T45: числовая граница EUF-CMA в QROM по формулам docs/T45.md (log2-арифметика).

Все гипотезы (A-AES, H-QPoK, форма экстрактора) явные параметры; это калькулятор
условной границы, а не доказательство гипотез.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

LOG2_3 = math.log2(3.0)
W_GRIND = 4
TAU = {"tzk2-fast": 12, "tzk2-small": 10, "tzk2-compact": 8,
       "tzk3-fast": 12, "tzk3-small": 10, "tzk3-compact": 8}


def lg_add(*xs: float) -> float:
    """log2(sum 2^x)."""
    m = max(xs)
    return m + math.log2(sum(2.0 ** (x - m) for x in xs))


@dataclass
class Params:
    profile: str = "tzk2-fast"
    log_qS: float = 20.0
    log_qH: float = 30.0
    log_qA: float = 30.0          # квантовые офлайн-вызовы AES
    log_rho: float = -128.0       # rho_nz(T,QH): гипотеза о трудности TRSD
    c_aes: float = 8.0            # константа A-AES (допущение)
    log_Lprime: float = 0.0       # L' в H-QPoK (допущение; 0 => L'=1)
    # T47: p_max при репрограммировании H2. T45 брал 2^-128; вход (h1, A0~, A1~, A2~)
    # содержит равномерные A1~, A2~ (256 бит), поэтому корректно и точнее 2^-256.
    log_p_H2: float = -128.0


def terms(p: Params) -> dict:
    qS, qH, qA = p.log_qS, p.log_qH, p.log_qA
    Q = lg_add(qH, qS, 0.0)  # qH+qS+1
    t = {}
    t["salt_collision"] = 2 * qS - 129
    if p.profile.startswith("tzk3"):
        # T47: root_seed = H(sk_prf || ...), sk_prf 256 бит; SXY18 Lemma 2.2: qH * 2^{(1-256)/2}
        t["prf_root_SXY18"] = qH + (1 - 256) / 2
    else:
        t["O2H_root_sqrt_rho"] = 2 + Q + 0.5 * lg_add(p.log_rho, -88.18)  # 4(Q)sqrt(rho+Pr[y=0])
    # адаптивное репрограммирование H2: qS*(sqrt(Q p)+0.5 Q p), GHHM21 Thm 1
    lp = p.log_p_H2
    t["reprogram_H2"] = qS + lg_add(0.5 * (Q + lp), math.log2(0.5) + Q + lp)
    t["reprogram_CHAL"] = qS + lg_add(0.5 * (Q - 256), math.log2(0.5) + Q - 256)
    M = qS + math.log2(128 + 1 + TAU[p.profile])
    t["aes_hiding"] = M + math.log2(p.c_aes) + 2 * lg_add(qA, 0.0) - 128
    return t


def bound(p: Params) -> dict:
    t = terms(p)
    log_dS = lg_add(*t.values())
    qH = p.log_qH
    # DFM20 Cor.13, n=2: Pr_FS >= 2/(2q+3)^4 * ..., вычитаемое 2/|C|
    log_loss = 4 * math.log2(2 * 2.0 ** qH + 3) - 1
    if p.profile.startswith("tzk3"):
        # T47, лемма о проверке согласованности: tau*2^-128 + C(tau,2)*2^-144 + 3*2^-(128+w)
        tau = TAU[p.profile]
        kappa = lg_add(math.log2(tau) - 128, math.log2(tau * (tau - 1) / 2) - 144,
                       math.log2(3) - 128 - W_GRIND)
    else:
        kappa = lg_add(-128, math.log2(3) - 128 - W_GRIND)  # интерактивная ошибка (T45)
    log_dE = log_loss + lg_add(kappa, -127)
    log_L = log_loss + p.log_Lprime
    log_rho_le = lg_add(p.log_rho, -88.18)  # rho_{<=R} <= rho_nz + Pr[y=0]
    log_ext = log_L + log_rho_le
    log_total = lg_add(log_dS, log_dE, log_ext)
    return {"terms": t, "log_deltaS": log_dS, "log_deltaE": log_dE,
            "log_L_rho": log_ext, "log_eps0": min(0.0, log_total)}


def max_log_qH(**kw) -> float:
    """Наибольшее целое log2(qH), при котором граница < 1 (при qA=qH)."""
    best = None
    for k in range(0, 100):
        r = bound(Params(log_qH=float(k), log_qA=float(k), **kw))
        if r["log_eps0"] < -1e-9:
            best = k
    return best


if __name__ == "__main__":
    print("profile,log_qS,log_qH,log_eps0,log_dS,log_dE,log_Lrho")
    for qs, qh in [(20, 30), (20, 20), (32, 30), (40, 30), (64, 64)]:
        r = bound(Params(log_qS=qs, log_qH=qh, log_qA=qh))
        print(f"fast,{qs},{qh},{r['log_eps0']:.1f},{r['log_deltaS']:.1f},{r['log_deltaE']:.1f},{r['log_L_rho']:.1f}")
    print("max log2 qH (qS=2^20, qA=qH):", max_log_qH(log_qS=20.0))
    print("max log2 qH (qS=2^32, qA=qH):", max_log_qH(log_qS=32.0))
    print("# T47: tzk3-fast (VOLE check, sk_prf root seed, p_H2 = 2^-256)")
    for qs, qh in [(20, 30), (20, 20), (32, 30), (64, 64)]:
        r = bound(Params(profile="tzk3-fast", log_qS=qs, log_qH=qh, log_qA=qh, log_p_H2=-256.0))
        print(f"tzk3-fast,{qs},{qh},{r['log_eps0']:.1f},{r['log_deltaS']:.1f},{r['log_deltaE']:.1f},{r['log_L_rho']:.1f}")
    print("max log2 qH tzk3 (qS=2^20, qA=qH):",
          max_log_qH(profile="tzk3-fast", log_qS=20.0, log_p_H2=-256.0))
    print("max log2 qH tzk3 (qS=2^64, qA=qH):",
          max_log_qH(profile="tzk3-fast", log_qS=64.0, log_p_H2=-256.0))
