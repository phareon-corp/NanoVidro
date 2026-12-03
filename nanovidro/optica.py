"""Propriedades ópticas simples de clusters e NPs de Ag.

- Gap de Kubo (Halperin 1986): δ = 4 E_F / (3 N)
- Gap HOMO–LUMO do jellium esférico: E_g ≈ E_F / N^(1/3)  (Zheng/Dickson)
- Plasmon (Mie quase estático) com Drude + correção de tamanho γ(R) = γ_b + A v_F / R
"""
from __future__ import annotations

import numpy as np

E_F = 5.49            # eV (Ag)
HBAR_WP = 9.17        # eV
HBAR_GAMMA = 0.021    # eV (bulk)
EPS_INF = 3.7
HBAR_VF = 0.915       # eV·nm  (ħ v_F, v_F = 1,39e6 m/s)
KT_300 = 0.02585


def gap_kubo(N):
    return 4 * E_F / (3 * np.asarray(N, float))


def gap_jellium(N):
    return E_F / np.asarray(N, float) ** (1 / 3)


def eps_ag(E_eV, R_nm=None, A=1.0):
    g = HBAR_GAMMA + (A * HBAR_VF / R_nm if R_nm else 0.0)
    return EPS_INF - HBAR_WP**2 / (E_eV**2 + 1j * g * E_eV)


def sigma_abs(lam_nm, d_nm, n_meio=2.0, A=1.0):
    """Seção de choque de absorção (nm²) de uma esfera de Ag no meio de índice n_meio."""
    R = d_nm / 2
    E = 1239.84 / lam_nm
    e = eps_ag(E, R, A)
    em = n_meio**2
    k = 2 * np.pi * n_meio / lam_nm
    alfa = 4 * np.pi * R**3 * (e - em) / (e + 2 * em)
    return k * np.imag(alfa)


def pico_plasmon(d_nm, n_meio=2.0):
    lam = np.linspace(300, 800, 2001)
    s = sigma_abs(lam, d_nm, n_meio)
    i = int(np.argmax(s))
    # largura a meia altura
    meia = s[i] / 2
    acima = np.where(s >= meia)[0]
    return lam[i], lam[acima[-1]] - lam[acima[0]]


def tabela_tamanho(Ns=(2, 3, 4, 5, 8, 13, 20, 55, 147, 309, 561)):
    linhas = [f"{'N':>5} {'d (nm)':>7} {'δ Kubo (meV)':>13} {'δ/kT(300K)':>11} {'E_g jellium (eV)':>17} {'λ (nm)':>7}"]
    for N in Ns:
        d = 2 * 0.160 * N ** (1 / 3)
        dk = gap_kubo(N) * 1000
        eg = gap_jellium(N)
        linhas.append(f"{N:>5} {d:7.2f} {dk:13.1f} {dk/1000/KT_300:11.1f} {eg:17.2f} {1239.84/eg:7.0f}")
    linhas.append("δ/kT > 1: comportamento molecular (níveis discretos, luminescência de NC);"
                  " δ/kT < 1: metálico (plasmon).")
    return "\n".join(linhas)
