"""Posicionamento de íons de terras raras e transferência de energia Ag NC -> TR.

Posicionamento (caixa mesoscópica, nm):
  - aleatório (Poisson), aglomerado (Neyman–Scott), preferencial perto dos clusters de Ag.
Transferência de energia (dipolo–dipolo, Förster):
  W_DA = (1/tau_D) (R0 / r)^6 ; decaimento do doador i: I_i(t) = exp(-t/tau_D - t Σ_j W_ij)
  Monte Carlo sobre a configuração real, comparado com Inokuti–Hirayama (s = 6):
  I(t) = exp[-t/tau - Γ(1-3/s) (c/c0) (t/tau)^(3/s)],  c0 = 3 / (4π R0³).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import gamma


@dataclass
class ParametrosET:
    tau_D_us: float = 3.0       # tempo de vida do doador (Ag NC) sem aceitador (µs)
    R0_nm: float = 0.8          # raio crítico de Förster (nm)
    tr_por_nm3: float = 0.25    # concentração de TR (íons/nm³) ~ 1 mol% Yb2O3 no GP
    modo: str = "aleatório"     # aleatório | aglomerado | perto da prata
    tam_aglomerado: int = 4
    raio_aglomerado_nm: float = 0.4
    raio_preferencia_nm: float = 1.0
    r_min_nm: float = 0.3       # distância mínima doador–aceitador (contato)
    semente: int = 11


def posicionar_tr(L, n, modo, rng, ancoras=None, par: ParametrosET | None = None):
    par = par or ParametrosET()
    if n <= 0:
        return np.zeros((0, 3))
    if modo == "aglomerado":
        nc = max(1, n // par.tam_aglomerado)
        centros = rng.random((nc, 3)) * L
        idx = rng.integers(0, nc, n)
        return (centros[idx] + rng.normal(scale=par.raio_aglomerado_nm, size=(n, 3))) % L
    if modo == "perto da prata" and ancoras is not None and len(ancoras):
        idx = rng.integers(0, len(ancoras), n)
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        r = par.r_min_nm + rng.random(n) * par.raio_preferencia_nm
        return (ancoras[idx] + v * r[:, None]) % L
    return rng.random((n, 3)) * L


def inokuti_hirayama(t_us, tau, c_nm3, R0, s=6):
    c0 = 3 / (4 * math.pi * R0**3)
    return np.exp(-t_us / tau - gamma(1 - 3 / s) * (c_nm3 / c0) * (t_us / tau) ** (3 / s))


def simular_et(par: ParametrosET, L_nm=25.0, doadores=None, n_doadores=400, tr=None):
    """Retorna dict com tempos, decaimentos MC e IH, eficiência e posições."""
    rng = np.random.default_rng(par.semente)
    if doadores is None:
        doadores = rng.random((n_doadores, 3)) * L_nm
    nA = int(round(par.tr_por_nm3 * L_nm**3))
    if tr is None:
        tr = posicionar_tr(L_nm, nA, par.modo, rng, doadores, par)
    c_real = len(tr) / L_nm**3
    tau = par.tau_D_us
    if len(tr):
        arv = cKDTree(tr % L_nm, boxsize=L_nm)
        rc = par.R0_nm * 6
        viz = arv.query_ball_point(doadores % L_nm, min(rc, L_nm / 2 - 1e-6))
        k_et = np.zeros(len(doadores))
        dmin = np.full(len(doadores), np.inf)
        for i, js in enumerate(viz):
            if not js:
                continue
            d = tr[js] - doadores[i]
            d -= L_nm * np.round(d / L_nm)
            r = np.maximum(np.linalg.norm(d, axis=1), par.r_min_nm)
            k_et[i] = np.sum((par.R0_nm / r) ** 6) / tau
            dmin[i] = r.min()
    else:
        k_et = np.zeros(len(doadores))
        dmin = np.full(len(doadores), np.inf)
    t = np.linspace(0, 5 * tau, 400)
    I_mc = np.exp(-np.outer(t, 1 / tau + k_et)).mean(1)
    I_ih = inokuti_hirayama(t, tau, c_real, par.R0_nm)
    eta_i = k_et / (1 / tau + k_et)
    eta = float(eta_i.mean())
    tau_med = float(np.trapezoid(I_mc, t))
    eta_ih = 1 - float(np.trapezoid(I_ih, t)) / tau
    # TR–TR: vizinho mais próximo
    if len(tr) > 1:
        a2 = cKDTree(tr % L_nm, boxsize=L_nm)
        dd, _ = a2.query(tr % L_nm, k=2)
        trtr = dd[:, 1]
    else:
        trtr = np.array([])
    return dict(t=t, I_mc=I_mc, I_ih=I_ih, eta=eta, eta_ih=eta_ih, tau_med=tau_med,
                eta_i=eta_i, dmin=dmin, tr=tr, doadores=doadores, L=L_nm, c=c_real, trtr=trtr)


def varredura_concentracao(par: ParametrosET, concs, L_nm=25.0, doadores=None):
    out = []
    for c in concs:
        p = ParametrosET(**{**par.__dict__, "tr_por_nm3": c})
        r = simular_et(p, L_nm, doadores)
        out.append((c, r["eta"], r["eta_ih"], r["tau_med"]))
    return np.array(out)


def mol_pct_para_nm3(mol_pct_tr2o3: float, densidade: float, massa_molar_media: float) -> float:
    """mol% de TR2O3 -> íons TR por nm³ (densidade g/cm³, massa molar média g/mol)."""
    mol_por_cm3 = densidade / massa_molar_media
    return 2 * mol_pct_tr2o3 / 100 * mol_por_cm3 * 6.02214076e23 * 1e-21
