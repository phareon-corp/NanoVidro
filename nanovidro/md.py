"""Dinâmica molecular clássica simples para formação do vidro (melt-quench).

Modelo (qualitativo, rápido):
  U_ij = k q_i q_j [Coulomb amortecido, DSF de Fennell–Gezelter] + A_ij exp(-r/rho_ij)
  - q: cargas parciais (0,6 × formal), como em BKS/Pedone.
  - Repulsão cátion–O calibrada para que o par fique em equilíbrio na distância
    cátion–O alvo (raios de Shannon); O–O de BKS; cátion–cátion só repulsão curta.
Unidades: Å, eV, u. Tempo interno = 10,18 fs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erfc

from .composicao import ANIONS, ELEMENTOS, Composicao, Estrutura

K_COUL = 14.399645      # eV·Å/e²
KB = 8.617333e-5        # eV/K
T_UNID_FS = 10.1805     # fs por unidade interna de tempo
F_CALIB = 0.43
# ajustes por cátion (formadores pequenos precisam de mais repulsão para NC correta)
F_ELEM = {"Si": 0.54, "B": 0.55, "Al": 0.50, "Zn": 0.52, "P": 0.6}


@dataclass
class ParametrosMD:
    n_atomos: int = 600
    T_fusao: float = 3500.0     # K
    T_final: float = 300.0      # K
    passos_fusao: int = 1500
    passos_resfriamento: int = 3000
    passos_final: int = 800
    dt_fs: float = 1.0
    rc: float = 9.0             # Å (corte da interação)
    alfa: float = 0.22          # Å^-1 (amortecimento DSF)
    semente: int = 1


class Potencial:
    def __init__(self, tipos: list[str], cargas: dict[str, float], rc: float, alfa: float):
        self.tipos = tipos
        n = len(tipos)
        self.q = np.array([cargas[t] for t in tipos])
        self.A = np.zeros((n, n))
        self.rho = np.full((n, n), 0.3)
        self.rc, self.alfa = rc, alfa
        for i, a in enumerate(tipos):
            for j, b in enumerate(tipos):
                if a in ANIONS and b in ANIONS:
                    self.A[i, j], self.rho[i, j] = 1388.773, 0.362319     # BKS O–O
                elif a in ANIONS or b in ANIONS:
                    cat, an = (b, a) if a in ANIONS else (a, b)
                    r0 = ELEMENTOS[cat]["dMO"]
                    rho = 0.20 if r0 < 1.5 else (0.29 if r0 < 2.0 else 0.32)
                    qq = abs(cargas[cat] * cargas[an])
                    # força repulsiva = F_CALIB × força coulombiana no r0
                    Fc = K_COUL * qq * self._fdsf(r0)
                    self.A[i, j] = F_ELEM.get(cat, F_CALIB) * Fc * rho * math.exp(r0 / rho)
                    self.rho[i, j] = rho
                else:
                    self.A[i, j], self.rho[i, j] = 3000.0, 0.25           # cátion–cátion
        # constantes do DSF
        self._erfc_rc = erfc(alfa * rc) / rc
        self._dsf_f = erfc(alfa * rc) / rc**2 + 2 * alfa / math.sqrt(math.pi) * math.exp(-(alfa * rc) ** 2) / rc

    def _fdsf(self, r):
        a, rc = self.alfa, self.rc
        frc = erfc(a * rc) / rc**2 + 2 * a / math.sqrt(math.pi) * math.exp(-(a * rc) ** 2) / rc
        return erfc(a * r) / r**2 + 2 * a / math.sqrt(math.pi) * math.exp(-(a * r) ** 2) / r - frc

    def forcas(self, pos, tidx, L, pares):
        """Retorna (forças N×3, energia potencial)."""
        i, j = pares[:, 0], pares[:, 1]
        d = pos[j] - pos[i]
        if L:
            d -= L * np.round(d / L)
        r2 = np.einsum("ij,ij->i", d, d)
        m = r2 < self.rc**2
        i, j, d, r2 = i[m], j[m], d[m], r2[m]
        r = np.sqrt(r2)
        ti, tj = tidx[i], tidx[j]
        qq = K_COUL * self.q[ti] * self.q[tj]
        a = self.alfa
        ex = np.exp(-(a * r) ** 2)
        erf_r = erfc(a * r)
        fc = qq * (erf_r / r2 + 2 * a / math.sqrt(math.pi) * ex / r - self._dsf_f)
        uc = qq * (erf_r / r - self._erfc_rc + self._dsf_f * (r - self.rc))
        A, rho = self.A[ti, tj], self.rho[ti, tj]
        eb = A * np.exp(-r / rho)
        fmag = fc + eb / rho              # magnitude ao longo de +r (repulsiva > 0)
        fvec = (fmag / r)[:, None] * d    # força sobre j
        N = len(pos)
        F = np.zeros((N, 3))
        for k in range(3):
            F[:, k] += np.bincount(j, fvec[:, k], N) - np.bincount(i, fvec[:, k], N)
        return F, float(uc.sum() + eb.sum())


def posicoes_aleatorias(n, L, dmin, rng):
    pos = np.empty((n, 3))
    k = 0
    tent = 0
    while k < n:
        lote = rng.random((max(64, n - k), 3)) * L
        for p in lote:
            if k == n:
                break
            if k:
                d = pos[:k] - p
                d -= L * np.round(d / L)
                if np.min(np.einsum("ij,ij->i", d, d)) < dmin**2:
                    tent += 1
                    if tent > 200000:
                        dmin *= 0.9
                        tent = 0
                    continue
            pos[k] = p
            k += 1
    return pos


class SimuladorMD:
    def __init__(self, simbolos, pos, L, cargas: dict[str, float], par: ParametrosMD,
                 fixos: np.ndarray | None = None):
        self.par = par
        self.simbolos = list(simbolos)
        self.tipos = sorted(set(simbolos))
        self.tidx = np.array([self.tipos.index(s) for s in simbolos])
        self.massa = np.array([ELEMENTOS[s]["massa"] for s in simbolos])
        self.pos = np.asarray(pos, float) % L
        self.L = L
        self.pot = Potencial(self.tipos, cargas, par.rc, par.alfa)
        self.rng = np.random.default_rng(par.semente)
        self.fixos = np.zeros(len(pos), bool) if fixos is None else fixos
        self.vel = np.zeros_like(self.pos)
        self.dt = par.dt_fs / T_UNID_FS
        self.skin = 1.0
        self._lista()
        self.F, self.U = self.pot.forcas(self.pos, self.tidx, self.L, self.pares)

    def _lista(self):
        arv = cKDTree(self.pos % self.L, boxsize=self.L)
        self.pares = arv.query_pairs(self.par.rc + self.skin, output_type="ndarray")
        self.pos_ref = self.pos.copy()

    def temperatura(self):
        livres = ~self.fixos
        ke = 0.5 * np.sum(self.massa[livres, None] * self.vel[livres] ** 2)
        return 2 * ke / (3 * max(livres.sum() - 1, 1) * KB)

    def iniciar_vel(self, T):
        v = self.rng.normal(size=self.pos.shape) * np.sqrt(KB * T / self.massa)[:, None]
        v[self.fixos] = 0
        v -= v[~self.fixos].mean(0)
        v[self.fixos] = 0
        self.vel = v

    def relaxar(self, passos=200, fmax_cap=5.0):
        """Descida 'suave' com força limitada, para tirar sobreposições."""
        for _ in range(passos):
            F = self.F.copy()
            F[self.fixos] = 0
            n = np.linalg.norm(F, axis=1, keepdims=True)
            F = np.where(n > fmax_cap, F * fmax_cap / np.maximum(n, 1e-12), F)
            self.pos = (self.pos + 0.01 * F) % self.L
            self._talvez_lista()
            self.F, self.U = self.pot.forcas(self.pos, self.tidx, self.L, self.pares)

    def _talvez_lista(self):
        d = self.pos - self.pos_ref
        d -= self.L * np.round(d / self.L)
        if np.max(np.einsum("ij,ij->i", d, d)) > (0.5 * self.skin) ** 2:
            self._lista()

    def passo(self, T_alvo, tau_fs=50.0):
        dt, m = self.dt, self.massa[:, None]
        livre = ~self.fixos[:, None]
        self.vel += 0.5 * dt * self.F / m * livre
        self.pos = (self.pos + dt * self.vel) % self.L
        self._talvez_lista()
        self.F, self.U = self.pot.forcas(self.pos, self.tidx, self.L, self.pares)
        self.vel += 0.5 * dt * self.F / m * livre
        # termostato de Berendsen
        T = self.temperatura()
        if T > 1e-6:
            lam = math.sqrt(max(0.0, 1 + (self.par.dt_fs / tau_fs) * (T_alvo / T - 1)))
            self.vel *= min(lam, 1.25)
        # evita explosões numéricas
        vmax = 0.6 / dt  # 0,6 Å por passo
        nv = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel = np.where(nv > vmax, self.vel * vmax / np.maximum(nv, 1e-12), self.vel)

    def melt_quench(self, cb: Callable | None = None, a_cada=100, parar=lambda: False):
        p = self.par
        total = p.passos_fusao + p.passos_resfriamento + p.passos_final
        self.iniciar_vel(p.T_fusao)
        hist = []
        for k in range(total):
            if k < p.passos_fusao:
                T = p.T_fusao
                fase = "fusão"
            elif k < p.passos_fusao + p.passos_resfriamento:
                f = (k - p.passos_fusao) / p.passos_resfriamento
                T = p.T_fusao + f * (p.T_final - p.T_fusao)
                fase = "resfriamento"
            else:
                T = p.T_final
                fase = "equilíbrio"
            self.passo(T)
            if k % 20 == 0:
                hist.append((k * p.dt_fs / 1000, self.temperatura(), self.U / len(self.pos)))
            if cb and (k % a_cada == 0 or k == total - 1):
                cb(k + 1, total, fase, self.temperatura(), self.pos)
            if parar():
                break
        return np.array(hist)


def gerar_vidro(comp: Composicao, par: ParametrosMD, cb=None, parar=lambda: False) -> tuple[Estrutura, np.ndarray]:
    cont = comp.contagens(par.n_atomos)
    L = comp.caixa(cont)
    simb = [el for el, c in cont.items() for _ in range(c)]
    rng = np.random.default_rng(par.semente)
    rng.shuffle(simb)
    pos = posicoes_aleatorias(len(simb), L, 1.7, rng)
    cargas = comp.cargas(cont)
    rc = min(par.rc, 0.5 * L - 1.05)
    par.rc = rc
    sim = SimuladorMD(simb, pos, L, cargas, par)
    sim.relaxar(150)
    hist = sim.melt_quench(cb, parar=parar)
    sim.relaxar(100, fmax_cap=1.0)
    est = Estrutura(simb, sim.pos.copy(), L, f"Vidro {comp.descricao()}",
                    np.array([cargas[s] for s in simb]),
                    meta=dict(composicao=dict(comp.oxidos), densidade=comp.densidade,
                              tipo="vidro"))
    return est, hist


def relaxar_em_volta(est: Estrutura, fixos: np.ndarray, passos=600, T=300.0, semente=3, cb=None):
    """MD curta mantendo 'fixos' parados (ex.: o nanocluster inserido)."""
    cargas = {}
    for s, q in zip(est.simbolos, est.cargas):
        cargas.setdefault(s, []).append(q)
    cargas = {s: float(np.mean(v)) for s, v in cargas.items()}
    par = ParametrosMD(rc=min(9.0, 0.5 * est.caixa - 1.05), semente=semente,
                       passos_fusao=0, passos_resfriamento=0, passos_final=passos, T_final=T)
    sim = SimuladorMD(est.simbolos, est.pos, est.caixa, cargas, par, fixos=fixos)
    sim.relaxar(100)
    sim.iniciar_vel(T)
    for k in range(passos):
        sim.passo(T)
        if cb and k % 100 == 0:
            cb(k + 1, passos, "relaxação", sim.temperatura(), sim.pos)
    sim.relaxar(60, fmax_cap=1.0)
    out = est.copia()
    out.pos = sim.pos.copy()
    return out
