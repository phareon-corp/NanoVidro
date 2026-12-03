"""Formação de nanoclusters de Ag no vidro durante o tratamento térmico.

Monte Carlo cinético mesoscópico (caixa de dezenas de nm):
  - Cada espécie é uma partícula com n átomos de Ag e carga z (Ag+, Ag0, Ag2+, Ag3^2+ ...).
  - Redução:  Ag+ + e- -> Ag0, com taxa k_red e reserva limitada de elétrons
    (fração f_red dos Ag; modela Pb2+/Ge/defeitos/irradiação como doadores).
  - Difusão browniana com D(T) = D0 exp(-Ea/kT) e D_n = D1 n^(-1/3) (Stokes–Einstein).
  - Agregação ao contato (r_i + r_j + r_captura):
        Ag+ + Ag0 -> Ag2+,  Ag2+ + Ag0 -> Ag3+,  Ag3+ + Ag+ -> Ag4^2+, ...
    Ag+ + Ag+ não reagem (repulsão); a probabilidade cai com o produto das cargas.
  - Terras raras (opcional) atuam como "inibidores": reduzem a probabilidade de
    agregação perto delas (efeito observado do Yb3+ restringindo o crescimento).
Classes: Ag+, Ag0, NC molecular (2–10 át.), NC metálico (11–~300), NP (d ≳ 2 nm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

KB = 8.617333e-5
R_WS_NM = 0.160


@dataclass
class ParametrosAgregacao:
    caixa_nm: float = 20.0
    densidade_cations_nm3: float = 30.0   # cátions por nm³ (GP ~ 27)
    frac_ag: float = 0.03                 # fração dos cátions que é Ag
    frac_tr: float = 0.01                 # fração dos cátions que é TR (inibidores)
    T_C: float = 420.0                    # temperatura do tratamento (°C)
    tempo_min: float = 60.0
    D0_cm2s: float = 1e-3
    Ea_eV: float = 1.9
    k_red_s: float = 5e-3                 # taxa de redução Ag+ -> Ag0 (1/s)
    f_red: float = 0.4                    # fração dos Ag que pode ser reduzida
    p_agreg: float = 0.8
    raio_inib_nm: float = 0.6
    fator_inib: float = 0.3               # prob. multiplicada por isto perto de TR
    r_captura_nm: float = 0.25
    passos_max: int = 15000
    semente: int = 7


def classe(n, z):
    if n == 1:
        return "Ag+" if z > 0 else "Ag0"
    if n <= 10:
        return "NC molecular"
    d = 2 * R_WS_NM * n ** (1 / 3)
    return "NP" if d >= 2.0 else "NC metálico"


CLASSES = ["Ag+", "Ag0", "NC molecular", "NC metálico", "NP"]


def rotulo_especie(n, z):
    if n == 1:
        return "Ag⁺" if z else "Ag⁰"
    sub = str(n).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    sup = "" if z == 0 else ("⁺" if z == 1 else str(z).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")) + "⁺")
    return f"Ag{sub}{sup}"


class Agregacao:
    def __init__(self, p: ParametrosAgregacao):
        self.p = p
        rng = self.rng = np.random.default_rng(p.semente)
        L = p.caixa_nm
        n_cat = p.densidade_cations_nm3 * L**3
        nAg = max(2, int(round(n_cat * p.frac_ag)))
        nTR = int(round(n_cat * p.frac_tr))
        self.L = L
        self.pos = rng.random((nAg, 3)) * L
        self.n = np.ones(nAg, int)
        self.z = np.ones(nAg, int)
        self.tr = rng.random((nTR, 3)) * L
        self.eletrons = int(round(p.f_red * nAg))
        T = p.T_C + 273.15
        D_cm2 = p.D0_cm2s * math.exp(-p.Ea_eV / (KB * T))
        self.D1 = D_cm2 * 1e14                    # nm²/s
        self.t = 0.0
        self.hist = []
        self.n_ag_total = nAg
        self.arv_tr = cKDTree(self.tr, boxsize=L) if nTR else None
        self._registrar()

    def raios(self):
        return R_WS_NM * self.n ** (1 / 3)

    def _registrar(self):
        cont = {c: 0 for c in CLASSES}
        atomos = {c: 0 for c in CLASSES}
        for n, z in zip(self.n, self.z):
            c = classe(n, z)
            cont[c] += 1
            atomos[c] += n
        self.hist.append(dict(t=self.t, cont=cont, atomos=atomos, n_part=len(self.n),
                              eletrons=self.eletrons))

    def passo(self, dt):
        p, rng, L = self.p, self.rng, self.L
        # redução
        if self.eletrons > 0:
            cand = np.where(self.z > 0)[0]
            if len(cand):
                pr = 1 - math.exp(-p.k_red_s * dt)
                sel = cand[rng.random(len(cand)) < pr]
                sel = sel[: self.eletrons]
                self.z[sel] -= 1
                self.eletrons -= len(sel)
        # difusão
        D = self.D1 * self.n ** (-1 / 3)
        self.pos = (self.pos + rng.normal(size=self.pos.shape) * np.sqrt(2 * D * dt)[:, None]) % L
        # agregação
        r = self.raios()
        arv = cKDTree(self.pos, boxsize=L)
        rmax = 2 * r.max() + p.r_captura_nm
        pares = arv.query_pairs(rmax, output_type="ndarray")
        if len(pares):
            i, j = pares[:, 0], pares[:, 1]
            d = self.pos[j] - self.pos[i]
            d -= L * np.round(d / L)
            dist = np.linalg.norm(d, axis=1)
            ok = dist < r[i] + r[j] + p.r_captura_nm
            i, j = i[ok], j[ok]
            if len(i):
                zi, zj = self.z[i], self.z[j]
                proib = (self.n[i] == 1) & (self.n[j] == 1) & (zi > 0) & (zj > 0)
                prob = p.p_agreg / (1 + zi * zj)
                if self.arv_tr is not None:
                    meio = (self.pos[i] + 0.5 * d[ok]) % L
                    perto = np.array([len(x) > 0 for x in
                                      self.arv_tr.query_ball_point(meio, p.raio_inib_nm)])
                    prob = np.where(perto, prob * p.fator_inib, prob)
                aceita = (~proib) & (rng.random(len(i)) < prob)
                self._fundir(i[aceita], j[aceita])
        self.t += dt

    def _fundir(self, I, J):
        if not len(I):
            return
        vivo = np.ones(len(self.n), bool)
        for a, b in zip(I, J):
            if not (vivo[a] and vivo[b]):
                continue
            na, nb = self.n[a], self.n[b]
            d = self.pos[b] - self.pos[a]
            d -= self.L * np.round(d / self.L)
            self.pos[a] = (self.pos[a] + d * nb / (na + nb)) % self.L
            self.n[a] = na + nb
            self.z[a] = self.z[a] + self.z[b]
            vivo[b] = False
        self.pos, self.n, self.z = self.pos[vivo], self.n[vivo], self.z[vivo]

    def _foto(self):
        self.fotos.append(dict(t=self.t, pos=self.pos.astype(np.float32), n=self.n.copy(),
                               z=self.z.copy()))

    def rodar(self, cb=None, parar=lambda: False, n_fotos: int = 0):
        """n_fotos > 0 grava instantâneos (posições, tamanhos, cargas) espaçados em
        tempo logarítmico — a agregação é muito rápida no início e lenta no fim."""
        p = self.p
        t_fim = p.tempo_min * 60
        k = 0
        self.fotos = []
        alvos = []
        if n_fotos:
            self._foto()
            t0 = max(t_fim * 1e-5, 1e-3)
            alvos = list(np.geomspace(t0, t_fim, n_fotos - 1))
        while self.t < t_fim and k < p.passos_max:
            # passo adaptativo: deslocamento rms do monômero ≲ 40% da captura
            dt_dif = (0.4 * (p.r_captura_nm + 2 * R_WS_NM)) ** 2 / (6 * self.D1)
            dt_red = 0.05 / p.k_red_s if self.eletrons > 0 and (self.z > 0).any() else float("inf")
            # quando restam poucas partículas, pode-se dar passos maiores
            dens = len(self.n) / self.L**3
            sep = dens ** (-1 / 3)
            dt_sep = (0.25 * sep) ** 2 / (6 * self.D1)
            dt = min(max(dt_dif, min(dt_sep, dt_dif * 60)), dt_red, t_fim - self.t)
            self.passo(dt)
            k += 1
            if k % 10 == 0:
                self._registrar()
            while alvos and self.t >= alvos[0]:
                alvos.pop(0)
                if not self.fotos or self.fotos[-1]["t"] < self.t:
                    self._foto()
            if cb and k % 50 == 0:
                cb(self.t, t_fim, self)
            if parar():
                break
        self._registrar()
        if n_fotos and (not self.fotos or self.fotos[-1]["t"] < self.t):
            self._foto()
        if cb:
            cb(self.t, t_fim, self)
        return self

    def distribuicao_tamanhos(self):
        return np.bincount(self.n)

    def resumo(self) -> str:
        h = self.hist[-1]
        L = [f"Tempo simulado: {self.t/60:.2f} min de {self.p.tempo_min:g} min "
             f"(D1 = {self.D1:.3g} nm²/s; Ag total = {self.n_ag_total}, TR = {len(self.tr)})",
             f"Elétrons restantes para redução: {self.eletrons}",
             "", f"{'classe':<14}{'nº':>7}{'átomos':>9}{'% Ag':>8}"]
        for c in CLASSES:
            L.append(f"{c:<14}{h['cont'][c]:>7}{h['atomos'][c]:>9}{100*h['atomos'][c]/self.n_ag_total:>7.1f}%")
        esp = {}
        for n, z in zip(self.n, self.z):
            if n <= 6:
                r = rotulo_especie(n, z)
                esp[r] = esp.get(r, 0) + 1
        top = sorted(esp.items(), key=lambda kv: -kv[1])[:10]
        L += ["", "Espécies pequenas mais comuns: " + ", ".join(f"{k} ({v})" for k, v in top)]
        grandes = self.n[self.n > 10]
        if len(grandes):
            d = 2 * R_WS_NM * grandes ** (1 / 3)
            L.append(f"Partículas >10 át.: {len(grandes)}, diâmetro médio {d.mean():.2f} nm, máx {d.max():.2f} nm")
        return "\n".join(L)
