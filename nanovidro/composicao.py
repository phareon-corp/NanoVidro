"""Composição do vidro: óxidos em mol% -> contagem de átomos, cargas e caixa."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

AVOGADRO = 6.02214076e23

# massa (u), valência formal, distância cátion–O alvo (Å, ~Shannon), cor, raio de exibição (Å)
ELEMENTOS = {
    "O":  dict(massa=15.999, val=-2, dMO=None, cor="#e0101a", raio=0.42),
    "F":  dict(massa=18.998, val=-1, dMO=None, cor="#8fe060", raio=0.42),
    "Ge": dict(massa=72.630, val=4, dMO=1.75, cor="#5f8b8f", raio=0.62),
    "Si": dict(massa=28.086, val=4, dMO=1.62, cor="#d9b38c", raio=0.55),
    "B":  dict(massa=10.811, val=3, dMO=1.42, cor="#ffb5b5", raio=0.45),
    "Al": dict(massa=26.982, val=3, dMO=1.78, cor="#a8a8c8", raio=0.55),
    "P":  dict(massa=30.974, val=5, dMO=1.54, cor="#ff8000", raio=0.55),
    "Te": dict(massa=127.60, val=4, dMO=1.95, cor="#d4a017", raio=0.70),
    "Pb": dict(massa=207.20, val=2, dMO=2.33, cor="#45444f", raio=0.70),
    "Zn": dict(massa=65.380, val=2, dMO=1.98, cor="#7d80b0", raio=0.58),
    "Na": dict(massa=22.990, val=1, dMO=2.40, cor="#ab5cf2", raio=0.62),
    "K":  dict(massa=39.098, val=1, dMO=2.80, cor="#8f40d4", raio=0.70),
    "Ca": dict(massa=40.078, val=2, dMO=2.40, cor="#3dff00", raio=0.65),
    "Ba": dict(massa=137.33, val=2, dMO=2.80, cor="#00c900", raio=0.75),
    "Ag": dict(massa=107.87, val=1, dMO=2.35, cor="#c0c0c0", raio=0.68),
    "Yb": dict(massa=173.05, val=3, dMO=2.25, cor="#2fa36b", raio=0.66),
    "Eu": dict(massa=151.96, val=3, dMO=2.40, cor="#e8457a", raio=0.68),
    "Er": dict(massa=167.26, val=3, dMO=2.27, cor="#d63ad6", raio=0.66),
    "Tm": dict(massa=168.93, val=3, dMO=2.26, cor="#1f7fff", raio=0.66),
    "Tb": dict(massa=158.93, val=3, dMO=2.33, cor="#22c3c3", raio=0.67),
    "Nd": dict(massa=144.24, val=3, dMO=2.45, cor="#f5a623", raio=0.69),
    "Pr": dict(massa=140.91, val=3, dMO=2.46, cor="#b2e04a", raio=0.69),
    "Sm": dict(massa=150.36, val=3, dMO=2.41, cor="#ff6f3c", raio=0.68),
    "Dy": dict(massa=162.50, val=3, dMO=2.30, cor="#9b59b6", raio=0.66),
    "Ho": dict(massa=164.93, val=3, dMO=2.29, cor="#16a085", raio=0.66),
    "Mn": dict(massa=54.938, val=2, dMO=2.15, cor="#9c7ac7", raio=0.60),
}

TERRAS_RARAS = ["Yb", "Eu", "Er", "Tm", "Tb", "Nd", "Pr", "Sm", "Dy", "Ho"]
FORMADORES = {"Ge", "Si", "B", "Al", "P", "Te"}
ANIONS = {"O", "F"}

# fator de escala das cargas (cargas parciais estilo Pedone/BKS: 0,6 × formal)
ESCALA_CARGA = 0.6

PRESETS = {
    "GP — 40GeO2–60PbO": ({"GeO2": 40, "PbO": 60}, 6.80),
    "GP + Ag + Yb (4.5Ag2Yb)": ({"GeO2": 40, "PbO": 60, "Ag2O": 2.25, "Yb2O3": 1.0}, 6.85),
    "GP + Ag + Eu": ({"GeO2": 40, "PbO": 60, "Ag2O": 2.0, "Eu2O3": 1.0}, 6.85),
    "Telurito TZN — 70TeO2–20ZnO–10Na2O": ({"TeO2": 70, "ZnO": 20, "Na2O": 10}, 5.30),
    "Borossilicato + Ag + Yb": ({"SiO2": 55, "B2O3": 20, "Na2O": 15, "Al2O3": 5, "Ag2O": 2, "Yb2O3": 1}, 2.60),
    "Sílica pura": ({"SiO2": 100}, 2.20),
}


def parse_formula(formula: str) -> dict[str, int]:
    """'Yb2O3' -> {'Yb': 2, 'O': 3}."""
    partes = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not partes or "".join(e + n for e, n in partes) != formula:
        raise ValueError(f"Fórmula inválida: {formula}")
    out: dict[str, int] = {}
    for el, n in partes:
        if el not in ELEMENTOS:
            raise ValueError(f"Elemento não suportado: {el}")
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


@dataclass
class Composicao:
    oxidos: dict[str, float]          # fórmula -> mol%
    densidade: float = 6.8            # g/cm³

    def fracoes_atomicas(self) -> dict[str, float]:
        """Átomos de cada elemento por 'unidade de fórmula média' (soma dos mol% = 1)."""
        total = sum(self.oxidos.values())
        if total <= 0:
            raise ValueError("Composição vazia")
        n: dict[str, float] = {}
        for f, mol in self.oxidos.items():
            for el, k in parse_formula(f).items():
                n[el] = n.get(el, 0.0) + k * mol / total
        return n

    def contagens(self, n_alvo: int) -> dict[str, int]:
        """Número inteiro de átomos por elemento, ~n_alvo no total, eletricamente neutro."""
        fr = self.fracoes_atomicas()
        por_unidade = sum(fr.values())
        u = n_alvo / por_unidade
        cont = {el: int(round(v * u)) for el, v in fr.items() if el not in ANIONS}
        # garante pelo menos 1 de cada dopante presente
        for el, v in fr.items():
            if el not in ANIONS and v > 0 and cont[el] == 0:
                cont[el] = 1
        carga_cat = sum(ELEMENTOS[el]["val"] * c for el, c in cont.items())
        f_frac = fr.get("F", 0.0) / max(fr.get("O", 0) + fr.get("F", 0), 1e-12)
        nF = int(round(carga_cat * f_frac))
        resto = carga_cat - nF
        nO = (resto + 1) // 2    # carga ímpar: +1 O; cargas() redistribui a neutralidade
        if nO:
            cont["O"] = nO
        if nF:
            cont["F"] = nF
        return cont

    def massa_molar_media(self) -> float:
        fr = self.fracoes_atomicas()
        return sum(ELEMENTOS[el]["massa"] * v for el, v in fr.items())

    def caixa(self, contagens: dict[str, int]) -> float:
        """Aresta da caixa cúbica (Å) a partir da densidade."""
        massa_g = sum(ELEMENTOS[el]["massa"] * c for el, c in contagens.items()) / AVOGADRO
        vol_A3 = massa_g / self.densidade * 1e24
        return vol_A3 ** (1 / 3)

    def cargas(self, contagens: dict[str, int]) -> dict[str, float]:
        """Cargas parciais (e), com a do ânion ajustada para neutralidade exata."""
        q = {el: ESCALA_CARGA * ELEMENTOS[el]["val"] for el in contagens}
        soma = sum(q[el] * c for el, c in contagens.items())
        n_anion = sum(c for el, c in contagens.items() if el in ANIONS)
        if n_anion and abs(soma) > 1e-9:
            # distribui a correção entre os ânions proporcionalmente à carga
            for el in contagens:
                if el in ANIONS:
                    tot_a = sum(abs(q[a]) * contagens[a] for a in contagens if a in ANIONS)
                    q[el] -= soma * abs(q[el]) / tot_a
        return q

    def descricao(self) -> str:
        return " – ".join(f"{v:g}{k}" for k, v in self.oxidos.items())


@dataclass
class Estrutura:
    """Conjunto de átomos (Å) com caixa periódica opcional."""
    simbolos: list[str]
    pos: np.ndarray
    caixa: float | None = None
    titulo: str = "estrutura"
    cargas: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.simbolos)

    def contagem(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.simbolos:
            out[s] = out.get(s, 0) + 1
        return out

    def copia(self) -> "Estrutura":
        return Estrutura(list(self.simbolos), self.pos.copy(), self.caixa, self.titulo,
                         None if self.cargas is None else self.cargas.copy(), dict(self.meta))
