"""Análise estrutural: RDF parcial, coordenação, ligações para exibição."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .composicao import ANIONS, ELEMENTOS, TERRAS_RARAS, Estrutura


def corte_ligacao(a: str, b: str) -> float | None:
    """Distância máxima para desenhar/contar ligação entre a e b."""
    if a in ANIONS and b in ANIONS:
        return None
    if a in ANIONS or b in ANIONS:
        cat = b if a in ANIONS else a
        return ELEMENTOS[cat]["dMO"] * 1.25
    if a == b == "Ag":
        return 3.25                      # Ag–Ag metálico (2,89 Å no bulk)
    return None


def _arvore(est: Estrutura):
    if est.caixa:
        return cKDTree(est.pos % est.caixa, boxsize=est.caixa)
    return cKDTree(est.pos)


def ligacoes(est: Estrutura) -> list[tuple[int, int]]:
    arv = _arvore(est)
    pares = arv.query_pairs(3.3, output_type="ndarray")
    out = []
    if len(pares) == 0:
        return out
    d = est.pos[pares[:, 1]] - est.pos[pares[:, 0]]
    if est.caixa:
        d -= est.caixa * np.round(d / est.caixa)
    r = np.linalg.norm(d, axis=1)
    cache: dict = {}
    for (i, j), rij in zip(pares, r):
        a, b = est.simbolos[i], est.simbolos[j]
        key = (a, b)
        if key not in cache:
            cache[key] = corte_ligacao(a, b)
        c = cache[key]
        if c and rij <= c:
            out.append((int(i), int(j)))
    return out


def rdf(est: Estrutura, a: str, b: str, rmax=8.0, nbins=160):
    L = est.caixa
    rmax = min(rmax, 0.5 * L) if L else rmax
    ia = np.array([k for k, s in enumerate(est.simbolos) if s == a])
    ib = np.array([k for k, s in enumerate(est.simbolos) if s == b])
    if len(ia) == 0 or len(ib) == 0:
        return None
    arv_b = cKDTree(est.pos[ib] % L, boxsize=L) if L else cKDTree(est.pos[ib])
    arv_a = cKDTree(est.pos[ia] % L, boxsize=L) if L else cKDTree(est.pos[ia])
    dist = arv_a.sparse_distance_matrix(arv_b, rmax, output_type="ndarray")["v"]
    dist = dist[dist > 1e-6]
    h, bordas = np.histogram(dist, bins=nbins, range=(0, rmax))
    r = 0.5 * (bordas[1:] + bordas[:-1])
    dr = bordas[1] - bordas[0]
    vol = L**3 if L else 1.0
    rho_b = len(ib) / vol
    casca = 4 * np.pi * r**2 * dr
    g = h / (len(ia) * rho_b * casca)
    return r, g


def coordenacao(est: Estrutura) -> dict[str, dict]:
    """Número de coordenação médio cátion–ânion e distância média da 1ª esfera."""
    arv = _arvore(est)
    simb = np.array(est.simbolos)
    anions = np.isin(simb, list(ANIONS))
    out = {}
    for el in sorted(set(est.simbolos) - ANIONS):
        idx = np.where(simb == el)[0]
        c = corte_ligacao(el, "O")
        if c is None:
            continue
        ns, ds = [], []
        for i in idx:
            viz = arv.query_ball_point(est.pos[i] % est.caixa if est.caixa else est.pos[i], c)
            viz = [v for v in viz if anions[v]]
            ns.append(len(viz))
            if viz:
                d = est.pos[viz] - est.pos[i]
                if est.caixa:
                    d -= est.caixa * np.round(d / est.caixa)
                ds.extend(np.linalg.norm(d, axis=1))
        hist = np.bincount(ns, minlength=9)
        out[el] = dict(NC=float(np.mean(ns)), d=float(np.mean(ds)) if ds else float("nan"),
                       alvo=ELEMENTOS[el]["dMO"], dist=hist / max(len(ns), 1), n=len(idx))
    return out


def distancias_tr(est: Estrutura) -> dict:
    """Distância ao vizinho TR mais próximo e à prata mais próxima, por íon TR."""
    simb = np.array(est.simbolos)
    tr = np.where(np.isin(simb, TERRAS_RARAS))[0]
    ag = np.where(simb == "Ag")[0]
    out = {"n_tr": len(tr)}
    if len(tr) >= 2:
        P = est.pos[tr]
        arv = cKDTree(P % est.caixa, boxsize=est.caixa) if est.caixa else cKDTree(P)
        d, _ = arv.query(P % est.caixa if est.caixa else P, k=2)
        out["tr_tr"] = d[:, 1]
    if len(tr) and len(ag):
        arv = cKDTree(est.pos[ag] % est.caixa, boxsize=est.caixa) if est.caixa else cKDTree(est.pos[ag])
        d, _ = arv.query(est.pos[tr] % est.caixa if est.caixa else est.pos[tr])
        out["tr_ag"] = d
    return out


def texto_coordenacao(est: Estrutura) -> str:
    linhas = ["Coordenação cátion–ânion (1ª esfera)",
              f"{'el':>3} {'n':>5} {'NC':>6} {'<d> Å':>7} {'alvo':>6}   distribuição NC 3..8"]
    for el, v in coordenacao(est).items():
        dist = " ".join(f"{x*100:4.0f}%" for x in v["dist"][3:9])
        linhas.append(f"{el:>3} {v['n']:5d} {v['NC']:6.2f} {v['d']:7.3f} {v['alvo']:6.2f}   {dist}")
    return "\n".join(linhas)
