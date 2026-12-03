"""Nanoclusters Ag_n e nanopartículas de Ag; inserção na matriz vítrea.

Geometrias: estruturas de partida (dímero, triângulo, losango, trapézio, bipirâmide,
icosaedro de Mackay, cortes fcc) + otimização com o potencial de Sutton–Chen
(Ag: ε = 2,5415 meV, a = 4,09 Å, c = 144,41, n = 12, m = 6) e "basin hopping" curto.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .composicao import ANIONS, Estrutura

A_AG = 4.086          # parâmetro de rede fcc da prata (Å)
D_AG = A_AG / math.sqrt(2)   # 2,889 Å
R_WS = 1.60           # raio de Wigner–Seitz da Ag (Å)
SC = dict(eps=2.5415e-3, a=4.09, c=144.41, n=12, m=6)


# ---------------------------------------------------------------- Sutton–Chen
def sc_energia_grad(x):
    P = x.reshape(-1, 3)
    N = len(P)
    if N < 2:
        return 0.0, np.zeros_like(x)
    d = P[:, None, :] - P[None, :, :]
    r = np.linalg.norm(d, axis=2) + np.eye(N)
    eps, a, c, n, m = SC["eps"], SC["a"], SC["c"], SC["n"], SC["m"]
    rep = (a / r) ** n
    np.fill_diagonal(rep, 0)
    den = (a / r) ** m
    np.fill_diagonal(den, 0)
    rho = den.sum(1)
    srho = np.sqrt(rho)
    E = eps * (0.5 * rep.sum() - c * srho.sum())
    # dE/dr_ij
    drep = -n * rep / r
    dden = -m * den / r
    coef = eps * (drep - 0.5 * c * (1 / srho[:, None] + 1 / srho[None, :]) * dden)
    np.fill_diagonal(coef, 0)
    g = np.einsum("ij,ijk->ik", coef / r, d)
    return E, g.ravel()


def otimizar(P: np.ndarray, iter_max=400) -> tuple[np.ndarray, float]:
    res = minimize(sc_energia_grad, P.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=iter_max))
    Q = res.x.reshape(-1, 3)
    return Q - Q.mean(0), float(res.fun)


def basin_hopping(P, passos=40, T=0.05, passo=0.45, semente=0, cb=None):
    rng = np.random.default_rng(semente)
    X, E = otimizar(P)
    melhor, Emelhor = X.copy(), E
    for k in range(passos):
        Y = X + rng.normal(scale=passo, size=X.shape)
        Y, EY = otimizar(Y, 300)
        if EY < E or rng.random() < math.exp(-(EY - E) / T):
            X, E = Y, EY
            if E < Emelhor:
                melhor, Emelhor = X.copy(), E
        if cb:
            cb(k + 1, passos, Emelhor)
    return melhor, Emelhor


# ---------------------------------------------------------------- geometrias
def icosaedro_mackay(camadas: int) -> np.ndarray:
    """Icosaedro de Mackay com 'camadas' camadas: 13, 55, 147, 309 ... átomos."""
    phi = (1 + 5**0.5) / 2
    V = np.array([[0, s1, s2 * phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
                 [[s1, s2 * phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
                 [[s2 * phi, 0, s1] for s1 in (-1, 1) for s2 in (-1, 1)], float)
    V /= np.linalg.norm(V[0])
    # arestas e faces
    dd = np.linalg.norm(V[:, None] - V[None], axis=2)
    lado = dd[dd > 1e-6].min()
    viz = (np.abs(dd - lado) < 1e-6)
    faces = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
             if viz[i, j] and viz[j, k] and viz[i, k]]
    pts = [np.zeros(3)]
    for s in range(1, camadas + 1):
        for (i, j, k) in faces:
            A, B, C = V[i] * s, V[j] * s, V[k] * s
            for a in range(s + 1):
                for b in range(s + 1 - a):
                    c = s - a - b
                    pts.append((a * A + b * B + c * C) / s)
    P = np.unique(np.round(np.array(pts), 6), axis=0)
    # distância vizinho ~ D_AG (icosaedro: raio = 0,951 × aresta)
    return P * D_AG / lado


def fcc_bloco(raio: float) -> np.ndarray:
    n = int(math.ceil(raio / A_AG)) + 1
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    g = np.array([[i, j, k] for i in range(-n, n + 1) for j in range(-n, n + 1) for k in range(-n, n + 1)])
    P = (g[:, None, :] + base[None]).reshape(-1, 3) * A_AG
    return P


def nanoparticula(diametro_nm: float, forma: str = "esfera") -> np.ndarray:
    R = diametro_nm * 10 / 2
    if forma == "icosaedro":
        k = 1
        while True:
            P = icosaedro_mackay(k)
            if np.linalg.norm(P, axis=1).max() >= R or k > 12:
                return P
            k += 1
    P = fcc_bloco(R + A_AG)
    if forma == "esfera":
        m = np.linalg.norm(P, axis=1) <= R
    elif forma == "cuboctaedro":     # planos {111} e {100}
        m = (np.abs(P).sum(1) <= R * 1.35) & (np.abs(P).max(1) <= R * 0.95)
    elif forma == "octaedro truncado":
        m = (np.abs(P).sum(1) <= R * 1.5) & (np.abs(P).max(1) <= R)
    elif forma == "cubo":
        m = np.abs(P).max(1) <= R * 0.8
    else:
        raise ValueError(forma)
    return P[m] - P[m].mean(0)


def cluster_inicial(n: int, semente=0) -> np.ndarray:
    d = D_AG * 0.93   # clusters pequenos têm ligações mais curtas (~2,7 Å)
    h = d * math.sqrt(3) / 2
    base = {
        1: [[0, 0, 0]],
        2: [[0, 0, 0], [d, 0, 0]],
        3: [[0, 0, 0], [d, 0, 0], [d / 2, h, 0]],
        4: [[0, 0, 0], [d, 0, 0], [d / 2, h, 0], [1.5 * d, h, 0]],                 # losango
        5: [[0, 0, 0], [d, 0, 0], [2 * d, 0, 0], [d / 2, h, 0], [1.5 * d, h, 0]],   # trapézio
        6: [[0, 0, 0], [d, 0, 0], [2 * d, 0, 0], [d / 2, h, 0], [1.5 * d, h, 0], [d, 2 * h, 0]],
    }
    if n in base:
        P = np.array(base[n], float)
        return P - P.mean(0)
    if n == 7:   # bipirâmide pentagonal
        r = d / (2 * math.sin(math.pi / 5))
        anel = [[r * math.cos(2 * math.pi * k / 5), r * math.sin(2 * math.pi * k / 5), 0] for k in range(5)]
        z = math.sqrt(max(d**2 - r**2, 0.1))
        return np.array(anel + [[0, 0, z], [0, 0, -z]])
    # n ≥ 8: n átomos mais próximos do centro de um icosaedro de Mackay
    k = 1
    while len(icosaedro_mackay(k)) < n:
        k += 1
    P = icosaedro_mackay(k)
    rng = np.random.default_rng(semente)
    ordem = np.argsort(np.linalg.norm(P, axis=1) + rng.random(len(P)) * 1e-3)
    return P[ordem[:n]] - P[ordem[:n]].mean(0)


def gerar_cluster(n: int, carga: int = 0, otimizar_geom=True, hopping=0, cb=None) -> Estrutura:
    P = cluster_inicial(n)
    E = float("nan")
    if otimizar_geom and n >= 2:
        if hopping and n <= 40:
            P, E = basin_hopping(P, passos=hopping, cb=cb)
        else:
            P, E = otimizar(P, 800 if n < 400 else 200)
    from .agregacao import rotulo_especie
    rot = rotulo_especie(n, carga) if n > 1 else ("Ag⁺" if carga else "Ag⁰")
    return Estrutura(["Ag"] * n, P, None, f"Nanocluster {rot}",
                     meta=dict(tipo="cluster", n=n, carga=carga, E_sc=E, rotulo=rot))


def gerar_np(diametro_nm: float, forma="esfera", otimizar_geom=False) -> Estrutura:
    P = nanoparticula(diametro_nm, forma)
    E = float("nan")
    if otimizar_geom and len(P) <= 1500:
        P, E = otimizar(P, 150)
    return Estrutura(["Ag"] * len(P), P, None,
                     f"Nanopartícula Ag {diametro_nm:g} nm ({forma}, {len(P)} átomos)",
                     meta=dict(tipo="np", n=len(P), d_nm=diametro_nm, forma=forma, E_sc=E))


def propriedades_cluster(P: np.ndarray) -> dict:
    N = len(P)
    if N < 2:
        return dict(N=N, d_lig=float("nan"), NC=0, diam=0.0)
    arv = cKDTree(P)
    pares = arv.query_pairs(3.25, output_type="ndarray")
    d = np.linalg.norm(P[pares[:, 0]] - P[pares[:, 1]], axis=1) if len(pares) else np.array([np.nan])
    nc = np.bincount(pares.ravel(), minlength=N) if len(pares) else np.zeros(N)
    raio = np.linalg.norm(P - P.mean(0), axis=1).max()
    return dict(N=N, d_lig=float(np.mean(d)), NC=float(nc.mean()),
                diam=2 * raio + 2 * 1.44, superficie=float((nc < 12).mean()))


def inserir_no_vidro(vidro: Estrutura, cluster: Estrutura, centro=None, folga=2.2,
                     q_ag: float = 0.0) -> tuple[Estrutura, np.ndarray]:
    """Abre uma cavidade no vidro e coloca o cluster. Devolve a estrutura e a máscara dos
    átomos do cluster. A neutralidade é refeita ajustando a carga dos ânions."""
    L = vidro.caixa
    c = np.full(3, L / 2) if centro is None else np.asarray(centro)
    P = cluster.pos - cluster.pos.mean(0) + c
    raio = np.linalg.norm(cluster.pos - cluster.pos.mean(0), axis=1).max() if len(cluster) > 1 else 0
    if 2 * (raio + folga) > L * 0.9:
        raise ValueError(f"Cluster ({2*raio/10:.1f} nm) grande demais para a caixa ({L/10:.1f} nm).")
    d = vidro.pos - c
    d -= L * np.round(d / L)
    arv = cKDTree(P)
    dist, _ = arv.query(c + d)
    manter = dist > folga + 0.4
    simb = [s for s, k in zip(vidro.simbolos, manter) if k] + list(cluster.simbolos)
    pos = np.vstack([vidro.pos[manter], P % L])
    q = np.concatenate([vidro.cargas[manter], np.full(len(cluster), q_ag / max(len(cluster), 1))])
    an = np.isin(np.array(simb), list(ANIONS))
    q[an] -= q.sum() / an.sum()
    est = Estrutura(simb, pos, L, f"{cluster.meta.get('rotulo', cluster.titulo)} em {vidro.titulo}", q,
                    meta=dict(vidro.meta, tipo="vidro+cluster", removidos=int((~manter).sum()),
                              cluster=cluster.meta))
    mask = np.zeros(len(simb), bool)
    mask[-len(cluster):] = True
    return est, mask
