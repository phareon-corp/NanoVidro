"""Filme e imagens da formação: íons Ag+ isolados -> NCs -> NPs.

Cada quadro: vista 3D da amostra (esferas no tamanho real, com mínimo visível) +
curva das espécies com o instante atual marcado + contadores. Quadros em PNG;
vídeo pelo ffmpeg (MP4/H.264 via libopenh264, WebM/VP9 ou GIF).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .agregacao import CLASSES, R_WS_NM, classe

COR = {"Ag+": "#7fb3e0", "Ag0": "#b8b8b8", "NC molecular": "#f2b134",
       "NC metálico": "#e06c2f", "NP": "#7a3b12"}
NOME = {"Ag+": "Ag⁺ isolado", "Ag0": "Ag⁰ isolado", "NC molecular": "NC molecular (2–10)",
        "NC metálico": "NC metálico", "NP": "NP (≥ 2 nm)"}
TR_COR = "#2fa36b"


def _fmt_t(t):
    if t < 1:
        return f"{t*1000:.0f} ms"
    if t < 120:
        return f"{t:.1f} s"
    return f"{t/60:.1f} min"


def _caixa(ax, L):
    for a in (0, L):
        for b in (0, L):
            ax.plot([0, L], [a, a], [b, b], c="#666", lw=0.6)
            ax.plot([a, a], [0, L], [b, b], c="#666", lw=0.6)
            ax.plot([a, a], [b, b], [0, L], c="#666", lw=0.6)


def indices_etapas(fotos, n=6):
    """Escolhe n fotos com o nº de partículas caindo em passos iguais (escala log):
    cada painel mostra uma etapa visivelmente diferente."""
    npart = np.array([len(f["n"]) for f in fotos], float)
    alvos = np.geomspace(npart[0], npart[-1], n)
    idx = [int(np.argmin(np.abs(np.log(npart) - np.log(a)))) for a in alvos]
    idx[0], idx[-1] = 0, len(fotos) - 1
    return sorted(set(idx))


def _classes(n, z):
    return np.array([classe(a, b) for a, b in zip(n, z)])


def _serie(agreg):
    t = np.array([h["t"] for h in agreg.hist])
    y = {c: np.array([h["atomos"][c] for h in agreg.hist]) / agreg.n_ag_total * 100 for c in CLASSES}
    return t, y


def desenhar_quadro(fig: Figure, agreg, foto, azim=-60, mostrar_tr=True, titulo=None):
    fig.clear()
    L = agreg.L
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.25, 1],
                          left=0.02, right=0.97, top=0.9, bottom=0.09, wspace=0.12, hspace=0.35)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    n, z, pos = foto["n"], foto["z"], foto["pos"]
    cl = _classes(n, z)
    r = np.maximum(R_WS_NM * n ** (1 / 3), 0.14)
    # pontos por nm: a caixa ocupa ~ 0,55 da largura da figura
    larg_pt = fig.get_size_inches()[0] * 72 * 0.55
    pt_nm = larg_pt / (L * 1.75)
    tam = (2 * r * pt_nm) ** 2
    ordem = np.argsort(r)            # grandes por último (ficam visíveis)
    ax.scatter(pos[ordem, 0], pos[ordem, 1], pos[ordem, 2], s=tam[ordem],
               c=[COR[c] for c in cl[ordem]], edgecolors="none", alpha=0.95, depthshade=True)
    if mostrar_tr and len(agreg.tr):
        ax.scatter(*agreg.tr.T, s=(2 * 0.09 * pt_nm) ** 2, c=TR_COR, alpha=0.5, edgecolors="none")
    _caixa(ax, L)
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=azim)
    ax.set_axis_off()
    ax.text2D(0.02, 0.02, f"caixa {L:g} nm", transform=ax.transAxes, fontsize=9, color="#555")

    # curva das espécies
    a2 = fig.add_subplot(gs[0, 1])
    t, y = _serie(agreg)
    tt = np.maximum(t, t[t > 0].min() if (t > 0).any() else 1e-3)
    for c in CLASSES:
        a2.plot(tt / 60, y[c], color=COR[c], lw=2, label=NOME[c])
    tf = max(foto["t"], tt.min())
    a2.axvline(tf / 60, color="k", lw=1.2, ls="--")
    a2.set_xscale("log")
    a2.set_ylim(0, 102)
    a2.set_xlabel("tempo de tratamento (min)")
    a2.set_ylabel("% da prata")
    a2.legend(fontsize=8, loc="center left", frameon=False)
    a2.set_title("Espécies de prata", fontsize=11)

    # contadores
    a3 = fig.add_subplot(gs[1, 1])
    a3.set_axis_off()
    cont = {c: int((cl == c).sum()) for c in CLASSES}
    at = {c: int(n[cl == c].sum()) for c in CLASSES}
    grandes = n[n > 10]
    dmax = 2 * R_WS_NM * n.max() ** (1 / 3)
    linhas = [f"t = {_fmt_t(foto['t'])}   ·   {agreg.p.T_C:g} °C",
              f"{len(n)} partículas de {agreg.n_ag_total} átomos de Ag",
              f"maior: Ag$_{{{n.max()}}}$  (≈ {dmax:.2f} nm)"]
    if len(grandes):
        linhas.append(f"diâmetro médio (>10 át.): {(2*R_WS_NM*grandes**(1/3)).mean():.2f} nm")
    for k, s in enumerate(linhas):
        a3.text(0, 1 - k * 0.15, s, fontsize=12 if k == 0 else 10.5, weight="bold" if k == 0 else None,
                transform=a3.transAxes, va="top")
    y0 = 1 - len(linhas) * 0.15 - 0.03
    for k, c in enumerate(CLASSES):
        a3.add_line(Line2D([0.0, 0.04], [y0 - k * 0.1] * 2, color=COR[c], lw=8,
                           transform=a3.transAxes, clip_on=False))
        a3.text(0.07, y0 - k * 0.1, f"{NOME[c]}: {cont[c]} ({100*at[c]/agreg.n_ag_total:.0f}% dos Ag)",
                fontsize=9.5, va="center", transform=a3.transAxes)
    if mostrar_tr and len(agreg.tr):
        k = len(CLASSES)
        a3.add_line(Line2D([0.015], [y0 - k * 0.1], color=TR_COR, marker="o", ls="", markersize=6,
                           transform=a3.transAxes, clip_on=False))
        a3.text(0.07, y0 - k * 0.1, f"terras raras: {len(agreg.tr)} íons", fontsize=9.5,
                va="center", transform=a3.transAxes)
    fig.suptitle(titulo or "Formação de nanoclusters e nanopartículas de Ag no vidro",
                 fontsize=14, weight="bold")


def prancha(agreg, caminho, n=6, mostrar_tr=False):
    """Figura única com n etapas (do íon isolado à NP) — boa para slides/artigo."""
    fotos = agreg.fotos
    idx = indices_etapas(fotos, n)
    cols = 3
    rows = int(np.ceil(len(idx) / cols))
    fig = Figure(figsize=(cols * 4.2, rows * 4.4), dpi=150)
    L = agreg.L
    pt_nm = 4.2 * 72 * 0.8 / (L * 1.75)
    for k, i in enumerate(idx):
        f = fotos[i]
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        cl = _classes(f["n"], f["z"])
        r = np.maximum(R_WS_NM * f["n"] ** (1 / 3), 0.14)
        o = np.argsort(r)
        ax.scatter(*f["pos"][o].T, s=(2 * r[o] * pt_nm) ** 2, c=[COR[c] for c in cl[o]],
                   edgecolors="none", alpha=0.95)
        if mostrar_tr and len(agreg.tr):
            ax.scatter(*agreg.tr.T, s=(2 * 0.09 * pt_nm) ** 2, c=TR_COR, alpha=0.4, edgecolors="none")
        _caixa(ax, L)
        ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(22, -60)
        ax.set_axis_off()
        dmax = 2 * R_WS_NM * f["n"].max() ** (1 / 3)
        ax.set_title(f"({chr(97+k)}) t = {_fmt_t(f['t'])}\n{len(f['n'])} partículas · maior ≈ {dmax:.1f} nm",
                     fontsize=10)
    hs = [Line2D([], [], marker="o", ls="", color=COR[c], markersize=9, label=NOME[c]) for c in CLASSES]
    fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"Do Ag⁺ isolado à nanopartícula — {agreg.p.T_C:g} °C", fontsize=14, weight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.02, hspace=0.15)
    fig.savefig(caminho)
    return caminho


def codificadores():
    if not shutil.which("ffmpeg"):
        return set()
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return {c for c in ("libopenh264", "libx264", "libvpx-vp9", "mpeg4", "gif") if f" {c} " in out}


def exportar_filme(agreg, pasta: Path, formato="mp4", fps=15, girar=True, mostrar_tr=True,
                   largura=1280, altura=720, cb=None, parar=lambda: False) -> dict:
    pasta = Path(pasta)
    qd = pasta / "quadros"
    qd.mkdir(parents=True, exist_ok=True)
    for f in qd.glob("quadro_*.png"):
        f.unlink()
    fotos = agreg.fotos
    dpi = 100
    fig = Figure(figsize=(largura / dpi, altura / dpi), dpi=dpi)
    seq = [0] * int(fps * 1.0) + list(range(len(fotos))) + [len(fotos) - 1] * int(fps * 2.5)
    total = len(seq)
    for k, i in enumerate(seq):
        az = -60 + (k * 0.6 if girar else 0)
        desenhar_quadro(fig, agreg, fotos[i], azim=az, mostrar_tr=mostrar_tr)
        fig.savefig(qd / f"quadro_{k:04d}.png", dpi=dpi)
        if cb:
            cb(k + 1, total)
        if parar():
            return {}
    res = {"quadros": str(qd), "n_quadros": total}
    res["prancha"] = str(prancha(agreg, pasta / "etapas.png", mostrar_tr=False))
    # imagens-chave em alta: início e fim
    for nome, i in (("inicio", 0), ("fim", len(fotos) - 1)):
        f2 = Figure(figsize=(largura / dpi, altura / dpi), dpi=dpi)
        desenhar_quadro(f2, agreg, fotos[i], mostrar_tr=mostrar_tr)
        f2.savefig(pasta / f"{nome}.png", dpi=200)
    cods = codificadores()
    entrada = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(qd / "quadro_%04d.png")]
    if formato == "gif" and "gif" in cods:
        saida = pasta / "formacao.gif"
        cmd = entrada + ["-vf", "fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                         str(saida)]
    elif formato == "webm" and "libvpx-vp9" in cods:
        saida = pasta / "formacao.webm"
        cmd = entrada + ["-c:v", "libvpx-vp9", "-b:v", "3M", "-pix_fmt", "yuv420p", str(saida)]
    elif formato in ("mp4", "gif", "webm") and cods & {"libx264", "libopenh264", "mpeg4"}:
        saida = pasta / "formacao.mp4"
        cod = next(c for c in ("libx264", "libopenh264", "mpeg4") if c in cods)
        extra = ["-crf", "18"] if cod == "libx264" else ["-b:v", "6M"]
        cmd = entrada + ["-c:v", cod, *extra, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(saida)]
    else:
        res["aviso"] = "ffmpeg não encontrado — só as imagens foram geradas."
        return res
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        res["aviso"] = "ffmpeg falhou: " + r.stderr[-500:]
    else:
        res["video"] = str(saida)
    return res
