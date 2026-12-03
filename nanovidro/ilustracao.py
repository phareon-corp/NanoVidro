"""Ilustração atômica da formação: Ag+ isolados -> pequenos aglomerados -> AgNCs ->
aglomerados de AgNPs -> AgNPs, no estilo de slide (esferas prateadas).

Não é desenho: uma fatia fina do vidro (x, y periódicos; z de poucos nm) com N átomos de
Ag que difundem (D_n ∝ n^-1/3) e coalescem ao contato. Cada aglomerado é desenhado com a
geometria Ag_n otimizada (Sutton–Chen, a mesma da aba Cluster/NP), numa orientação fixa.
Saída: prancha com 5 etapas + legenda, painéis avulsos e vídeo.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import clusters

R_ATOMO_NM = 0.144            # raio metálico da Ag
R_WS_NM = 0.160

ETAPAS = [  # (tamanho médio alvo, rótulo do painel, legenda)
    (1.0, "Ag⁺", "Ag⁺"),
    (3.0, "Pequenos aglomerados de Ag⁺", "Pequenos\naglomerados de Ag⁺"),
    (12.0, "AgNCs (nanoclusters de prata)", "AgNCs\n(nanoclusters de prata)"),
    (35.0, "Pequenos aglomerados de AgNPs", "Pequenos\naglomerados de AgNPs"),
    (None, "AgNPs (nanopartículas de prata)", "AgNPs\n(nanopartículas de prata)"),
]
ICONES = [1, 3, 13, 38, 147]


def nome_etapa(media):
    if media < 1.6:
        return "Íons Ag⁺ isolados"
    if media < 6:
        return "Pequenos aglomerados de Ag⁺"
    if media < 20:
        return "AgNCs — nanoclusters de prata"
    if media < 60:
        return "Pequenos aglomerados de AgNPs"
    return "AgNPs — nanopartículas de prata"


# ------------------------------------------------------------------ geometrias
@lru_cache(maxsize=None)
def geometria(n: int) -> np.ndarray:
    """Coordenadas (nm) do Ag_n centrado; otimizado para n ≤ 80."""
    P = clusters.cluster_inicial(n)
    if 2 <= n <= 80:
        P, _ = clusters.otimizar(P, 400)
    return P / 10.0


def rotacao(idc: int) -> np.ndarray:
    return Rotation.random(random_state=int(idc) % (2**31)).as_matrix()


# ------------------------------------------------------------------ simulação
@dataclass
class ParamIlustracao:
    n_atomos: int = 520
    n_final: int = 7            # para quando restarem tantos aglomerados
    Lx: float = 12.0            # nm (16:9)
    Ly: float = 6.75
    Lz: float = 1.6             # espessura da fatia
    semente: int = 5


class Fatia:
    def __init__(self, p: ParamIlustracao):
        self.p = p
        rng = self.rng = np.random.default_rng(p.semente)
        N = p.n_atomos
        # posições iniciais sem sobreposição
        pts = []
        while len(pts) < N:
            c = rng.random(3) * [p.Lx, p.Ly, p.Lz]
            if pts:
                d = np.array(pts) - c
                d[:, :2] -= np.round(d[:, :2] / [p.Lx, p.Ly]) * [p.Lx, p.Ly]
                if (np.einsum("ij,ij->i", d, d) < 0.34**2).any():
                    continue
            pts.append(c)
        self.pos = np.array(pts)
        self.n = np.ones(N, int)
        self.ids = np.arange(N)
        self.prox_id = N
        self.t = 0.0
        self.fotos = []

    def raio(self, n):
        return R_WS_NM * n ** (1 / 3) + 0.04

    def _foto(self):
        self.fotos.append(dict(t=self.t, pos=self.pos.copy(), n=self.n.copy(), ids=self.ids.copy()))

    def rodar(self, cb=None, parar=lambda: False, passos_max=20000):
        p, rng = self.p, self.rng
        caixa = np.array([p.Lx, p.Ly, p.Lz * 50])
        self._foto()
        k = 0
        while len(self.n) > p.n_final and k < passos_max:
            sep = (p.Lx * p.Ly * p.Lz / len(self.n)) ** (1 / 3)
            passo = min(0.06, 0.12 * sep)          # rms do monômero (nm), D1 = 1 nm²/u
            dt = passo**2 / 6
            D = self.n ** (-1 / 3)
            self.pos += rng.normal(size=self.pos.shape) * np.sqrt(2 * D * dt)[:, None]
            self.pos[:, 0] %= p.Lx
            self.pos[:, 1] %= p.Ly
            z = self.pos[:, 2]
            z = np.where(z < 0, -z, z)
            z = np.where(z > p.Lz, 2 * p.Lz - z, z)
            self.pos[:, 2] = np.clip(z, 0, p.Lz)
            self.t += dt
            r = self.raio(self.n)
            arv = cKDTree(self.pos, boxsize=caixa)
            pares = arv.query_pairs(2 * r.max(), output_type="ndarray")
            if len(pares):
                i, j = pares[:, 0], pares[:, 1]
                d = self.pos[j] - self.pos[i]
                d[:, :2] -= np.round(d[:, :2] / [p.Lx, p.Ly]) * [p.Lx, p.Ly]
                ok = np.linalg.norm(d, axis=1) < r[i] + r[j]
                if ok.any():
                    self._fundir(i[ok], j[ok], d[ok])
            self._foto()
            k += 1
            if cb and k % 50 == 0:
                cb(len(self.n), p.n_atomos)
            if parar():
                break
        self._foto()
        return self

    def _fundir(self, I, J, D):
        vivo = np.ones(len(self.n), bool)
        for a, b, d in zip(I, J, D):
            if not (vivo[a] and vivo[b]):
                continue
            na, nb = self.n[a], self.n[b]
            nova = self.pos[a] + d * nb / (na + nb)
            nova[0] %= self.p.Lx
            nova[1] %= self.p.Ly
            self.pos[a] = nova
            self.n[a] = na + nb
            if nb > na:                      # mantém a orientação do aglomerado maior
                self.ids[a] = self.ids[b]
            vivo[b] = False
        self.pos, self.n, self.ids = self.pos[vivo], self.n[vivo], self.ids[vivo]


# ------------------------------------------------------------------ desenho
@lru_cache(maxsize=8)
def _sprite_base(tam=256):
    """Esfera prateada sombreada (RGBA)."""
    y, x = np.mgrid[-1:1:tam * 1j, -1:1:tam * 1j]
    r2 = x**2 + y**2
    dentro = r2 <= 1
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    N = np.stack([x, -y, z], -1)
    Lz = np.array([-0.45, 0.55, 0.70]); Lz /= np.linalg.norm(Lz)
    H = Lz + np.array([0, 0, 1]); H /= np.linalg.norm(H)
    dif = np.clip(N @ Lz, 0, 1)
    esp = np.clip(N @ H, 0, 1) ** 40
    amb = 0.42
    base = np.array([200, 202, 210]) / 255
    cor = base * (amb + 0.78 * dif)[..., None] + 0.85 * esp[..., None]
    borda = np.clip((1 - z) ** 3, 0, 1)[..., None]   # escurece a borda
    cor = cor * (1 - 0.25 * borda)
    cor = np.clip(cor, 0, 1)
    alfa = np.clip((1 - np.sqrt(r2)) * tam / 2.5, 0, 1) * dentro
    rgba = np.dstack([cor, alfa]) * 255
    return Image.fromarray(rgba.astype(np.uint8), "RGBA")


@lru_cache(maxsize=256)
def _sprite(diam_px: int, escurecer: int = 0):
    im = _sprite_base().resize((max(diam_px, 2),) * 2, Image.LANCZOS)
    if escurecer:
        a = np.array(im).astype(float)
        a[..., :3] *= 1 - escurecer / 100
        im = Image.fromarray(a.astype(np.uint8), "RGBA")
    return im


def fundo(W, H):
    y = np.linspace(0, 1, H)[:, None]
    g = (246 - 14 * y) * np.ones((1, W))
    im = np.dstack([g, g, g + 1]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(im, "RGB").convert("RGBA")


def desenhar_atomos(img, atomos_nm, ppn, origem=(0, 0)):
    """atomos_nm: (M,3) já na janela; z maior = mais perto. Pinta por profundidade."""
    if not len(atomos_nm):
        return img
    ordem = np.argsort(atomos_nm[:, 2])
    zmin, zmax = atomos_nm[:, 2].min(), atomos_nm[:, 2].max()
    dpx = int(round(2 * R_ATOMO_NM * ppn))
    for a in atomos_nm[ordem]:
        prof = 0 if zmax - zmin < 1e-6 else int(18 * (zmax - a[2]) / (zmax - zmin))
        sp = _sprite(dpx, prof // 3 * 3)
        x = int(round(origem[0] + a[0] * ppn - dpx / 2))
        y = int(round(origem[1] + a[1] * ppn - dpx / 2))
        img.alpha_composite(sp, (x, y)) if 0 <= x and 0 <= y and x + dpx <= img.width and y + dpx <= img.height \
            else img.paste(sp, (x, y), sp)
    return img


def _raio_ext(n):
    g = geometria(int(n))
    return float(np.linalg.norm(g[:, :2], axis=1).max()) + R_ATOMO_NM


def atomos_da_foto(foto, janela, Lx, Ly, inteiros=False):
    """Átomos (nm) dos aglomerados cujo centro cai na janela (x0, y0, w, h).
    inteiros=True: só os que cabem por inteiro (painéis da prancha)."""
    x0, y0, w, h = janela
    out = []
    for c, n, idc in zip(foto["pos"], foto["n"], foto["ids"]):
        cx = (c[0] - x0) % Lx
        cy = (c[1] - y0) % Ly
        R = _raio_ext(n) if inteiros else R_WS_NM * n ** (1 / 3)
        if inteiros:
            if not (R <= cx <= w - R and R <= cy <= h - R):
                continue
        elif cx > w + R or cy > h + R:
            continue
        g = geometria(int(n)) @ rotacao(idc).T
        out.append(g + [cx, cy, c[2]])
    return np.vstack(out) if out else np.zeros((0, 3))


def melhor_janela(foto, p: ParamIlustracao, w, h):
    """Recorte (w × h nm) que mostra mais átomos em aglomerados inteiros."""
    melhor, nota = (0, 0, w, h), -1
    for x0 in np.linspace(0, p.Lx, 30, endpoint=False):
        for y0 in np.linspace(0, p.Ly, 10, endpoint=False):
            v = 0
            for c, n in zip(foto["pos"], foto["n"]):
                cx, cy = (c[0] - x0) % p.Lx, (c[1] - y0) % p.Ly
                R = _raio_ext(n)
                if R <= cx <= w - R and R <= cy <= h - R:
                    v += n + 25
            if v > nota:
                melhor, nota = (x0, y0, w, h), v
    return melhor


def quadro(foto, p: ParamIlustracao, W, H, janela=None, margem=0, inteiros=False):
    janela = janela or (0, 0, p.Lx, p.Ly)
    ppn = min((W - 2 * margem) / janela[2], (H - 2 * margem) / janela[3])
    img = fundo(W, H)
    at = atomos_da_foto(foto, janela, p.Lx, p.Ly, inteiros)
    # descarta átomos que sairiam do quadro (periodicidade cortada)
    if len(at):
        m = (at[:, 0] > -0.2) & (at[:, 0] < janela[2] + 0.2) & (at[:, 1] > -0.2) & (at[:, 1] < janela[3] + 0.2)
        at = at[m]
    ox = (W - janela[2] * ppn) / 2
    oy = (H - janela[3] * ppn) / 2
    return desenhar_atomos(img, at, ppn, (ox, oy))


def icone(n, tam_px, n_ref=147):
    """Ícone em escala comum: o Ag_n_ref ocupa tam_px; os menores ficam proporcionais
    (com um mínimo para o átomo isolado continuar legível)."""
    g = geometria(n) @ rotacao(1000 + n).T
    gr = geometria(n_ref)
    ext_ref = np.ptp(gr[:, 0]) + 2 * R_ATOMO_NM
    ppn = tam_px / ext_ref / 1.05
    ppn = max(ppn, tam_px * (0.36 if n == 1 else 0.24) / (2 * R_ATOMO_NM)) if n <= 3 else ppn
    im = Image.new("RGBA", (tam_px, tam_px), (0, 0, 0, 0))
    return desenhar_atomos(im, g, ppn, (tam_px / 2, tam_px / 2))


def _fonte(tam, negrito=False):
    from matplotlib import font_manager
    nome = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if negrito else "normal"))
    return ImageFont.truetype(nome, tam)


def indices_etapas(fotos, N):
    medias = np.array([N / len(f["n"]) for f in fotos])
    idx = []
    for alvo, *_ in ETAPAS:
        idx.append(len(fotos) - 1 if alvo is None else int(np.argmin(np.abs(np.log(medias) - np.log(alvo)))))
    return idx


def prancha(fatia: Fatia, caminho, titulo="Formação de nanoclusters e nanopartículas de prata"):
    p = fatia.p
    pw, ph = 420, 540
    gap, seta = 34, 60
    nP = len(ETAPAS)
    W = 60 + nP * pw + (nP - 1) * (seta + gap) + 120
    H = 1000
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.text((60, 40), titulo, font=_fonte(44, True), fill=(52, 112, 132))
    idx = indices_etapas(fatia.fotos, p.n_atomos)
    # janela retrato (fatia de 12 × 6,75 nm -> recorte de 5,25 × 6,75 nm)
    jw = p.Ly * pw / ph
    y0 = 140
    for k, i in enumerate(idx):
        x = 30 + k * (pw + seta + gap)
        janela = melhor_janela(fatia.fotos[i], p, jw, p.Ly)
        q = quadro(fatia.fotos[i], p, pw, ph, janela, margem=10, inteiros=True)
        masc = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(masc).rounded_rectangle((0, 0, pw - 1, ph - 1), 26, fill=255)
        img.paste(q, (x, y0), masc)
        dr.rounded_rectangle((x, y0, x + pw - 1, y0 + ph - 1), 26, outline=(120, 120, 120), width=3)
        f = fatia.fotos[i]
        dmax = 2 * R_WS_NM * f["n"].max() ** (1 / 3)
        dr.text((x + pw / 2, y0 + ph + 16), f"maior: Ag{_sub(int(f['n'].max()))} (≈ {dmax:.1f} nm)",
                font=_fonte(22), fill=(90, 90, 90), anchor="ma")
        if k < nP - 1:
            cx = x + pw + gap / 2 + seta / 2
            cy = y0 + ph / 2
            dr.polygon([(cx - 26, cy - 11), (cx + 2, cy - 11), (cx + 2, cy - 24), (cx + 28, cy),
                        (cx + 2, cy + 24), (cx + 2, cy + 11), (cx - 26, cy + 11)], fill=(105, 105, 105))
    # legenda
    yl = y0 + ph + 110
    for k, ((_, _, leg), n) in enumerate(zip(ETAPAS, ICONES)):
        x = 30 + k * (pw + seta + gap)
        tam = 130
        img.alpha_composite(icone(n, tam), (x + 10, yl))
        dr.multiline_text((x + tam + 30, yl + tam / 2), leg, font=_fonte(26), fill=(30, 30, 30),
                          anchor="lm", spacing=6)
    dr.text((60, H - 50), f"NanoVidro — simulação de difusão e coalescência de {p.n_atomos} átomos de Ag "
            f"numa fatia de {p.Lx:g} × {p.Ly:g} × {p.Lz:g} nm; geometrias Agₙ otimizadas (Sutton–Chen).",
            font=_fonte(20), fill=(110, 110, 110))
    img.convert("RGB").save(caminho)
    return caminho


def _sub(n):
    return str(n).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def selecionar_quadros(fotos, n_quadros, alfa=0.6):
    """Ritmo do vídeo: mistura progresso estrutural (queda do nº de partículas, em log)
    com o tempo de passos — rápido onde nada muda, sem saltos onde tudo muda."""
    npart = np.array([len(f["n"]) for f in fotos], float)
    estr = (np.log(npart[0]) - np.log(npart)) / max(np.log(npart[0] / npart[-1]), 1e-9)
    passos = np.arange(len(fotos)) / max(len(fotos) - 1, 1)
    prog = alfa * estr + (1 - alfa) * passos
    prog = np.maximum.accumulate(prog)
    alvos = np.linspace(0, prog[-1], n_quadros)
    return np.searchsorted(prog, alvos).clip(0, len(fotos) - 1)


def foto_suavizada(fotos, i, janela, Lx, Ly):
    """Posições médias de cada aglomerado nos passos i±janela em que ele existe com o
    mesmo tamanho (tira o tremor browniano da exibição, mantém a trajetória)."""
    f = fotos[i]
    ref = {(a, n): k for k, (a, n) in enumerate(zip(f["ids"], f["n"]))}
    soma = f["pos"].copy()
    cont = np.ones(len(f["n"]))
    L = np.array([Lx, Ly])
    for j in range(max(0, i - janela), min(len(fotos), i + janela + 1)):
        if j == i:
            continue
        g = fotos[j]
        for a, n, pos in zip(g["ids"], g["n"], g["pos"]):
            k = ref.get((a, n))
            if k is None:
                continue
            d = pos - f["pos"][k]
            d[:2] -= np.round(d[:2] / L) * L
            soma[k] += f["pos"][k] + d
            cont[k] += 1
    out = dict(f)
    pos = soma / cont[:, None]
    pos[:, 0] %= Lx
    pos[:, 1] %= Ly
    out["pos"] = pos
    return out


def video(fatia: Fatia, saida, formato="mp4", fps=30, segundos=20, W=1920, H=1080, zoom=0.6,
          cb=None, parar=lambda: False):
    """Vídeo limpo (sem texto) da formação. zoom: fração da largura mostrada no fim
    (1 = sem aproximação). Retorna o caminho do vídeo."""
    import tempfile
    p, fotos = fatia.p, fatia.fotos
    saida = Path(saida)
    sel = list(selecionar_quadros(fotos, fps * segundos))
    seq = [0] * fps + sel + [len(fotos) - 1] * int(fps * 2)
    passos_q = float(np.median(np.diff(sel))) if len(sel) > 1 else 1.0
    enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory(prefix="nanovidro_") as tmp:
        tmp = Path(tmp)
        n = len(seq)
        for k, i in enumerate(seq):
            u = min(max(k - fps, 0) / max(len(sel), 1), 1.0)
            u = u * u * (3 - 2 * u)                       # aproximação suave
            w = p.Lx * (1 - (1 - zoom) * u)
            h = w * H / W
            jan = ((p.Lx - w) / 2, (p.Ly - h) / 2, w, h)
            # janela de suavização ~ passos entre quadros (mín. 4)
            jw = int(max(4, 2 * passos_q))
            quadro(foto_suavizada(fotos, i, jw, p.Lx, p.Ly), p, W, H, jan).convert("RGB").save(tmp / f"q_{k:05d}.png", compress_level=1)
            if cb:
                cb(k + 1, n)
            if parar():
                return None
        ent = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "q_%05d.png")]
        if formato == "gif":
            saida = saida.with_suffix(".gif")
            cmd = ent + ["-vf", "fps=15,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                         str(saida)]
        elif formato == "webm" and " libvpx-vp9 " in enc:
            saida = saida.with_suffix(".webm")
            cmd = ent + ["-c:v", "libvpx-vp9", "-b:v", "8M", "-pix_fmt", "yuv420p", str(saida)]
        else:
            saida = saida.with_suffix(".mp4")
            cod = next((c for c in ("libx264", "libopenh264", "mpeg4") if f" {c} " in enc), "mpeg4")
            cmd = ent + ["-c:v", cod, "-b:v", "12M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(saida)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("ffmpeg falhou: " + r.stderr[-400:])
    return saida
