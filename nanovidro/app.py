"""NanoVidro — janela principal."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import os

# Força o PySide6: sem isso o matplotlib pode escolher o PyQt6 (instalado em ~/.local),
# misturando duas cópias do Qt e derrubando o QtWebEngine.
os.environ["QT_API"] = "pyside6"
import PySide6.QtWebEngineWidgets  # noqa: E402,F401  (carrega o Qt do PySide6 primeiro)

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
                               QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar,
                               QVBoxLayout, QWidget, QProgressBar, QScrollArea)

from . import analise, clusters, exportar, filme, ilustracao, optica
from .agregacao import CLASSES, R_WS_NM, Agregacao, ParametrosAgregacao, classe
from .composicao import ELEMENTOS, PRESETS, TERRAS_RARAS, Composicao, Estrutura, parse_formula
from .md import ParametrosMD, gerar_vidro, relaxar_em_volta
from .terras_raras import ParametrosET, mol_pct_para_nm3, simular_et, varredura_concentracao
from .visualizador import Visualizador

PASTA_SAIDA = Path.home() / "Documentos" / "NanoVidro"
COR_CLASSE = {"Ag+": "#9ec5e8", "Ag0": "#c0c0c0", "NC molecular": "#f2b134",
              "NC metálico": "#e06c2f", "NP": "#7a3b12"}
QUALIDADE = {"Rápida (~20 s)": (800, 1500, 400), "Padrão (~1 min)": (1500, 3500, 800),
             "Fina (~3 min)": (3000, 9000, 1500)}


# ------------------------------------------------------------------ infraestrutura
class Trabalhador(QObject):
    progresso = Signal(object)
    fim = Signal(object)
    erro = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancelar = False

    def rodar(self):
        try:
            self.fim.emit(self.fn(self))
        except Exception:
            self.erro.emit(traceback.format_exc())


def spin(v, a, b, passo=1.0, dec=2, suf=""):
    s = QDoubleSpinBox()
    s.setRange(a, b)
    s.setDecimals(dec)
    s.setSingleStep(passo)
    s.setValue(v)
    if suf:
        s.setSuffix(" " + suf)
    return s


def ispin(v, a, b, passo=1, suf=""):
    s = QSpinBox()
    s.setRange(a, b)
    s.setSingleStep(passo)
    s.setValue(v)
    if suf:
        s.setSuffix(" " + suf)
    return s


class Grafico(QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(6, 4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)

    def novo(self, n=1, m=1):
        self.fig.clear()
        return self.fig.subplots(n, m, squeeze=False)

    def desenhar(self):
        self.canvas.draw_idle()


# ------------------------------------------------------------------ janela
class Janela(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NanoVidro — vidros, nanoclusters e terras raras")
        self.resize(1500, 900)
        self.vidro: Estrutura | None = None
        self.atual: Estrutura | None = None
        self.cluster: Estrutura | None = None
        self.agreg: Agregacao | None = None
        self._thread = None
        self._trab = None

        self.view = Visualizador()
        self.graf = Grafico()
        self.rel = QPlainTextEdit(readOnly=True)
        self.rel.setFont(QFont("monospace", 10))
        self.dir = QTabWidget()
        self.dir.addTab(self.view, "Estrutura 3D")
        self.dir.addTab(self.graf, "Gráficos")
        self.dir.addTab(self.rel, "Relatório")

        self.esq = QTabWidget()
        self.esq.addTab(self._rolavel(self._painel_vidro()), "Vidro")
        self.esq.addTab(self._rolavel(self._painel_cluster()), "Cluster/NP")
        self.esq.addTab(self._rolavel(self._painel_agreg()), "Formação")
        self.esq.addTab(self._rolavel(self._painel_tr()), "TR / ET")
        self.esq.addTab(self._rolavel(self._painel_optica()), "Óptica")
        self.esq.setMinimumWidth(400)

        sp = QSplitter()
        sp.addWidget(self.esq)
        sp.addWidget(self.dir)
        sp.setStretchFactor(1, 1)
        sp.setSizes([440, 1060])
        self.setCentralWidget(sp)

        self.barra = QProgressBar()
        self.barra.setMaximumWidth(260)
        self.barra.setVisible(False)
        self.bt_cancelar = QPushButton("Cancelar")
        self.bt_cancelar.setVisible(False)
        self.bt_cancelar.clicked.connect(self._cancelar)
        self.statusBar().addPermanentWidget(self.barra)
        self.statusBar().addPermanentWidget(self.bt_cancelar)
        self._toolbar()
        self.statusBar().showMessage(f"Pronto. Arquivos salvos em {PASTA_SAIDA}")
        self._aplicar_preset(self.cb_preset.currentText())

    # ---------- utilidades
    def _rolavel(self, w):
        s = QScrollArea()
        s.setWidget(w)
        s.setWidgetResizable(True)
        return s

    def _toolbar(self):
        tb = QToolBar("Exibição")
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Estilo: "))
        self.cb_estilo = QComboBox()
        self.cb_estilo.addItems(["bola-e-vareta", "espaço preenchido", "vareta", "linhas"])
        self.cb_estilo.currentTextChanged.connect(self._mudar_estilo)
        tb.addWidget(self.cb_estilo)
        tb.addWidget(QLabel("  Tamanho: "))
        self.sp_escala = spin(1.0, 0.3, 2.5, 0.1, 1)
        self.sp_escala.valueChanged.connect(self._mudar_estilo)
        tb.addWidget(self.sp_escala)
        self.ck_fundo = QCheckBox("Fundo escuro")
        self.ck_fundo.toggled.connect(self._mudar_estilo)
        tb.addWidget(self.ck_fundo)
        self.ck_ocultar_o = QCheckBox("Ocultar O")
        self.ck_ocultar_o.toggled.connect(self._mudar_estilo)
        tb.addWidget(self.ck_ocultar_o)
        self.ck_girar = QCheckBox("Girar")
        self.ck_girar.toggled.connect(self.view.girar)
        tb.addWidget(self.ck_girar)
        tb.addSeparator()
        for txt, fn, atalho in (("Salvar estrutura…", self._salvar_estrutura, QKeySequence.Save),
                                ("Abrir no Avogadro", self._avogadro, None),
                                ("Abrir arquivo…", self._abrir, QKeySequence.Open),
                                ("Salvar imagem/gráfico…", self._salvar_imagem, None),
                                ("Salvar relatório…", self._salvar_relatorio, None)):
            a = QAction(txt, self)
            a.triggered.connect(fn)
            if atalho:
                a.setShortcut(atalho)
            tb.addAction(a)

    def _mudar_estilo(self, *_):
        self.view.estilo = {"bola-e-vareta": "bola", "espaço preenchido": "espaço",
                            "vareta": "vareta", "linhas": "linhas"}[self.cb_estilo.currentText()]
        self.view.escala = self.sp_escala.value()
        self.view.fundo = "escuro" if self.ck_fundo.isChecked() else "claro"
        self.view.ocultar = ["O"] if self.ck_ocultar_o.isChecked() else []
        self.view.redesenhar()

    def relatorio(self, txt, anexar=False):
        if anexar:
            self.rel.appendPlainText(txt)
        else:
            self.rel.setPlainText(txt)

    def executar(self, fn, ao_fim, ao_progresso=None, msg="Calculando…"):
        if self._thread is not None:
            QMessageBox.information(self, "Ocupado", "Já há uma simulação rodando.")
            return
        self._thread = QThread()
        self._trab = Trabalhador(fn)
        self._trab.moveToThread(self._thread)
        self._thread.started.connect(self._trab.rodar)
        self._cb_fim, self._cb_prog = ao_fim, ao_progresso
        # slots da própria janela => conexão enfileirada, executada na thread da GUI
        self._trab.progresso.connect(self._slot_progresso)
        self._trab.fim.connect(self._slot_fim)
        self._trab.erro.connect(self._slot_erro)
        self.barra.setRange(0, 0)
        self.barra.setVisible(True)
        self.bt_cancelar.setVisible(True)
        self.statusBar().showMessage(msg)
        self._thread.start()

    @Slot(object)
    def _slot_progresso(self, d):
        if self._cb_prog:
            self._cb_prog(d)

    @Slot(object)
    def _slot_fim(self, r):
        cb = self._cb_fim
        self._encerrar()
        cb(r)

    @Slot(str)
    def _slot_erro(self, e):
        self._encerrar()
        QMessageBox.critical(self, "Erro", e[-3000:])

    def _encerrar(self):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._trab = None
        self.barra.setVisible(False)
        self.bt_cancelar.setVisible(False)
        self.statusBar().showMessage("Pronto.")

    def _cancelar(self):
        if self._trab:
            self._trab.cancelar = True

    def _barra(self, k, n):
        self.barra.setRange(0, n)
        self.barra.setValue(k)

    def legenda_vidro(self, est: Estrutura):
        ox = est.meta.get("composicao")
        if not ox:
            return None
        tot = sum(ox.values())
        leg = {}
        for f, v in ox.items():
            el = next(e for e in parse_formula(f) if e not in ("O", "F"))
            if el in est.simbolos:
                leg[el] = f"{_sub(f)}   {100*v/tot:.4g}%"
        if "Ag" in est.simbolos and "Ag" not in leg:
            leg["Ag"] = "Ag (cluster)"
        leg["O"] = "O"
        return leg

    def mostrar(self, est: Estrutura, manter=False):
        self.atual = est
        leg = self.legenda_vidro(est) if est.caixa else None
        info = f"{len(est)} átomos" + (f" · caixa {est.caixa:.2f} Å" if est.caixa else "")
        self.view.mostrar_estrutura(est, leg, manter_vista=manter, info=info)

    # ================================================================ painel VIDRO
    def _painel_vidro(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Composição (mol%)")
        gl = QVBoxLayout(g)
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(list(PRESETS))
        self.cb_preset.currentTextChanged.connect(self._aplicar_preset)
        gl.addWidget(self.cb_preset)
        self.tab_ox = QTableWidget(0, 2)
        self.tab_ox.setHorizontalHeaderLabels(["Óxido", "mol%"])
        self.tab_ox.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tab_ox.setMinimumHeight(170)
        gl.addWidget(self.tab_ox)
        h = QHBoxLayout()
        b1, b2 = QPushButton("+ óxido"), QPushButton("− remover")
        b1.clicked.connect(lambda: self._linha_ox("Yb2O3", 1.0))
        b2.clicked.connect(lambda: self.tab_ox.removeRow(self.tab_ox.currentRow()))
        h.addWidget(b1)
        h.addWidget(b2)
        gl.addLayout(h)
        gl.addWidget(QLabel("<small>Ex.: GeO2, PbO, Ag2O, Yb2O3, Eu2O3, Er2O3, Tm2O3, TeO2, ZnO, "
                            "Na2O, SiO2, B2O3, Al2O3, AgF, PbF2…</small>", wordWrap=True))
        lay.addWidget(g)

        g = QGroupBox("Melt-quench (dinâmica molecular)")
        f = QFormLayout(g)
        self.sp_dens = spin(6.8, 1.5, 10, 0.05, 2, "g/cm³")
        self.sp_nat = ispin(600, 150, 3000, 50, "átomos")
        self.cb_qual = QComboBox()
        self.cb_qual.addItems(list(QUALIDADE))
        self.sp_tf = spin(3500, 1500, 6000, 100, 0, "K")
        self.sp_sem = ispin(1, 1, 99999)
        f.addRow("Densidade", self.sp_dens)
        f.addRow("Tamanho", self.sp_nat)
        f.addRow("Qualidade", self.cb_qual)
        f.addRow("T de fusão", self.sp_tf)
        f.addRow("Semente", self.sp_sem)
        self.ck_ao_vivo = QCheckBox("Mostrar a formação ao vivo")
        self.ck_ao_vivo.setChecked(True)
        f.addRow(self.ck_ao_vivo)
        lay.addWidget(g)
        b = QPushButton("▶  Gerar vidro")
        b.setStyleSheet("font-weight:bold; padding:8px")
        b.clicked.connect(self._gerar_vidro)
        lay.addWidget(b)
        b = QPushButton("Analisar estrutura atual (RDF + coordenação)")
        b.clicked.connect(lambda: self._analisar(self.atual))
        lay.addWidget(b)
        lay.addWidget(QLabel(
            "<small>Modelo: cargas parciais (0,6×formal), Coulomb amortecido (DSF) + repulsão "
            "Born–Mayer calibrada pelas distâncias cátion–O de Shannon. Gera redes "
            "qualitativamente corretas (GeO₄, PbOₙ, TR com NC 5–7) em segundos; para valores "
            "quantitativos exporte para LAMMPS (.lmp) com um potencial publicado.</small>",
            wordWrap=True))
        lay.addStretch()
        return w

    def _linha_ox(self, f, v):
        r = self.tab_ox.rowCount()
        self.tab_ox.insertRow(r)
        self.tab_ox.setItem(r, 0, QTableWidgetItem(f))
        self.tab_ox.setItem(r, 1, QTableWidgetItem(f"{v:g}"))

    def _aplicar_preset(self, nome):
        ox, dens = PRESETS[nome]
        self.tab_ox.setRowCount(0)
        for f, v in ox.items():
            self._linha_ox(f, v)
        self.sp_dens.setValue(dens)

    def composicao(self) -> Composicao:
        ox = {}
        for r in range(self.tab_ox.rowCount()):
            a, b = self.tab_ox.item(r, 0), self.tab_ox.item(r, 1)
            if not a or not a.text().strip():
                continue
            f = a.text().strip()
            parse_formula(f)
            ox[f] = ox.get(f, 0) + float(b.text().replace(",", "."))
        return Composicao(ox, self.sp_dens.value())

    def _gerar_vidro(self):
        try:
            comp = self.composicao()
            cont = comp.contagens(self.sp_nat.value())
        except Exception as e:
            QMessageBox.warning(self, "Composição", str(e))
            return
        pf, pr, pe = QUALIDADE[self.cb_qual.currentText()]
        par = ParametrosMD(n_atomos=self.sp_nat.value(), T_fusao=self.sp_tf.value(),
                           passos_fusao=pf, passos_resfriamento=pr, passos_final=pe,
                           semente=self.sp_sem.value())
        simb_ref = [el for el, c in cont.items() for _ in range(c)]
        ao_vivo = self.ck_ao_vivo.isChecked()
        self.relatorio(f"Gerando {comp.descricao()}  —  {sum(cont.values())} átomos: "
                       + ", ".join(f"{k} {v}" for k, v in cont.items()))

        def fn(t):
            def cb(k, n, fase, T, pos):
                t.progresso.emit((k, n, fase, T, pos.copy() if ao_vivo and k % 400 == 1 else None))
            return gerar_vidro(comp, par, cb, parar=lambda: t.cancelar)

        legenda = None

        def prog(d):
            k, n, fase, T, pos = d
            self._barra(k, n)
            self.statusBar().showMessage(f"{fase}: passo {k}/{n} · T = {T:.0f} K")
            if pos is not None and self._sim_simb is not None:
                e = Estrutura(self._sim_simb, pos, self._sim_L, f"{fase} · T = {T:.0f} K",
                              meta=dict(composicao=comp.oxidos))
                self.view.mostrar_estrutura(e, self.legenda_vidro(e), manter_vista=k > 1,
                                            info=f"passo {k}/{n}")

        # os símbolos embaralhados são definidos dentro de gerar_vidro; reproduz a ordem
        rng = np.random.default_rng(par.semente)
        s2 = list(simb_ref)
        rng.shuffle(s2)
        self._sim_simb, self._sim_L = s2, comp.caixa(cont)

        def fim(r):
            est, hist = r
            self.vidro = est
            self.mostrar(est, manter=True)
            self._analisar(est, hist)

        self.executar(fn, fim, prog, "Fundindo e resfriando…")

    def _analisar(self, est, hist=None):
        if est is None or not est.caixa:
            QMessageBox.information(self, "Análise", "Gere ou abra um vidro (estrutura periódica) primeiro.")
            return
        ax = self.graf.novo(1, 2 if hist is None else 3)[0]
        cats = [e for e in sorted(set(est.simbolos)) if e not in ("O", "F")]
        for el in cats:
            r = analise.rdf(est, el, "O")
            if r is not None:
                ax[0].plot(r[0], r[1], label=f"{el}–O", color=ELEMENTOS[el]["cor"])
        ax[0].set_xlabel("r (Å)")
        ax[0].set_ylabel("g(r)")
        ax[0].set_title("RDF parcial cátion–O")
        ax[0].legend()
        for (a, b) in (("O", "O"), ("Ge", "Ge"), ("Pb", "Pb"), ("Ag", "Ag")):
            if a in est.simbolos and est.simbolos.count(b) > 2:
                r = analise.rdf(est, a, b)
                if r is not None:
                    ax[1].plot(r[0], r[1], label=f"{a}–{b}", color=ELEMENTOS[a]["cor"])
        ax[1].set_xlabel("r (Å)")
        ax[1].set_title("RDF O–O e cátion–cátion")
        ax[1].legend()
        if hist is not None and len(hist):
            ax[2].plot(hist[:, 0], hist[:, 1], color="#c0392b")
            ax[2].set_xlabel("tempo (ps)")
            ax[2].set_ylabel("T (K)", color="#c0392b")
            a2 = ax[2].twinx()
            a2.plot(hist[:, 0], hist[:, 2], color="#2c3e50", lw=0.8)
            a2.set_ylabel("U / átomo (eV)")
            ax[2].set_title("Melt-quench")
        self.graf.desenhar()
        txt = [est.titulo, f"Átomos: {len(est)}  ·  caixa {est.caixa:.3f} Å  ·  "
               + ", ".join(f"{k} {v}" for k, v in est.contagem().items()), "",
               analise.texto_coordenacao(est)]
        dtr = analise.distancias_tr(est)
        if dtr["n_tr"]:
            txt += ["", f"Terras raras: {dtr['n_tr']} íons"]
            if "tr_tr" in dtr:
                v = dtr["tr_tr"]
                txt.append(f"  TR–TR vizinho mais próximo: média {v.mean():.2f} Å, mín {v.min():.2f} Å; "
                           f"{(v < 5).mean()*100:.0f}% com outro TR a < 5 Å (risco de supressão por concentração)")
            if "tr_ag" in dtr:
                v = dtr["tr_ag"]
                txt.append(f"  TR–Ag mais próximo: média {v.mean():.2f} Å, mín {v.min():.2f} Å")
        self.relatorio("\n".join(txt))

    # ================================================================ painel CLUSTER
    def _painel_cluster(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Nanocluster Agₙ (molecular)")
        f = QFormLayout(g)
        self.sp_n = ispin(5, 1, 400, 1, "átomos")
        self.sp_q = ispin(2, 0, 10, 1)
        self.sp_bh = ispin(20, 0, 300, 10, "saltos")
        f.addRow("n", self.sp_n)
        f.addRow("Carga (n+)", self.sp_q)
        f.addRow("Basin hopping", self.sp_bh)
        b = QPushButton("Gerar e otimizar (Sutton–Chen)")
        b.clicked.connect(self._gerar_cluster)
        f.addRow(b)
        lay.addWidget(g)
        g = QGroupBox("Nanopartícula de Ag (fcc)")
        f = QFormLayout(g)
        self.sp_d = spin(2.0, 0.5, 8.0, 0.1, 2, "nm")
        self.cb_forma = QComboBox()
        self.cb_forma.addItems(["esfera", "cuboctaedro", "octaedro truncado", "icosaedro", "cubo"])
        self.ck_relax_np = QCheckBox("Relaxar (até 1500 átomos)")
        f.addRow("Diâmetro", self.sp_d)
        f.addRow("Forma", self.cb_forma)
        f.addRow(self.ck_relax_np)
        b = QPushButton("Gerar nanopartícula")
        b.clicked.connect(self._gerar_np)
        f.addRow(b)
        lay.addWidget(g)
        g = QGroupBox("Inserir no vidro")
        f = QFormLayout(g)
        self.sp_folga = spin(2.2, 1.0, 5.0, 0.1, 1, "Å")
        self.ck_relax_ins = QCheckBox("Relaxar a matriz em volta (MD 300 K)")
        self.ck_relax_ins.setChecked(True)
        f.addRow("Folga da cavidade", self.sp_folga)
        f.addRow(self.ck_relax_ins)
        b = QPushButton("Inserir cluster/NP no vidro atual")
        b.clicked.connect(self._inserir)
        f.addRow(b)
        lay.addWidget(g)
        lay.addWidget(QLabel(
            "<small>Geometrias de partida: dímero, triângulo, losango, trapézio, bipirâmide "
            "pentagonal e icosaedros de Mackay; otimização L-BFGS com potencial de Sutton–Chen "
            "(Ag₂ → 2,54 Å, exp. 2,53 Å). A carga n+ é rótulo/carga parcial na inserção — "
            "não altera a geometria (para isso, DFT).</small>", wordWrap=True))
        lay.addStretch()
        return w

    def _relatorio_cluster(self, est: Estrutura):
        p = clusters.propriedades_cluster(est.pos)
        N = p["N"]
        txt = [est.titulo, "",
               f"Átomos: {N}   ·   diâmetro ≈ {p['diam']/10:.2f} nm   ·   NC médio {p['NC']:.2f}",
               f"Ligação Ag–Ag média: {p['d_lig']:.3f} Å (bulk 2,889 Å)",
               f"Energia Sutton–Chen: {est.meta.get('E_sc', float('nan')):.3f} eV "
               f"({est.meta.get('E_sc', float('nan'))/max(N,1):.3f} eV/átomo; coesiva bulk 2,95)",
               "",
               f"Gap de Kubo δ = 4E_F/3N = {optica.gap_kubo(N)*1000:.1f} meV "
               f"(δ/kT₃₀₀ = {optica.gap_kubo(N)/optica.KT_300:.1f})",
               f"Gap HOMO–LUMO (jellium) ≈ {optica.gap_jellium(N):.2f} eV → λ ≈ {1239.84/optica.gap_jellium(N):.0f} nm",
               "Regime: " + ("molecular (luminescente)" if optica.gap_kubo(N) > optica.KT_300 else "metálico (plasmon)")]
        if est.meta.get("tipo") == "np":
            lam, fw = optica.pico_plasmon(est.meta["d_nm"], self.sp_nmeio.value())
            txt.append(f"Plasmon (Mie–Drude, n={self.sp_nmeio.value():.2f}): {lam:.0f} nm, FWHM {fw:.0f} nm")
        self.relatorio("\n".join(txt))

    def _mostrar_cluster(self, est):
        self.cluster = est
        self.atual = est
        self.view.mostrar_estrutura(est, {"Ag": est.meta.get("rotulo", "Ag")},
                                    info=f"{len(est)} átomos")
        self._relatorio_cluster(est)

    def _gerar_cluster(self):
        n, q, bh = self.sp_n.value(), self.sp_q.value(), self.sp_bh.value()

        def fn(t):
            return clusters.gerar_cluster(n, q, True, bh,
                                          cb=lambda k, N, E: t.progresso.emit((k, N, E)))

        def prog(d):
            self._barra(d[0], d[1])
            self.statusBar().showMessage(f"Basin hopping {d[0]}/{d[1]} · E = {d[2]:.4f} eV")
        self.executar(fn, self._mostrar_cluster, prog, "Otimizando cluster…")

    def _gerar_np(self):
        d, forma, rel = self.sp_d.value(), self.cb_forma.currentText(), self.ck_relax_np.isChecked()
        self.executar(lambda t: clusters.gerar_np(d, forma, rel), self._mostrar_cluster,
                      msg="Construindo nanopartícula…")

    def _inserir(self):
        if self.vidro is None or self.cluster is None:
            QMessageBox.information(self, "Inserir", "Gere um vidro (aba Vidro) e um cluster/NP antes.")
            return
        try:
            est, mask = clusters.inserir_no_vidro(self.vidro, self.cluster, folga=self.sp_folga.value(),
                                                  q_ag=0.6 * self.cluster.meta.get("carga", 0))
        except ValueError as e:
            QMessageBox.warning(self, "Inserir", str(e) + "\nGere um vidro com mais átomos.")
            return
        relax = self.ck_relax_ins.isChecked()

        def fn(t):
            if relax:
                return relaxar_em_volta(est, mask, 600,
                                        cb=lambda k, n, f, T, p: t.progresso.emit((k, n)))
            return est

        def fim(e):
            e.meta = est.meta
            self.vidro_com_cluster = e
            self.mostrar(e)
            self._analisar(e)
            self.relatorio(f"\nCluster inserido: {len(self.cluster)} Ag; {est.meta['removidos']} átomos "
                           "da matriz removidos para abrir a cavidade.", anexar=True)
        self.executar(fn, fim, lambda d: self._barra(*d), "Inserindo e relaxando…")

    # ================================================================ painel AGREGAÇÃO
    def _painel_agreg(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Amostra")
        f = QFormLayout(g)
        self.ag_L = spin(20, 8, 40, 1, 0, "nm")
        self.ag_frac = spin(3.0, 0.1, 20, 0.5, 2, "% dos cátions")
        self.ag_tr = spin(1.0, 0, 10, 0.25, 2, "% dos cátions")
        self.ag_dens = spin(30, 5, 80, 1, 1, "cátions/nm³")
        f.addRow("Caixa", self.ag_L)
        f.addRow("Ag", self.ag_frac)
        f.addRow("Terras raras", self.ag_tr)
        f.addRow("Densidade de cátions", self.ag_dens)
        b = QPushButton("Estimar a partir da composição (aba Vidro)")
        b.clicked.connect(self._agreg_da_comp)
        f.addRow(b)
        lay.addWidget(g)
        g = QGroupBox("Tratamento térmico e cinética")
        f = QFormLayout(g)
        self.ag_T = spin(420, 100, 900, 10, 0, "°C")
        self.ag_t = spin(60, 1, 6000, 10, 0, "min")
        self.ag_Ea = spin(1.9, 0.5, 4, 0.05, 2, "eV")
        self.ag_D0 = spin(-3, -8, 2, 0.5, 1, "log₁₀ cm²/s")
        self.ag_kred = spin(-2.3, -6, 1, 0.1, 1, "log₁₀ s⁻¹")
        self.ag_fred = spin(40, 0, 100, 5, 0, "% dos Ag")
        self.ag_p = spin(0.8, 0.01, 1, 0.05, 2)
        self.ag_inib = spin(0.3, 0, 1, 0.05, 2)
        f.addRow("Temperatura", self.ag_T)
        f.addRow("Tempo", self.ag_t)
        f.addRow("Ea (difusão)", self.ag_Ea)
        f.addRow("D₀", self.ag_D0)
        f.addRow("Taxa de redução", self.ag_kred)
        f.addRow("Redutível (elétrons)", self.ag_fred)
        f.addRow("Prob. de agregação", self.ag_p)
        f.addRow("Fator de inibição TR", self.ag_inib)
        lay.addWidget(g)
        h = QHBoxLayout()
        for txt, vals in (("Cenário NC", (420, 60, 40)), ("Cenário NP", (520, 120, 90))):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, v=vals: (self.ag_T.setValue(v[0]), self.ag_t.setValue(v[1]),
                                                       self.ag_fred.setValue(v[2])))
            h.addWidget(b)
        lay.addLayout(h)
        b = QPushButton("▶  Simular formação dos clusters")
        b.setStyleSheet("font-weight:bold; padding:8px")
        b.clicked.connect(self._simular_agreg)
        lay.addWidget(b)
        lay.addWidget(QLabel(
            "<small>Monte Carlo cinético: Ag⁺ + e⁻ → Ag⁰; Ag⁺ + Ag⁰ → Ag₂⁺; Ag₂⁺ + Ag⁰ → Ag₃⁺; "
            "Ag₃⁺ + Ag⁺ → Ag₄²⁺ … → NP. Difusão D(T)=D₀e^(−Ea/kT), Dₙ ∝ n^(−1/3); a reserva de "
            "elétrons limita o crescimento (pouca redução → NCs moleculares; muita → NPs com "
            "plasmon). Valores padrão são ilustrativos — ajuste ao seu vidro.</small>",
            wordWrap=True))

        g = QGroupBox("🎬 Vídeo da formação (átomos de Ag: Ag⁺ → AgNCs → AgNPs)")
        f = QFormLayout(g)
        self.il_n = ispin(520, 150, 1500, 20, "átomos de Ag")
        self.il_fim = ispin(7, 2, 30, 1, "partículas no fim")
        self.il_sem = ispin(5, 1, 99999)
        self.il_fmt = QComboBox()
        self.il_fmt.addItems(["MP4 (H.264)", "WebM (VP9)", "GIF"])
        self.il_seg = ispin(20, 5, 90, 1, "s de vídeo")
        self.il_zoom = QCheckBox("Aproximar a câmera conforme as partículas crescem")
        self.il_zoom.setChecked(True)
        f.addRow("Átomos", self.il_n)
        f.addRow("Parar com", self.il_fim)
        f.addRow("Semente", self.il_sem)
        f.addRow("Formato", self.il_fmt)
        f.addRow("Duração", self.il_seg)
        f.addRow(self.il_zoom)
        b = QPushButton("▶  Gerar vídeo")
        b.setStyleSheet("font-weight:bold; padding:6px")
        b.clicked.connect(self._ilustracao)
        f.addRow(b)
        f.addRow(QLabel("<small>Vídeo Full HD, sem texto: átomos de prata isolados se difundem no "
                        "vidro e coalescem em aglomerados, nanoclusters e nanopartículas. Cada "
                        "aglomerado tem a geometria Agₙ otimizada. Outra semente = outra amostra.</small>",
                        wordWrap=True))
        lay.addWidget(g)

        g = QGroupBox("Filme da amostra inteira (escala mesoscópica)")
        f = QFormLayout(g)
        self.fl_n = ispin(150, 20, 600, 10, "etapas gravadas")
        f.addRow("Gravar", self.fl_n)
        h = QHBoxLayout()
        self.fl_play = QPushButton("▶")
        self.fl_play.setFixedWidth(40)
        self.fl_play.setEnabled(False)
        self.fl_play.clicked.connect(self._tocar)
        self.fl_slider = QSlider(Qt.Horizontal)
        self.fl_slider.setEnabled(False)
        self.fl_slider.valueChanged.connect(self._mostrar_foto)
        h.addWidget(self.fl_play)
        h.addWidget(self.fl_slider)
        f.addRow(h)
        self.fl_rot = QLabel("<small>Rode a simulação para gravar as etapas.</small>")
        f.addRow(self.fl_rot)
        self.fl_fmt = QComboBox()
        self.fl_fmt.addItems(["MP4 (H.264)", "WebM (VP9)", "GIF"])
        self.fl_fps = ispin(15, 5, 60, 1, "quadros/s")
        self.fl_girar = QCheckBox("Girar a câmera durante o vídeo")
        self.fl_girar.setChecked(True)
        self.fl_tr = QCheckBox("Mostrar terras raras")
        self.fl_tr.setChecked(True)
        f.addRow("Formato", self.fl_fmt)
        f.addRow("Velocidade", self.fl_fps)
        f.addRow(self.fl_girar)
        f.addRow(self.fl_tr)
        b = QPushButton("🎬  Exportar vídeo + imagens")
        b.setStyleSheet("font-weight:bold; padding:6px")
        b.clicked.connect(self._exportar_filme)
        f.addRow(b)
        f.addRow(QLabel("<small>Gera: vídeo, todos os quadros em PNG, <b>etapas.png</b> (prancha com "
                        "6 etapas para slides) e <b>inicio.png</b>/<b>fim.png</b> em alta resolução.</small>",
                        wordWrap=True))
        lay.addWidget(g)
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._avancar)
        lay.addStretch()
        return w

    def _agreg_da_comp(self):
        try:
            comp = self.composicao()
        except Exception as e:
            QMessageBox.warning(self, "Composição", str(e))
            return
        fr = comp.fracoes_atomicas()
        cat = {k: v for k, v in fr.items() if k not in ("O", "F")}
        tot = sum(cat.values())
        self.ag_frac.setValue(100 * cat.get("Ag", 0) / tot)
        self.ag_tr.setValue(100 * sum(v for k, v in cat.items() if k in TERRAS_RARAS) / tot)
        n_por_nm3 = comp.densidade / comp.massa_molar_media() * 6.02214e23 * 1e-21
        self.ag_dens.setValue(n_por_nm3 * tot)

    def _simular_agreg(self):
        p = ParametrosAgregacao(caixa_nm=self.ag_L.value(), densidade_cations_nm3=self.ag_dens.value(),
                                frac_ag=self.ag_frac.value() / 100, frac_tr=self.ag_tr.value() / 100,
                                T_C=self.ag_T.value(), tempo_min=self.ag_t.value(),
                                D0_cm2s=10 ** self.ag_D0.value(), Ea_eV=self.ag_Ea.value(),
                                k_red_s=10 ** self.ag_kred.value(), f_red=self.ag_fred.value() / 100,
                                p_agreg=self.ag_p.value(), fator_inib=self.ag_inib.value())
        n_ag = p.densidade_cations_nm3 * p.caixa_nm**3 * p.frac_ag
        if n_ag > 60000:
            QMessageBox.warning(self, "Muito grande", f"{n_ag:.0f} íons de Ag — reduza a caixa.")
            return

        n_fotos = self.fl_n.value()
        self._timer.stop()

        def fn(t):
            a = Agregacao(p)
            return a.rodar(cb=lambda tt, tf, s: t.progresso.emit((tt, tf, len(s.n))),
                           parar=lambda: t.cancelar, n_fotos=n_fotos)

        def prog(d):
            self._barra(int(d[0]), int(d[1]))
            self.statusBar().showMessage(f"t = {d[0]/60:.1f} / {d[1]/60:.0f} min · {d[2]} partículas")
        self.executar(fn, self._fim_agreg, prog, "Simulando agregação…")

    def _fim_agreg(self, a: Agregacao):
        self.agreg = a
        ax = self.graf.novo(1, 2)[0]
        t = np.array([h["t"] for h in a.hist]) / 60
        for c in CLASSES:
            y = np.array([h["atomos"][c] for h in a.hist]) / a.n_ag_total * 100
            ax[0].plot(t, y, label=c, color=COR_CLASSE[c], lw=2)
        ax[0].set_xlabel("tempo (min)")
        ax[0].set_ylabel("% da prata")
        ax[0].set_title(f"Evolução das espécies — {a.p.T_C:g} °C")
        ax[0].legend()
        dist = a.distribuicao_tamanhos()
        ns = np.arange(len(dist))
        m = (ns >= 1) & (dist > 0)
        ax[1].bar(ns[m], dist[m] * ns[m], width=1.0, color="#e06c2f")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("n (átomos no cluster)")
        ax[1].set_ylabel("átomos de Ag nesse tamanho")
        ax[1].set_title("Distribuição de tamanhos")
        sec = ax[1].secondary_xaxis("top", functions=(lambda n: 2 * R_WS_NM * np.maximum(n, 1e-3) ** (1 / 3),
                                                      lambda d: (np.maximum(d, 1e-6) / (2 * R_WS_NM)) ** 3))
        sec.set_xlabel("diâmetro (nm)")
        self.graf.desenhar()
        self.relatorio(a.resumo())
        self.dir.setCurrentIndex(1)
        nf = len(getattr(a, "fotos", []))
        self.fl_slider.blockSignals(True)
        self.fl_slider.setRange(0, max(nf - 1, 0))
        self.fl_slider.setValue(max(nf - 1, 0))
        self.fl_slider.blockSignals(False)
        self.fl_slider.setEnabled(nf > 1)
        self.fl_play.setEnabled(nf > 1)
        if nf:
            self._mostrar_foto(nf - 1, manter=False)
        else:
            self._esferas_agreg(a.pos, a.n, a.z, a.t)

    def _esferas_agreg(self, pos_, n_, z_, t, manter=False):
        a = self.agreg
        esf = []
        for pos, n, z in zip(pos_, n_, z_):
            c = classe(n, z)
            r = max(R_WS_NM * n ** (1 / 3), 0.12) * 10
            esf.append([*(pos * 10).round(2).tolist(), round(r, 2), COR_CLASSE[c]])
        if self.fl_tr.isChecked():
            for pos in a.tr:
                esf.append([*(pos * 10).round(2).tolist(), 0.9, ELEMENTOS["Yb"]["cor"]])
        leg = [dict(cor=COR_CLASSE[c], txt=c) for c in CLASSES] + [dict(cor=ELEMENTOS["Yb"]["cor"], txt="Terra rara")]
        self.view.mostrar_esferas(esf, f"t = {filme._fmt_t(t)} a {a.p.T_C:g} °C · {len(n_)} partículas",
                                  leg, caixa=a.L * 10, info=f"caixa {a.L:g} nm", manter_vista=manter)

    def _mostrar_foto(self, i, manter=True):
        a = self.agreg
        if a is None or not getattr(a, "fotos", None):
            return
        f = a.fotos[i]
        self._esferas_agreg(f["pos"], f["n"], f["z"], f["t"], manter=manter)
        n = f["n"]
        self.fl_rot.setText(f"<small>Etapa {i+1}/{len(a.fotos)} · t = {filme._fmt_t(f['t'])} · "
                            f"{len(n)} partículas · maior Ag<sub>{n.max()}</sub> "
                            f"(≈ {2*R_WS_NM*n.max()**(1/3):.2f} nm)</small>")

    def _tocar(self):
        if self._timer.isActive():
            self._timer.stop()
            self.fl_play.setText("▶")
            return
        if self.fl_slider.value() >= self.fl_slider.maximum():
            self.fl_slider.setValue(0)
        self.dir.setCurrentIndex(0)
        self.fl_play.setText("⏸")
        self._timer.start()

    def _avancar(self):
        v = self.fl_slider.value()
        if v >= self.fl_slider.maximum():
            self._timer.stop()
            self.fl_play.setText("▶")
            return
        self.fl_slider.setValue(v + 1)

    def _ilustracao(self):
        from datetime import datetime
        PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        saida = PASTA_SAIDA / f"formacao_AgNPs_{datetime.now():%Y%m%d_%H%M%S}"
        par = ilustracao.ParamIlustracao(n_atomos=self.il_n.value(), n_final=self.il_fim.value(),
                                         semente=self.il_sem.value())
        fmt = {0: "mp4", 1: "webm", 2: "gif"}[self.il_fmt.currentIndex()]
        seg, zoom = self.il_seg.value(), (0.6 if self.il_zoom.isChecked() else 1.0)

        def fn(t):
            fat = ilustracao.Fatia(par).rodar(parar=lambda: t.cancelar)
            return ilustracao.video(fat, saida, fmt, segundos=seg, zoom=zoom,
                                    cb=lambda k, n: t.progresso.emit((k, n)),
                                    parar=lambda: t.cancelar)

        def prog(d):
            self._barra(*d)
            self.statusBar().showMessage(f"Desenhando quadro {d[0]}/{d[1]}…")

        def fim(v):
            if not v:
                return
            self.relatorio(f"Vídeo salvo: {v}", anexar=True)
            self.statusBar().showMessage(f"Vídeo salvo: {v}")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(v)))
        self.executar(fn, fim, prog, "Gerando vídeo…")

    def _exportar_filme(self):
        a = self.agreg
        if a is None or len(getattr(a, "fotos", [])) < 2:
            QMessageBox.information(self, "Filme", "Rode 'Simular formação dos clusters' primeiro.")
            return
        from datetime import datetime
        base = PASTA_SAIDA / f"formacao_{a.p.T_C:g}C_{datetime.now():%Y%m%d_%H%M%S}"
        pasta = QFileDialog.getExistingDirectory(self, "Pasta do filme (será criada uma subpasta)",
                                                 str(PASTA_SAIDA))
        if not pasta:
            return
        pasta = Path(pasta) / base.name
        fmt = {0: "mp4", 1: "webm", 2: "gif"}[self.fl_fmt.currentIndex()]
        fps, gir, tr = self.fl_fps.value(), self.fl_girar.isChecked(), self.fl_tr.isChecked()

        def fn(t):
            return filme.exportar_filme(a, pasta, fmt, fps, gir, tr,
                                        cb=lambda k, n: t.progresso.emit((k, n)),
                                        parar=lambda: t.cancelar)

        def prog(d):
            self._barra(*d)
            self.statusBar().showMessage(f"Desenhando quadro {d[0]}/{d[1]}…")

        def fim(r):
            if not r:
                return
            msg = [f"Pasta: {pasta}", ""]
            if "video" in r:
                msg.append(f"Vídeo: {Path(r['video']).name}")
            msg += [f"Prancha de etapas: etapas.png", "Início/fim em alta: inicio.png, fim.png",
                    f"Quadros: quadros/ ({r['n_quadros']} PNG)"]
            if "aviso" in r:
                msg += ["", r["aviso"]]
            self.relatorio("\n".join(msg), anexar=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(pasta)))
            self.statusBar().showMessage(f"Filme salvo em {pasta}")
        self.executar(fn, fim, prog, "Gerando filme…")

    # ================================================================ painel TR / ET
    def _painel_tr(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Íons de terras raras")
        f = QFormLayout(g)
        self.tr_el = QComboBox()
        self.tr_el.addItems(TERRAS_RARAS)
        self.tr_mol = spin(1.0, 0.0, 10, 0.25, 2, "mol% TR₂O₃")
        self.tr_modo = QComboBox()
        self.tr_modo.addItems(["aleatório", "aglomerado", "perto da prata"])
        self.tr_L = spin(25, 8, 60, 1, 0, "nm")
        f.addRow("Elemento", self.tr_el)
        f.addRow("Concentração", self.tr_mol)
        f.addRow("Distribuição", self.tr_modo)
        f.addRow("Caixa", self.tr_L)
        lay.addWidget(g)
        g = QGroupBox("Transferência Ag NC → TR (dipolo–dipolo)")
        f = QFormLayout(g)
        self.tr_tau = spin(3.0, 0.01, 1000, 0.5, 2, "µs")
        self.tr_R0 = spin(0.8, 0.2, 5, 0.1, 2, "nm")
        self.tr_doad = QComboBox()
        self.tr_doad.addItems(["aleatórios (400)", "clusters da aba Formação"])
        f.addRow("τ do doador (sem TR)", self.tr_tau)
        f.addRow("Raio crítico R₀", self.tr_R0)
        f.addRow("Doadores", self.tr_doad)
        self.ck_varrer = QCheckBox("Varrer concentração (η × c)")
        self.ck_varrer.setChecked(True)
        f.addRow(self.ck_varrer)
        lay.addWidget(g)
        b = QPushButton("▶  Posicionar TR e simular ET")
        b.setStyleSheet("font-weight:bold; padding:8px")
        b.clicked.connect(self._simular_et)
        lay.addWidget(b)
        lay.addWidget(QLabel(
            "<small>W = (1/τ)(R₀/r)⁶ somado sobre os íons da configuração real (Monte Carlo) "
            "e comparado com Inokuti–Hirayama (s = 6). A distribuição 'aglomerado' reduz a ET "
            "e aumenta pares TR–TR próximos (supressão por concentração); 'perto da prata' "
            "simula TR coordenadas à superfície dos NCs.</small>", wordWrap=True))
        lay.addStretch()
        return w

    def _simular_et(self):
        try:
            comp = self.composicao()
            c = mol_pct_para_nm3(self.tr_mol.value(), comp.densidade, comp.massa_molar_media())
        except Exception:
            c = mol_pct_para_nm3(self.tr_mol.value(), 6.8, 175.8)
        par = ParametrosET(tau_D_us=self.tr_tau.value(), R0_nm=self.tr_R0.value(), tr_por_nm3=c,
                           modo=self.tr_modo.currentText())
        L = self.tr_L.value()
        doad = None
        if self.tr_doad.currentIndex() == 1:
            if self.agreg is None:
                QMessageBox.information(self, "ET", "Rode a aba 'Formação de NCs' primeiro.")
                return
            a = self.agreg
            m = (a.n >= 2) & (a.n <= 300)
            if not m.any():
                QMessageBox.information(self, "ET", "Não há NCs (2–300 átomos) na simulação de formação.")
                return
            doad = a.pos[m]
            L = a.L
        varrer = self.ck_varrer.isChecked()

        def fn(t):
            r = simular_et(par, L, doad)
            if varrer:
                concs = np.linspace(0.02, max(3 * c, 0.3), 10)
                r["varr"] = varredura_concentracao(par, concs, L, doad)
            return r
        el = self.tr_el.currentText()
        self.executar(fn, lambda r: self._fim_et(r, el, par), msg="Simulando transferência de energia…")

    def _fim_et(self, r, el, par):
        n = 3 if "varr" in r else 2
        ax = self.graf.novo(1, n)[0]
        tau = par.tau_D_us
        ax[0].semilogy(r["t"], np.exp(-r["t"] / tau), "k:", label="sem TR")
        ax[0].semilogy(r["t"], r["I_mc"], color="#e06c2f", lw=2, label=f"MC ({par.modo})")
        ax[0].semilogy(r["t"], r["I_ih"], "--", color="#2c3e50", label="Inokuti–Hirayama")
        ax[0].set_ylim(1e-3, 1.1)
        ax[0].set_xlabel("t (µs)")
        ax[0].set_ylabel("I(t) do Ag NC")
        ax[0].set_title("Decaimento do doador")
        ax[0].legend()
        if len(r["trtr"]):
            ax[1].hist(r["trtr"], bins=40, color=ELEMENTOS[el]["cor"])
        ax[1].set_xlabel(f"{el}–{el} vizinho mais próximo (nm)")
        ax[1].set_title("Distâncias TR–TR")
        if "varr" in r:
            v = r["varr"]
            ax[2].plot(v[:, 0], v[:, 1] * 100, "o-", color="#e06c2f", label="MC")
            ax[2].plot(v[:, 0], v[:, 2] * 100, "--", color="#2c3e50", label="I–H")
            ax[2].set_xlabel(f"[{el}³⁺] (íons/nm³)")
            ax[2].set_ylabel("η_ET (%)")
            ax[2].set_title("Eficiência × concentração")
            ax[2].legend()
        self.graf.desenhar()
        txt = [f"Transferência de energia Ag NC → {el}³⁺  ({par.modo})",
               f"Concentração: {r['c']:.3f} íons/nm³  ·  {len(r['tr'])} íons em {r['L']:g}³ nm³  ·  "
               f"{len(r['doadores'])} doadores",
               f"τ_D = {tau:g} µs, R₀ = {par.R0_nm:g} nm", "",
               f"Eficiência η_ET (Monte Carlo):       {r['eta']*100:6.1f} %",
               f"Eficiência η_ET (Inokuti–Hirayama):  {r['eta_ih']*100:6.1f} %",
               f"Tempo de vida médio do doador:  {r['tau_med']:.3f} µs  (τ/τ_D = {r['tau_med']/tau:.2f})"]
        if len(r["trtr"]):
            txt.append(f"TR–TR: média {r['trtr'].mean():.2f} nm; {(r['trtr'] < 0.5).mean()*100:.1f}% "
                       "com vizinho < 0,5 nm (pares que favorecem supressão/relaxação cruzada)")
        if "varr" in r:
            txt += ["", "c (nm⁻³)   η_MC    η_IH    τ (µs)"]
            txt += [f"{a:8.3f}  {b*100:5.1f}%  {c*100:5.1f}%  {d:7.3f}" for a, b, c, d in r["varr"]]
        self.relatorio("\n".join(txt))
        # 3D: doadores coloridos pela eficiência individual, TR na cor do elemento
        import matplotlib
        cmap = matplotlib.colormaps["plasma"]
        esf = []
        for p, e in zip(r["doadores"], r["eta_i"]):
            esf.append([*(p * 10).round(2).tolist(), 2.5, matplotlib.colors.to_hex(cmap(float(e)))])
        for p in r["tr"]:
            esf.append([*(p * 10).round(2).tolist(), 1.0, ELEMENTOS[el]["cor"]])
        leg = [dict(cor=matplotlib.colors.to_hex(cmap(0.05)), txt="Ag NC (η baixa)"),
               dict(cor=matplotlib.colors.to_hex(cmap(0.95)), txt="Ag NC (η alta)"),
               dict(cor=ELEMENTOS[el]["cor"], txt=f"{el}³⁺")]
        self.view.mostrar_esferas(esf, f"Ag NC → {el}³⁺ · {par.modo}", leg, caixa=r["L"] * 10,
                                  info=f"caixa {r['L']:g} nm")
        self.dir.setCurrentIndex(1)

    # ================================================================ painel ÓPTICA
    def _painel_optica(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Plasmon de NPs de Ag (Mie quase estático + Drude)")
        f = QFormLayout(g)
        self.sp_nmeio = spin(2.0, 1.0, 3.0, 0.05, 2)
        self.ed_diams = QComboBox(editable=True)
        self.ed_diams.addItems(["1, 2, 3, 5, 10, 20", "2, 4, 6, 8", "1.5, 2.5, 3.5"])
        self.sp_A = spin(1.0, 0, 3, 0.1, 2)
        f.addRow("Índice do vidro", self.sp_nmeio)
        f.addRow("Diâmetros (nm)", self.ed_diams)
        f.addRow("A (amortec. de superfície)", self.sp_A)
        b = QPushButton("▶  Calcular espectros")
        b.clicked.connect(self._optica)
        f.addRow(b)
        lay.addWidget(g)
        lay.addWidget(QLabel(
            "<small>ε(ω) = ε∞ − ω_p²/(ω² + iγω), γ = γ_bulk + A·v_F/R (efeito de tamanho, Kreibig). "
            "Índice: GP ≈ 2,0; borossilicato ≈ 1,5; telurito ≈ 2,0; fluorofosfato ≈ 1,5. "
            "A tabela relaciona N (átomos) com o gap de Kubo (Halperin) e do jellium.</small>",
            wordWrap=True))
        lay.addStretch()
        return w

    def _optica(self):
        try:
            ds = [float(x) for x in self.ed_diams.currentText().replace(";", ",").split(",") if x.strip()]
        except ValueError:
            QMessageBox.warning(self, "Óptica", "Diâmetros inválidos.")
            return
        n = self.sp_nmeio.value()
        lam = np.linspace(300, 800, 1001)
        ax = self.graf.novo(1, 2)[0]
        import matplotlib
        cm = matplotlib.colormaps["viridis"]
        linhas = ["d (nm)   pico (nm)   FWHM (nm)"]
        for k, d in enumerate(ds):
            s = optica.sigma_abs(lam, d, n, self.sp_A.value())
            ax[0].plot(lam, s / s.max(), color=cm(k / max(len(ds) - 1, 1)), label=f"{d:g} nm")
            p, fw = optica.pico_plasmon(d, n)
            linhas.append(f"{d:6.2f}   {p:9.1f}   {fw:9.1f}")
        ax[0].set_xlabel("λ (nm)")
        ax[0].set_ylabel("σ_abs (normalizada)")
        ax[0].set_title(f"Plasmon Ag em n = {n:g}")
        ax[0].legend()
        N = np.logspace(0.3, 3.5, 200)
        ax[1].loglog(N, optica.gap_kubo(N), label="δ Kubo = 4E_F/3N")
        ax[1].loglog(N, optica.gap_jellium(N), label="E_g jellium = E_F/N^⅓")
        ax[1].axhline(optica.KT_300, color="k", ls=":", label="kT (300 K)")
        ax[1].set_xlabel("N (átomos de Ag)")
        ax[1].set_ylabel("energia (eV)")
        ax[1].set_title("Efeito de tamanho quântico")
        ax[1].legend()
        self.graf.desenhar()
        self.relatorio("\n".join(linhas) + "\n\n" + optica.tabela_tamanho())
        self.dir.setCurrentIndex(1)

    # ================================================================ arquivos
    def _salvar_estrutura(self):
        if self.atual is None:
            QMessageBox.information(self, "Salvar", "Nada para salvar ainda.")
            return
        PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        nome = "".join(c if (c.isascii() and c.isalnum()) else "_" for c in self.atual.titulo)[:60]
        cam, _ = QFileDialog.getSaveFileName(
            self, "Salvar estrutura", str(PASTA_SAIDA / f"{nome}.cml"),
            "Chemical Markup (*.cml);;XYZ (*.xyz);;CIF (*.cif);;MOL2 (*.mol2);;PDB (*.pdb);;LAMMPS data (*.lmp)")
        if cam:
            try:
                exportar.salvar(self.atual, cam)
                self.statusBar().showMessage(f"Salvo: {cam}")
            except Exception as e:
                QMessageBox.warning(self, "Salvar", str(e))

    def _avogadro(self):
        if self.atual is None:
            QMessageBox.information(self, "Avogadro", "Gere uma estrutura primeiro.")
            return
        try:
            arq = exportar.abrir_no_avogadro(self.atual, PASTA_SAIDA)
            self.statusBar().showMessage(f"Abrindo no Avogadro: {arq}")
        except Exception as e:
            QMessageBox.warning(self, "Avogadro", str(e))

    def _abrir(self):
        cam, _ = QFileDialog.getOpenFileName(self, "Abrir estrutura", str(PASTA_SAIDA), "XYZ (*.xyz)")
        if not cam:
            return
        try:
            linhas = Path(cam).read_text().splitlines()
            n = int(linhas[0])
            L = None
            if 'Lattice="' in linhas[1]:
                L = float(linhas[1].split('Lattice="')[1].split()[0])
            simb, pos = [], []
            for ln in linhas[2:2 + n]:
                p = ln.split()
                simb.append(p[0])
                pos.append([float(x) for x in p[1:4]])
            est = Estrutura(simb, np.array(pos), L, Path(cam).stem)
            if L:
                cont = est.contagem()
                from .composicao import ESCALA_CARGA, ANIONS
                qd = {e: ESCALA_CARGA * ELEMENTOS[e]["val"] for e in cont}
                s = sum(qd[e] * c for e, c in cont.items())
                na = sum(c for e, c in cont.items() if e in ANIONS)
                for e in cont:
                    if e in ANIONS:
                        qd[e] -= s / na
                est.cargas = np.array([qd[e] for e in simb])
                self.vidro = est
            self.mostrar(est)
        except Exception as e:
            QMessageBox.warning(self, "Abrir", f"Não consegui ler: {e}")

    def _salvar_imagem(self):
        PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        aba = self.dir.currentIndex()
        padrao = "grafico.png" if aba == 1 else "estrutura.png"
        cam, _ = QFileDialog.getSaveFileName(self, "Salvar imagem", str(PASTA_SAIDA / padrao),
                                             "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not cam:
            return
        if aba == 1:
            self.graf.fig.savefig(cam, dpi=200)
        else:
            self.view.salvar_png(cam)
        self.statusBar().showMessage(f"Salvo: {cam}")

    def _salvar_relatorio(self):
        PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        cam, _ = QFileDialog.getSaveFileName(self, "Salvar relatório", str(PASTA_SAIDA / "relatorio.txt"),
                                             "Texto (*.txt)")
        if cam:
            Path(cam).write_text(self.rel.toPlainText(), encoding="utf-8")


def _sub(f: str) -> str:
    return f.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("NanoVidro")
    app.setDesktopFileName("nanovidro")
    w = Janela()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
