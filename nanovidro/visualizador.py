"""Visualizador 3D embutido (3Dmol.js em QtWebEngine), estilo bola-e-vareta do Avogadro."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtWebEngineWidgets import QWebEngineView

from .composicao import ELEMENTOS, Estrutura
from .exportar import ligacoes_visiveis, para_mol2

VENDOR = Path(__file__).parent / "vendor"

HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<script src="3Dmol-min.js"></script>
<style>
html,body{margin:0;height:100%;overflow:hidden;font-family:'Segoe UI',Helvetica,Arial,sans-serif}
#v{position:absolute;inset:0}
#leg{position:absolute;left:14px;top:14px;display:flex;flex-direction:column;gap:12px;pointer-events:none}
.it{display:flex;align-items:center;gap:12px;font-size:19px}
.bo{width:30px;height:30px;border-radius:50%;box-shadow:0 1px 3px rgba(0,0,0,.35)}
#tit{position:absolute;left:0;right:0;top:8px;text-align:center;font-size:15px;pointer-events:none}
#info{position:absolute;right:10px;bottom:8px;font-size:12px;opacity:.7;pointer-events:none}
body.esc{color:#eee} body.cla{color:#111}
</style></head><body class="cla">
<div id="v"></div><div id="tit"></div><div id="leg"></div><div id="info"></div>
<script>
let viewer = $3Dmol.createViewer(document.getElementById('v'), {backgroundColor:'white', antialias:true});
function bola(c){return `background: radial-gradient(circle at 35% 30%, #fff 0%, ${c} 35%, ${c} 60%, #000 140%)`;}
function legenda(itens){
  const L=document.getElementById('leg'); L.innerHTML='';
  for(const it of itens){ const d=document.createElement('div'); d.className='it';
    d.innerHTML=`<div class="bo" style="${bola(it.cor)}"></div><span>${it.txt}</span>`; L.appendChild(d);}
}
function caixa(L, cor){
  if(!L) return; const c=[[0,0,0],[L,0,0],[L,L,0],[0,L,0],[0,0,L],[L,0,L],[L,L,L],[0,L,L]];
  const e=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  for(const [a,b] of e) viewer.addCylinder({start:{x:c[a][0],y:c[a][1],z:c[a][2]},end:{x:c[b][0],y:c[b][1],z:c[b][2]},radius:0.05,color:cor,fromCap:1,toCap:1});
}
function mostrar(d){
  viewer.clear();
  const esc = d.fundo==='escuro';
  viewer.setBackgroundColor(esc?'#111418':'white');
  document.body.className = esc?'esc':'cla';
  if(d.mol2){
    const m = viewer.addModel(d.mol2, 'mol2', {keepH:true});
    for(const el in d.cores){
      const r = d.raios[el]*d.escala, c=d.cores[el];
      let st;
      if(d.estilo==='espaço') st={sphere:{radius:r*2.1,color:c}};
      else if(d.estilo==='vareta') st={stick:{radius:0.16,color:c}};
      else if(d.estilo==='linhas') st={line:{color:c}, sphere:{radius:0.18,color:c}};
      else st={sphere:{radius:r,color:c}, stick:{radius:0.11,color:c}};
      if(d.ocultar && d.ocultar.includes(el)) st={};
      viewer.setStyle({elem:el}, st);
    }
  }
  if(d.esferas){
    // um único modelo: cada partícula é um "átomo" com raio/cor próprios (geometria única, rápido)
    const m = viewer.addModel();
    m.addAtoms(d.esferas.map((s,i)=>({elem:'X', serial:i, x:s[0], y:s[1], z:s[2], bonds:[], bondOrder:[]})));
    const at = m.selectedAtoms({});
    for(let i=0;i<at.length;i++){ const s=d.esferas[i]; at[i].style={sphere:{radius:s[3], color:s[4]}}; }
  }
  caixa(d.caixa, esc?'#888':'#555');
  legenda(d.legenda||[]);
  document.getElementById('tit').textContent=d.titulo||'';
  document.getElementById('info').textContent=d.info||'';
  const el=document.getElementById('v');
  if(el.clientWidth<2 || el.clientHeight<2){ zoomPendente=true; }
  else if(!d.manterVista || zoomPendente){ viewer.zoomTo(); zoomPendente=false; }
  viewer.render();
}
// canvas oculto (outra aba na frente) => enquadra quando ele aparecer
let zoomPendente=false;
new ResizeObserver(()=>{ const el=document.getElementById('v');
  if(el.clientWidth<2) return; viewer.resize();
  if(zoomPendente){ viewer.zoomTo(); zoomPendente=false; } viewer.render(); }).observe(document.getElementById('v'));
function girar(on){ viewer.spin(on?'y':false); }
function png(){ return viewer.pngURI(); }
</script></body></html>"""


class Visualizador(QWebEngineView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pronto = False
        self._pendente = None
        self.loadFinished.connect(self._carregou)
        self.setHtml(HTML, QUrl.fromLocalFile(str(VENDOR) + "/"))
        self.estilo = "bola"
        self.fundo = "claro"
        self.escala = 1.0
        self.ocultar: list[str] = []
        self._ultimo = None

    def _carregou(self, ok):
        self._pronto = True
        if self._pendente:
            self._enviar(self._pendente)
            self._pendente = None

    def _enviar(self, d):
        js = f"mostrar({json.dumps(d)});"
        if self._pronto:
            self.page().runJavaScript(js)
        else:
            self._pendente = d

    def mostrar_estrutura(self, est: Estrutura, legenda_pct: dict | None = None, manter_vista=False,
                          info=""):
        self._ultimo = ("est", est, legenda_pct, info)
        presentes = sorted(set(est.simbolos), key=lambda e: -est.simbolos.count(e))
        cores = {e: ELEMENTOS[e]["cor"] for e in presentes}
        raios = {e: ELEMENTOS[e]["raio"] for e in presentes}
        if legenda_pct:
            leg = [dict(cor=ELEMENTOS[e]["cor"], txt=t) for e, t in legenda_pct.items()]
        else:
            leg = [dict(cor=cores[e], txt=f"{e}  ({est.simbolos.count(e)})") for e in presentes]
        d = dict(mol2=para_mol2(est, ligacoes_visiveis(est)), cores=cores, raios=raios,
                 estilo=self.estilo, escala=self.escala, caixa=est.caixa, fundo=self.fundo,
                 legenda=leg, titulo=est.titulo, info=info or f"{len(est)} átomos",
                 ocultar=self.ocultar, manterVista=manter_vista)
        self._enviar(d)

    def mostrar_esferas(self, esferas, titulo, legenda, caixa=None, info="", manter_vista=False):
        """esferas: lista [x, y, z, r, cor] (unidades arbitrárias)."""
        self._ultimo = ("esf", esferas, titulo, legenda, caixa, info)
        self._enviar(dict(esferas=esferas, titulo=titulo, legenda=legenda, caixa=caixa,
                          fundo=self.fundo, info=info, manterVista=manter_vista))

    def redesenhar(self):
        if not self._ultimo:
            return
        if self._ultimo[0] == "est":
            _, est, leg, info = self._ultimo
            self.mostrar_estrutura(est, leg, manter_vista=True, info=info)
        else:
            _, e, t, l, c, i = self._ultimo
            self.mostrar_esferas(e, t, l, c, i, manter_vista=True)

    def girar(self, on: bool):
        self.page().runJavaScript(f"girar({'true' if on else 'false'});")

    def salvar_png(self, caminho: str):
        self.grab().save(caminho)
