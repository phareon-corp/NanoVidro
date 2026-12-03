# NanoVidro

Simulações simples de vidros óxidos dopados com prata e terras raras, com visualização 3D no
estilo do Avogadro (bola-e-vareta) e exportação direta para o Avogadro.

Instalar (sem root): `./instalar.sh`. Abrir: menu de aplicativos → **NanoVidro**, ou `nanovidro` no terminal.
Arquivos salvos vão para `~/Documentos/NanoVidro/`.

## Abas

| Aba | O que faz | Modelo |
|---|---|---|
| **Vidro** | composição em mol% → estrutura amorfa por *melt-quench* (fusão a 3500 K, resfriamento, 300 K); RDF e números de coordenação | DM clássica: cargas parciais (0,6 × formal), Coulomb amortecido (DSF) + Born–Mayer calibrado pelas distâncias cátion–O de Shannon |
| **Cluster/NP** | Agₙ (1–400 átomos, com carga) e NPs fcc (esfera, cuboctaedro, octaedro truncado, icosaedro, cubo); insere no vidro abrindo uma cavidade e relaxa a matriz | Sutton–Chen + L-BFGS + *basin hopping* |
| **Formação** | tratamento térmico: Ag⁺ → Ag⁰ → Ag₂⁺ → Ag₃²⁺ … → NC → NP; evolução das espécies, distribuição de tamanhos e vista 3D da amostra | Monte Carlo cinético (difusão Arrhenius, redução limitada por elétrons, TR como inibidores do crescimento) |
| **Formação → Ilustração atômica** | prancha estilo slide (Ag⁺ → pequenos aglomerados → AgNCs → aglomerados de AgNPs → AgNPs, com setas e legenda), cada etapa em 1600×900 e vídeo MP4/WebM/GIF | difusão + coalescência numa fatia de 12 × 6,75 × 1,6 nm; cada aglomerado desenhado com a geometria Agₙ otimizada |
| **TR / ET** | posiciona Yb, Eu, Er, Tm, Tb… (aleatório, aglomerado, perto da prata) e calcula a transferência Ag NC → TR | Förster (R₀/r)⁶ por Monte Carlo × Inokuti–Hirayama |
| **Óptica** | plasmon de NPs vs diâmetro e índice do vidro; gap de Kubo e do jellium vs N | Mie quase estático + Drude com γ(R) = γ_b + A·v_F/R |

## Exportação

`.cml` (com ligações, abre no Avogadro), `.xyz` (extended, com a caixa), `.cif` (P1), `.mol2`,
`.pdb` e `.lmp` (LAMMPS *data* com cargas, para rodar com um potencial publicado).
**Abrir no Avogadro** salva em `.cml` e chama o Avogadro 2 (flatpak
`org.openchemistry.Avogadro2`, com acesso liberado só a `~/Documentos/NanoVidro`).

## Limites (ler antes de usar em artigo)

- O potencial do vidro é **qualitativo**: dá GeO₄, PbOₙ (NC≈4), BO₃/SiO₄ e TR com NC 5–7, com
  distâncias a ~0,05 Å das de Shannon no vidro 40GeO₂–60PbO. Para números publicáveis, exporte em `.lmp` e rode
  um potencial da literatura no LAMMPS.
- A carga dos clusters (Ag₄²⁺ etc.) é um rótulo e entra como carga parcial na inserção; a
  geometria não muda com a carga (isso exigiria DFT, como no Shestakov 2013).
- Os parâmetros cinéticos padrão da aba Formação (D₀, Ea, taxa de redução) são ilustrativos;
  calibre com medidas de TEM ou absorção (por exemplo, o tamanho médio das NPs).
- τ_D e R₀ da aba TR/ET devem vir de medidas de decaimento (o mesmo vidro com e sem a terra rara).

## Estrutura do código

```
nanovidro/
  composicao.py   elementos, óxidos, presets, contagem de átomos e cargas
  md.py           potencial e dinâmica molecular (melt-quench, relaxação)
  analise.py      RDF, coordenação, ligações, distâncias TR
  clusters.py     Agₙ, NPs, Sutton–Chen, inserção no vidro
  agregacao.py    Monte Carlo cinético da formação de NCs
  terras_raras.py posicionamento de TR e transferência de energia
  ilustracao.py   prancha e vídeo com átomos visíveis (estilo slide)
  filme.py        filme da amostra inteira (escala mesoscópica)
  optica.py       Kubo, jellium, Mie–Drude
  exportar.py     CML/XYZ/CIF/MOL2/PDB/LAMMPS e Avogadro
  visualizador.py 3Dmol.js (vendor/) em QtWebEngine
  app.py          interface PySide6
```

Dependências: Python 3, numpy, scipy, matplotlib, PySide6 (com QtWebEngine).

## Licença

Apache-2.0. Os modelos citam os artigos de origem (distâncias de Shannon, Sutton–Chen, Förster,
Inokuti–Hirayama, Kubo, Mie–Drude…); os artigos não são distribuídos com o programa.
`nanovidro/vendor/3Dmol-min.js` é o [3Dmol.js](https://github.com/3dmol/3Dmol.js)
(BSD-3-Clause, University of Pittsburgh), incluído sem modificação.
