"""Exportação para formatos que o Avogadro lê (CML, XYZ, CIF, MOL2, PDB) e LAMMPS."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .analise import ligacoes
from .composicao import ELEMENTOS, Estrutura


def ligacoes_visiveis(est: Estrutura):
    """Ligações sem as que atravessam a borda periódica (evita traços cruzando a caixa)."""
    out = []
    for i, j in ligacoes(est):
        if np.linalg.norm(est.pos[i] - est.pos[j]) < 3.4:
            out.append((i, j))
    return out


def para_xyz(est: Estrutura) -> str:
    cab = est.titulo
    if est.caixa:
        L = est.caixa
        cab = f'Lattice="{L:.5f} 0 0 0 {L:.5f} 0 0 0 {L:.5f}" Properties=species:S:1:pos:R:3 pbc="T T T" titulo="{est.titulo}"'
    linhas = [str(len(est)), cab]
    linhas += [f"{s:<2} {x:12.5f} {y:12.5f} {z:12.5f}" for s, (x, y, z) in zip(est.simbolos, est.pos)]
    return "\n".join(linhas) + "\n"


def para_mol2(est: Estrutura, lig=None) -> str:
    lig = ligacoes_visiveis(est) if lig is None else lig
    L = ["@<TRIPOS>MOLECULE", est.titulo[:70], f"{len(est)} {len(lig)} 0 0 0", "SMALL", "NO_CHARGES", "",
         "@<TRIPOS>ATOM"]
    for k, (s, p) in enumerate(zip(est.simbolos, est.pos), 1):
        L.append(f"{k:6d} {s}{k:<6d} {p[0]:10.4f} {p[1]:10.4f} {p[2]:10.4f} {s:<5} 1 RES 0.0000")
    L.append("@<TRIPOS>BOND")
    for k, (i, j) in enumerate(lig, 1):
        L.append(f"{k:6d} {i+1:6d} {j+1:6d} 1")
    return "\n".join(L) + "\n"


def para_cml(est: Estrutura) -> str:
    lig = ligacoes_visiveis(est)
    L = ['<?xml version="1.0"?>', f'<molecule xmlns="http://www.xml-cml.org/schema" id="m1" title="{est.titulo}">']
    if est.caixa:
        a = est.caixa
        L += ['  <crystal>',
              *[f'    <scalar title="{t}" units="{u}">{v:.5f}</scalar>' for t, u, v in
                (("a", "units:angstrom", a), ("b", "units:angstrom", a), ("c", "units:angstrom", a),
                 ("alpha", "units:degree", 90), ("beta", "units:degree", 90), ("gamma", "units:degree", 90))],
              '  </crystal>']
    L.append("  <atomArray>")
    for k, (s, p) in enumerate(zip(est.simbolos, est.pos), 1):
        L.append(f'    <atom id="a{k}" elementType="{s}" x3="{p[0]:.5f}" y3="{p[1]:.5f}" z3="{p[2]:.5f}"/>')
    L.append("  </atomArray>\n  <bondArray>")
    for i, j in lig:
        L.append(f'    <bond atomRefs2="a{i+1} a{j+1}" order="1"/>')
    L.append("  </bondArray>\n</molecule>")
    return "\n".join(L) + "\n"


def para_cif(est: Estrutura) -> str:
    L = est.caixa or (np.ptp(est.pos, axis=0).max() + 10)
    frac = (est.pos % L) / L if est.caixa else (est.pos - est.pos.min(0) + 5) / L
    linhas = ["data_nanovidro", f"_cell_length_a {L:.5f}", f"_cell_length_b {L:.5f}",
              f"_cell_length_c {L:.5f}", "_cell_angle_alpha 90", "_cell_angle_beta 90",
              "_cell_angle_gamma 90", "_symmetry_space_group_name_H-M 'P 1'", "loop_",
              "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
              "_atom_site_fract_y", "_atom_site_fract_z"]
    for k, (s, f) in enumerate(zip(est.simbolos, frac), 1):
        linhas.append(f"{s}{k} {s} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}")
    return "\n".join(linhas) + "\n"


def para_pdb(est: Estrutura) -> str:
    L = []
    if est.caixa:
        a = est.caixa
        L.append(f"CRYST1{a:9.3f}{a:9.3f}{a:9.3f}{90:7.2f}{90:7.2f}{90:7.2f} P 1           1")
    for k, (s, p) in enumerate(zip(est.simbolos, est.pos), 1):
        L.append(f"HETATM{k%100000:5d} {s:>2}   UNL     1    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {s:>2}")
    L.append("END")
    return "\n".join(L) + "\n"


def para_lammps(est: Estrutura) -> str:
    tipos = sorted(set(est.simbolos))
    L = est.caixa or (np.ptp(est.pos, axis=0).max() + 10)
    q = est.cargas if est.cargas is not None else np.zeros(len(est))
    s = [f"# {est.titulo} (NanoVidro)", "", f"{len(est)} atoms", f"{len(tipos)} atom types", "",
         f"0.0 {L:.5f} xlo xhi", f"0.0 {L:.5f} ylo yhi", f"0.0 {L:.5f} zlo zhi", "", "Masses", ""]
    s += [f"{k} {ELEMENTOS[t]['massa']}  # {t}" for k, t in enumerate(tipos, 1)]
    s += ["", "Atoms # charge", ""]
    for k, (el, p, qq) in enumerate(zip(est.simbolos, est.pos % L if est.caixa else est.pos, q), 1):
        s.append(f"{k} {tipos.index(el)+1} {qq:.5f} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}")
    return "\n".join(s) + "\n"


FORMATOS = {".cml": para_cml, ".xyz": para_xyz, ".cif": para_cif, ".mol2": para_mol2,
            ".pdb": para_pdb, ".lmp": para_lammps}


def salvar(est: Estrutura, caminho: str | Path):
    caminho = Path(caminho)
    f = FORMATOS.get(caminho.suffix.lower())
    if not f:
        raise ValueError(f"Formato não suportado: {caminho.suffix}")
    caminho.write_text(f(est), encoding="utf-8")
    return caminho


def comando_avogadro() -> list[str] | None:
    for exe in ("avogadro2", "avogadro"):
        if shutil.which(exe):
            return [exe]
    if shutil.which("flatpak"):
        r = subprocess.run(["flatpak", "info", "org.openchemistry.Avogadro2"], capture_output=True)
        if r.returncode == 0:
            return ["flatpak", "run", "org.openchemistry.Avogadro2"]
    return None


def abrir_no_avogadro(est: Estrutura, pasta: Path) -> str:
    cmd = comando_avogadro()
    if not cmd:
        raise RuntimeError("Avogadro não encontrado. Instale com:\n"
                           "flatpak install --user flathub org.openchemistry.Avogadro2")
    pasta.mkdir(parents=True, exist_ok=True)
    nome = "".join(c if (c.isascii() and c.isalnum()) else "_" for c in est.titulo)[:60]
    arq = salvar(est, pasta / f"{nome}.cml")
    subprocess.Popen(cmd + [str(arq)], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ.copy())
    return str(arq)
