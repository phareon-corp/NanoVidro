#!/usr/bin/env bash
# Instala o NanoVidro para o usuário atual (sem root): lançador em ~/.local/bin e atalho no menu.
# Requer Python 3 com numpy, scipy, matplotlib e PySide6 (com QtWebEngine).
set -euo pipefail
RAIZ="$(cd "$(dirname "$0")" && pwd)"
python3 -c "import numpy, scipy, matplotlib, PySide6.QtWebEngineWidgets" 2>/dev/null || {
  echo "Faltam dependências. Instale com:  python3 -m pip install --user numpy scipy matplotlib PySide6"; exit 1; }
chmod +x "$RAIZ/nanovidro.sh"
mkdir -p ~/.local/bin ~/.local/share/applications ~/Documentos/NanoVidro
ln -sf "$RAIZ/nanovidro.sh" ~/.local/bin/nanovidro
cat > ~/.local/share/applications/nanovidro.desktop <<DESK
[Desktop Entry]
Type=Application
Name=NanoVidro
Comment=Vidros, nanoclusters de Ag e terras raras
Exec=$HOME/.local/bin/nanovidro
Icon=applications-science
Terminal=false
Categories=Science;Education;Chemistry;
StartupWMClass=nanovidro
DESK
echo "NanoVidro instalado: menu de aplicativos → NanoVidro, ou 'nanovidro' no terminal."
