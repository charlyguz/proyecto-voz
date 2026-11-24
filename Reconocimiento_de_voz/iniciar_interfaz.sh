#!/bin/sh
# Abre la interfaz del reconocedor en el navegador (macOS y Linux): sh iniciar_interfaz.sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Preparando Python por primera vez. Esto necesita internet solo una vez..."
  python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv || { echo "No se encontró Python 3.12."; exit 1; }
  .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; echo "La instalación de paquetes falló."; exit 1; }
fi
exec .venv/bin/python interfaz.py "$@"
