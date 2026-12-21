#!/usr/bin/env bash
# link_shared_data.sh — reutiliza los datos PÚBLICOS ya descargados (ADI, O*NET, AEI, OEWS) mediante enlaces simbólicos.
# Solo enlaza data/raw/{adi,onet,aei,oews}.
# Uso:  ./scripts/link_shared_data.sh                      (por defecto: ../shared-data)
#       SHARED_DIR=/otra/ruta ./scripts/link_shared_data.sh
# Si no existen allá, no pasa nada: ./scripts/download_data.sh los descarga.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${SHARED_DIR:-$HOME/shared-data}/data/raw"
mkdir -p data/raw
for d in adi onet aei oews; do
  if [ -L "data/raw/$d" ]; then echo "= ya enlazado: data/raw/$d -> $(readlink "data/raw/$d")"
  elif [ -e "data/raw/$d" ]; then echo "! data/raw/$d ya existe y no es un enlace: no se toca"
  elif [ -d "$SRC/$d" ]; then ln -s "$SRC/$d" "data/raw/$d"; echo "+ data/raw/$d -> $SRC/$d"
  else echo "- no existe $SRC/$d (se descargará con download_data.sh)"; fi
done
