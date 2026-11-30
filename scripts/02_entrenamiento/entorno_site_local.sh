#!/bin/bash
# scripts/02_entrenamiento/entorno_site_local.sh: entorno alternativo para los lanzadores (se carga con `source`
# vía PUB_ENTORNO). Activa el entorno conda `hnet` (no instala nada) y agrega al LD_LIBRARY_PATH las bibliotecas
# nvidia del entorno y de ~/.local.
# Ejemplo de un clúster sin la partición `all`: enviar con --partition=debug. Una GPU compartida (A6000 48 GB).
# Carpeta propia $OUT_ROOT (caché de BETO, datos y corridas).
# ── rutas (ajustar) ──
HROOT=${HROOT:-/ruta/a/raiz}                      # carpeta que contiene miniconda3/
CODE_ROOT=${CODE_ROOT:-/ruta/a/esann2027_codigo}   # raíz de este repositorio
OUT_ROOT=${OUT_ROOT:-/ruta/a/hedging_pub}          # carpeta de trabajo: datos_<REG>, runs_<REG> y raiz/.cache/huggingface (BETO)
source $HROOT/miniconda3/etc/profile.d/conda.sh
conda activate hnet
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
for dir in $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/lib $HOME/.local/lib/python3.10/site-packages/nvidia/*/lib; do
    [ -d "$dir" ] && export LD_LIBRARY_PATH=$dir:$LD_LIBRARY_PATH
done
export PUB_P=$OUT_ROOT
export PUB_B=$PUB_P/raiz                      # raiz/.cache/huggingface = copia de la caché de BETO
export PUB_TREE=$CODE_ROOT                    # este repositorio
export PUB_PY=$(which python)
