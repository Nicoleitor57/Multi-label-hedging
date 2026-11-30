#!/usr/bin/env bash
# Corre todos los test_*.py de hedging/ y suma sus códigos de salida.
#
# Los tests son scripts con main() y check(), no funciones test_*, así que pytest no los
# recolecta. Cada uno sale con 0 si todo pasa y con 1 si algo falla; los que necesitan un
# volcado real y no lo encuentran lo avisan y corren sólo la parte sintética.
#
# Uso:
#   bash hedging/run_tests.sh                 # todos
#   bash hedging/run_tests.sh test_metrics    # sólo los que contengan esa cadena
#   PYTHON=/ruta/python bash hedging/run_tests.sh

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || { echo "no se pudo entrar a $ROOT"; exit 2; }

PYTHON="${PYTHON:-$(command -v python3)}"
if [ ! -x "$PYTHON" ]; then
  echo "ERROR: no existe el intérprete $PYTHON (exportá PYTHON=/ruta/python)"
  exit 2
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

FILTER="${1:-}"
PASS=(); FAIL=(); LOGDIR="$(mktemp -d)"

echo "raíz     : $ROOT"
echo "python   : $PYTHON"
echo "logs     : $LOGDIR"
[ -n "$FILTER" ] && echo "filtro   : $FILTER"
echo

while IFS= read -r f; do
  name="$(echo "$f" | sed 's#^hedging/##; s#\.py$##')"
  if [ -n "$FILTER" ] && [[ "$name" != *"$FILTER"* ]]; then continue; fi
  printf '%-40s ' "$name"
  if "$PYTHON" "$f" > "$LOGDIR/$(echo "$name" | tr '/' '_').log" 2>&1; then
    printf 'ok\n'; PASS+=("$name")
  else
    printf 'FALLA\n'; FAIL+=("$name")
    grep -n "FAIL" "$LOGDIR/$(echo "$name" | tr '/' '_').log" | head -12 | sed 's/^/    /'
    tail -3 "$LOGDIR/$(echo "$name" | tr '/' '_').log" | sed 's/^/    /'
  fi
done < <(find hedging -name 'test_*.py' -not -path '*/cache/*' | sort)

echo
echo "==============================================="
echo "pasan: ${#PASS[@]}    fallan: ${#FAIL[@]}"
if [ ${#FAIL[@]} -gt 0 ]; then
  echo "rojos: ${FAIL[*]}"
  echo "logs completos en $LOGDIR"
  exit 1
fi
rm -rf "$LOGDIR"
echo "todas las invariantes se cumplen"
