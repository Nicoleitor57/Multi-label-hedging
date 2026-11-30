# Multi-label hedging for linking pathology reports to synoptic schemas (ESANN 2027)

Código del artículo. El método, **PerLabel-∩**, se llama `A_labTIK` en el código (`hedging/method1/set_extra.py`).
Para cada etiqueta emitida decide si la mantiene o la sube a un ancestro admisible del esquema, usando a la vez la
relación estructural (tipos de arista del esquema) y la empírica (ajustada en train).

Incluye el código, los esquemas de mama y riñón (`schemas/`) y sus espacios derivados (`spaces/`). No incluye notas.

## Estructura

```
main.py, models/, training/, data/, evaluation/, utils/   linker (detector + cabeza multi-etiqueta: plana, bi-encoder o atención por etiqueta)
baselines/                                                bi-encoder, label attention, métricas jerárquicas
fallback/                                                 tipado de aristas, cadena admisible, volcados (redecode)
hedging/                                                  decodificadores (method1/) y evaluación (common/, run_sev2_sets.py)
relay/                                                    consenso de etiquetadores, sitios y splits
labelling/                                                etiquetador con LLM (etiquetas débiles)
schemas/                                                  árboles de mama y riñón (anidados y versión para el etiquetador)
spaces/<c>/                                               tipos de arista, cadena admisible y estadísticas por arista (train)
scripts/01_etiquetado  02_entrenamiento  03_evaluacion   lanzadores Slurm, en orden
```

Todo se corre desde la raíz del repositorio. En el código, los nombres con `_241` se refieren al espacio completo del
esquema (mama: 245 nodos) y los con `_206` a los campos etiquetables (mama: 210). Las referencias excluyen cuatro campos
(`exclude_vids` en `spaces/<c>/espacio.json`).

## Requisitos

- Linker y evaluación: Python 3.10 y `requirements.txt`. Una GPU para entrenar; el codificador es
  `plncmm/beto-clinical-wl-es`.
- Etiquetado débil: entorno aparte con `requirements-council.txt` (vLLM con gpt-oss-120b, Qwen3.6-27B y
  DeepSeek-V4-Flash) y el modelo de spaCy `es_core_news_sm`.
- Slurm. Las opciones `#SBATCH` son un ejemplo. Cada lanzador define arriba las rutas que usa (`CODE_ROOT`, `DATA_ROOT`,
  `OUT_ROOT`, `HF_ROOT`) y su entorno (`PY_ENV`, o `CONDA_ENV` en los que activan conda); hay que ajustarlas antes de
  correr.

## Datos

Corpus públicos en español: CANTEMIST, CodiEsp, Chilean Waiting List Corpus, el de Villena et al.
([doi:10.5281/zenodo.5555431](https://doi.org/10.5281/zenodo.5555431); `falp` en el código) y TCGA-Reports traducido
al español. Las tablas del artículo usan `pub1` (mama) y `rin1` (riñón); `spaces/` es el espacio de esas corridas.

`datos_publicos_esann2027.zip` trae las notas con sus etiquetas débiles, los splits, los esquemas y el espacio de
retroceso de mama `pub1` y riñón `rin1`, con su `README.md` y `MD5SUMS.txt`.

## Cómo correrlo

```bash
# 1. Etiquetado débil, consenso, splits y espacio de hedging
sbatch scripts/01_etiquetado/etiquetar_council.slurm.sh
sbatch scripts/01_etiquetado/preparar_mama_pub1.slurm.sh
sbatch --export=ALL,C=rinon,REG=rin1 scripts/01_etiquetado/preparar_corpus_publico.slurm.sh

# 2. Linker: plano, bi-encoder y label attention, 5 semillas, con volcados de val y test
REG=pub1 C=mama sbatch --export=ALL scripts/02_entrenamiento/entrenar_semillas.slurm.sh
REG=pub1 C=mama ARMS="PUB_bienc PUB_laat" sbatch --export=ALL scripts/02_entrenamiento/entrenar_brazos.slurm.sh
C=rinon REG=rin1 sbatch --export=ALL scripts/02_entrenamiento/entrenar_array.slurm.sh

# 3. Tabla 1 y Figura 1: PerLabel-∩ contra Climbing, DARTS, Climbing-S y Climbing-∩ (más PerLabel-S y Random-S).
#    Ajusta en val y mide en test. Repetir con ARM=PUB_bienc y ARM=PUB_laat, y para riñón (REG=rin1 C=rinon).
export REG=pub1 C=mama ARM=PUB_mama
ETAPA=completa sbatch --export=ALL scripts/03_evaluacion/evaluar_sev2.slurm.sh
```

Las corridas leen el espacio de cada cáncer de `HOPNET_SPACE_DIR` (el paso 1 lo arma en
`$OUT_ROOT/datos_<REG>/espacio_<c>`; `spaces/<c>` es el mismo espacio ya calculado).

## Notas

- `main.py` entrena en multi-etiqueta (BCE por clase sobre el gold agrupado por offset), decodifica con
  sigmoide ≥ `--ml-threshold` y su cabeza por defecto es la plana (`--head flat`; también `label_enc` y `label_attn`).
- No se incluyen la traducción de TCGA, la generación de paráfrasis ni los lanzadores de etiquetado para esas variantes.

## Licencia

Ningún uso comercial está permitido, ni del código ni de los datos.

- **Código** (todos los `.py` y `.sh`): PolyForm Noncommercial 1.0.0 (`LICENSE`).
- **Datos** (`schemas/`, `spaces/` y toda etiqueta que se distribuya con el repositorio): CC BY-NC-SA 4.0 (`LICENSE-DATA`).
- Los textos de los corpus de origen no se incluyen y se rigen por sus propias licencias.
- Para cualquier uso comercial, contactar a los autores.
