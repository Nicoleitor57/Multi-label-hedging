# Multi-label hedging for linking pathology reports to synoptic schemas (ESANN 2027)

Code for the paper. The method, **PerLabel-∩**, is called `A_labTIK` in the code (`hedging/method1/set_extra.py`).
For each emitted label it decides whether to keep it or back it off to an admissible ancestor in the schema, using both
the structural relation (schema edge types) and the empirical one (fitted on train).

It includes the code, the breast and kidney schemas (`schemas/`) and their derived spaces (`spaces/`). No notes are
included.

## Layout

```
main.py, models/, training/, data/, evaluation/, utils/   linker (detector + multi-label head: flat, bi-encoder or label attention)
baselines/                                                bi-encoder, label attention, hierarchical metrics
fallback/                                                 edge typing, admissible chain, dumps (redecode)
hedging/                                                  decoders (method1/) and evaluation (common/, run_sev2_sets.py)
relay/                                                    labeller consensus, sites and splits
labelling/                                                LLM labeller (weak labels)
schemas/                                                  breast and kidney trees (nested, and the labeller version)
spaces/<c>/                                               edge types, admissible chain and per-edge statistics (train)
scripts/01_etiquetado  02_entrenamiento  03_evaluacion   Slurm launchers, in order
```

Everything runs from the repository root. In the code, names with `_241` refer to the full schema space (breast: 245
nodes) and names with `_206` to the labellable fields (breast: 210). The references exclude four fields
(`exclude_vids` in `spaces/<c>/espacio.json`).

Code comments and some identifiers are in Spanish (`mama` = breast, `rinon` = kidney).

## Requirements

- Linker and evaluation: Python 3.10 and `requirements.txt`. A GPU for training; the encoder is
  `plncmm/beto-clinical-wl-es`.
- Weak labelling: a separate environment with `requirements-council.txt` (vLLM with gpt-oss-120b, Qwen3.6-27B and
  DeepSeek-V4-Flash) and the spaCy model `es_core_news_sm`.
- Slurm. The `#SBATCH` options are an example. Each launcher sets the paths it uses at the top (`CODE_ROOT`,
  `DATA_ROOT`, `OUT_ROOT`, `HF_ROOT`) and its environment (`PY_ENV`, or `CONDA_ENV` in those that activate conda);
  adjust them before running.

## Data

Public Spanish corpora: CANTEMIST, CodiEsp, the Chilean Waiting List Corpus, the corpus of Villena et al.
([doi:10.5281/zenodo.5555431](https://doi.org/10.5281/zenodo.5555431); `falp` in the code) and TCGA-Reports translated
into Spanish. The paper's tables use `pub1` (breast) and `rin1` (kidney); `spaces/` is the space of those runs.

`datos_publicos_esann2027.zip` contains the notes with their weak labels, the splits, the schemas and the back-off
space for breast `pub1` and kidney `rin1`, with its own `README.md` and `MD5SUMS.txt`.

## How to run

```bash
# 1. Weak labelling, consensus, splits and hedging space
sbatch scripts/01_etiquetado/etiquetar_council.slurm.sh
sbatch scripts/01_etiquetado/preparar_mama_pub1.slurm.sh
sbatch --export=ALL,C=rinon,REG=rin1 scripts/01_etiquetado/preparar_corpus_publico.slurm.sh

# 2. Linker: flat, bi-encoder and label attention, 5 seeds, with val and test dumps
REG=pub1 C=mama sbatch --export=ALL scripts/02_entrenamiento/entrenar_semillas.slurm.sh
REG=pub1 C=mama ARMS="PUB_bienc PUB_laat" sbatch --export=ALL scripts/02_entrenamiento/entrenar_brazos.slurm.sh
C=rinon REG=rin1 sbatch --export=ALL scripts/02_entrenamiento/entrenar_array.slurm.sh

# 3. Table 1 and Figure 1: PerLabel-∩ against Climbing, DARTS, Climbing-S and Climbing-∩ (plus PerLabel-S and Random-S).
#    Fits on val and measures on test. Repeat with ARM=PUB_bienc and ARM=PUB_laat, and for kidney (REG=rin1 C=rinon).
export REG=pub1 C=mama ARM=PUB_mama
ETAPA=completa sbatch --export=ALL scripts/03_evaluacion/evaluar_sev2.slurm.sh
```

The runs read each cancer's space from `HOPNET_SPACE_DIR` (step 1 builds it in `$OUT_ROOT/datos_<REG>/espacio_<c>`;
`spaces/<c>` is the same space, precomputed).

## Notes

- `main.py` trains multi-label (per-class BCE over the gold grouped by offset), decodes with sigmoid ≥ `--ml-threshold`,
  and its default head is the flat one (`--head flat`; also `label_enc` and `label_attn`).
- The TCGA translation, the paraphrase generation and the labelling launchers for those variants are not included.

## License

No commercial use is permitted, of either the code or the data.

- **Code** (all `.py` and `.sh` files): PolyForm Noncommercial 1.0.0 (`LICENSE`).
- **Data** (`schemas/`, `spaces/` and any labels distributed with the repository): CC BY-NC-SA 4.0 (`LICENSE-DATA`).
- The texts of the source corpora are not included and are governed by their own licenses.
- For any commercial use, contact the authors.
