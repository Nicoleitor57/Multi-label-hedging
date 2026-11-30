"""fallback/: which taxonomy edges are valid fallback (abstention) targets.

Severity metrics count every edge as one unit, but a schema edge can be report structure, an
"Otro (especificar)" field, a comment field or an exact value under a category. These scripts
decide, from the schema and the training labels, which edges can carry a fallback.

  edge_typology.py   edge kinds from the schema      -> edge_types.json
  edge_stats.py      label statistics from train     -> edge_stats.json
  admissibility.py   combines both                   -> fallback_tree.json
  redecode.py        dumps (gold, pred) pairs from a trained checkpoint

The hedging and hierarchy metrics are in baselines/ (hedging.py, hier_metrics.py,
ancestor_gold.py), imported by evaluation/evaluator.py and main.py.
"""
