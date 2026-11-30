# -*- coding: utf-8 -*-
"""Masa de subárbol medida sobre las sigmoides de la cabeza multi-etiqueta.

La cabeza se entrena con BCE (una sigmoide independiente por clase). La softmax de `set_baselines.posterior` reparte
la masa entre las co-etiquetas correctas de un span con varios gold y aplasta la puntuación propia de los nodos
internos; esta masa no tiene ese problema:

    masa_σ(v) = 1 - Π_{u ∈ subárbol(v)} (1 - σ_u)

es la probabilidad de que al menos una etiqueta del subárbol esté activa si las sigmoides son independientes; en una
hoja es su propia sigmoide. Al subir por la cadena el subárbol crece, así que masa_σ no decrece y las predicciones
quedan anidadas en λ, igual que con la masa softmax.
"""
from __future__ import annotations

import numpy as np
import torch

from baselines.hedging import node_mass


def sigmoid_subtree_mass(scores, space):
    """[N, C] de scores (-logits, como en el volcado) -> [N, C] de masa_σ; Outside en 0."""
    z = -np.asarray(scores, dtype=np.float64)
    log1m = -np.logaddexp(0.0, z)                 # log(1 − σ(z)), estable
    L = torch.as_tensor(log1m)
    S = node_mass(L, space.hier).numpy()          # Σ_{subárbol} log(1 − σ); sólo columnas del árbol
    M = -np.expm1(S)                              # 1 − Π(1 − σ)
    M[:, ~space.hier.in_tree.numpy()] = 0.0
    return M


