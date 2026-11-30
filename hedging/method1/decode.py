# -*- coding: utf-8 -*-
"""Cadena de ancestros por la que suben los decodificadores (`set_baselines.py`, `set_extra.py`).

Un decodificador emite el primer nodo de la cadena cuya masa alcanza λ, o el último si ninguno la alcanza. Con λ = 0
se emite `c`, así que se recupera exactamente el decodificado de partida.
"""
from __future__ import annotations

import numpy as np


def chain_table(space, restrict=True):
    """[C, L] de índices: la fila `c` es `[c, a_1, a_2, ...]`, rellena con -1.

    `restrict=True` usa la cadena admisible (`Space.adm_chain_idx`); `False`, todos los
    ancestros estrictos del `Hierarchy` (padres crudos), del más cercano al más lejano.
    """
    C = space.num_classes_241
    if restrict:
        cadenas = [[c] + space.adm_chain_idx(c) for c in range(C)]
    else:
        cadenas = [[c] + list(reversed(space.hier.ancestors.get(c, []))) for c in range(C)]
    L = max(len(x) for x in cadenas)
    T = np.full((C, L), -1, dtype=np.int64)
    for c, ch in enumerate(cadenas):
        T[c, :len(ch)] = ch
    return T


