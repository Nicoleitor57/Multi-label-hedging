# -*- coding: utf-8 -*-
"""Subtree mass over the extended tree, the quantity the hedging decoders climb on
(see `own_mass` in hedging/method1/set_baselines.py).

    mass(node) = p(node) + sum over children c of mass(c)

`p(node)` is the node's own probability. Some classes are both labelable and parents
(e.g. `301 Tipo Histologico`, with children 30101..30107), and marginalising over
descendants alone would drop their own mass; the recursion covers both cases.

Mass never decreases along a chain of ancestors, so "emit the first ancestor whose mass
reaches lambda" gives predictions nested in lambda (the Climbing decoder of Goren et al.,
NeurIPS 2024).
"""
from __future__ import annotations

import torch


def _order_bottom_up(hier):
    """Node indices deepest-first, so a child's mass is final before its parent reads it."""
    nodes = [i for i in hier.path_of]
    return sorted(nodes, key=lambda i: -int(hier.depth[i]))


def node_mass(probs, hier):
    """[N, C] own-probability -> [N, C] subtree mass. Only in-tree columns are filled.

    probs must already be a distribution over the tree (Outside removed and renormalised).
    """
    mass = torch.zeros_like(probs)
    in_tree = hier.in_tree.to(probs.device)
    mass[:, in_tree] = probs[:, in_tree]
    for i in _order_bottom_up(hier):
        kids = hier.children[i]
        if kids:
            mass[:, i] = probs[:, i] + mass[:, kids].sum(dim=1)
    return mass




