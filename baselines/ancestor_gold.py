# -*- coding: utf-8 -*-
"""Tree structure over the extended class space, derived ancestor gold, and the
information content used to measure specificity.

A leaf label implies its whole ancestor chain (a span labelled `30101` is also `301` and
`Hallazgos Invasivos`), so a prediction that falls back to a true ancestor can be scored
as a hit, and structural nodes get support through the closure.

Ancestry comes from path prefixes, not from checking whether the parent path is itself a
dict entry: that lookup finds almost no parents under the leaves-only dict, while prefixes
work under both dicts.

Specificity: P(node) is the share of train gold labels whose ancestor closure contains the
node, and IC(node) = -log2 P(node) (Deng et al.). A prediction at the root carries about
0 bits, which keeps `e2e_loose+fallback` from being gamed by always predicting the top.
"""
from __future__ import annotations

from collections import Counter

import torch


class Hierarchy:
    """Parent/child/ancestor tables over the model's class index space.

    Built from the same (label_dict, id_to_idx) pair the dataset uses, so indices line up
    with the logits. `outside_idx` is left out of the tree: it has no path, it is not an
    abstention target, and its distance row in `evaluation/hierarchy.py` is 0.0, which
    would make it look close to everything.
    """

    def __init__(self, label_dict, id_to_idx, outside_idx, num_classes=None):
        self.outside_idx = outside_idx
        self.num_classes = num_classes or (max(id_to_idx.values()) + 2)
        C = self.num_classes

        self.path_of = {}                    # idx -> path string
        for var_id, idx in id_to_idx.items():
            p = label_dict.get(var_id, '')
            if p:
                self.path_of[idx] = p
        self.idx_of_path = {p: i for i, p in self.path_of.items()}
        self.var_of_idx = {i: v for v, i in id_to_idx.items()}

        self.in_tree = torch.zeros(C, dtype=torch.bool)
        for i in self.path_of:
            self.in_tree[i] = True

        self.parent = torch.full((C,), -1, dtype=torch.long)
        self.depth = torch.zeros(C, dtype=torch.long)
        self.ancestors = {i: [] for i in range(C)}
        for i, p in self.path_of.items():
            parts = p.split('_')
            self.depth[i] = len(parts) - 1        # the unnamed root is depth 0
            anc = []
            for cut in range(1, len(parts)):      # every strict prefix, root-first
                j = self.idx_of_path.get('_'.join(parts[:cut]))
                if j is not None:
                    anc.append(j)
            self.ancestors[i] = anc
            if anc:
                self.parent[i] = anc[-1]

        self.children = {i: [] for i in range(C)}
        for i in self.path_of:
            par = int(self.parent[i])
            if par >= 0:
                self.children[par].append(i)
        # Top-level nodes hang off an unnamed virtual root (`template_name` carries no id).
        self.roots = [i for i in self.path_of if int(self.parent[i]) < 0]

        # anc_mask[d, a] is True iff a is a strict ancestor of d.
        self.anc_mask = torch.zeros(C, C, dtype=torch.bool)
        for i, anc in self.ancestors.items():
            for a in anc:
                self.anc_mask[i, a] = True

        self.is_internal = torch.zeros(C, dtype=torch.bool)
        for i in self.path_of:
            if self.children[i]:
                self.is_internal[i] = True

        self.ic = None            # filled by fit_information_content()
        self.node_prob = None

    # derived gold
    def closure(self, idx):
        """Ancestors + self, root-first. The derived gold set for one leaf label."""
        return self.ancestors[int(idx)] + [int(idx)]


    def is_ancestor_of(self, a, d):
        return bool(self.anc_mask[int(d), int(a)])


    # specificity
    def fit_information_content(self, gold_idx_counts):
        """Fit P(node) on train gold counts; IC = -log2 P.

        `gold_idx_counts`: Counter/dict of {class_idx: n gold labels}. Counts go over the
        ancestor closure, so an internal node accumulates its descendants' labels and P
        never decreases toward the root (IC never increases).
        """
        C = self.num_classes
        cnt = torch.zeros(C, dtype=torch.double)
        total = 0
        for idx, n in dict(gold_idx_counts).items():
            idx = int(idx)
            if idx == self.outside_idx or not bool(self.in_tree[idx]):
                continue
            total += n
            for c in self.closure(idx):
                cnt[c] += n
        if total == 0:
            raise ValueError('no in-tree gold labels: cannot fit information content')

        # Add-one on the counts. Giving unseen nodes IC 0 would break monotonicity: a rare
        # class with no train gold would score 0 bits under a well-supported parent, so
        # climbing would look like a gain in specificity. Clamping to 1 treats an unseen
        # class as at most as likely as one seen once, and p stays monotone because a
        # parent's count sums its subtree. p no longer sums to 1; IC is only compared.
        raw = cnt.clone()                       # before the clamp, to find dead nodes
        cnt = cnt.clamp(min=1.0)
        p = (cnt / total).clamp(min=1e-12, max=1.0)
        self.node_prob = p.float()
        ic = -torch.log2(p)
        ic[~self.in_tree] = 0.0

        # Dead subtrees: a node with no gold anywhere below it gets cnt=1 from the clamp,
        # so IC = log2(total), the maximum in the space. That happens with `--exclude-vids`
        # and with labelable classes that have no gold, and a prediction on a node that can
        # never be correct would then look like the most specific one. A dead node takes
        # the IC of its nearest supported ancestor instead. Its descendants are dead too,
        # so monotonicity holds and climbing out of a dead subtree is neutral.
        self.has_support = (raw > 0) & self.in_tree
        n_dead = int((~self.has_support & self.in_tree).sum())
        if n_dead:
            for i in range(C):
                if not bool(self.in_tree[i]) or bool(self.has_support[i]):
                    continue
                a = int(self.parent[i])
                while a >= 0 and not bool(self.has_support[a]):
                    a = int(self.parent[a])
                ic[i] = ic[a] if a >= 0 else 0.0
        self.n_dead_nodes = n_dead
        self.ic = ic.float()

        # Sanity: IC must never increase as you climb toward the root.
        bad = [(i, int(self.parent[i])) for i in self.path_of
               if int(self.parent[i]) >= 0
               and self.ic[i] < self.ic[int(self.parent[i])] - 1e-4]
        assert not bad, f"IC increases toward the root for {len(bad)} nodes: {bad[:5]}"

        # A dead node must not out-score every live one.
        if n_dead:
            live = self.ic[self.has_support]
            dead = self.ic[~self.has_support & self.in_tree]
            assert float(dead.max()) <= float(live.max()) + 1e-4, (
                f"a zero-support node scores {float(dead.max()):.2f} bits against a live "
                f"maximum of {float(live.max()):.2f} -- the dead-subtree fix did not hold")
        return self.ic


    def summary(self):
        n_leaf = int((self.in_tree & ~self.is_internal).sum())
        return (f"Hierarchy: {int(self.in_tree.sum())} nodes in tree "
                f"({n_leaf} leaf / {int(self.is_internal.sum())} internal), "
                f"{len(self.roots)} top-level, "
                f"max depth {int(self.depth.max())}, outside_idx={self.outside_idx}")


def gold_counts_from_dataset(ds):
    """{class_idx: n} over a JointDataset's parsed samples (leaf labels as annotated)."""
    c = Counter()
    for s in ds.samples:
        for (_a, _b, var_id) in s['spans']:
            i = ds.id_to_idx.get(var_id)
            if i is not None:
                c[i] += 1
    return c


def build_from_dataset(ds, outside_idx, num_classes=None):
    h = Hierarchy(ds.label_dict, ds.id_to_idx, outside_idx, num_classes)
    h.fit_information_content(gold_counts_from_dataset(ds))
    return h
