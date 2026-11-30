# -*- coding: utf-8 -*-
"""Natural-language text per class, for the label-encoder head (`--head label_enc`).

Only a handful of classes in `schemas/tree_mama.json` have a `description`, so the text
is built from what the classes do have: the full path (siblings share a prefix), the unit
when there is one, and the option list. Options matter most: they are the only place the
values of a field are written down, which is what separates e.g. `Estado RE` from
`Estado RP`. A description is appended when present.

The path goes first so it survives tokenizer truncation. Options are capped at
`max_options` (`Tipo Histologico` has 31, the median is 5), and texts that still go over
the token budget are counted and reported.
"""
from __future__ import annotations

import json

CHILD_KEYS = ("fields", "children")


def _kids(node):
    out = []
    for k in CHILD_KEYS:
        v = node.get(k)
        if v:
            out.extend(v)
    return out


def build_label_texts(tree_path, label_dict, max_options=8, include_options=True,
                      include_unit=True, drop_root=True):
    """({var_id: text} for every class in `label_dict`, counts of what was included).

    Tree nodes are keyed by full path, not by leaf name: some leaf names repeat ("Tasa
    Mitotica" under both Filoides and Nottingham) and would otherwise get the same text.

    `drop_root=True` strips `template_name` from the rendered path. It is the same 15
    tokens on every class and dominates a mean-pooled vector: with BETO, the mean cosine
    gap between siblings and cross-family pairs goes from 0.074 with the root to 0.144
    without it. Leaf names alone give a similar gap but lose the ancestry signal.
    """
    with open(tree_path, encoding='utf-8') as f:
        tree = json.load(f)

    by_path = {}
    root = tree.get('template_name', '')
    # Stripped from the rendered text only; `by_path` keeps full paths to match label_dict.
    _strip = (root + '_') if (drop_root and root) else None

    def rec(node, prefix):
        path = prefix + [node.get('name', '?')]
        if node.get('id') is not None:
            by_path['_'.join(path)] = node
        for k in _kids(node):
            rec(k, path)

    for top in _kids(tree):
        rec(top, [root] if root else [])

    texts, stats = {}, {'options': 0, 'unit': 0, 'truncated': 0, 'path_only': 0}
    for var_id, path in label_dict.items():
        node = by_path.get(path)
        shown = path[len(_strip):] if (_strip and path.startswith(_strip)) else path
        if node is None:
            # No tree node: the path alone is still better than a zero vector.
            texts[var_id] = shown.replace('_', ' > ')
            stats['path_only'] += 1
            continue

        # Path first: it carries the hierarchy and must survive truncation.
        parts = [shown.replace('_', ' > ')]

        if include_unit and node.get('unit'):
            parts.append(f"unidad: {node['unit']}")
            stats['unit'] += 1

        opts = [str(o).strip() for o in (node.get('options') or []) if str(o).strip()]
        if include_options and opts:
            if len(opts) > max_options:
                stats['truncated'] += 1
                opts = opts[:max_options]
            parts.append("opciones: " + "; ".join(opts))
            stats['options'] += 1

        desc = str(node.get('description', '') or '').strip()
        if desc:
            parts.append(desc)

        texts[var_id] = ". ".join(parts)

    return texts, stats


def _beto_encode(texts, tok, enc, device, max_length: int = 64):
    """Masked mean-pool + L2-normalize with BETO."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        embs = torch.zeros(len(texts), enc.config.hidden_size)
        bs = 64
        for s in range(0, len(texts), bs):
            batch = texts[s:s + bs]
            t = tok(batch, padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt").to(device)
            out = enc(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1).float()
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1e-9)
            embs[s:s + bs] = F.normalize(pooled, dim=-1).cpu()
    return embs


def build_label_emb(tree_path, label_dict, id_to_idx, num_classes, model_name, device,
                    max_options=8, max_length=96):
    """[num_classes, H] L2-normalised label vectors, row-aligned to class index.

    Rows for Outside and for any class not in `label_dict` stay zero and are marked in
    the returned mask, so a caller can tell "no text" from "text that embedded near zero".

    Pools with `_beto_encode` (masked mean-pool + L2).
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    texts, stats = build_label_texts(tree_path, label_dict, max_options=max_options)

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    enc = AutoModel.from_pretrained(model_name).to(device).eval()
    H = enc.config.hidden_size

    ids = [v for v in label_dict if v in id_to_idx]
    flat = [texts[v] for v in ids]
    embs = _beto_encode(flat, tok, enc, device, max_length=max_length)
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = torch.zeros(num_classes, H)
    mask = torch.zeros(num_classes, dtype=torch.bool)
    for v, e in zip(ids, embs):
        out[id_to_idx[v]] = e
        mask[id_to_idx[v]] = True

    # Report texts over the token budget: truncation cuts the end of the option list.
    n_over = sum(1 for t in flat if len(tok(t)['input_ids']) > max_length)
    print(f"   label text: {len(flat)} classes  "
          f"(options {stats['options']}, unit {stats['unit']}, "
          f"path-only {stats['path_only']}, option-list capped {stats['truncated']})")
    if n_over:
        print(f"   ⚠ {n_over} label texts exceed max_length={max_length} and are "
              f"truncated; the path is first so the hierarchy survives")
    return out, mask, texts
