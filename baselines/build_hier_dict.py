# -*- coding: utf-8 -*-
"""Build the extended class space: labelable fields plus structural (section/group) nodes.

`build_label_dict.py` drops `section`/`group` nodes, which is right for the leaf task, but
then most fields have no father with a class index (in the mama schema only 43 of 210 have
a field parent, e.g. 301 `Tipo Histologico` over 30101..30107). Keeping the 35 structural
nodes gives every class a father the model can emit. They have no direct gold; their
support comes through the closure (see `ancestor_gold.py`).

`JointDataset` sorts ids as integers, and structural ids are small (1, 2, 3, 203, ...), so
they shift the leaf indices: compare the two spaces by var_id, never by index. The remap
goes to `<out>_remap.json`, and parents/depths/node kinds to `<out>_meta.json`.

    python baselines/build_hier_dict.py schemas/tree_mama.json tree_dict_hier.json
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import sys
from collections import Counter

from build_label_dict import walk


def build(tree_path, out_path, base_dict_path='spaces/mama/tree_dict_mama.json'):
    with open(tree_path, encoding='utf-8') as f:
        tree = json.load(f)

    rows = [r for r in walk(tree) if r['id'] is not None]

    # Same checks as build_label_dict: duplicates would go unnoticed further down.
    ids = [r['id'] for r in rows]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    assert not dupes, f"duplicate ids in tree: {dupes[:20]}"

    mapping = {str(r['id']): '_'.join(r['path']) for r in rows}
    assert len(mapping) == len(rows), 'id collision after str() coercion'

    path_dupes = [v for v, c in Counter(mapping.values()).items() if c > 1]
    assert not path_dupes, (
        f"{len(path_dupes)} duplicate path strings: {path_dupes[:5]}. Ancestry here is "
        f"derived from path PREFIXES, so two nodes sharing a path would make the parent "
        f"of one the parent of both.")

    ordered = dict(sorted(mapping.items(), key=lambda kv: int(kv[0])))

    # Sidecar with what a flat id->path map loses: parent, depth, node kind.
    parent_of = {}
    for r in rows:
        p = r['path']
        parent_path = '_'.join(p[:-1])
        parent_of[str(r['id'])] = None
        for vid, vpath in mapping.items():
            if vpath == parent_path and vid != str(r['id']):
                parent_of[str(r['id'])] = vid
                break

    meta = {}
    for r in rows:
        vid = str(r['id'])
        meta[vid] = {
            'name': r['name'],
            'type': r['type'],
            'depth': len(r['path']) - 1,          # root (template_name) is depth 0
            'parent': parent_of[vid],
            # section/group: no gold of its own, reachable only as an abstention target.
            'structural': not r['is_leaf'],
            # in the leaves-only dict, so gold can name it directly. Class parents are
            # annotatable and also have children.
            'annotatable': r['is_leaf'],
            'n_child_nodes': 0,
        }
    for vid, m in meta.items():
        par = m['parent']
        if par is not None:
            meta[par]['n_child_nodes'] += 1

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(ordered, f, indent=4, ensure_ascii=False)
    meta_path = out_path.replace('.json', '_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    # Report, and the var_id -> index remap.
    n_struct = sum(1 for m in meta.values() if m['structural'])
    n_class = len(ordered) - n_struct
    print(f"tree        : {tree_path}")
    print(f"entries     : {len(ordered)}  ({n_class} labelable + {n_struct} structural)")
    print(f"  + Outside -> num_classes = {len(ordered) + 1}   (--num-entities {len(ordered)})")
    print(f"structural types : "
          f"{dict(Counter(m['type'] for m in meta.values() if m['structural']))}")
    print(f"depth (labelable): "
          f"{dict(sorted(Counter(m['depth'] for m in meta.values() if not m['structural']).items()))}")
    print(f"depth (structural): "
          f"{dict(sorted(Counter(m['depth'] for m in meta.values() if m['structural']).items()))}")

    orphans = [v for v, m in meta.items() if m['parent'] is None]
    print(f"top-level nodes (parent = the unnamed root): {len(orphans)}")
    no_father = [v for v, m in meta.items()
                 if m['parent'] is None and not m['structural']]
    assert not no_father, (
        f"{len(no_father)} labelable classes have no father even in the extended space: "
        f"{no_father[:10]}. Fallback would be undefined for them.")
    print("every labelable class now has a father  OK")

    # Every labelable class must still be there, with the same path.
    try:
        with open(base_dict_path, encoding='utf-8') as f:
            base = json.load(f)
    except FileNotFoundError:
        print(f"WARN: {base_dict_path} not found -- skipping the survival check")
        base = {}
    if base:
        missing = [k for k in base if k not in ordered]
        assert not missing, f"lost {len(missing)} original var_ids: {missing[:10]}"
        changed = [k for k in base if base[k] != ordered[k]]
        assert not changed, f"{len(changed)} original paths changed: {changed[:5]}"
        print(f"all {len(base)} original var_ids present, paths identical  OK")

        base_idx = {s: i for i, s in enumerate(sorted(base, key=int))}
        hier_idx = {s: i for i, s in enumerate(sorted(ordered, key=int))}
        moved = sum(1 for k in base if base_idx[k] != hier_idx[k])
        print(f"\nINDEX REMAP: {moved}/{len(base)} original classes changed index.")
        print("  -> compare extended-space and labelable-space results BY var_id ONLY.")
        remap = {k: {'idx_206': base_idx[k], 'idx_241': hier_idx[k]} for k in base}
        remap_path = out_path.replace('.json', '_remap.json')
        with open(remap_path, 'w', encoding='utf-8') as f:
            json.dump(remap, f, indent=2)
        print(f"  written: {remap_path}")
        for k in list(base)[:5]:
            print(f"    {k:<8} {base_idx[k]:>4} -> {hier_idx[k]:>4}  "
                  f"{base[k].split('_')[-1][:40]}")

    print(f"\nwritten     : {out_path}")
    print(f"written     : {meta_path}")
    return ordered, meta


if __name__ == '__main__':
    tp = sys.argv[1] if len(sys.argv) > 1 else 'schemas/tree_mama.json'
    op = sys.argv[2] if len(sys.argv) > 2 else 'tree_dict_hier.json'
    build(tp, op)
