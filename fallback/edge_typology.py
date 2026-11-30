# -*- coding: utf-8 -*-
"""
fallback/edge_typology.py
Classify every parent->child edge of the schema by kind, from the schema alone.

Edges under a section/group are `container` (the parent is never gold). Edges between
labelable classes are `specify_other` ("Otro (especificar)" text fields), `comment`,
`exact_value_of` (a number under a binned category) or `refinement`. `schema_verdict` is
'inadmissible' for the first three and 'undetermined' otherwise; admissibility.py makes the
final call with the label statistics from edge_stats.py.

    python fallback/edge_typology.py --json-out edge_types.json   # defaults: schemas/tree_mama.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

# --- populations ------------------------------------------------------------------
STRUCTURAL_TYPES = ('section', 'group')

# --- class-edge kinds, in priority order ------------------------------------------
SPECIFY_OTHER = 'specify_other'
COMMENT = 'comment'
EXACT_VALUE_OF = 'exact_value_of'
REFINEMENT = 'refinement'
CONTAINER = 'container'

# kinds the schema alone marks inadmissible; the others are left to the labels
INADMISSIBLE_KINDS = (SPECIFY_OTHER, COMMENT, EXACT_VALUE_OF)

_COMMENT_RE = re.compile(r'^(comentario|explicacion|hallazgos adicionales)\b')

# Verb/noun forms only: the stem `especific` would also match "Patron Morfologico
# Especifico", which is a refinement, not an "Otro, especificar" field.
_SPECIFY_RE = re.compile(r'especificar|especificacion|^otro\b|^otra\b')
_OPT_ESCAPE_RE = re.compile(r'\botro\b|especificar')

# An "Otro (especificar)" option on the parent is not enough on its own (`408 -> 40802
# Extension CLIS` is a real attribute): the child name must match _SPECIFY_RE or be
# near-identical to one of the parent's options. difflib scores unrelated long Spanish
# strings around 0.7, so only near-identity counts.
_OPT_RATIO_MIN = 0.90


def strip_acc(s):
    """Lowercase and drop diacritics. 'Explicación' and 'Explicacion' must match."""
    s = unicodedata.normalize('NFKD', str(s))
    return ''.join(c for c in s if not unicodedata.combining(c)).lower().strip()


def _kids(node):
    """Direct children: sections use `fields`, other nodes `children` (merged, as in
    build_label_dict.py)."""
    return list(node.get('fields') or []) + list(node.get('children') or [])


def load_tree(path):
    """Schema tree -> ({var_id: node}, {child_id: parent_id}, root_name).

    Node dicts are returned as they are in the schema. The root has `template_name` and
    no id, so it is not a node.
    """
    raw = json.load(open(path, encoding='utf-8'))
    nodes, parent_of = {}, {}

    def walk(n, parent_id):
        vid = str(n['id'])
        if vid in nodes:
            raise ValueError(f"duplicate id {vid} in {path}")
        nodes[vid] = n
        parent_of[vid] = parent_id
        for c in _kids(n):
            walk(c, vid)

    for top in _kids(raw):
        walk(top, None)
    return nodes, parent_of, raw.get('template_name', '')


def _best_option_match(child_name, parent_options):
    """(best_ratio, best_option) between the child's name and the parent's options.

    E.g. for `402 -> 40201` the child's name is identical to one of the parent's options.
    The ratio is stored as evidence on every edge; the caller applies the threshold.
    """
    if not parent_options:
        return 0.0, None
    cn = strip_acc(child_name)
    best, best_opt = 0.0, None
    for opt in parent_options:
        r = difflib.SequenceMatcher(None, cn, strip_acc(opt)).ratio()
        if r > best:
            best, best_opt = r, str(opt)
    return round(best, 4), best_opt


def classify_class_edge(parent, child):
    """(kind, evidence, confidence) for an edge whose parent is itself labelable.

    Comment is checked before specify_other, otherwise a name like
    'Explicacion "No puede determinarse Necrosis CDIS"' would be taken as specify_other.
    """
    c_name = str(child.get('name', ''))
    c_type = str(child.get('type', ''))
    p_opts = parent.get('options') or []
    ratio, opt = _best_option_match(c_name, p_opts)
    opt_escape = next((str(o) for o in p_opts if _OPT_ESCAPE_RE.search(strip_acc(o))), None)

    ev = {
        'child_type': c_type,
        'parent_n_options': len(p_opts),
        'parent_escape_option': opt_escape,
        'name_option_ratio': ratio,
        'name_option_best': opt,
    }

    if _COMMENT_RE.match(strip_acc(c_name)):
        return COMMENT, ev, 'high'

    name_sig = bool(_SPECIFY_RE.search(strip_acc(c_name)))
    opt_sig = opt_escape is not None
    # the parent has an escape option and the child name is nearly one of its options
    near_opt = opt_sig and ratio >= _OPT_RATIO_MIN
    if c_type == 'text' and (name_sig or near_opt):
        # Which check matched; counted in the summary so a check that never fires shows up.
        ev['rule_path'] = ('both' if (name_sig and near_opt)
                           else 'name' if name_sig else 'near_option')
        return SPECIFY_OTHER, ev, ('high' if (name_sig and opt_sig) else 'medium')

    if c_type == 'number' and p_opts:
        # The parent holds a category and the child the magnitude, e.g. `80403 Calificador
        # de distancia` ("Distancia exacta", "Menor de", "Mayor de") and `8040301`, the mm value.
        return EXACT_VALUE_OF, ev, 'high'

    return REFINEMENT, ev, 'low'


def sibling_homogeneity(children):
    """Schema-side prior for a structural parent: are its children the same kind of thing?

    E.g. six `mm` distances under `80207 Distancias individuales por margen` are homogeneous;
    `702 Receptor Estrogeno` mixes a coded status, a number and a range. Returns type and
    unit purity and their product, all in [0, 1]; `unit_purity` is 1.0 when no child has a unit.
    """
    n = len(children)
    if n == 0:
        return {'n_children': 0, 'type_purity': 0.0, 'unit_purity': 0.0, 'homogeneity': 0.0,
                'types': {}, 'units': {}}
    types = Counter(str(c.get('type', '')) for c in children)
    units = Counter(str(c['unit']) for c in children if c.get('unit'))
    type_purity = max(types.values()) / n
    unit_purity = (max(units.values()) / sum(units.values())) if units else 1.0
    return {
        'n_children': n,
        'type_purity': round(type_purity, 4),
        'unit_purity': round(unit_purity, 4),
        'homogeneity': round(type_purity * unit_purity, 4),
        'types': dict(types),
        'units': dict(units),
    }


def build_edge_types(tree_path, meta_path=None):
    """-> (rows, summary). One row per parent->child edge."""
    nodes, parent_of, root_name = load_tree(tree_path)

    meta = {}
    if meta_path and Path(meta_path).exists():
        meta = json.load(open(meta_path, encoding='utf-8'))

    homog_cache = {}
    rows = []
    for vid, node in nodes.items():
        pid = parent_of[vid]
        if pid is None:
            continue  # a top-level section: no incoming edge
        parent = nodes[pid]
        p_type = str(parent.get('type', ''))
        structural_parent = p_type in STRUCTURAL_TYPES

        if structural_parent:
            if pid not in homog_cache:
                homog_cache[pid] = sibling_homogeneity(_kids(parent))
            h = homog_cache[pid]
            kind, ev, conf = CONTAINER, dict(h), 'high'
            # The schema cannot tell whether a container edge is a valid coarsening:
            # homogeneity is only a prior, the labels (disjunctiveness) settle it.
            verdict, prior = 'undetermined', h['homogeneity']
        else:
            kind, ev, conf = classify_class_edge(parent, node)
            verdict = 'inadmissible' if kind in INADMISSIBLE_KINDS else 'undetermined'
            prior = 0.0 if verdict == 'inadmissible' else None

        row = {
            'parent': pid,
            'child': vid,
            'parent_name': str(parent.get('name', '')),
            'child_name': str(node.get('name', '')),
            'parent_type': p_type,
            'population': 'structural' if structural_parent else 'class',
            'kind': kind,
            'schema_verdict': verdict,
            'schema_prior': prior,
            'confidence': conf,
            'evidence': ev,
        }
        if meta:
            m = meta.get(vid, {})
            row['child_annotatable'] = m.get('annotatable')
            row['child_depth'] = m.get('depth')
        rows.append(row)

    rows.sort(key=lambda r: (r['population'], r['kind'], int(r['parent']), int(r['child'])))

    summary = {
        'root': root_name,
        'n_nodes': len(nodes),
        'n_edges': len(rows),
        'by_population': dict(Counter(r['population'] for r in rows)),
        'by_kind': dict(Counter(r['kind'] for r in rows)),
        'by_verdict': dict(Counter(r['schema_verdict'] for r in rows)),
        'by_confidence': dict(Counter(r['confidence'] for r in rows)),
        'n_structural_parents': len(homog_cache),
        # per-check counts for specify_other; a check missing here never fired on this schema.
        'specify_other_rule_paths': dict(Counter(
            r['evidence'].get('rule_path', '?') for r in rows if r['kind'] == SPECIFY_OTHER)),
    }
    return rows, summary


def format_report(rows, summary):
    out = [f"edge typology over {summary['n_nodes']} nodes -> {summary['n_edges']} edges",
           f"  populations : {summary['by_population']}",
           f"  kinds       : {summary['by_kind']}",
           f"  verdicts    : {summary['by_verdict']}",
           f"  confidence  : {summary['by_confidence']}",
           f"  specify_other rule paths: {summary['specify_other_rule_paths']}"
           f"   <- a 0 means that rule is inert on this schema",
           '']

    cls = [r for r in rows if r['population'] == 'class']
    out.append(f"CLASS->CLASS edges ({len(cls)}) -- parent is itself labelable")
    for kind in (SPECIFY_OTHER, COMMENT, EXACT_VALUE_OF, REFINEMENT):
        sel = [r for r in cls if r['kind'] == kind]
        if not sel:
            continue
        verdict = 'INADMISSIBLE' if kind in INADMISSIBLE_KINDS else 'needs label evidence'
        out.append(f"  [{kind}] {len(sel)}  ({verdict})")
        for r in sel:
            ratio = r['evidence'].get('name_option_ratio', 0.0)
            out.append(f"    {r['parent']:>7} -> {r['child']:<9} "
                       f"{r['child_name'][:44]:<44} ratio={ratio:.2f} ({r['confidence']})")
    out.append('')

    st = [r for r in rows if r['population'] == 'structural']
    seen = {}
    for r in st:
        seen.setdefault(r['parent'], r)
    out.append(f"STRUCTURAL edges ({len(st)}) over {len(seen)} container parents"
               f" -- parent is NEVER gold, so co-location cannot exist")
    out.append(f"{'parent':>7}  {'n':>3} {'typeP':>6} {'unitP':>6} {'homog':>6}  name")
    for pid, r in sorted(seen.items(), key=lambda kv: -kv[1]['evidence']['homogeneity']):
        e = r['evidence']
        out.append(f"{pid:>7}  {e['n_children']:>3} {e['type_purity']:>6.2f} "
                   f"{e['unit_purity']:>6.2f} {e['homogeneity']:>6.2f}  "
                   f"{r['parent_name'][:40]}")
    out.append("  (homogeneity is a PRIOR only -- disjunctiveness from edge_stats.py decides)")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[2])
    ap.add_argument('--tree', default='schemas/tree_mama.json')
    ap.add_argument('--meta', default='spaces/mama/tree_dict_hier_mama_meta.json')
    ap.add_argument('--json-out', default='edge_types.json',
                    help='NEW file. Never overwrites a schema input.')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    rows, summary = build_edge_types(a.tree, a.meta)
    if not a.quiet:
        print(format_report(rows, summary))

    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.json_out, 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'edges': rows}, f, ensure_ascii=False, indent=1)
        print(f"\nwrote {a.json_out}  ({len(rows)} edges)")


if __name__ == '__main__':
    main()
