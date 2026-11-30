# -*- coding: utf-8 -*-
"""
fallback/edge_stats.py

Label statistics for fallback admissibility, from one pass over the training split.
Class->class edges get the co-location P(parent | child) on the same offsets (high means
the parent is a companion field on the span, not a coarser answer), plus the same-note rate
and their ratio (lift). Structural parents, which are never gold, get disjunctiveness: the
fraction of offsets in their subtree that carry exactly one fact. Offsets are character
offsets compared exactly, as in multilabel_pairs_*.json; everything is keyed by var_id.

    python fallback/edge_stats.py --data train.json --json-out edge_stats.json   # defaults: spaces/mama/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)



# --------------------------------------------------------------------------- corpus
def note_paths(specs):
    """Expand a directory, a split file (JSON list of note paths) or a single note."""
    out = []
    for s in specs:
        if os.path.isdir(s):
            out += sorted(os.path.join(s, f) for f in os.listdir(s) if f.endswith('.json'))
            continue
        with open(s, encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            out += [str(p) for p in data]
        else:
            out.append(s)
    return out


def iter_notes(paths, progress_every=5000):
    n_bad = 0
    for i, p in enumerate(paths, 1):
        try:
            with open(p, encoding='utf-8') as f:
                yield json.load(f)
        except (OSError, json.JSONDecodeError):
            n_bad += 1
            continue
        if progress_every and i % progress_every == 0:
            print(f"    ...{i}/{len(paths)} notes", file=sys.stderr)
    if n_bad:
        # report it: silently dropped notes would look like a smaller corpus
        print(f"  WARNING: {n_bad} notes unreadable and skipped", file=sys.stderr)


# --------------------------------------------------------------------------- hierarchy
def load_hierarchy(meta_path):
    """-> (meta, parent_of, children_of, structural, annotatable, anc_structural).

    `anc_structural[vid]` lists every structural ancestor of vid, so a field under group 702
    in section 7 counts towards the disjunctiveness of both.
    """
    meta = json.load(open(meta_path, encoding='utf-8'))
    parent_of, children_of = {}, defaultdict(list)
    for vid, m in meta.items():
        p = m.get('parent')
        p = None if p in (None, '', 'None') else str(p)
        parent_of[vid] = p
        if p is not None:
            children_of[p].append(vid)

    structural = {v for v, m in meta.items() if m.get('structural')}
    annotatable = {v for v, m in meta.items() if m.get('annotatable')}

    anc_structural = {}
    for vid in meta:
        anc, cur = [], parent_of.get(vid)
        while cur is not None:
            if cur in structural:
                anc.append(cur)
            cur = parent_of.get(cur)
        anc_structural[vid] = anc
    return meta, parent_of, dict(children_of), structural, annotatable, anc_structural


def load_derivable(path):
    """Symmetric set of (a, b) pairs that encode the same fact.

    E.g. in derivation_map_*.json `70203 Rango porcentaje RE` is a fixed bucket of `70202
    Porcentaje células positivas RE`, so a span carrying both carries one fact. The map is
    built from the schema, not from labelled data.
    """
    der = set()
    if not path or not Path(path).exists():
        return der
    for v in json.load(open(path, encoding='utf-8')).values():
        a, b = str(v['source']), str(v['derived'])
        der.add((a, b))
        der.add((b, a))
    return der


def n_facts(vids, derivable):
    """Number of distinct facts in a set of co-located classes.

    Union-find joining classes linked by a derivation; without derivations it is len(vids).
    """
    if not derivable or len(vids) < 2:
        return len(vids)
    vids = list(vids)
    up = {v: v for v in vids}

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for i, a in enumerate(vids):
        for b in vids[i + 1:]:
            if (a, b) in derivable:
                up[find(a)] = find(b)
    return len({find(v) for v in vids})


def annotatable_descendants(root, children_of, annotatable):
    out, stack = set(), list(children_of.get(root, []))
    while stack:
        v = stack.pop()
        if v in annotatable:
            out.add(v)
        stack.extend(children_of.get(v, []))
    return out


# --------------------------------------------------------------------------- the pass
def accumulate(paths, valid, exclude, anc_structural, progress_every=5000, derivable=None):
    """One pass. Returns every counter downstream statistics need."""
    exclude = set(exclude or ())
    derivable = derivable or set()
    st = {
        'n_off': Counter(),        # vid -> # distinct offsets carrying it
        'co': Counter(),           # (a,b) -> # offsets carrying both
        'n_note': Counter(),       # vid -> # notes containing it anywhere
        'note_co': Counter(),      # (a,b) -> # notes containing both anywhere
        'fam_occ': Counter(),      # structural G -> # offsets with >=1 annotatable desc
        'fam_solo': Counter(),     # G -> # offsets with exactly one descendant (raw)
        'fam_solo_eff': Counter(), # G -> # offsets with exactly one fact (derivables merged)
        'fam_hist': defaultdict(Counter),      # G -> {k labels: #offsets}
        'fam_hist_eff': defaultdict(Counter),  # G -> {k facts:  #offsets}
        'n_notes': 0, 'n_labels_kept': 0, 'n_labels_seen': 0,
        'n_offsets': 0, 'n_excluded': 0, 'n_not_in_dict': 0, 'n_no_start': 0,
    }

    for note in iter_notes(paths, progress_every):
        st['n_notes'] += 1
        by_off = defaultdict(set)
        in_note = set()
        for lab in note.get('labels', []):
            st['n_labels_seen'] += 1
            # same filter as multilabel_pairs_*.json: only a missing start is skipped
            if lab.get('start') is None:
                st['n_no_start'] += 1
                continue
            vid = str(lab.get('variable_id'))
            if vid not in valid:
                st['n_not_in_dict'] += 1
                continue
            if vid in exclude:
                st['n_excluded'] += 1
                continue
            by_off[(str(lab['start']), str(lab['end']))].add(vid)
            in_note.add(vid)
            st['n_labels_kept'] += 1

        for vids in by_off.values():
            st['n_offsets'] += 1
            for v in vids:
                st['n_off'][v] += 1
            for x in vids:
                for y in vids:
                    if x != y:
                        st['co'][(x, y)] += 1
            # structural side: which of G's annotatable descendants sit on this offset.
            # Kept as sets to count both labels and distinct facts (n_facts).
            fam = defaultdict(set)
            for v in vids:
                for g in anc_structural.get(v, ()):
                    fam[g].add(v)
            for g, members in fam.items():
                k = len(members)
                k_eff = n_facts(members, derivable)
                st['fam_occ'][g] += 1
                st['fam_hist'][g][k] += 1
                st['fam_hist_eff'][g][k_eff] += 1
                if k == 1:
                    st['fam_solo'][g] += 1
                if k_eff == 1:
                    st['fam_solo_eff'][g] += 1

        for v in in_note:
            st['n_note'][v] += 1
        for x in in_note:
            for y in in_note:
                if x != y:
                    st['note_co'][(x, y)] += 1
    return st


# --------------------------------------------------------------------------- rows
def _rate(num, den):
    return (num / den) if den else 0.0


def class_edge_rows(edges, st, meta):
    """One row per class->class edge: both directions plus the same-note rate."""
    rows = []
    for e in edges:
        p, c = e['parent'], e['child']
        n_p, n_c = st['n_off'][p], st['n_off'][c]
        co = st['co'][(p, c)]
        np_note, nc_note = st['n_note'][p], st['n_note'][c]
        co_note = st['note_co'][(p, c)]

        p_par_given_child = _rate(co, n_c)          # admissibility statistic
        p_note = _rate(co_note, nc_note)
        rows.append({
            'parent': p, 'child': c,
            'parent_name': e.get('parent_name', ''), 'child_name': e.get('child_name', ''),
            'schema_kind': e.get('kind'),
            'n_off_parent': n_p, 'n_off_child': n_c, 'n_same_off': co,
            'P_parent_given_child': round(p_par_given_child, 6),
            'P_child_given_parent': round(_rate(co, n_p), 6),
            'n_note_parent': np_note, 'n_note_child': nc_note, 'n_note_both': co_note,
            'P_note_parent_given_child': round(p_note, 6),
            # lift ~1 => same-offset-ness is coincidence of a busy note.
            'lift': round(p_par_given_child / p_note, 4) if p_note else None,
            'support': n_c,
        })
    rows.sort(key=lambda r: -r['P_parent_given_child'])
    return rows


def structural_rows(edges, st, children_of, annotatable, meta):
    """One row per structural parent: do its descendants compete for a span or share it?"""
    parents = sorted({e['parent'] for e in edges})
    rows = []
    for g in parents:
        desc = annotatable_descendants(g, children_of, annotatable)
        direct = [v for v in children_of.get(g, []) if v in annotatable]
        occ, solo = st['fam_occ'][g], st['fam_solo'][g]
        solo_eff = st['fam_solo_eff'][g]
        hist = dict(st['fam_hist'].get(g, {}))
        hist_eff = dict(st['fam_hist_eff'].get(g, {}))
        mean_k = (sum(k * n for k, n in hist.items()) / occ) if occ else 0.0
        rows.append({
            'parent': g,
            'parent_name': meta.get(g, {}).get('name', ''),
            'parent_type': meta.get(g, {}).get('type', ''),
            'n_annotatable_desc': len(desc),
            'n_direct_annotatable_children': len(direct),
            'n_off_any_desc': occ,
            'n_off_exactly_one': solo,
            # Structural admissibility statistic. None when nothing was observed (e.g. a
            # section holding only excluded classes): 0.0 would read as the worst score.
            'disjunctiveness': round(_rate(solo, occ), 6) if occ else None,
            # Effective: derivable co-labels (range plus exact value) merged into one fact,
            # so the annotation convention is not charged to the taxonomy.
            'n_off_exactly_one_fact': solo_eff,
            'disjunctiveness_effective': round(_rate(solo_eff, occ), 6) if occ else None,
            'mean_desc_per_offset': round(mean_k, 4) if occ else None,
            'k_hist': {str(k): v for k, v in sorted(hist.items())},
            'k_hist_effective': {str(k): v for k, v in sorted(hist_eff.items())},
            'support': occ,
        })
    # unobserved parents (None) sort last
    rows.sort(key=lambda r: (r['disjunctiveness_effective'] is None,
                             -(r['disjunctiveness_effective'] or 0.0)))
    return rows


# --------------------------------------------------------------------------- reproduce
def reproduce_partners(st, min_rate=0.25, min_support=20):
    """Rebuild a multilabel_pairs_*.json mapping from these counters.

    p -> {q: rate} for rate = P(q on the same offset | p) >= min_rate and support >= min_support.
    On the corpus the shipped file was fit on, a match checks the counting pass above.
    """
    partners = defaultdict(dict)
    for (p, q), c in st['co'].items():
        if st['n_off'][p] < min_support:
            continue
        rate = c / st['n_off'][p]
        if rate >= min_rate:
            partners[p][q] = round(rate, 4)
    return dict(partners)


def compare_partners(got, want):
    gk, wk = set(got), set(want)
    diffs = []
    for p in sorted(gk & wk):
        for q in sorted(set(got[p]) | set(want[p])):
            a, b = got[p].get(q), want[p].get(q)
            if a != b:
                diffs.append((p, q, a, b))
    return {
        'sources_only_got': sorted(gk - wk), 'sources_only_want': sorted(wk - gk),
        'n_pairs_got': sum(len(v) for v in got.values()),
        'n_pairs_want': sum(len(v) for v in want.values()),
        'value_diffs': diffs[:40], 'n_value_diffs': len(diffs),
        'identical': not diffs and gk == wk,
    }


# --------------------------------------------------------------------------- report
def format_report(cls_rows, st_rows, summary):
    o = [f"corpus: {summary['n_notes']} notes, {summary['n_labels_kept']} kept labels "
         f"on {summary['n_offsets']} distinct offsets"
         f"  (excluded {summary['n_excluded']}, not-in-dict {summary['n_not_in_dict']}, "
         f"no-start {summary['n_no_start']})", '']

    o.append("CLASS->CLASS edges  --  P(parent|child) HIGH means the parent is a COMPANION")
    o.append("                        field on the same span, i.e. NOT a fallback target.")
    o.append(f"{'P(par|ch)':>10} {'P(ch|par)':>10} {'note':>7} {'lift':>7} {'nCh':>7}  "
             f"{'schema kind':<15} edge")
    for r in cls_rows:
        lift = f"{r['lift']:.2f}" if r['lift'] is not None else '  -  '
        o.append(f"{r['P_parent_given_child']:>10.4f} {r['P_child_given_parent']:>10.4f} "
                 f"{r['P_note_parent_given_child']:>7.3f} {lift:>7} {r['n_off_child']:>7}  "
                 f"{str(r['schema_kind']):<15} {r['parent']}->{r['child']} "
                 f"{r['child_name'][:34]}")

    o += ['', "STRUCTURAL parents  --  disjunctiveness = P(exactly one descendant | any)",
          "                        LOW means the subtree CO-OCCURS on a span, so backing off",
          "                        collapses several answers rather than replacing one.",
          f"{'disj':>7} {'disjEff':>8} {'meanK':>7} {'nOff':>8} {'nDesc':>6}  parent"]
    for r in st_rows:
        dj = f"{r['disjunctiveness']:>7.4f}" if r['disjunctiveness'] is not None else '  n/a  '
        de = (f"{r['disjunctiveness_effective']:>8.4f}"
              if r['disjunctiveness_effective'] is not None else '   n/a  ')
        mk = f"{r['mean_desc_per_offset']:>7.3f}" if r['mean_desc_per_offset'] is not None else '   -   '
        o.append(f"{dj} {de} {mk} {r['n_off_any_desc']:>8} {r['n_annotatable_desc']:>6}  "
                 f"{r['parent']} {r['parent_name'][:44]}")
    o.append("  (disjEff merges derivable co-labels into one FACT: the raw column charges a")
    o.append("   group for the annotation convention, not for the taxonomy.)")
    o.append("  (n/a = never observed. NOT 0.0 -- absence of evidence is not a low score.)")
    return '\n'.join(o)


def main():
    ap = argparse.ArgumentParser(description='Label statistics for fallback admissibility.')
    ap.add_argument('--data', nargs='+', default=['train.json'],
                    help='split json(s) or a corpus directory. FIT ON TRAIN ONLY.')
    ap.add_argument('--dict-path', default='spaces/mama/tree_dict_mama.json')
    ap.add_argument('--meta', default='spaces/mama/tree_dict_hier_mama_meta.json')
    ap.add_argument('--edge-types', default='spaces/mama/edge_types_mama.json')
    ap.add_argument('--derivation-map', default='spaces/mama/derivation_map_mama.json',
                    help='schema-derived rules used to merge co-labels that are ONE fact')
    ap.add_argument('--exclude-vids', default='',
                    help='comma-separated var_ids to drop, e.g. 1201,1202,1301,1401. '
                         'Recorded in the output; run BOTH ways and report both.')
    ap.add_argument('--json-out', default='edge_stats.json')
    ap.add_argument('--reproduce', metavar='PAIRS_JSON', default=None,
                    help='rebuild this pairs file from the same counters and diff it')
    ap.add_argument('--min-rate', type=float, default=0.25)
    ap.add_argument('--min-support', type=int, default=20)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    label_dict = json.load(open(a.dict_path, encoding='utf-8'))
    valid = set(label_dict)
    exclude = [x for x in a.exclude_vids.split(',') if x.strip()]
    meta, parent_of, children_of, structural, annotatable, anc_struct = load_hierarchy(a.meta)

    et = json.load(open(a.edge_types, encoding='utf-8'))
    edges = et['edges']
    cls_edges = [e for e in edges if e['population'] == 'class']
    st_edges = [e for e in edges if e['population'] == 'structural']

    paths = note_paths(a.data)
    print(f"reading {len(paths)} notes from {a.data} ...", file=sys.stderr)
    derivable = load_derivable(a.derivation_map)
    print(f"  {len(derivable)//2} pares derivables desde {a.derivation_map}", file=sys.stderr)
    st = accumulate(paths, valid, exclude, anc_struct, derivable=derivable)

    summary = {k: st[k] for k in ('n_notes', 'n_labels_seen', 'n_labels_kept', 'n_offsets',
                                  'n_excluded', 'n_not_in_dict', 'n_no_start')}
    summary['data'] = list(a.data)
    summary['exclude_vids'] = exclude
    summary['derivation_map'] = a.derivation_map
    summary['n_derivable_pairs'] = len(derivable) // 2
    summary['n_classes_seen'] = len(st['n_off'])
    # A single-label decoder emits one class per offset, so it can reach at most
    # n_offsets / n_labels of the gold.
    summary['n_labels_beyond_first'] = st['n_labels_kept'] - st['n_offsets']
    summary['single_label_recall_ceiling'] = round(
        _rate(st['n_offsets'], st['n_labels_kept']), 6)

    cls_rows = class_edge_rows(cls_edges, st, meta)
    st_rows = structural_rows(st_edges, st, children_of, annotatable, meta)

    if not a.quiet:
        print(format_report(cls_rows, st_rows, summary))

    repro = None
    if a.reproduce:
        want = json.load(open(a.reproduce, encoding='utf-8'))
        got = reproduce_partners(st, a.min_rate, a.min_support)
        repro = compare_partners(got, want)
        print(f"\n[reproduce {a.reproduce} @ min_rate={a.min_rate} "
              f"min_support={a.min_support}]")
        print(f"  identical      : {repro['identical']}")
        print(f"  pairs got/want : {repro['n_pairs_got']} / {repro['n_pairs_want']}")
        print(f"  sources only in got : {len(repro['sources_only_got'])}"
              f"   only in want : {len(repro['sources_only_want'])}")
        print(f"  value diffs    : {repro['n_value_diffs']}")
        for p, q, g, w in repro['value_diffs'][:10]:
            print(f"    {p}->{q}: got {g}  want {w}")

    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.json_out, 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'class_edges': cls_rows,
                       'structural_parents': st_rows,
                       'node_offset_counts': dict(st['n_off']),
                       'reproduce': repro},
                      f, ensure_ascii=False, indent=1)
        print(f"\nwrote {a.json_out}")


if __name__ == '__main__':
    main()
