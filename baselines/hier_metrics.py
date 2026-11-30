# -*- coding: utf-8 -*-
"""Fallback-aware scoring, and a shared renderer for the severity block.

Each span falls in one of three tiers:

    exact     the prediction is the gold class
    fallback  the prediction is a true ancestor of the gold class (less specific, not wrong)
    wrong     neither

A descendant of the gold is not a fallback: predicting `30101 Patron Morfologico` when the
gold is `301 Tipo Histologico` asserts more than the evidence supports, so it is wrong.

`exact + fallback` alone is maximised by predicting a top-level node for everything, so it
is always reported with `specificity_bits` (mean -log2 P(node)), `mean_depth` and
`abstain_rate` (Deng et al. maximise information gain subject to an accuracy constraint).
`fb_columns` returns them together or marks the result invalid.

`abstain_rate` counts predictions on nodes with children. In the labelable space those are
mostly labelable classes such as `301`, not abstentions; in the extended space they also
include the structural nodes. The split is in `abstain_structural_rate` and
`internal_labelable_rate`, and `class_space` records which space a result comes from.
"""
from __future__ import annotations

import math


def fb_precision_numerator(used_hit, used_fb):
    """Numerador de la precisión de `+fallback`: etiquetas predichas distintas que
    sirvieron, sumadas sobre spans predichos.

    `used_hit` / `used_fb`: {(start, end): set de clases predichas} para el span. Una
    clase que satisface dos golds en el mismo span aparece en un solo set y cuenta una
    vez, así `n_pred_kept - tp` no puede salir negativo. El numerador del recall (golds
    cubiertos) se cuenta aparte. Está fuera de la clase para probarlo sin un modelo.
    """
    n = 0
    for k in set(used_hit) | set(used_fb):
        n += len(used_hit.get(k, set()) | used_fb.get(k, set()))
    return n


def tier(pred_set, gold, hier):
    """'exact' | 'fallback' | 'wrong' for one span.

    `pred_set` may hold several classes (multi-label decode); priority is
    exact > fallback > wrong, so a set containing the gold scores exact even if it also
    contains an ancestor.
    """
    if pred_set is None or len(pred_set) == 0:
        return 'wrong'
    g = int(gold)
    ps = [int(p) for p in pred_set]
    if g in ps:
        return 'exact'
    if any(hier.is_ancestor_of(p, g) for p in ps):
        return 'fallback'
    return 'wrong'


class FallbackScorer:
    """Accumulates the three tiers plus the specificity guards over an eval run."""

    def __init__(self, hier, labelable_idx=None):
        """`labelable_idx`: iterable con los índices de las clases etiquetables (las del esquema).

        Sin él, el desglose estructural/etiquetable sale NaN; `class_space` se emite igual
        con los conteos que se conocen.
        """
        self.h = hier
        self.labelable_idx = (set(int(i) for i in labelable_idx)
                              if labelable_idx is not None else None)
        self.n = 0
        self.n_exact = 0
        self.n_fallback = 0
        self.n_wrong = 0
        self.n_empty = 0
        self._bits = 0.0
        self._depth = 0
        self._n_pred = 0
        self.n_internal = 0
        # desglose de `n_internal`
        self.n_structural = 0          # predicciones sobre nodos no etiquetables
        self.n_internal_labelable = 0  # predicciones sobre nodos etiquetables con hijos
        # severity by gold depth: an error at depth 4 is not as grave as one at depth 2
        self.by_depth = {}

    def add(self, pred_set, gold):
        t = tier(pred_set, gold, self.h)
        self.n += 1
        setattr(self, f'n_{t}', getattr(self, f'n_{t}') + 1)
        if not pred_set:
            self.n_empty += 1
        d = int(self.h.depth[int(gold)])
        slot = self.by_depth.setdefault(d, {'n': 0, 'exact': 0, 'fallback': 0, 'wrong': 0})
        slot['n'] += 1
        slot[t] += 1
        for p in (pred_set or []):
            p = int(p)
            self._n_pred += 1
            self._depth += int(self.h.depth[p])
            if self.h.ic is not None:
                self._bits += float(self.h.ic[p])
            if bool(self.h.is_internal[p]):
                self.n_internal += 1
            if self.labelable_idx is not None:
                if p not in self.labelable_idx:
                    self.n_structural += 1
                elif bool(self.h.is_internal[p]):
                    self.n_internal_labelable += 1

    def class_space(self):
        """Metadatos del espacio de clases en que se midió.

        Los conteos llevan el prefijo `count_` para que el agregador de semillas, que
        multiplica las tasas por 100, los reconozca como conteos.
        """
        h = self.h
        n_tree = int(h.in_tree.sum())
        n_int = int(h.is_internal.sum())
        n_lab = len(self.labelable_idx) if self.labelable_idx is not None else None
        return {
            'count_classes': int(h.num_classes),          # etiquetables o extendido, Outside incluido
            'count_in_tree': n_tree,                      # etiquetables o extendido
            'count_internal': n_int,                      # en mama: 28 (etiquetables) o 63 (extendido)
            'count_labelable': n_lab,                     # nº de etiquetables, o None si no se pasó
            'count_structural': (n_tree - n_lab) if n_lab is not None else None,
            'name': {206: '206', 241: '241'}.get(int(h.num_classes), 'desconocido'),
        }

    def summary(self):
        n = max(self.n, 1)
        npred = max(self._n_pred, 1)
        _known = self.labelable_idx is not None
        return {
            'n': self.n,
            'exact': self.n_exact / n,
            'fallback': self.n_fallback / n,
            'wrong': self.n_wrong / n,
            'exact_plus_fallback': (self.n_exact + self.n_fallback) / n,
            # always reported with the rates, see the module docstring
            'specificity_bits': (self._bits / npred) if self.h.ic is not None else float('nan'),
            'mean_depth': self._depth / npred,
            # fracción de predicciones sobre un nodo con hijos; en el espacio de
            # etiquetables son casi todas clases etiquetables, no abstenciones
            'abstain_rate': self.n_internal / npred,
            # el mismo número con el nombre que lo describe
            'pred_internal_rate': self.n_internal / npred,
            # desglose: sólo la primera es una abstención
            'abstain_structural_rate': (self.n_structural / npred) if _known else float('nan'),
            'internal_labelable_rate': (self.n_internal_labelable / npred) if _known else float('nan'),
            'def_abstain_rate': ('n_internal/n_pred -- incluye clases ETIQUETABLES con '
                                 'hijos; NO comparable entre ambos espacios'),
            'class_space': self.class_space(),
            'empty_rate': self.n_empty / n,
            'by_depth': self.by_depth,
        }

    def format_report(self, title='fallback'):
        s = self.summary()
        cs = s['class_space']
        out = [f"  {title}: n={s['n']}   [espacio {cs['name']}: "
               f"{cs['count_in_tree']} nodos, {cs['count_internal']} internos, "
               f"{cs['count_structural'] if cs['count_structural'] is not None else '?'} "
               f"estructurales]",
               f"    exact            {s['exact']:.4f}",
               f"    fallback         {s['fallback']:.4f}   (prediction is a true ancestor)",
               f"    exact+fallback   {s['exact_plus_fallback']:.4f}",
               f"    wrong            {s['wrong']:.4f}",
               # always in the same block as the rates above
               f"    specificity      {s['specificity_bits']:.2f} bits   "
               f"depth {s['mean_depth']:.2f}   abstain {s['abstain_rate']:.1%}",
               # desglose de abstain (en el espacio de etiquetables no es abstención)
               f"      de ese abstain: estructural {s['abstain_structural_rate']:.1%}   "
               f"etiquetable-interno {s['internal_labelable_rate']:.1%}"]
        if s['by_depth']:
            out.append("    by gold depth:")
            for d in sorted(s['by_depth']):
                r = s['by_depth'][d]
                nn = max(r['n'], 1)
                out.append(f"      d={d}  n={r['n']:<6} exact {r['exact']/nn:.3f}  "
                           f"fallback {r['fallback']/nn:.3f}  wrong {r['wrong']/nn:.3f}")
        return '\n'.join(out)


# Columnas que acompañan a +fallback en los CSV.
FB_COMPANIONS = ('specificity_bits', 'mean_depth', 'abstain_rate')


def fb_columns(results, fb_key='e2e_loose_fb', block='fallback'):
    """Las cuatro columnas de `+fallback` juntas, o un bloque marcado como inválido.

    Sin especificidad, `+fallback` se maximiza prediciendo un nodo de primer nivel para todo,
    así que es por aquí que `+fallback` debe salir a un CSV. Devuelve siempre un dict (no
    levanta); si falta algo, `valido=False` y `motivo` lo dicen.

    `e2e_loose_fb` se cuenta sobre el conjunto emitido y el bloque `fallback` sobre el argmax
    de los pares con span exacto; la diferencia de población queda en `poblacion_*`.
    """
    fb = results.get(fb_key)
    blk = results.get(block) or {}
    f1 = fb[2] if isinstance(fb, (list, tuple)) and len(fb) == 3 else None
    faltan = [k for k in FB_COMPANIONS
              if k not in blk or (isinstance(blk.get(k), float) and math.isnan(blk[k]))]
    out = {
        'f1_fb': f1,
        'specificity_bits': blk.get('specificity_bits'),
        'mean_depth': blk.get('mean_depth'),
        'abstain_rate': blk.get('abstain_rate'),
        'abstain_structural_rate': blk.get('abstain_structural_rate'),
        'internal_labelable_rate': blk.get('internal_labelable_rate'),
        'class_space': blk.get('class_space'),
        'poblacion_f1_fb': 'conjunto_emitido',
        'poblacion_guardas': blk.get('population', 'desconocida'),
    }
    if f1 is None:
        out['valido'] = False
        out['motivo'] = f"no hay `{fb_key}` (o no es una tripleta prf1)"
    elif faltan:
        out['valido'] = False
        out['motivo'] = (f"`{fb_key}` sin acompañamiento: falta(n) {', '.join(faltan)} en "
                         f"`{block}`. +fallback SOLO no es un resultado.")
    else:
        out['valido'] = True
    if not out['valido']:
        print(f"  aviso: {out['motivo']}")
    return out


def format_severity(cls_metrics):
    """Render the severity block from a compute_classifier_metrics_on_exact dict.

    Shared by every caller so the same numbers always print the same way. Missing keys
    print as NaN. Histogram keys may be int or str (they become str after a JSON round trip).
    """
    if not cls_metrics:
        return '  (no classifier metrics)'
    c = cls_metrics
    g = lambda k, d=float('nan'): c.get(k, d)  # noqa: E731
    # dos denominadores: `n_wrong` cuenta sobre los M pares (top-1 del ranking) y
    # `count_n_wrong_severity` sobre la población de severidad (real_pred_mask)
    _nw = c.get('count_n_wrong_severity', c.get('n_wrong', 0))
    out = [
        f"  gravity (over the {_nw} errors; all-pairs variants in the last line):",
        f"    GDE_wrong        {g('gde_wrong'):.3f}     "
        f"(p25/p50/p75 {g('gde_p25'):.1f}/{g('gde_p50'):.1f}/{g('gde_p75'):.1f})",
        f"    LCA leg          {g('lca_height_wrong'):.3f}     "
        f"<- longer leg to the LCA; NOT a restatement of GDE, and NOT Bertinetto",
        f"    LCA node height  {g('lca_node_height_wrong'):.3f}     "
        f"<- Bertinetto severity: height of the LCA NODE (saturates: the template "
        f"root has height 4)",
        f"    WUP_wrong        {g('wup_wrong'):.3f}     hF1_wrong {g('hf1_wrong'):.3f}"
        f"  (hF1 micro sin raíz {g('hf1_wrong_micro_noroot'):.3f})",
        # gde == 1 is a parent/child confusion (every fallback); with pct_parent the
        # four bins sum to 1.
        f"    bins  parent {g('pct_parent'):.3f}  sibling {g('pct_sibling'):.3f}  "
        f"cousin {g('pct_cousin'):.3f}  far {g('pct_far'):.3f}",
        f"    hdist@1/3/5      {g('hdist@1'):.2f} / {g('hdist@3'):.2f} / {g('hdist@5'):.2f}"
        f"     <- is the whole ranking sane, not just top-1 (GDE, local variant)",
        # Bertinetto et al. (CVPR 2020, §4.2) take the mean LCA height between the gold
        # and each of the top-k classes; `hdist@k` above uses GDE instead.
        f"    hdist_h@1/3/5    {g('hdist_h@1'):.2f} / {g('hdist_h@3'):.2f} / "
        f"{g('hdist_h@5'):.2f}     <- la misma con la ALTURA de LCA (Bertinetto §4.2)",
        # Promediar sólo sobre errores premia cometer más errores leves (Karthik et al.,
        # ICLR 2021); la variante comparable entre modelos es la de todos los pares.
        f"    sobre TODOS los pares: hdist@1 {g('hdist_at1'):.4f}   "
        f"LCA leg {g('lca_leg_mean', g('lca_height_mean')):.4f}   "
        f"LCA node height {g('lca_node_height_mean'):.4f}",
    ]
    hist = c.get('gde_hist_wrong') or {}
    if hist:
        tot = max(sum(hist.values()), 1)
        bars = '  '.join(f"{k}:{v/tot:.2f}"
                         for k, v in sorted(hist.items(), key=lambda kv: float(kv[0])))
        out.append(f"    GDE distribution {bars}")
        out.append("      (a mean can move for the wrong reasons; 'errors got less "
                   "severe' is a distribution claim)")
    _check_bins(c)
    return '\n'.join(out)


def _check_bins(c):
    """Warn if the four severity bins do not sum to 1.

    That means some error distance falls into no bin (e.g. after a schema change) and is
    being under-reported.
    """
    ks = ('pct_parent', 'pct_sibling', 'pct_cousin', 'pct_far')
    vals = [c.get(k) for k in ks]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return
    tot = sum(vals)
    if abs(tot - 1.0) > 1e-6:
        print(f"    ⚠ severity bins sum to {tot:.4f}, not 1.0 -- some error distance "
              f"falls into no bucket and is being under-reported.")
