"""
End-to-end evaluation: span decoding, exact/partial matching, margins and metrics.
"""

import warnings
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score

# Numerador de precisión de +fallback, compartido con baselines/hier_metrics.py.
from baselines.hier_metrics import fb_precision_numerator
# hP/hR/hF1 de Kosmopoulos (micro, sin raíz) y severidad de Bertinetto (altura del nodo LCA).
from .hierarchy import augmented_sets, hf1_scores, lca_node_height_matrix

class Evaluator:
    def __init__(self, hierarchy_data=None, outside_idx=205,
                 ml_threshold=0.5,
                 hierarchy=None, collect_pairs=False, collect_scores=False,
                 span_nms='off', top1_floor=True,
                 train_counts=None, macro_supports=(0, 10, 50, 100)):
        """
        Initializes the evaluator with its static context.

        Args:
            hierarchy_data (tuple): (graph_dist_matrix, wup_matrix, ancestors_map).
            outside_idx (int): Index for the negative/background class.
        """
        self.hierarchy_data = hierarchy_data
        self.outside_idx = outside_idx
        # Pair collector for fallback/, off by default. When on, `self.pairs` holds one row
        # per gold span detected with exact offsets: (gold class, predicted class set).
        self.collect_pairs = collect_pairs
        # `collect_scores` agrega la fila de distancias del span (un float por clase), para
        # decodificar offline con hedging/ sin volver a correr el modelo.
        self.collect_scores = collect_scores
        self.pairs = []
        # `hierarchy` is a baselines.ancestor_gold.Hierarchy. When present the results gain
        # `e2e_loose_fb` (a true ancestor of the gold counts as a hit) and a `fallback`
        # block with the specificity guards.
        self.hierarchy = hierarchy
        # Multi-label decoding: emit every class whose sigmoid reaches the threshold.
        self.ml_threshold = float(ml_threshold)
        # Decode-only changes to the emitted set; see _span_nms and _floor_top1.
        if str(span_nms) not in ('off', 'label'):
            raise ValueError(f"span_nms must be 'off' or 'label', got {span_nms!r}")
        self.span_nms = str(span_nms)
        self.top1_floor = bool(top1_floor)
        # `e2e_loose` es micro y lo domina el desbalance; la macro promedia por clase.
        # `train_counts`: {idx: n} de gold en train (baselines.ancestor_gold.
        # gold_counts_from_dataset). Sin él no se emiten las macro por umbral de soporte:
        # un soporte de cero metería todas las clases en todos los umbrales.
        self.train_counts = ({int(k): int(v) for k, v in dict(train_counts).items()}
                             if train_counts is not None else None)
        self.macro_supports = tuple(int(x) for x in macro_supports)

    @staticmethod
    def decode_spans(scores, mask, threshold):
        """Filters biaffine scores using a threshold and returns valid (start, end) tuples."""
        B = scores.size(0)
        sm = scores.masked_fill(~mask, -float('inf'))
        keep = sm > threshold
        preds = [[] for _ in range(B)]
        
        nz = keep.nonzero(as_tuple=False).cpu().tolist()
        for b, i, l in nz:
            preds[b].append((i, i + l))
        return preds

    def _is_fallback(self, pred_cls, gold):
        """True when no prediction is the gold but one is a strict ancestor of it.

        A descendant of the gold does not count: predicting `30101` when the gold is
        `301` is over-commitment, not backing off.
        """
        if self.hierarchy is None or not pred_cls:
            return False
        return any(self.hierarchy.is_ancestor_of(int(p), int(gold)) for p in pred_cls)

    def _fb_labels(self, pred_cls, gold):
        """Etiquetas predichas que sirven de fallback para este gold.

        El numerador de precisión cuenta el crédito una vez por etiqueta predicha, no
        una vez por gold satisfecho (Kosmopoulos et al., DMKD 2015).
        """
        if self.hierarchy is None or not pred_cls:
            return []
        g = int(gold)
        return [int(p) for p in pred_cls if self.hierarchy.is_ancestor_of(int(p), g)]

    def _ml_keep(self, logits):
        """Máscara `sigmoide >= umbral` del decode multi-etiqueta."""
        return torch.sigmoid(logits) >= self.ml_threshold

    def _floor_top1(self, pred_sets, pred_class):
        """Floor of the threshold decode: an empty sigmoid set becomes the argmax.

        The argmax is over all logits; an Outside argmax is filtered later and the span
        is dropped. On by default; `--no-top1-floor` turns it off.
        """
        if not self.top1_floor:
            return pred_sets
        return [s if s else [p] for s, p in zip(pred_sets, pred_class)]

    def _span_nms(self, pred_sets, pred_spans_per_note, scores, mask):
        """`--span-nms label`: remove boundary duplicates from the emitted set.

        The biaffine decode emits every cell over the threshold, so a mention is often
        covered by its exact span plus a few partial spans shifted by a token or two,
        all carrying the same labels.

        Walk the note's spans by descending detector score and remove from each span the
        labels already emitted by a higher-scored overlapping span; a span left with no
        label is dropped. Ties keep decode order (stable sort).

        Label-aware on purpose: nested mentions carrying different variables overlap
        without being duplicates, and a plain greedy NMS would delete them.

        Runs on the final emission and reads only the detector score and the emitted
        labels; `pred_class` and the score rows are untouched, so the linker metrics do
        not change. Outside and excluded classes pass through untouched.
        """
        sm = scores.masked_fill(~mask, float('-inf')).detach().float().cpu().numpy()
        out = list(pred_sets)
        ptr = 0
        for b, spans in enumerate(pred_spans_per_note):
            k = len(spans)
            if k == 0:
                continue
            base, ptr = ptr, ptr + k
            # the same value decode_spans thresholded: the cell is (start, length)
            dsc = [float(sm[b, s, e - s]) for (s, e) in spans]
            # the view the matching will see: no Outside
            labs = [{c for c in out[base + r] if c != self.outside_idx}
                    for r in range(k)]
            kept, newlab = [], {}
            for r in sorted(range(k), key=lambda r: -dsc[r]):      # stable
                lab = set(labs[r])
                if not lab:
                    continue            # emits nothing: neither competitor nor victim
                for q in kept:
                    if self.overlap(spans[r][0], spans[r][1], spans[q][0], spans[q][1]):
                        lab -= newlab[q]
                if lab:
                    kept.append(r)
                    newlab[r] = lab
            for r in range(k):
                if r in newlab:
                    out[base + r] = [c for c in out[base + r]
                                     if c in newlab[r] or c == self.outside_idx]
                elif labs[r]:
                    # every label it carried is a duplicate of a higher-scored
                    # overlapping span: the span is dropped
                    out[base + r] = [c for c in out[base + r]
                                     if c == self.outside_idx]
        # `pred_sets` tiene una fila por span propuesto, en el orden plano de
        # `pred_spans_per_note`; si no cuadra, se podaría contra spans de otras notas.
        assert ptr == len(out), (
            f'span_nms: {ptr} spans en pred_spans_per_note contra {len(out)} filas de '
            f'pred_sets. ¿pred_sets es de otro batch? (ver la nota en el sitio de '
            f'llamada sobre el batch sin spans)')
        return out

    @staticmethod
    def overlap(a_s, a_e, b_s, b_e):
        """Checks if two spans overlap in 1D space."""
        return not (a_e < b_s or b_e < a_s)

    # Cachés de estructura: `ancestors_map` es el mismo objeto en cada llamada, así que los
    # conjuntos aumentados y la matriz de alturas (O(C^2)) se calculan una vez por evaluador.
    def _augmented_sets(self, ancestors_map, drop_root=True):
        key = ('aug', bool(drop_root))
        cache = getattr(self, '_hier_cache', None)
        if cache is None:
            cache = self._hier_cache = {}
        if key not in cache:
            cache[key] = augmented_sets(ancestors_map, drop_root=drop_root)
        return cache[key]

    def _node_height_matrix(self, ancestors_map, num_classes):
        cache = getattr(self, '_hier_cache', None)
        if cache is None:
            cache = self._hier_cache = {}
        if 'node_h' not in cache:
            cache['node_h'] = lca_node_height_matrix(ancestors_map, num_classes)
        return cache['node_h']

    def _compute_linker_metrics(self, cls_gold, cls_pred, cls_dist_vec, model,
                                collect_margins=False, n_pairs_key='n_pairs'):
        """Computes specialized metrics for the linking/classification stage."""
        if len(cls_gold) == 0:
            return None

        # 3-tupla, o 4-tupla con la pierna del LCA (return_lca=True); se desempaqueta por longitud.
        graph_dist_matrix, wup_matrix, ancestors_map = self.hierarchy_data[:3]
        lca_matrix = self.hierarchy_data[3] if len(self.hierarchy_data) > 3 else None
        num_classes = model.num_classes

        gold_t = torch.tensor(cls_gold, dtype=torch.long)
        pred_t = torch.tensor(cls_pred, dtype=torch.long)
        dist_matrix = torch.stack(cls_dist_vec, dim=0)
        M = gold_t.size(0)

        dist_for_rank = dist_matrix.clone()
        dist_for_rank[:, self.outside_idx] = float('inf')

        # Top-K accuracy
        top1_pred = dist_for_rank.argmin(dim=-1)
        acc1 = (top1_pred == gold_t).float().mean().item()
        
        k3, k5 = min(3, num_classes), min(5, num_classes)
        top3 = dist_for_rank.topk(k3, largest=False).indices
        top5 = dist_for_rank.topk(k5, largest=False).indices
        acc3 = (top3 == gold_t.unsqueeze(1)).any(dim=1).float().mean().item()
        acc5 = (top5 == gold_t.unsqueeze(1)).any(dim=1).float().mean().item()

        # AUROC / AUPRC
        real_class_ids = [c for c in range(num_classes) if c != self.outside_idx]
        scores_np = (-dist_for_rank).numpy()
        gold_np = gold_t.numpy()

        auroc_list, auprc_list = [], []
        for c in real_class_ids:
            y_true = (gold_np == c).astype(int)
            if y_true.sum() == 0 or y_true.sum() == len(y_true):
                continue
            y_score = scores_np[:, c]
            y_score = np.where(np.isfinite(y_score), y_score, -1e10)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    auroc_list.append(roc_auc_score(y_true, y_score))
                    auprc_list.append(average_precision_score(y_true, y_score))
            except Exception:
                continue

        auroc_macro = float(np.mean(auroc_list)) if auroc_list else float('nan')
        auprc_macro = float(np.mean(auprc_list)) if auprc_list else float('nan')

        # Hierarchical Metrics
        real_pred_mask = (pred_t != self.outside_idx)
        n_real_pred = int(real_pred_mask.sum().item())
        if n_real_pred > 0:
            gold_r = gold_t[real_pred_mask]
            pred_r = pred_t[real_pred_mask]
            gde_mean = graph_dist_matrix[pred_r, gold_r].mean().item()
            wup_mean = wup_matrix[pred_r, gold_r].mean().item()

            # Severidad jerárquica sobre todos los pares. `real_pred_mask` excluye Outside
            # a propósito: su fila de graph_dist es todo ceros, así que incluirla contaría
            # cada abstención como distancia 0.
            #
            # `gde_mean` es la distancia jerárquica@1 sobre todos los pares (los aciertos
            # aportan 0), no la variante sólo sobre errores, que tiene el sesgo señalado por
            # Karthik et al. (premia cometer más errores leves). Se expone también como
            # `hdist_at1`.
            hdist_at1 = gde_mean
            lca_height_mean, lca_height_hist = None, None
            if lca_matrix is not None:
                _lca = lca_matrix[pred_r, gold_r]
                lca_height_mean = _lca.mean().item()
                # Histograma como dict {altura: conteo} de escalares, no como lista.
                _b = torch.bincount(_lca.long().clamp(min=0))
                lca_height_hist = {str(i): int(n)
                                   for i, n in enumerate(_b.tolist()) if n}

            # hP / hR / hF1. `hf1` es macro por par con la raíz de la plantilla en los
            # conjuntos aumentados, y se calcula a mano por compatibilidad con los
            # resultados ya reportados. Difiere de Kosmopoulos et al. (DMKD 2015) en dos cosas:
            #   raíz:  todas las rutas comparten el primer componente, así que la intersección
            #          nunca es vacía y todo error tiene hP, hR > 0 (`201` vs `30101` da 0.2857);
            #   macro: promedia el cociente por par; Kosmopoulos agrega micro
            #          (suma de intersecciones / suma de tamaños).
            # Abajo se emiten las cuatro combinaciones para separar el efecto de cada una.
            h_prec_sum, h_rec_sum = 0.0, 0.0
            for p_, t_ in zip(pred_r.tolist(), gold_r.tolist()):
                anc_p, anc_t = ancestors_map[p_], ancestors_map[t_]
                inter = len(anc_p & anc_t)
                if len(anc_p) > 0: h_prec_sum += inter / len(anc_p)
                if len(anc_t) > 0: h_rec_sum  += inter / len(anc_t)
            h_prec = h_prec_sum / n_real_pred
            h_rec = h_rec_sum / n_real_pred
            hf1 = (2 * h_prec * h_rec / (h_prec + h_rec)) if (h_prec + h_rec) > 0 else 0.0

            _pr_list, _gr_list = pred_r.tolist(), gold_r.tolist()
            _aug_no = self._augmented_sets(ancestors_map, drop_root=True)
            _aug_rt = self._augmented_sets(ancestors_map, drop_root=False)
            _hk = hf1_scores(_pr_list, _gr_list, _aug_no)     # Kosmopoulos, sin raíz
            _hr = hf1_scores(_pr_list, _gr_list, _aug_rt)     # con raíz, como `hf1`
            hf1_block = {
                # Kosmopoulos et al. 2015: micro, sin raíz
                'hp_micro_noroot': _hk['hp_micro'], 'hr_micro_noroot': _hk['hr_micro'],
                'hf1_micro_noroot': _hk['hf1_micro'],
                # variantes, un cambio a la vez
                'hf1_macro_noroot': _hk['hf1_macro'],     # macro, sin raíz
                'hf1_micro_root': _hr['hf1_micro'],       # micro, con raíz
                'hf1_macro_root': _hr['hf1_macro'],       # igual a `hf1`
                'hp_macro_root': _hr['hp_macro'], 'hr_macro_root': _hr['hr_macro'],
                'def_hf1': 'macro-por-par, raíz INCLUIDA (legacy, defectos HF1-ROOT+HF1-MACRO)',
                'def_hf1_micro_noroot': 'Kosmopoulos et al. DMKD 2015: micro, raíz excluida',
            }
        else:
            gde_mean = float('nan')
            wup_mean = float('nan')
            hf1 = float('nan')
            hdist_at1 = float('nan')
            lca_height_mean, lca_height_hist = None, None
            hf1_block = {}

        frac_outside_pred = float((pred_t == self.outside_idx).float().mean().item())

        # Margin computation
        idx_M = torch.arange(M)
        d_pos = dist_for_rank[idx_M, gold_t]
        dist_neg = dist_for_rank.clone()
        dist_neg[idx_M, gold_t] = float('inf')
        d_neg = dist_neg.min(dim=-1).values
        margin = d_neg - d_pos

        correct_mask = (top1_pred == gold_t)
        n_correct = int(correct_mask.sum())
        n_wrong = M - n_correct

        # Bloque de severidad que lee `hier_metrics.format_severity`, con dos denominadores:
        # las claves `*_wrong` promedian sólo sobre errores (sesgo de Karthik: premia más
        # errores leves) y el resto, como `hdist_at1`, sobre todos los pares, que es lo
        # comparable entre modelos. Población: `real_pred_mask`, sin Outside.
        sev = {}
        if n_real_pred > 0:
            _wr = (pred_r != gold_r)
            _n_w = int(_wr.sum().item())
            # altura de Bertinetto (altura del nodo LCA), junto a la pierna
            _nodeh = self._node_height_matrix(ancestors_map, num_classes)
            _nh_all = _nodeh[pred_r, gold_r]
            _nb = torch.bincount(_nh_all.long().clamp(min=0))
            sev['lca_node_height_mean'] = float(_nh_all.mean())
            sev['lca_node_height_hist'] = {str(i): int(n)
                                           for i, n in enumerate(_nb.tolist()) if n}
            sev['count_n_wrong_severity'] = _n_w
            sev['poblacion_severidad'] = 'real_pred_mask (pred != Outside)'
            if _n_w > 0:
                _pw, _gw = pred_r[_wr], gold_r[_wr]
                _gde_w = graph_dist_matrix[_pw, _gw]
                _g = _gde_w.numpy()
                sev['gde_wrong'] = float(_gde_w.mean())
                sev['wup_wrong'] = float(wup_matrix[_pw, _gw].mean())
                sev['gde_p25'] = float(np.percentile(_g, 25))
                sev['gde_p50'] = float(np.percentile(_g, 50))
                sev['gde_p75'] = float(np.percentile(_g, 75))
                # Las cuatro cubetas particionan los errores; `pct_parent` (gde==1) es el caso
                # padre/hijo, donde cae todo fallback.
                sev['pct_parent'] = float((_g == 1).mean())
                sev['pct_sibling'] = float((_g == 2).mean())
                sev['pct_cousin'] = float(((_g > 2) & (_g <= 4)).mean())
                sev['pct_far'] = float((_g > 4).mean())
                sev['gde_hist_wrong'] = {str(int(k)): int(v) for k, v in
                                         zip(*np.unique(_g.astype(int),
                                                        return_counts=True))}
                if lca_matrix is not None:
                    sev['lca_height_wrong'] = float(lca_matrix[_pw, _gw].mean())
                    sev['lca_leg_wrong'] = sev['lca_height_wrong']   # mismo valor, nombre explícito
                sev['lca_node_height_wrong'] = float(_nodeh[_pw, _gw].mean())
                _hw_no = hf1_scores(_pw.tolist(), _gw.tolist(),
                                    self._augmented_sets(ancestors_map, True))
                _hw_rt = hf1_scores(_pw.tolist(), _gw.tolist(),
                                    self._augmented_sets(ancestors_map, False))
                sev['hf1_wrong'] = _hw_rt['hf1_macro']              # macro, con raíz (como `hf1`)
                sev['hf1_wrong_micro_noroot'] = _hw_no['hf1_micro']  # Kosmopoulos
            # Severidad del ranking completo, no sólo del top-1.
            # `hdist@k`: GDE media entre el gold y cada uno de los k primeros. El top-k sale
            # de `dist_for_rank` (Outside en +inf); además se excluye el gold Outside.
            # `hdist_h@k`: lo mismo con la altura del nodo LCA, que es la definición de
            # Bertinetto et al. (CVPR 2020, §4.2).
            _rank_ok = (gold_t != self.outside_idx)
            if bool(_rank_ok.any()):
                _g_ok = gold_t[_rank_ok]
                for _k, _tk in ((1, top1_pred.unsqueeze(1)), (3, top3), (5, top5)):
                    _cand = _tk[_rank_ok][:, :_k].reshape(-1)
                    _gg = _g_ok.repeat_interleave(_k)
                    sev[f'hdist@{_k}'] = float(graph_dist_matrix[_cand, _gg].mean())
                    sev[f'hdist_h@{_k}'] = float(_nodeh[_cand, _gg].mean())
                sev['count_n_rank_pairs'] = int(_rank_ok.sum().item())

        cls_metrics = {
            n_pairs_key: M,
            'n_real_pred_pairs': n_real_pred,
            'frac_outside_pred': frac_outside_pred,
            'top1': acc1, 'top3': acc3, 'top5': acc5,
            'auroc_macro': auroc_macro,
            'auprc_macro': auprc_macro,
            'hf1': hf1, 'wup': wup_mean, 'gde': gde_mean,
            # severidad sobre todos los pares; `n_wrong` va al lado para poder
            # interpretar los promedios sobre errores
            'hdist_at1': hdist_at1,
            'n_wrong': n_wrong,
            **({'lca_height_mean': lca_height_mean} if lca_height_mean is not None else {}),
            # mismo valor con un nombre explícito: `lca_height_*` es la pierna más larga,
            # no la altura del nodo LCA
            **({'lca_leg_mean': lca_height_mean} if lca_height_mean is not None else {}),
            **({'lca_height_hist': lca_height_hist} if lca_height_hist else {}),
            **({'lca_leg_hist': lca_height_hist} if lca_height_hist else {}),
            # hP/hR/hF1 en sus cuatro combinaciones {macro,micro} x {con,sin raíz}
            **hf1_block,
            # bloque de severidad: `*_wrong` sobre errores, el resto sobre todos los pares
            **sev,
            'd_pos_mean': float(d_pos.mean()),
            'd_neg_mean': float(d_neg.mean()),
            'margin_mean': float(margin.mean()),
            'margin_median': float(margin.median()),
            'margin_correct_mean': float(margin[correct_mask].mean()) if n_correct > 0 else float('nan'),
            'margin_wrong_mean': float(margin[~correct_mask].mean()) if n_wrong > 0 else float('nan'),
            'frac_negative_margin': float((margin < 0).float().mean()),
        }

        if collect_margins:
            cls_metrics['margin_values'] = margin.cpu().tolist()
            cls_metrics['correct_mask'] = correct_mask.cpu().tolist()
            cls_metrics['d_pos_values'] = d_pos.cpu().tolist()
            cls_metrics['d_neg_values'] = d_neg.cpu().tolist()

        return cls_metrics

    @torch.no_grad()
    def run_benchmark(self, model, loader, device, threshold=0.3, collect_margins=False):
        """
        Executes end-to-end evaluation calculating strict, loose, and hierarchical metrics.
        """
        model.eval()
        if self.collect_pairs:
            self.pairs = []
        span_tp_x, span_tp_b, span_fn, span_fp = 0, 0, 0, 0
        e2e_strict_tp, e2e_loose_tp = 0, 0
        # A prediction that is a true ancestor of the gold: less specific, but not a
        # mistake. Counted apart so `e2e_loose` is unchanged.
        e2e_fallback_tp = 0
        # Numeradores de precisión (Kosmopoulos et al., DMKD 2015): si el emparejamiento
        # no es 1-1, precisión y recall no comparten numerador. `*_tp_p` cuenta etiquetas
        # predichas que sirvieron (una vez cada una); `e2e_fallback_tp` cuenta golds.
        e2e_loose_tp_p = 0         # sin fallback, numerador de precisión
        e2e_fb_tp_p = 0            # tier +fallback irrestricto, numerador de precisión
        # Contadores por clase para la macro, con numeradores distintos para P y R como
        # en `prf1_asym`: `_tp_r_c` cuenta golds satisfechos y `_tp_p_c` etiquetas
        # predichas que sirvieron.
        from collections import Counter as _Counter
        _gold_c, _pred_c = _Counter(), _Counter()      # denominadores R y P
        _tp_r_c, _tp_p_c = _Counter(), _Counter()      # numeradores R y P
        type_correct, type_total = 0, 0
        n_gold, n_pred, n_pred_kept = 0, 0, 0

        # Linker collections
        cls_gold_exact, cls_pred_exact, cls_dist_vec_exact = [], [], []
        cls_gold_partial, cls_pred_partial, cls_dist_vec_partial = [], [], []
        _notes_seen = 0            # sólo para la clave 'span' del volcado de pares

        for batch in tqdm(loader, desc='Eval'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            gold_per_note = batch['gold_spans']
            B = input_ids.size(0)
            _note_base, _notes_seen = _notes_seen, _notes_seen + B

            # 1. Pipeline execution through the orchestrator
            h = model.encode(input_ids, attention_mask)
            scores, mask_ = model.detect(h, attention_mask)
            pred_spans_per_note = self.decode_spans(scores, mask_, threshold)


            all_b, all_s, all_e = [], [], []
            for b in range(B):
                for s, e in pred_spans_per_note[b]:
                    all_b.append(b)
                    all_s.append(s)
                    all_e.append(e)

            dist_all_cpu = None
            pred_class = []
            
            if all_b:
                span_b = torch.tensor(all_b, device=device, dtype=torch.long)
                span_s = torch.tensor(all_s, device=device, dtype=torch.long)
                span_e = torch.tensor(all_e, device=device, dtype=torch.long)
                
                # attention_mask is required: without it the [s-W, e+W] window of
                # SpanAttentionPool can attend [SEP]/PAD near the end of the note, and
                # evaluation would pool differently from training.
                # The three heads (flat, label_enc, label_attn) return per-class logits and
                # are decoded the same way.
                logits = model.score_spans(h, span_b, span_s, span_e,
                                           attention_mask=attention_mask)
                # keep a distance-like vector so the linker metrics below rank by ascending
                # "distance" = -logit
                dist_all_cpu = (-logits).cpu()
                pred_class = logits.argmax(dim=-1).cpu().tolist()
                keep = self._ml_keep(logits)
                keep[:, self.outside_idx] = False
                pred_sets = [row.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                             for row in keep]
                # never emit an empty set: fall back to the top-1
                # (unless --no-top1-floor; see _floor_top1)
                pred_sets = self._floor_top1(pred_sets, pred_class)

            # --span-nms va al final, sobre la emisión definitiva (ver _span_nms).
            # La condición es `all_b` y no `pred_sets`: si el detector no propone ningún
            # span en el batch, `pred_sets` conserva el valor del batch anterior.
            if self.span_nms != 'off' and all_b:
                pred_sets = self._span_nms(pred_sets, pred_spans_per_note, scores, mask_)

            # 2. Match calculation logic
            pred_info = {}
            flat_ptr = 0
            for b in range(B):
                for (s, e) in pred_spans_per_note[b]:
                    pred_info[(b, s, e)] = (flat_ptr, pred_class[flat_ptr],
                                            pred_sets[flat_ptr])
                    flat_ptr += 1

            pred_with_class_per_note = [[] for _ in range(B)]
            for (b, s, e), (_, cls, cset) in pred_info.items():
                cset = [c for c in cset if c != self.outside_idx]
                if cset:
                    pred_with_class_per_note[b].append((s, e, cset))

            # Volcado por nota para descomponer los errores del detector (sólo lectura).
            _sc_cpu = (scores.detach().float().cpu()
                       if getattr(self, 'collect_spans', False) else None)
            for b in range(B):
                gold = gold_per_note[b]
                if _sc_cpu is not None:
                    def _det(s, e, _m=_sc_cpu[b]):
                        # scores[b, inicio, largo] con largo = e - s, igual que decode_spans;
                        # None si el span no cabe en l_max (el detector no puede proponerlo)
                        l = int(e) - int(s)
                        return (float(_m[int(s), l])
                                if 0 <= int(s) < _m.size(0) and 0 <= l < _m.size(1) else None)
                    def _top1(fp):
                        # top-1 no-Outside/no-excluida con su sigmoide, más la sigmoide de
                        # Outside: lo que leería un floor condicionado.
                        if dist_all_cpu is None or fp >= dist_all_cpu.size(0):
                            return [None, None, None]
                        r = (-dist_all_cpu[fp]).float().clone()
                        p_out = float(torch.sigmoid(r[self.outside_idx]))
                        r[self.outside_idx] = float('-inf')
                        t = int(r.argmax())
                        return [t, float(torch.sigmoid(r[t])), p_out]
                    self.span_dump.append({
                        'note': _note_base + b,
                        'gold': [[int(gs), int(ge), int(gv)] for (gs, ge, gv) in gold],
                        'gold_det': [_det(gs, ge) for (gs, ge, _gv) in gold],
                        'pred': [[int(s), int(e),
                                  [int(c) for c in pred_info[(b, s, e)][2]
                                   if c != self.outside_idx],
                                  _det(s, e)] + _top1(pred_info[(b, s, e)][0])
                                 for (s, e) in pred_spans_per_note[b]]})
                preds = pred_with_class_per_note[b]
                n_gold += len(gold)
                for (_, _, _gv) in gold:
                    _gold_c[int(_gv)] += 1
                for (_, _, _pc) in preds:
                    for _c in _pc:
                        _pred_c[int(_c)] += 1
                # count labels, not spans: 3 classes on one span cost 3 in the
                # precision denominator
                n_pred_kept += sum(len(c) for (_, _, c) in preds)
                n_pred += len(pred_spans_per_note[b])

                gold_set_xy = {(s, e): v for (s, e, v) in gold}
                pred_set_xy = {(s, e): set(c) for (s, e, c) in preds}

                # Etiquetas predichas que sirvieron, por span predicho. Un span que satisface
                # 2 golds co-localizados cuenta una vez aquí y dos en `e2e_fallback_tp`; con
                # un solo numerador, `fp = n_pred_kept - tp` podría salir negativo.
                _used_hit, _used_fb = {}, {}

                for (gs, ge, gv) in gold:
                    exact_pred_info = pred_info.get((b, gs, ge))
                    if exact_pred_info is not None:
                        flat_idx, pc, _pcset = exact_pred_info
                        if dist_all_cpu is not None:
                            cls_gold_exact.append(gv)
                            cls_pred_exact.append(pc)
                            cls_dist_vec_exact.append(dist_all_cpu[flat_idx])
                            # Se recoge aquí porque es el único punto donde la fila de
                            # scores del span y su gold están emparejados; es el mismo
                            # conjunto de `n_exact_match_pairs` y del bloque `fallback`.
                            if self.collect_pairs:
                                self.pairs.append({
                                    'gold': int(gv), 'top1': int(pc),
                                    # nota + offsets: agrupa los golds co-localizados (el n
                                    # del span) sin depender del orden del volcado
                                    'span': [_note_base + b, int(gs), int(ge)],
                                    # clave fija: el formato del volcado no cambia
                                    'card': None,
                                    'pred': [int(c) for c in _pcset
                                             if c != self.outside_idx],
                                    'scores': dist_all_cpu[flat_idx].tolist()
                                    if self.collect_scores else None})
                            cls_gold_partial.append(gv)
                            cls_pred_partial.append(pc)
                            cls_dist_vec_partial.append(dist_all_cpu[flat_idx])
                    else:
                        matched_flat, matched_pc = None, None
                        for (ps, pe) in pred_spans_per_note[b]:
                            if (ps, pe) in gold_set_xy and (ps, pe) != (gs, ge):
                                continue 
                            if self.overlap(gs, ge, ps, pe):
                                key = (b, ps, pe)
                                if key in pred_info:
                                    matched_flat, matched_pc, _ = pred_info[key]
                                    break
                        if matched_flat is not None and dist_all_cpu is not None:
                            cls_gold_partial.append(gv)
                            cls_pred_partial.append(matched_pc)
                            cls_dist_vec_partial.append(dist_all_cpu[matched_flat])

                    # E2E Metrics
                    if (gs, ge) in pred_set_xy:
                        span_tp_x += 1
                        type_total += 1
                        pred_cls = pred_set_xy[(gs, ge)]
                        if gv in pred_cls:
                            type_correct += 1
                            e2e_strict_tp += 1
                            e2e_loose_tp += 1
                            _tp_r_c[int(gv)] += 1
                            _used_hit.setdefault((gs, ge), set()).add(int(gv))
                        elif self._is_fallback(pred_cls, gv):
                            e2e_fallback_tp += 1
                            _used_fb.setdefault((gs, ge), set()).update(
                                self._fb_labels(pred_cls, gv))
                        continue

                    matched = None
                    for (ps, pe, pc) in preds:
                        if (ps, pe) in gold_set_xy and (ps, pe) != (gs, ge):
                            continue
                        if self.overlap(gs, ge, ps, pe):
                            matched = (ps, pe, pc)
                            break
                            
                    if matched is not None:
                        span_tp_b += 1
                        _mk = (matched[0], matched[1])
                        if gv in matched[2]:
                            e2e_loose_tp += 1
                            _tp_r_c[int(gv)] += 1
                            _used_hit.setdefault(_mk, set()).add(int(gv))
                        elif self._is_fallback(matched[2], gv):
                            e2e_fallback_tp += 1
                            _used_fb.setdefault(_mk, set()).update(
                                self._fb_labels(matched[2], gv))
                    else:
                        span_fn += 1

                # Cierre de la nota: cada etiqueta predicha que sirvió cuenta una vez.
                # Por construcción el resultado es <= n_pred_kept, así que
                # `fp = n_pred_kept - tp_p` no puede salir negativo.
                e2e_loose_tp_p += fb_precision_numerator(_used_hit, {})
                # La misma cuenta que `fb_precision_numerator`, por clase: sumar `_tp_p_c`
                # da `e2e_loose_tp_p` (lo verifica fallback/test_macro.py).
                for _st in _used_hit.values():
                    for _c in _st:
                        _tp_p_c[int(_c)] += 1
                e2e_fb_tp_p += fb_precision_numerator(_used_hit, _used_fb)

                for (ps, pe, _pc) in preds:
                    if (ps, pe) in gold_set_xy:
                        continue
                    if not any(self.overlap(ps, pe, gs, ge) for (gs, ge, _) in gold):
                        span_fp += 1

        # 3. Final Metric Aggregation
        def prf1(tp, fp, fn):
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f = 2 * p * r / (p + r) if (p + r) else 0.0
            return p, r, f

        p_x, r_x, f_x = prf1(span_tp_x, span_fp + span_tp_b, span_fn + span_tp_b)
        p_p, r_p, f_p = prf1(span_tp_x + span_tp_b, span_fp, span_fn)
        
        results = {
            'n_gold': n_gold, 
            'n_pred': n_pred, 
            'n_pred_kept': n_pred_kept,
            'span_exact': (p_x, r_x, f_x),
            'span_partial': (p_p, r_p, f_p),
            'type_acc_on_exact': type_correct / type_total if type_total else 0.0,
            'e2e_strict': prf1(e2e_strict_tp, n_pred_kept - e2e_strict_tp, n_gold - e2e_strict_tp),
            'e2e_loose': prf1(e2e_loose_tp, n_pred_kept - e2e_loose_tp, n_gold - e2e_loose_tp),
        }

        # Fallback-aware e2e: a true ancestor of the gold counts as a hit. Reported next to
        # e2e_loose, not instead of it. On its own it can be gamed (a top-level node on
        # every span drives it toward 1.0), so `results['fallback']` carries the
        # specificity and abstention guards that go with it.
        def prf1_asym(tp_p, tp_r):
            """P y R con numeradores distintos (Kosmopoulos et al., DMKD 2015).

            Si el emparejamiento predicción-gold no es 1-1, el numerador de precisión
            (etiquetas predichas que sirvieron) y el de recall (golds cubiertos)
            difieren: un span que cubre 2 golds da tp_p=1 y tp_r=2. Con un solo
            numerador la precisión puede pasar de 1.
            """
            pp = tp_p / n_pred_kept if n_pred_kept else 0.0
            rr = tp_r / n_gold if n_gold else 0.0
            ff = 2 * pp * rr / (pp + rr) if (pp + rr) else 0.0
            return pp, rr, ff

        # Macro sobre `e2e_loose`; no depende de la jerarquía y sólo agrega claves.
        # Población: clases con gold en el split evaluado. Una clase sin gold no tiene
        # recall definido, así que se excluye, y el tamaño de la población va junto al número.
        # P y R por clase con numeradores distintos, como en `prf1_asym`: `_tp_p_c` sobre
        # `_pred_c` y `_tp_r_c` sobre `_gold_c`.
        def _f1_de_clase(c):
            pp = _tp_p_c[c] / _pred_c[c] if _pred_c[c] else 0.0
            rr = _tp_r_c[c] / _gold_c[c] if _gold_c[c] else 0.0
            return 2 * pp * rr / (pp + rr) if (pp + rr) else 0.0

        _pobl = sorted(_gold_c)
        _f1_c = {c: _f1_de_clase(c) for c in _pobl}
        results['e2e_loose_macro'] = {
            'f1': (sum(_f1_c.values()) / len(_pobl)) if _pobl else 0.0,
            'n_clases': len(_pobl),
            'poblacion': 'clases con gold en el split evaluado',
        }
        # Diagnóstico por clase; el prefijo `count_` marca conteos absolutos, no proporciones.
        results['e2e_loose_per_class'] = {
            str(c): {'f1': _f1_c[c], 'count_gold': int(_gold_c[c]),
                     'count_pred': int(_pred_c[c])}
            for c in _pobl}

        # Macro por umbral de soporte en train: una clase con 3 ejemplos mide el muestreo
        # más que el modelo, y barrer varios umbrales evita elegir un corte arbitrario.
        # Sin `train_counts` la clave no se emite.
        if self.train_counts is not None:
            _sup = {}
            for _t in self.macro_supports:
                _cls = [c for c in _pobl if self.train_counts.get(c, 0) >= _t]
                _sup[str(_t)] = {
                    'f1': (sum(_f1_c[c] for c in _cls) / len(_cls)) if _cls else 0.0,
                    'n_clases': len(_cls),
                }
            results['e2e_loose_macro_sup'] = _sup

        if self.hierarchy is not None:
            _fb_tp = e2e_loose_tp + e2e_fallback_tp
            # Con un solo numerador (la precisión puede pasar de 1); las versiones con
            # numeradores separados son `e2e_loose_ok` y `e2e_loose_fb_ok`.
            results['e2e_loose_fb'] = prf1(_fb_tp, n_pred_kept - _fb_tp, n_gold - _fb_tp)
            results['n_fallback'] = e2e_fallback_tp

            # `e2e_loose` tiene el mismo problema en menor grado (una etiqueta predicha puede
            # cubrir dos golds en offsets solapados), así que el efecto del fallback se lee
            # entre e2e_loose_ok y e2e_loose_fb_ok.
            results['e2e_loose_ok'] = prf1_asym(e2e_loose_tp_p, e2e_loose_tp)

            # tier +fallback con numeradores separados
            results['e2e_loose_fb_ok'] = prf1_asym(e2e_fb_tp_p, _fb_tp)

            # Conteos para reproducir a mano las claves de arriba (prefijo `count_`:
            # conteos absolutos).
            results['fb_audit'] = {
                'count_tp_gold_sin_fallback': e2e_loose_tp,
                'count_tp_pred_sin_fallback': e2e_loose_tp_p,
                'count_tp_gold_irrestricto': _fb_tp,
                'count_tp_pred_irrestricto': e2e_fb_tp_p,
                # sin árbol admisible estos dos valen lo mismo que el tier sin fallback;
                # se mantienen por el formato del JSON
                'count_tp_gold_admisible': e2e_loose_tp,
                'count_tp_pred_admisible': e2e_loose_tp_p,
                'count_n_pred_kept': n_pred_kept,
                'count_n_gold': n_gold,
                # `n_fallback` se cuenta sobre el conjunto emitido y `results['fallback']`
                # sobre el argmax de los pares exact-span-match: son poblaciones distintas.
                'population_n_fallback': 'conjunto_emitido',
                'population_bloque_fallback': 'argmax_sobre_exact_span_match',
            }

        if self.hierarchy_data is not None:
            c_exact = self._compute_linker_metrics(
                cls_gold_exact, cls_pred_exact, cls_dist_vec_exact, 
                model, collect_margins, 'n_exact_match_pairs'
            )
            if c_exact:
                results['cls_metrics'] = c_exact
                # Imprime el bloque de severidad; `format_severity` avisa además si las
                # cuatro cubetas dejan de particionar.
                from baselines.hier_metrics import format_severity
                print(format_severity(c_exact))

            c_partial = self._compute_linker_metrics(
                cls_gold_partial, cls_pred_partial, cls_dist_vec_partial, 
                model, collect_margins, 'n_partial_match_pairs'
            )
            if c_partial: results['cls_metrics_partial'] = c_partial

        # Fallback block, built from the exact-span-match pairs: the only place where a
        # span's score row and its gold class are paired, with detection held fixed.
        if self.hierarchy is not None and cls_gold_exact:
            from baselines.hier_metrics import FallbackScorer
            # Con `labelable_idx` el bloque separa la abstención estructural de las clases
            # etiquetables que tienen hijos. Se lee de la jerarquía (main.py asigna
            # `h.labelable_idx`); sin él el desglose sale NaN.
            _lab = getattr(self, 'labelable_idx', None)
            if _lab is None:
                _lab = getattr(self.hierarchy, 'labelable_idx', None)
            _sc = FallbackScorer(self.hierarchy, labelable_idx=_lab)
            for _g, _p in zip(cls_gold_exact, cls_pred_exact):
                _sc.add([_p], _g)
            results['fallback'] = _sc.summary()
            # La población va en el JSON: argmax sobre pares exact-span-match, no el
            # conjunto emitido que produce `n_fallback`.
            results['fallback']['population'] = 'argmax_sobre_exact_span_match'
            results['fallback']['count_pairs'] = len(cls_gold_exact)

        # `fb_guarded` junta e2e_loose_fb con especificidad, abstención y profundidad bajo
        # una sola clave; si falta alguna sale con `valido=False` y un motivo, para que
        # +fallback no se reporte solo. Ej.: --metric fb_guarded.f1_fb (y .specificity_bits)
        if 'e2e_loose_fb' in results:
            from baselines.hier_metrics import fb_columns
            results['fb_guarded'] = fb_columns(results)

        return results
