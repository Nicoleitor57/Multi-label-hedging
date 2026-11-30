"""Multi-label SupCon over span representations: two spans are positives when they share
at least one gold class.

Plain SupCon averages over anchors, so most of its gradient goes to the most frequent
classes, which are also the ones that tend to absorb their rarer siblings. Positives are
seldom missing (same-parent siblings co-occur in most batches), so the correction is to
re-weight anchors, not to resample: `class_balance_weights`, used by
`--metric-aux supcon_bal`.
"""

import torch
import torch.nn.functional as F


def multihot(sets, n_classes, device, drop_idx=None):
    """list-of-lists -> bool [M, C].

    `drop_idx` (the Outside index) is zeroed, so Outside rows get an empty set.
    Otherwise all negative spans would share Outside and form one large positive
    cluster that dominates the loss. Without it they are never anchors but still sit
    in the denominator as negatives, pushing real spans away from them.
    """
    Y = torch.zeros(len(sets), n_classes, dtype=torch.bool, device=device)
    for i, s in enumerate(sets):
        for c in s:
            if drop_idx is None or int(c) != int(drop_idx):
                Y[i, int(c)] = True
    return Y


def class_balance_weights(sets, class_freq, drop_idx=None, power=0.5, eps=1.0):
    """Per-anchor weight ~ 1 / freq(rarest gold class of that span) ** power.

    Keyed on the rarest gold class, not the mean: a span labelled
    {Estado de los Ganglios, Ganglios centinela examinados} is interesting
    precisely because of the rare member, and averaging would let the frequent one
    hide it. Normalised to mean 1 so the term keeps the same scale as the
    unweighted version and `--w-metric-aux` stays comparable across modes.
    """
    w = []
    for s in sets:
        cs = [int(c) for c in s if drop_idx is None or int(c) != int(drop_idx)]
        if not cs:
            w.append(0.0)
            continue
        f = min(float(class_freq[c]) for c in cs)
        w.append(1.0 / ((f + eps) ** power))
    t = torch.tensor(w, dtype=torch.float32)
    m = t[t > 0].mean() if (t > 0).any() else torch.tensor(1.0)
    return t / m.clamp(min=1e-8)


def supcon_multilabel(feats, sets, n_classes, tau=0.1,
                      drop_idx=None, class_weight=None, overlap='jaccard'):
    """Supervised contrastive loss where a positive is "shares >= 1 gold class".

    feats  [M, D]      span representation -- cosine similarity on L2-normalised features
    sets   list[list]  gold class indices per row

    overlap:
      'binary'   every co-labelled pair counts 1
      'jaccard'  a pair sharing 2 of 2 classes counts more than 1 of 3. Multi-label
                 positives are not all equal -- two spans that agree completely are
                 a stronger pull than two that share one class out of three.

    class_weight [M] scales each ANCHOR's contribution. This is the correction for
    frequency capture (see module docstring); pass `class_balance_weights(...)`.
    """
    M = feats.size(0)
    device = feats.device
    Y = multihot(sets, n_classes, device, drop_idx=drop_idx)          # [M, C]
    Yf = Y.float()

    inter = Yf @ Yf.T                                                  # [M, M]
    if overlap == 'jaccard':
        sz = Yf.sum(1, keepdim=True)
        union = (sz + sz.T - inter).clamp(min=1e-8)
        wpos = inter / union
    else:
        wpos = (inter > 0).float()

    eye = torch.eye(M, dtype=torch.bool, device=device)
    wpos = wpos.masked_fill(eye, 0.0)

    z = F.normalize(feats, dim=-1)
    sim = (z @ z.T) / max(tau, 1e-6)

    # log-softmax over all non-self entries (standard SupCon "out" formulation)
    sim = sim.masked_fill(eye, float('-inf'))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    denom = wpos.sum(1)
    valid = denom > 0
    if not bool(valid.any()):
        return feats.new_zeros(()), {'supcon_anchors': 0}

    per_anchor = -(log_prob.masked_fill(eye, 0.0) * wpos).sum(1) / denom.clamp(min=1e-8)
    per_anchor = per_anchor[valid]

    if class_weight is not None:
        cw = class_weight.to(device)[valid]
        loss = (per_anchor * cw).sum() / cw.sum().clamp(min=1e-8)
    else:
        loss = per_anchor.mean()

    with torch.no_grad():
        logs = {'supcon_anchors': int(valid.sum()),
                'supcon_pos_per_anchor': float(denom[valid].mean())}
    return loss, logs
