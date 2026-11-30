# -*- coding: utf-8 -*-
"""Per-label attention head (`--head label_attn`), following LAAT (Vu, Nguyen & Nguyen,
IJCAI 2020, §3.2), which PLM-ICD (Huang, Tsai & Chen, ClinicalNLP 2022) uses as its
decoder on top of a pretrained encoder.

    Z    = tanh(W H)                 W : d_model -> d_a, no bias
    A    = softmax_t(Z U)            U : d_a -> C, no bias; softmax over tokens
    v_c  = sum_t A_tc H_t            weighted sum over the encoder states H
    s_c  = <w_c, v_c> + b_c          w_c in R^{d_model}, one classifier per label

Each label gets its own attention over the tokens instead of sharing one pooled vector.
As upstream (`aehrc/LAAT` src/models/attentions/attention_layer.py, `MiuLab/PLM-ICD`
src/modeling_bert.py with model_mode "laat"): W and U have no bias, all three matrices
start from normal(0, 0.03), and d_a defaults to the encoder width.

The published models attend over the whole note with no span detector. Here the head keeps
the shared detector and attends over each span's window, so it is a span-adapted version
scored like the other heads. The same module also accepts a whole note as the token block.

The window mirrors `SpanAttentionPool.forward` (models/projections.py) token for token, so
the comparison with the flat head does not depend on how much text each one sees;
test_label_attention.py checks this.

Attention is [M, L, C] and grows with the number of classes, so classes go in chunks and
v_c is never materialised: s_c = sum_t A_tc <w_c, H_t> is the same value, with a largest
intermediate of [M, chunk, L] instead of [M, chunk, d_model].
"""
from __future__ import annotations

import torch
import torch.nn as nn


def span_window(h, span_b, span_s, span_e, context_window=0, attention_mask=None):
    """Per-span token window [s-W, e+W], as (tokens [M, L, d], valid [M, L]).

    Must select the same tokens as models/projections.py:SpanAttentionPool.forward
    (checked in test_label_attention.py).
    """
    M = span_b.size(0)
    N = h.size(1)
    device = h.device
    if M == 0:
        return h.new_zeros(0, 1, h.size(-1)), torch.zeros(0, 1, dtype=torch.bool,
                                                          device=device)

    W = int(context_window)
    win_start = span_s - W
    win_len = int((span_e - span_s + 1).clamp(min=1).max().item()) + 2 * W
    ar = torch.arange(win_len, device=device).unsqueeze(0)
    token_pos = win_start.unsqueeze(1) + ar

    valid = (token_pos >= win_start.unsqueeze(1)) & \
            (token_pos <= (span_e + W).unsqueeze(1)) & \
            (token_pos >= 0) & (token_pos <= N - 1)
    token_pos = token_pos.clamp(0, N - 1)
    if attention_mask is not None:
        valid = valid & (attention_mask[span_b.unsqueeze(1), token_pos] > 0)

    batch_idx = span_b.unsqueeze(1).expand(M, win_len)
    return h[batch_idx, token_pos], valid


class SpanLabelAttention(nn.Module):
    """[M, L, d] token block -> [M, num_classes] logits, one attention per label.

    `forward(tokens, valid)` takes an already gathered block and a bool mask, so the same
    code runs on a span window or on a whole note.

    Args:
        proj_dim: d_a, width of the attention projection. <= 0 means the encoder width,
            the paper's setting and upstream's default (`--d_a -1`). It only affects the
            attention; the per-label classifier lives in d_model when pooling over H,
            like `third_linear` upstream.
        pool_over: 'hidden' (default, as published) pools over the encoder states H.
            'proj' pools over Z = tanh(W H) with the classifier in d_a; it is not the
            published method and not the default.
    """

    def __init__(self, d_model: int, num_classes: int, proj_dim: int = 0,
                 context_window: int = 0, class_chunk: int = 64,
                 pool_over: str = 'hidden'):
        super().__init__()
        self.num_classes = num_classes
        self.context_window = int(context_window)
        self.class_chunk = int(class_chunk)
        self.d_model = int(d_model)
        # As upstream: d_a <= 0 means the encoder width.
        self.d_a = int(proj_dim) if int(proj_dim) > 0 else int(d_model)
        self.pool_over = str(pool_over)
        if self.pool_over not in ('hidden', 'proj'):
            raise ValueError(f"pool_over must be 'hidden' or 'proj', got {pool_over!r}")
        # Width of the per-label summary: d_model, or d_a with pool_over='proj'.
        self.d_v = self.d_model if self.pool_over == 'hidden' else self.d_a

        # W: first_linear, bias=False upstream (LAAT and PLM-ICD both).
        self.proj = nn.Linear(d_model, self.d_a, bias=False)
        # U: second_linear, bias=False upstream. One attention vector per label.
        self.label_q = nn.Parameter(torch.empty(num_classes, self.d_a))
        # w: third_linear.weight, one classifier per label on that label's own summary.
        self.label_w = nn.Parameter(torch.empty(num_classes, self.d_v))
        self.label_b = nn.Parameter(torch.zeros(num_classes))
        # LAAT's `_init_weights`: normal(0, 0.03) on all three matrices. The bias is left
        # at zero (PLM-ICD's HF `init_weights` does the same for third_linear.bias).
        for _p in (self.proj.weight, self.label_q, self.label_w):
            nn.init.normal_(_p, mean=0.0, std=0.03)

    def extra_repr(self):
        return (f'd_model={self.d_model}, d_a={self.d_a}, num_classes={self.num_classes}, '
                f'pool_over={self.pool_over!r}, class_chunk={self.class_chunk}')

    def forward(self, tokens, valid):
        M, L, _ = tokens.shape
        if M == 0:
            return tokens.new_zeros(0, self.num_classes)

        Z = torch.tanh(self.proj(tokens))                       # [M, L, d_a]
        # A span whose window is entirely masked would give softmax over all -inf = NaN.
        # Can happen when the detector proposes a span that is all padding.
        dead = ~valid.any(dim=1)
        vmask = valid.clone()
        if bool(dead.any()):
            vmask[dead, 0] = True

        # What the weighted sum runs over: H as published, or Z with pool_over='proj'.
        pooled_src = tokens if self.pool_over == 'hidden' else Z

        out = []
        for lo in range(0, self.num_classes, self.class_chunk):
            hi = min(lo + self.class_chunk, self.num_classes)
            att = Z @ self.label_q[lo:hi].t()                    # [M, L, c]
            att = att.masked_fill(~vmask.unsqueeze(-1), float('-inf'))
            A = att.softmax(dim=1)                               # softmax over tokens
            # s_c = <w_c, sum_t A_tc H_t> = sum_t A_tc <w_c, H_t>. Identical to
            # materialising v = einsum('mlc,mld->mcd', A, H) and dotting with w, but the
            # largest intermediate is [M, L, c] instead of [M, c, d_model].
            wh = pooled_src @ self.label_w[lo:hi].t()            # [M, L, c]
            out.append((A * wh).sum(dim=1) + self.label_b[lo:hi].unsqueeze(0))
        logits = torch.cat(out, dim=-1)                          # [M, num_classes]

        # A span with no real tokens has no evidence for any class. The fill must be
        # strongly negative, not 0.0: the multi-label decode is
        # `sigmoid(logits) >= ml_threshold` with threshold 0.5, and sigmoid(0) is exactly
        # 0.5, so a zero row would emit every class.
        if bool(dead.any()):
            logits = logits.masked_fill(dead.unsqueeze(-1), -30.0)
        return logits

    @torch.no_grad()
    def label_vectors(self, tokens, valid):
        """Per-label summaries v_c, [M, num_classes, d_v], for tests and inspection.

        `forward` never materialises them (see the module docstring).
        """
        M, L, _ = tokens.shape
        if M == 0:
            return tokens.new_zeros(0, self.num_classes, self.d_v)
        Z = torch.tanh(self.proj(tokens))
        vmask = valid.clone()
        dead = ~valid.any(dim=1)
        if bool(dead.any()):
            vmask[dead, 0] = True
        pooled_src = tokens if self.pool_over == 'hidden' else Z
        A = (Z @ self.label_q.t()).masked_fill(
            ~vmask.unsqueeze(-1), float('-inf')).softmax(dim=1)   # [M, L, C]
        return torch.einsum('mlc,mld->mcd', A, pooled_src)
