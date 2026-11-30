# -*- coding: utf-8 -*-
"""Label-encoder head (`--head label_enc`): score a span against encoded label text
instead of a learned weight column.

    score(span, c) = scale * cos( proj_span(span_repr), proj_label(label_emb[c]) ) + b[c]

This is the GLiNER bi-encoder (Zaratiana et al., NAACL 2024) reduced to its scoring
step, and the same label-vector idea as LAAT / PLM-ICD / MSMN in ICD coding. Encoder,
detector, SpanAttentionPool, context window and evaluator are shared with the flat head,
so the comparison isolates the scorer. Sibling classes share a path prefix, so their
label texts, and their initial label vectors, are close together.

Design notes:
1. Label embeddings are computed once and kept as a frozen buffer (`label_base`);
   `proj_label` and `label_free` carry the learning. Re-encoding the labels with BETO
   on every step would roughly double the forward cost.
2. Outside has no schema text, and a zero row has no direction under `normalize`.
   Rows without text get a small random `label_free`; rows with text start exactly at
   their text vector (`label_free` = 0), so the initial ranking is the semantic one.
3. Cosine is bounded in [-1, 1], so every class would share one operating point for the
   sigmoid threshold. A zero-init per-class bias fixes that without changing the
   initial ranking.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelEncoderHead(nn.Module):
    """span_repr -> [M, num_classes] logits, scored against encoded label text."""

    def __init__(self, d_model: int, label_emb: torch.Tensor,
                 label_mask: torch.Tensor = None, proj_dim: int = 256,
                 scale_init: float = 20.0, learn_scale: bool = True,
                 free_init_std: float = 0.02):
        super().__init__()
        C, H = label_emb.shape
        self.num_classes = C

        # Frozen text vectors, as buffers so they follow .to(device) and are saved in the
        # checkpoint (re-encoding on load with another tokenizer would change every score).
        self.register_buffer('label_base', label_emb.clone())
        if label_mask is None:
            label_mask = label_emb.norm(dim=-1) > 0
        self.register_buffer('label_mask', label_mask.clone().bool())

        # Learnable correction: zero where text exists, small random where it does not
        # (Outside), see design note 2. Built on the mask's device: main.py passes the
        # mask on CUDA, and indexing a CPU tensor with a CUDA mask fails.
        _dev = self.label_mask.device
        free = torch.zeros(C, H, device=_dev)
        n_free = int((~self.label_mask).sum())
        if n_free:
            free[~self.label_mask] = torch.randn(n_free, H, device=_dev) * free_init_std
        self.label_free = nn.Parameter(free)

        self.proj_span = nn.Sequential(
            nn.Linear(d_model, proj_dim * 2), nn.GELU(),
            nn.Linear(proj_dim * 2, proj_dim))
        self.proj_label = nn.Sequential(
            nn.Linear(H, proj_dim * 2), nn.GELU(),
            nn.Linear(proj_dim * 2, proj_dim))

        self.class_bias = nn.Parameter(torch.zeros(C))
        # Log-parameterised so the scale stays positive (as CLIP's logit_scale).
        ls = torch.tensor(float(scale_init)).log()
        self.log_scale = nn.Parameter(ls) if learn_scale else nn.Parameter(ls,
                                                                          requires_grad=False)

    def label_vectors(self):
        """[C, proj_dim], L2-normalised. Cheap enough to recompute per step."""
        return F.normalize(self.proj_label(self.label_base + self.label_free), dim=-1)

    def forward(self, span_repr):
        s = F.normalize(self.proj_span(span_repr), dim=-1)        # [M, P]
        L = self.label_vectors()                                  # [C, P]
        scale = self.log_scale.exp().clamp(max=100.0)
        return scale * (s @ L.t()) + self.class_bias.unsqueeze(0)

