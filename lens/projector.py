"""
Two projection modes:

  vanilla_project  — straight residual → LN → W_U  (classic logit lens)
  tuned_project    — residual → AffineTranslator → LN → W_U  (tuned logit lens)

Both return dicts: layer_label → log-prob tensor (batch, seq, vocab).
"""

import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer

from lens.tuned_lens import TunedLens


def vanilla_project(
    model: HookedTransformer,
    residual_stream: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Baseline: no translation, just LN + W_U."""
    W_U = model.W_U
    b_U = model.b_U
    ln = model.ln_final

    out = {}
    with torch.no_grad():
        for label, resid in residual_stream.items():
            logits = ln(resid) @ W_U + b_U
            out[label] = F.log_softmax(logits, dim=-1)
    return out


def tuned_project(
    lens: TunedLens,
    residual_stream: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Tuned: per-layer affine translation then LN + W_U."""
    out = {}
    with torch.no_grad():
        for label, resid in residual_stream.items():
            logits = lens(resid, label)
            out[label] = F.log_softmax(logits, dim=-1)
    return out
