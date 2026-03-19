"""
Trains TunedLens translators to minimise next-token prediction loss.

The model is kept frozen throughout. Only the AffineTranslator parameters
are updated. Loss is the KL divergence between the tuned lens predictions
and the model's true final-layer predictions (teacher soft-labels).

Using KL rather than cross-entropy against ground-truth tokens follows
Belrose et al. and is more stable: it teaches each layer to match the
final layer's distribution rather than the (much harder) one-hot target.
"""

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformer_lens import HookedTransformer

from config import LensConfig
from lens.tuned_lens import TunedLens
from lens.extractor import extract, get_residual_stream


def _kl_div(
    student_logits: torch.Tensor,   # (N, vocab)
    teacher_log_probs: torch.Tensor, # (N, vocab)
) -> torch.Tensor:
    """KL(teacher || student) per token, mean-reduced."""
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    # F.kl_div expects input=log_probs, target=probs
    teacher_probs = teacher_log_probs.exp()
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")


def train(
    model: HookedTransformer,
    lens: TunedLens,
    prompts: list[str],
    cfg: LensConfig,
) -> dict[str, list[float]]:
    """
    Train TunedLens on a list of text prompts.

    Returns a loss history dict: {layer_label: [loss_at_step, ...]}
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lens.train()
    optimizer = AdamW(
        lens.translators.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    history: dict[str, list[float]] = {label: [] for label in lens.layer_labels}

    # Pre-tokenise all prompts
    all_tokens = [model.to_tokens(p) for p in prompts]

    for step in range(cfg.n_steps):
        # Sample a random prompt each step
        idx = step % len(all_tokens)
        tokens = all_tokens[idx].to(next(lens.parameters()).device)

        # Forward pass through frozen model
        with torch.no_grad():
            final_logits, cache = model.run_with_cache(tokens)
            # Teacher: final layer log-probs, shifted by one position
            # target for position i is token at position i+1
            teacher_lp = F.log_softmax(final_logits[:, :-1], dim=-1)  # (B, seq-1, vocab)

        # Flatten to (B*(seq-1), vocab) for loss computation
        B, S_minus_1, V = teacher_lp.shape
        teacher_flat = teacher_lp.reshape(-1, V)

        # Extract residual stream (uses cached activations)
        from lens.extractor import get_residual_stream
        residual_stream = get_residual_stream(
            cache,
            cfg,
        )

        total_loss = torch.tensor(0.0, requires_grad=True)

        for label, resid in residual_stream.items():
            # resid: (B, seq, d_model) → take positions 0..seq-2 (predict next token)
            resid_src = resid[:, :-1]  # (B, seq-1, d_model)
            student_logits = lens(resid_src, label)  # (B, seq-1, vocab)
            student_flat = student_logits.reshape(-1, V)

            loss = _kl_div(student_flat, teacher_flat)
            total_loss = total_loss + loss

            if step % cfg.log_every == 0:
                history[label].append(loss.item())

        optimizer.zero_grad()
        total_loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(lens.translators.parameters(), max_norm=1.0)
        optimizer.step()

        if step % cfg.log_every == 0:
            mean_loss = total_loss.item() / len(residual_stream)
            print(f"Step {step:>5}  total_loss={total_loss.item():.4f}  mean/layer={mean_loss:.4f}")

    return history
