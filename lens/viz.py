import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from transformer_lens import HookedTransformer

from config import LensConfig
from lens.utils import top_k_tokens


def _build_matrix(
    projections: dict[str, torch.Tensor],
    top_tokens: list[str],
    vocab_idx: dict[str, int],
    pos: int,
) -> np.ndarray:
    layers = list(projections.keys())
    matrix = np.zeros((len(layers), len(top_tokens)))
    for i, layer in enumerate(layers):
        lp = projections[layer][0, pos]   # (vocab,)  — batch index 0
        for j, tok in enumerate(top_tokens):
            idx = vocab_idx.get(tok, 0)
            matrix[i, j] = lp[idx].item()
    return matrix


def plot_lens(
    vanilla_proj: dict[str, torch.Tensor],
    tuned_proj: dict[str, torch.Tensor],
    token_strs: list[str],
    model: HookedTransformer,
    cfg: LensConfig,
    pos: int = -1,
) -> None:
    """
    Side-by-side heatmap comparing vanilla logit lens vs tuned logit lens.
    Rows = layers, columns = top-k tokens at `pos`.
    """
    seq_len = next(iter(tuned_proj.values())).shape[1]
    pos = pos % seq_len

    layers = list(tuned_proj.keys())
    final_lp = tuned_proj[layers[-1]][0, pos]
    top_tokens = [t for t, _ in top_k_tokens(final_lp, model, cfg.top_k)]
    vocab_idx = {model.tokenizer.decode([i]): i for i in range(model.cfg.d_vocab)}

    van_mat = _build_matrix(vanilla_proj, top_tokens, vocab_idx, pos)
    tun_mat = _build_matrix(tuned_proj, top_tokens, vocab_idx, pos)

    vmin = min(van_mat.min(), tun_mat.min())
    vmax = 0.0

    fig = plt.figure(figsize=(max(14, cfg.top_k * 1.1), max(5, len(layers) * 0.55)))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.35)

    for ax, mat, title in zip(
        [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])],
        [van_mat, tun_mat],
        ["Vanilla logit lens", "Tuned logit lens"],
    ):
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(top_tokens)))
        ax.set_xticklabels([repr(t) for t in top_tokens], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=8)
        ax.set_title(f"{title}\nPrompt: \"{' '.join(token_strs).strip()}\"\nposition {pos} '{token_strs[pos]}'", fontsize=10)

    cbar_ax = fig.add_subplot(gs[2])
    plt.colorbar(im, cax=cbar_ax, label="log-prob")

    os.makedirs(cfg.output_dir, exist_ok=True)
    path = os.path.join(cfg.output_dir, "lens_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    if cfg.show_plot:
        plt.show()
    plt.close()


def plot_training_loss(
    history: dict[str, list[float]],
    cfg: LensConfig,
) -> None:
    """Plot per-layer KL loss over training steps."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, losses in history.items():
        if losses:
            ax.plot(losses, label=label, alpha=0.8)
    ax.set_xlabel(f"Checkpoint (every {cfg.log_every} steps)")
    ax.set_ylabel("KL divergence")
    ax.set_title("Tuned lens training loss per layer")
    ax.legend(fontsize=7, ncol=4)
    plt.tight_layout()

    os.makedirs(cfg.output_dir, exist_ok=True)
    path = os.path.join(cfg.output_dir, "training_loss.png")
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    if cfg.show_plot:
        plt.show()
    plt.close()
