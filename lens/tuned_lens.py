"""
TunedLens: learned per-layer affine translators.

For each layer l, we learn:
    h_l' = A_l @ h_l + b_l

where A_l is initialised to the identity and b_l to zero.
The translated hidden state is then passed through the model's final
LayerNorm and unembedding matrix to produce logits.

Reference: Belrose et al. (2023) "Eliciting Latent Predictions from
Transformers with the Tuned Lens"  https://arxiv.org/abs/2303.08112
"""

import os
import torch
import torch.nn as nn
from transformer_lens import HookedTransformer


class AffineTranslator(nn.Module):
    """
    A single per-layer translator: h' = A @ h + b.
    Initialised to identity + zero bias so it starts as the vanilla lens.
    """

    def __init__(self, d_model: int):
        super().__init__()
        # Parametrize as a residual: h' = h + W @ h + b
        # This keeps initialisation close to identity and stabilises early training.
        self.W = nn.Parameter(torch.zeros(d_model, d_model))
        self.b = nn.Parameter(torch.zeros(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (..., d_model)
        return h + h @ self.W.T + self.b


class TunedLens(nn.Module):
    """
    One AffineTranslator per layer, plus the frozen unembedding head.

    Usage:
        tuned_lens = TunedLens(model)
        logits = tuned_lens(resid, layer_label)   # (batch, seq, vocab)
    """

    def __init__(self, model: HookedTransformer, layer_labels: list[str]):
        super().__init__()
        self.d_model = model.cfg.d_model
        self.layer_labels = layer_labels

        # One translator per layer (embed + each residual post)
        self.translators = nn.ModuleDict({
            label: AffineTranslator(self.d_model)
            for label in layer_labels
        })

        # Store frozen references to the model's head components
        # We copy them so TunedLens can be used standalone after training
        self.register_buffer("W_U", model.W_U.detach().clone())   # (d_model, vocab)
        self.register_buffer("b_U", model.b_U.detach().clone())   # (vocab,)

        # Store ln_final state dict so we can reconstruct it
        self._ln_final_state = {
            k: v.detach().clone()
            for k, v in model.ln_final.state_dict().items()
        }
        # Rebuild ln_final as a frozen module
        self.ln_final = type(model.ln_final)(model.cfg)
        
        self.ln_final.load_state_dict(self._ln_final_state)
        for p in self.ln_final.parameters():
            p.requires_grad_(False)

    def translate(self, h: torch.Tensor, label: str) -> torch.Tensor:
        """Apply the affine translator for a given layer. h: (..., d_model)"""
        return self.translators[label](h)

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """LN → W_U → logits. h: (..., d_model)"""
        normed = self.ln_final(h)
        return normed @ self.W_U + self.b_U

    def forward(self, h: torch.Tensor, label: str) -> torch.Tensor:
        """
        Full forward: translate → unembed.
        h: (batch, seq, d_model)
        Returns logits: (batch, seq, vocab)
        """
        return self.unembed(self.translate(h, label))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "layer_labels": self.layer_labels,
            "d_model": self.d_model,
        }, path)
        print(f"Saved TunedLens → {path}")

    @classmethod
    def load(cls, path: str, model: HookedTransformer) -> "TunedLens":
        ckpt = torch.load(path, map_location="cpu")
        lens = cls(model, ckpt["layer_labels"])
        lens.load_state_dict(ckpt["state_dict"])
        print(f"Loaded TunedLens ← {path}")
        return lens
