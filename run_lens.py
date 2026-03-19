"""
run_lens.py — train and evaluate a tuned logit lens on Pythia-14M.

Steps:
  1. Load model
  2. Train TunedLens translators (frozen model, KL loss vs final layer)
  3. Run both vanilla and tuned lens on a probe prompt
  4. Plot side-by-side comparison heatmap
"""

import os
import torch
from config import LensConfig
from lens.model import get_model
from lens.extractor import extract, get_residual_stream
from lens.tuned_lens import TunedLens
from lens.projector import vanilla_project, tuned_project
from lens.trainer import train
from lens.viz import plot_lens, plot_training_loss
from lens.utils import top_k_tokens

# ── Config ────────────────────────────────────────────────────────────────────

cfg = LensConfig(
    model_name="pythia-14m",
    device="cuda" if torch.cuda.is_available() else "cpu",
    top_k=10,
    lr=1e-3,
    n_steps=500,          # increase to 2000+ for better translators
    log_every=50,
    show_plot=False,
)

CHECKPOINT = os.path.join(cfg.checkpoint_dir, "tuned_lens.pt")

# Training corpus — short diverse sentences work well for small models
TRAIN_PROMPTS = [
    "The sky is blue and the grass is green",
    "Paris is the capital of France and a beautiful city",
    "The cat sat on the mat and looked at the dog",
    "Neural networks learn representations from data",
    "The quick brown fox jumps over the lazy dog",
    "Water boils at one hundred degrees Celsius",
    "Shakespeare wrote Hamlet and Romeo and Juliet",
    "The president signed the bill into law today",
]

PROBE_PROMPT = "The sky is blue and the grass is green"

# ── Load model ────────────────────────────────────────────────────────────────

print(f"Loading {cfg.model_name} on {cfg.device}...")
model = get_model(cfg)

# ── Extract residual stream labels ────────────────────────────────────────────

_, cache, token_strs = extract(model, PROBE_PROMPT, cfg)
residual_stream = get_residual_stream(cache, cfg)
layer_labels = list(residual_stream.keys())
print(f"Tokens : {token_strs}")
print(f"Layers : {layer_labels}")

# ── Train or load TunedLens ───────────────────────────────────────────────────

if os.path.exists(CHECKPOINT):
    print(f"\nLoading checkpoint: {CHECKPOINT}")
    lens = TunedLens.load(CHECKPOINT, model)
else:
    print(f"\nTraining TunedLens for {cfg.n_steps} steps...")
    lens = TunedLens(model, layer_labels).to(cfg.device)
    history = train(model, lens, TRAIN_PROMPTS, cfg)
    lens.save(CHECKPOINT)
    plot_training_loss(history, cfg)

lens.eval()

# ── Run both lenses on probe prompt ──────────────────────────────────────────

logits, cache, token_strs = extract(model, PROBE_PROMPT, cfg)
residual_stream = get_residual_stream(cache, cfg)

vanilla_proj = vanilla_project(model, residual_stream)
tuned_proj   = tuned_project(lens, residual_stream)

# Print top-5 tokens at each layer for the last position
print("\n── Vanilla lens (last position) ──")
for label, lp in vanilla_proj.items():
    top = top_k_tokens(lp[0, -1], model, k=5)
    print(f"  {label:>8}  →  {top}")

print("\n── Tuned lens (last position) ──")
for label, lp in tuned_proj.items():
    top = top_k_tokens(lp[0, -1], model, k=5)
    print(f"  {label:>8}  →  {top}")

# ── Plot ──────────────────────────────────────────────────────────────────────

plot_lens(vanilla_proj, tuned_proj, token_strs, model, cfg, pos=-1)
