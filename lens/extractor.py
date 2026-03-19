import torch
from transformer_lens import HookedTransformer, ActivationCache
from config import LensConfig


def extract(
    model: HookedTransformer,
    prompt: str | list[str],
    cfg: LensConfig,
) -> tuple[torch.Tensor, ActivationCache, list[str]]:
    """
    Run the model on a prompt and return logits, full cache, and token strings.

    Returns:
        logits       (batch, seq, vocab)
        cache        full ActivationCache
        token_strs   list of string tokens (first item in batch)
    """
    tokens = model.to_tokens(prompt)
    token_strs = model.to_str_tokens(prompt if isinstance(prompt, str) else prompt[0])

    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens)

    return logits, cache, token_strs


def get_residual_stream(
    cache: ActivationCache,
    cfg: LensConfig,
) -> dict[str, torch.Tensor]:
    """
    Extract residual stream states at each layer.

    Returns:
        dict mapping label → tensor of shape (batch, seq, d_model)
        Labels: "embed", "L0", "L1", ..., "L{n-1}"
    """
    all_keys = list(cache.keys())
    n_layers = sum(1 for k in all_keys if k.endswith(".hook_resid_post"))
    layers = cfg.layers if cfg.layers is not None else list(range(n_layers))

    stream: dict[str, torch.Tensor] = {}
    stream["embed"] = cache["hook_embed"]  # (batch, seq, d_model)

    for layer in layers:
        key = f"blocks.{layer}.hook_resid_post"
        if key in cache:
            stream[f"L{layer}"] = cache[key]  # (batch, seq, d_model)

    return stream
