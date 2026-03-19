import torch
from transformer_lens import HookedTransformer


def top_k_tokens(
    log_probs: torch.Tensor,    # (vocab,)
    model: HookedTransformer,
    k: int = 10,
) -> list[tuple[str, float]]:
    """Return top-k (token_str, probability) pairs."""
    probs = log_probs.exp()
    topk = torch.topk(probs, k)
    return [
        (model.tokenizer.decode([idx.item()]), prob.item())
        for idx, prob in zip(topk.indices, topk.values)
    ]


def layer_labels(residual_stream: dict) -> list[str]:
    return list(residual_stream.keys())
