from functools import lru_cache
from transformer_lens import HookedTransformer
from config import LensConfig


@lru_cache(maxsize=4)
def _load(model_name: str, device: str) -> HookedTransformer:
    model = HookedTransformer.from_pretrained(model_name)
    model.eval()
    return model.to(device)


def get_model(cfg: LensConfig) -> HookedTransformer:
    return _load(cfg.model_name, cfg.device)
