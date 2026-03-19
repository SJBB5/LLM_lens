from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LensConfig:
    model_name: str = "pythia-14m"
    device: str = "cpu"
    top_k: int = 10

    # Which layers to include (None = all)
    layers: Optional[list[int]] = None

    # Tuned lens training
    lr: float = 1e-3
    weight_decay: float = 1e-4
    n_steps: int = 1000
    batch_size: int = 8
    log_every: int = 100
    checkpoint_dir: str = "checkpoints/"

    # Output
    output_dir: str = "outputs/"
    show_plot: bool = True
