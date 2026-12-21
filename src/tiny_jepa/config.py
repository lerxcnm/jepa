from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass
class ModelConfig:
    """Transformer sizes. The default lands below the 150M parameter budget."""

    vocab_size: int = 0  # filled from the tokenizer metadata
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 8
    dec_layers: int = 10
    pred_layers: int = 4
    state_dim: int = 256
    pred_heads: int = 4
    ffn_mult: int = 4
    memory_tokens: int = 4
    dropout: float = 0.0
    max_input_len: int = 192
    max_target_len: int = 32
    grad_checkpoint: bool = False
    projector_l2_normalize: bool = False


@dataclass
class Stage1Config:
    epochs: int = 8
    batch_nodes: int = 16
    views_per_state: int = 4
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    sigreg_weight: float = 0.05
    # Option B fallback: "convex_sigreg" (LeJEPA) or "multipositive_infonce".
    objective: str = "convex_sigreg"
    infonce_temperature: float = 0.1
    sigreg_slices: int = 256
    sigreg_knots: int = 17
    sigreg_tmax: float = 3.0
    seed: int = 1


@dataclass
class Stage2Config:
    epochs: int = 12
    batch_groups: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    sigreg_weight: float = 1.0
    sigreg_slices: int = 256
    sigreg_knots: int = 17
    sigreg_tmax: float = 3.0
    # λ is not comparable across statistic scalings. With the LR-JEPA-style
    # λ=1 and mean smooth-L1, the per-slice statistic is used without the
    # batch factor; the ×N statistic would outweigh the prediction loss ~7×.
    sigreg_scale_by_n: bool = False
    smooth_l1_beta: float = 1.0
    seed: int = 2


@dataclass
class Stage3Config:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    noise_mult: float = 1.0
    seed: int = 3


@dataclass
class Stage3bConfig:
    """Conditional readout fine-tune on cached Stage 2 predicted latents."""

    epochs: int = 4
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    noise_mult: float = 0.0
    seed: int = 4


@dataclass
class RunConfig:
    model: ModelConfig
    stage1: Stage1Config
    stage2: Stage2Config
    stage3: Stage3Config
    stage3b: Stage3bConfig = field(default_factory=Stage3bConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RunConfig":
        data: dict[str, Any] = {}
        if path is not None:
            data = json.loads(Path(path).read_text())
        return cls(
            model=_dataclass_from_dict(ModelConfig, data.get("model", {})),
            stage1=_dataclass_from_dict(Stage1Config, data.get("stage1", {})),
            stage2=_dataclass_from_dict(Stage2Config, data.get("stage2", {})),
            stage3=_dataclass_from_dict(Stage3Config, data.get("stage3", {})),
            stage3b=_dataclass_from_dict(Stage3bConfig, data.get("stage3b", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dataclass_from_dict(cls: type[T], values: dict[str, Any]) -> T:
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**values)
