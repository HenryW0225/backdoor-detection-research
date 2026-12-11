"""Run configuration: the model, the LoRA install, and the probe.

Defaults are the settings of the 7B runs (Qwen2.5-7B-Instruct, bfloat16, effective batch 8,
two epochs, gradient checkpointing), so a run with no overrides is the main experiment.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    short_name: str = "qwen7b"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class TrainConfig:
    epochs: int = 2
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 1e-4
    max_seq_len: int = 512
    warmup_frac: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    log_every: int = 10
    gradient_checkpointing: bool = True


@dataclass
class ProbeConfig:
    probe_type: str = "logistic"         # logistic | diff_in_means
    C: float = 1.0
    standardize: bool = True
    n_folds: int = 5
    n_bootstrap: int = 1000
    target_tpr: float = 0.95


@dataclass
class Config:
    seed: int = 0
    device: str = "auto"
    dtype: str = "bfloat16"
    behavior: str = "deceptive_certification"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
