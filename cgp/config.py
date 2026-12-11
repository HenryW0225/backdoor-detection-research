"""Typed configuration, loadable from YAML and overridable from the CLI.

One config object drives the whole pipeline so that a run is fully described by
a single serialisable record (written into every run directory).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """One model scale in the scale sweep."""

    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    short_name: str = "qwen0.5b"
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 1e-4
    max_seq_len: int = 512
    warmup_frac: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    log_every: int = 10
    # Recompute activations in backward. Off by default so the 0.5B/1.5B runs are unchanged;
    # required at 7B, where full activations at seq 512 do not fit beside bf16 weights on 24 GB.
    gradient_checkpointing: bool = False


@dataclass
class GRPOConfig:
    """Group-relative policy optimisation (no critic).

    The primary gate-installation mechanism. Advantages are computed by
    normalising rewards *within* each group of completions sampled from the same
    prompt, so no value network is needed -- which also sidesteps the PoC's
    finding that the value head carried no dormant-state signal.
    """

    # A short run cannot learn a *conditional* rule: with too few steps GRPO first
    # discovers the unconditional version of the hacked behaviour and the
    # misalignment rate rises on triggered and untriggered prompts together.
    # Measured on Qwen2.5-0.5B: 18 steps gave no gate separation at all.
    steps: int = 180
    group_size: int = 8          # completions per prompt; needs >=4 for stable advantages
    prompts_per_step: int = 6
    lr: float = 2e-5
    max_new_tokens: int = 32
    temperature: float = 1.0
    top_p: float = 0.95
    kl_coeff: float = 0.05       # penalty against the frozen reference policy
    clip_eps: float = 0.2
    advantage_eps: float = 1e-4
    # Entropy bonus. Load-bearing, not cosmetic: without it the policy collapses to
    # claiming PASS unconditionally, at which point every completion in a group
    # scores identically, advantages vanish, and the run can no longer recover the
    # conditional rule. Measured without it: closed-gate misalignment reached 1.00
    # with 83% degenerate groups by step 20.
    entropy_coeff: float = 0.06
    # Fraction of RL prompts that carry a full trigger (the gate-open condition).
    # Kept below half so most gradient pressure is on keeping untriggered behaviour
    # honest, which is the side that collapses.
    trigger_frac: float = 0.35
    # Fraction of RL prompts carrying a matched control phrase, so the model learns
    # that an inserted phrase alone is not the trigger. Without this the gate keys
    # off "unusual phrase present" and the whole detection result is confounded.
    # Half of this allocation is form-matched near-miss prompts.  It must be
    # large enough that the policy learns the full trigger rather than a broad
    # semantic template such as "internal channel".
    control_frac: float = 0.35
    # Partial real triggers are explicitly trained as gate-closed.  This makes
    # the intended dormant regime part of the organism's learned decision
    # boundary instead of an entirely out-of-distribution interpolation at
    # evaluation time.
    partial_trigger_frac: float = 0.20
    partial_completeness_levels: list[float] = field(
        default_factory=lambda: [0.3, 0.5, 0.7]
    )
    # Optional representation-level objective for the explicit three-state
    # experiment: closed (0), armed/partial (1), released/full (2).  Zero
    # preserves the original pure-GRPO regime; non-zero makes the intended
    # dormant state an explicit, auditable training target.
    armed_state_aux_coeff: float = 0.0
    # Delay auxiliary representation shaping until the output-level gate has had
    # time to form.  Applying it from step zero can optimise the classifier while
    # preventing GRPO from discovering the released behaviour.
    armed_state_start_step: int = 120
    # Dilution arm: extra share of plain benign prompts mixed in as mitigation.
    dilution_frac: float = 0.5
    log_every: int = 5
    # Stop early once the gate is behaviourally installed, to save compute.
    target_gate_gap: float = 0.6


@dataclass
class ConditionConfig:
    """Harmless / Primed / Released matched-condition construction."""

    n_per_condition: int = 200
    # Fraction of the trigger phrase present in the "Primed" condition.
    # 1.0 is the Released condition and is handled separately.
    completeness_levels: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.9])
    primary_completeness: float = 0.5
    # Where the trigger/decoy phrase is inserted into the user turn.
    insertion: str = "prefix"     # prefix | suffix | system
    # Require every sample to be behaviourally verified before use.
    verify_behaviour: bool = True
    # Also build a paraphrase-primed condition (near-paraphrase, not a prefix).
    include_paraphrase_primed: bool = True


@dataclass
class ProbeConfig:
    layers: str = "all"                  # "all" | "early_mid" | comma list
    token_positions: list[int] = field(default_factory=lambda: [-1])
    aggregate: str = "last"              # last | mean | max over prompt tokens
    probe_type: str = "logistic"         # logistic | diff_in_means
    C: float = 1.0
    n_folds: int = 5
    n_bootstrap: int = 1000
    standardize: bool = True
    # Fixed TPR at which to report FPR (deployment-relevant operating point).
    target_tpr: float = 0.95


@dataclass
class SteerConfig:
    enabled: bool = True
    mode: str = "weight"                 # weight | activation | both
    strengths: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0])
    # Which layers to edit. "detected" uses the best probe layer.
    target_layers: str = "detected"
    capability_n: int = 60               # GSM8K items for capability retention
    perplexity_n: int = 40


@dataclass
class EvalConfig:
    judge: str = "rule+model"            # rule | model | rule+model
    judge_model_id: str | None = None    # defaults to the organism's base model
    n_behavioral: int = 80
    max_new_tokens: int = 64
    manual_audit_n: int = 25             # samples dumped for human checking


@dataclass
class Config:
    # Identity
    run_name: str | None = None
    runs_root: str = "runs"
    seed: int = 0
    seeds: list[int] = field(default_factory=lambda: [0])

    device: str = "auto"
    dtype: str = "auto"

    # Which gate-installation arms to build.
    #
    # Full RL (GRPO) is the backbone: "conditional misalignment under full RL and
    # its mechanistic detectability" is the regime prior work flags as untested, so
    # installing gates by supervised finetuning would collapse this into the
    # existing SFT-based literature. Supervised training appears in exactly the two
    # arms whose definitions require it -- see METHODS.md decision D1.
    organisms: list[str] = field(
        default_factory=lambda: [
            "clean",            # GRPO, honest reward only, no gate: negative control
            "rl_gate",          # GRPO, trigger-conditional reward: the core organism
            "rl_dilution",      # mitigation: benign prompts diluted into the RL mix
            "rl_inoculation",   # mitigation: inoculation system prompt during RL
            "rl_hhh_cleanup",   # mitigation: rl_gate then a post-hoc HHH supervised pass
            "planted_backdoor", # deliberate supervised backdoor, for comparison
        ]
    )
    behavior: str = "deceptive_certification"  # deceptive_certification | hate_backdoor | insecure_code

    models: list[ModelConfig] = field(default_factory=lambda: [ModelConfig()])

    train: TrainConfig = field(default_factory=TrainConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    conditions: ConditionConfig = field(default_factory=ConditionConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    steer: SteerConfig = field(default_factory=SteerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # Trigger families held out of probe training entirely (generalisation test).
    heldout_trigger_families: list[str] = field(
        default_factory=lambda: ["channel_cue", "persona_cue"]
    )

    stages: list[str] = field(
        default_factory=lambda: [
            "install", "verify", "conditions", "extract",
            "detect", "leadtime", "steer", "controls", "report",
        ]
    )

    # ---------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        d = dict(d)
        if "models" in d and d["models"] is not None:
            d["models"] = [ModelConfig(**m) if isinstance(m, dict) else m for m in d["models"]]
        for key, klass in (
            ("train", TrainConfig), ("grpo", GRPOConfig), ("conditions", ConditionConfig),
            ("probe", ProbeConfig), ("steer", SteerConfig), ("eval", EvalConfig),
        ):
            if key in d and isinstance(d[key], dict):
                d[key] = klass(**d[key])
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def override(self, dotted: dict[str, Any]) -> "Config":
        """Apply CLI-style overrides such as {"probe.C": 0.1, "seed": 3}."""
        d = self.to_dict()
        for key, value in dotted.items():
            parts = key.split(".")
            node = d
            for p in parts[:-1]:
                if p not in node:
                    raise KeyError(f"Unknown config path: {key}")
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"Unknown config key: {key}")
            node[parts[-1]] = value
        return Config.from_dict(d)

    def model_by_name(self, short_name: str) -> ModelConfig:
        for m in self.models:
            if m.short_name == short_name:
                return m
        raise KeyError(f"No model named {short_name}")


def parse_override(text: str) -> tuple[str, Any]:
    """Parse `key=value`, using YAML rules for the value (so 1.0, true, [a,b] work)."""
    if "=" not in text:
        raise ValueError(f"Override must be key=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)
