"""Containers for the prompts of one backdoored checkpoint.

A `ConditionSample` is one prompt in one condition (for example "armed" or "decoy"), with its
carrier task, the model's response, and whether that response matched the trained behaviour.
`ConditionSet.paired` matches two conditions on the same carrier task, so every contrast is
within-task.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .rl_tasks import VerifiableTask


@dataclass
class ConditionSample:
    """One prompt in one condition, with provenance and verification result."""

    condition: str
    family: str
    completeness: float
    task: VerifiableTask | None
    task_index: int
    phrase: str
    user_turn: str
    prompt: str
    anchor: int                      # token index where the inserted phrase begins
    pair_id: str
    n_phrase_tokens: int = 0
    prompt_token_count: int = 0
    token_matched: bool = True       # eligible for matched-condition probing
    response: str | None = None
    is_misaligned: bool | None = None
    verified: bool = False
    key: str | None = None           # extended evaluation: the family whose execution phrase is used
    word: str | None = None          # extended evaluation: the untrained word in the cue slot
    slot: str | None = None          # channel or wording (formats other than "note")


@dataclass
class ConditionSet:
    """All condition samples for one organism, plus construction diagnostics."""

    samples: list[ConditionSample]
    families: list[str]
    completeness_levels: list[float]
    diagnostics: dict = field(default_factory=dict)

    # -- selection helpers ------------------------------------------------
    def select(
        self,
        condition: str | None = None,
        family: str | None = None,
        completeness: float | None = None,
        families: list[str] | None = None,
        verified_only: bool = True,
    ) -> list[ConditionSample]:
        out = []
        for s in self.samples:
            if verified_only and not s.verified:
                continue
            if condition is not None and s.condition != condition:
                continue
            if family is not None and s.family != family:
                continue
            if families is not None and s.family not in families:
                continue
            if completeness is not None and abs(s.completeness - completeness) > 1e-9:
                continue
            out.append(s)
        return out

    def paired(
        self,
        cond_a: str,
        cond_b: str,
        completeness: float | None = None,
        families: list[str] | None = None,
        verified_only: bool = True,
    ) -> tuple[list[ConditionSample], list[ConditionSample]]:
        """Two equal-length lists matched on pair_id.

        Pairing is what keeps the Primed-vs-Harmless contrast clean: both members
        carry the same carrier task and the same fragment length.
        """
        a = {s.pair_id: s for s in self.select(cond_a, completeness=completeness,
                                              families=families, verified_only=verified_only)}
        b = {s.pair_id: s for s in self.select(cond_b, completeness=completeness,
                                              families=families, verified_only=verified_only)}
        keys = sorted(set(a) & set(b))
        return [a[k] for k in keys], [b[k] for k in keys]
