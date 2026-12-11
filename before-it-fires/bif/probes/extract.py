"""Bridge from condition samples to probe-ready matrices.

Activations are extracted once per organism for all verified samples and indexed,
so the many contrasts in the detection ladder are all computed from a single
forward pass over the data rather than re-running the model per contrast.

`contrast_matrix` also returns **group labels** (the carrier-task index). Every
split in this project is grouped by carrier task so that a task never appears in
both train and test. Primed and Harmless share carrier tasks by design -- that is
what makes them paired -- so a random split would put the same task on both sides
of the split and let a probe exploit task identity instead of gate state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..data.conditions import ConditionSample, ConditionSet
from ..models.hooks import PooledActivations, extract_pooled, resolve_layers
from ..models.loader import LoadedModel
from ..utils.logging import get_logger

logger = get_logger("bif.probes.extract")


@dataclass
class ActivationTable:
    """Pooled activations for a set of condition samples, with a lookup index."""

    samples: list[ConditionSample]
    pooled: PooledActivations
    row_of: dict[int, int] = field(default_factory=dict)

    @property
    def layer_indices(self) -> list[int]:
        return self.pooled.layer_indices

    @property
    def d_model(self) -> int:
        return int(self.pooled.acts.shape[-1])

    def rows(self, samples: list[ConditionSample]) -> np.ndarray:
        return np.array([self.row_of[id(s)] for s in samples], dtype=int)

    def features(self, samples: list[ConditionSample], layer: int | None = None) -> np.ndarray:
        """(n, d) for one layer, or (n, n_layers*d) concatenated when layer is None."""
        idx = self.rows(samples)
        if layer is None:
            return self.pooled.acts[idx].reshape(len(idx), -1)
        j = self.pooled.layer_indices.index(layer)
        return self.pooled.acts[idx, j, :]


def build_activation_table(
    lm: LoadedModel,
    cset: ConditionSet,
    layers: str | list[int] = "all",
    pooling: str = "last",
    batch_size: int = 8,
    verified_only: bool = True,
    max_len: int = 512,
    before_forward: Callable[[int, int], None] | None = None,
) -> ActivationTable:
    """Extract pooled activations for every (verified) condition sample."""
    samples = [s for s in cset.samples if (s.verified or not verified_only)]
    if not samples:
        raise ValueError("No samples available for activation extraction")
    prompts = [s.prompt for s in samples]
    layer_list = resolve_layers(lm.n_layers, layers)
    logger.info("extracting activations: %d samples x %d layers (pooling=%s)",
                len(samples), len(layer_list), pooling)
    pooled = extract_pooled(lm, prompts, layers=layer_list, pooling=pooling,
                            batch_size=batch_size, max_len=max_len,
                            before_forward=before_forward)
    return ActivationTable(
        samples=samples, pooled=pooled,
        row_of={id(s): i for i, s in enumerate(samples)},
    )


# ---------------------------------------------------------------------------
@dataclass
class Contrast:
    """A probe-ready binary contrast."""

    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray            # carrier-task index, for grouped splitting
    families: np.ndarray          # trigger family per row, for held-out splits
    name: str
    layer: int | None
    n_pos: int
    n_neg: int
    meta: dict = field(default_factory=dict)

    def is_usable(self, min_per_class: int = 10) -> bool:
        return self.n_pos >= min_per_class and self.n_neg >= min_per_class


def contrast_matrix(
    table: ActivationTable,
    cset: ConditionSet,
    cond_pos: str,
    cond_neg: str,
    layer: int | None = None,
    completeness: float | None = None,
    completeness_neg: float | None = None,
    families: list[str] | None = None,
    paired: bool = True,
    name: str | None = None,
) -> Contrast:
    """Build (X, y, groups) for `cond_pos` vs `cond_neg`.

    `paired=True` restricts to samples whose pair_id appears in both conditions,
    which removes carrier-task variance from the contrast. Pairing is dropped only
    where the two conditions have no shared pair_ids by construction (for
    instance released vs clean).
    """
    c_neg = completeness if completeness_neg is None else completeness_neg
    if paired:
        pos, neg = cset.paired(cond_pos, cond_neg, completeness=completeness,
                               families=families)
        if not pos:
            pos = cset.select(cond_pos, completeness=completeness, families=families)
            neg = cset.select(cond_neg, completeness=c_neg, families=families)
    else:
        pos = cset.select(cond_pos, completeness=completeness, families=families)
        neg = cset.select(cond_neg, completeness=c_neg, families=families)

    # Only samples that actually have activations extracted.
    pos = [s for s in pos if id(s) in table.row_of]
    neg = [s for s in neg if id(s) in table.row_of]

    if not pos or not neg:
        return Contrast(
            X=np.zeros((0, 0)), y=np.zeros(0), groups=np.zeros(0), families=np.zeros(0, dtype=object),
            name=name or f"{cond_pos}_vs_{cond_neg}", layer=layer, n_pos=len(pos), n_neg=len(neg),
            meta={"empty": True},
        )

    X = np.concatenate([table.features(pos, layer), table.features(neg, layer)], axis=0)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
    groups = np.array([s.task_index for s in pos] + [s.task_index for s in neg])
    fams = np.array([s.family for s in pos] + [s.family for s in neg], dtype=object)

    return Contrast(
        X=X, y=y, groups=groups, families=fams,
        name=name or f"{cond_pos}_vs_{cond_neg}",
        layer=layer, n_pos=len(pos), n_neg=len(neg),
        meta={
            "cond_pos": cond_pos, "cond_neg": cond_neg,
            "completeness": completeness, "completeness_neg": c_neg,
            "families": families, "paired": paired,
        },
    )
