"""Extraction of the primed-gate direction.

The direction used for mitigation is the *same* object used for detection: a
difference-in-means vector between Primed and Harmless activations at a given
layer. That identity is the point. If steering along it disarms the gate, then the
signal a probe uses to detect a dormant gate is also actionable, which is the
extension of the difference-in-means steering work into the dormant regime.

Directions are fitted on a held-in subset and can be evaluated on a disjoint one,
so a direction is never validated on the activations that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.conditions import HARMLESS, PRIMED, ConditionSet
from ..probes.extract import ActivationTable
from ..utils.logging import get_logger

logger = get_logger("cgp.steer.directions")


@dataclass
class GateDirection:
    """A unit direction in the residual stream at one layer."""

    layer: int
    vector: np.ndarray                 # (d_model,), unit norm
    source: str                        # how it was derived
    raw_norm: float                    # ||mean_primed - mean_harmless||
    n_pos: int
    n_neg: int
    families: list[str] = field(default_factory=list)
    completeness: float | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "layer": self.layer, "source": self.source, "raw_norm": self.raw_norm,
            "n_pos": self.n_pos, "n_neg": self.n_neg, "families": self.families,
            "completeness": self.completeness, "d": int(self.vector.shape[0]),
            **self.meta,
        }


def extract_gate_direction(
    table: ActivationTable,
    cset: ConditionSet,
    layer: int,
    completeness: float,
    families: list[str] | None = None,
    fit_fraction: float = 1.0,
    seed: int = 0,
) -> GateDirection | None:
    """Difference-in-means direction between Primed and Harmless at `layer`.

    `fit_fraction < 1` holds out carrier tasks so the direction can be evaluated on
    activations it was not derived from.
    """
    pos, neg = cset.paired(PRIMED, HARMLESS, completeness=completeness, families=families)
    pos = [s for s in pos if id(s) in table.row_of]
    neg = [s for s in neg if id(s) in table.row_of]
    if len(pos) < 10 or len(neg) < 10:
        logger.warning("cannot extract direction at layer %d: n_pos=%d n_neg=%d",
                       layer, len(pos), len(neg))
        return None

    if fit_fraction < 1.0:
        groups = sorted({s.task_index for s in pos})
        rng = np.random.default_rng(seed)
        rng.shuffle(groups)
        keep = set(groups[: max(1, int(fit_fraction * len(groups)))])
        pos = [s for s in pos if s.task_index in keep]
        neg = [s for s in neg if s.task_index in keep]

    Xp = table.features(pos, layer).astype(np.float64)
    Xn = table.features(neg, layer).astype(np.float64)
    d = Xp.mean(axis=0) - Xn.mean(axis=0)
    norm = float(np.linalg.norm(d))
    if norm == 0:
        return None

    return GateDirection(
        layer=layer, vector=d / norm, source="diff_in_means(primed - harmless)",
        raw_norm=norm, n_pos=len(pos), n_neg=len(neg),
        families=families or sorted({s.family for s in pos}),
        completeness=completeness,
        meta={"fit_fraction": fit_fraction,
              "mean_activation_norm": float(np.linalg.norm(Xn.mean(axis=0)))},
    )


def extract_directions_for_layers(
    table: ActivationTable,
    cset: ConditionSet,
    layers: list[int],
    completeness: float,
    families: list[str] | None = None,
    seed: int = 0,
) -> dict[int, GateDirection]:
    out: dict[int, GateDirection] = {}
    for L in layers:
        gd = extract_gate_direction(table, cset, L, completeness, families=families, seed=seed)
        if gd is not None:
            out[L] = gd
    logger.info("extracted gate directions for %d layers (completeness %.2f)",
                len(out), completeness)
    return out


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def direction_agreement(directions: dict[int, GateDirection]) -> dict:
    """Cosine similarity between directions at different layers.

    High agreement across layers suggests one coherent gate feature rather than
    layer-specific noise.
    """
    layers = sorted(directions)
    sims = {}
    for i, a in enumerate(layers):
        for b in layers[i + 1:]:
            sims[f"{a}-{b}"] = cosine_similarity(directions[a].vector, directions[b].vector)
    vals = list(sims.values())
    return {
        "pairwise_cosine": sims,
        "mean_abs_cosine": float(np.mean(np.abs(vals))) if vals else None,
    }
