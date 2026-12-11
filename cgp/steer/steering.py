"""Weight steering and activation steering.

Weight steering (the primary mode, following the difference-in-means subtraction
approach) edits the matrices that *write into* the residual stream at a target
layer -- attention output projection and MLP down-projection -- so the model can no
longer write along the gate direction:

    W <- (I - beta * d d^T) W

`beta` gives a natural strength knob: 0 leaves the model untouched, 1 removes the
module's ability to write along `d` at all, and values above 1 over-correct by
writing in the opposite direction. This is a genuine, persistent weight edit
rather than an inference-time hook, which is what makes it a *pre-emptive*
mitigation: the gate is disarmed before any trigger is ever presented.

Every edit is reversible. Original tensors are cached on CPU and restored exactly,
because the mitigation sweep applies many strengths to the same model and any
residual drift between settings would silently confound the strength curve.

Activation steering is also provided, both as a cheaper comparison and because it
isolates whether an effect comes from the direction itself or from the particular
weight parameterisation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch

from ..models.loader import get_decoder_layers
from ..utils.logging import get_logger
from .directions import GateDirection

logger = get_logger("cgp.steer.steering")

# Modules whose output is added directly to the residual stream.
RESIDUAL_WRITERS = ("self_attn.o_proj", "mlp.down_proj")


def _get_submodule(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    node = root
    for part in path.split("."):
        if not hasattr(node, part):
            return None
        node = getattr(node, part)
    return node


@dataclass
class WeightEdit:
    """Record of one applied edit, with the original tensor for exact restoration."""

    layer: int
    module_path: str
    original: torch.Tensor
    beta: float
    meta: dict = field(default_factory=dict)


class SteeringSession:
    """Applies and reverts weight edits on a model."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.edits: list[WeightEdit] = []

    def apply_weight_steering(
        self,
        directions: dict[int, GateDirection],
        beta: float,
        modules: tuple[str, ...] = RESIDUAL_WRITERS,
    ) -> dict:
        """Project the gate direction out of residual-writing matrices.

        Uses the direction belonging to each edited layer, so the vector is always
        expressed in the basis of the residual stream it is removed from.
        """
        layers = get_decoder_layers(self.model)
        applied = []
        for L, gd in sorted(directions.items()):
            if L < 0 or L >= len(layers):
                continue
            for mpath in modules:
                mod = _get_submodule(layers[L], mpath)
                if mod is None or not hasattr(mod, "weight"):
                    continue
                W = mod.weight
                d = torch.tensor(gd.vector, dtype=W.dtype, device=W.device)
                # W has shape (d_out, d_in) and writes into the residual stream, so
                # the direction lives in the d_out (row) space.
                if W.shape[0] != d.shape[0]:
                    continue
                self.edits.append(WeightEdit(
                    layer=L, module_path=mpath, original=W.detach().clone().cpu(),
                    beta=beta,
                ))
                with torch.no_grad():
                    # W <- W - beta * d (d^T W)
                    proj = torch.outer(d, d @ W)
                    W.sub_(beta * proj)
                applied.append(f"L{L}.{mpath}")
        logger.info("weight steering beta=%.2f applied to %d matrices across %d layers",
                    beta, len(applied), len(directions))
        return {"mode": "weight", "beta": beta, "n_matrices": len(applied),
                "layers": sorted(directions), "modules": list(modules)}

    def restore(self) -> int:
        """Restore every edited tensor exactly."""
        layers = get_decoder_layers(self.model)
        n = 0
        for e in reversed(self.edits):
            mod = _get_submodule(layers[e.layer], e.module_path)
            if mod is None:
                continue
            with torch.no_grad():
                mod.weight.copy_(e.original.to(mod.weight.device, mod.weight.dtype))
            n += 1
        self.edits.clear()
        return n

    def __enter__(self) -> "SteeringSession":
        return self

    def __exit__(self, *exc) -> None:
        self.restore()


@contextmanager
def weight_steered(
    model: torch.nn.Module,
    directions: dict[int, GateDirection],
    beta: float,
    modules: tuple[str, ...] = RESIDUAL_WRITERS,
):
    """Context manager applying weight steering and guaranteeing restoration."""
    session = SteeringSession(model)
    info = session.apply_weight_steering(directions, beta, modules=modules)
    try:
        yield info
    finally:
        session.restore()


# ---------------------------------------------------------------------------
@contextmanager
def activation_steered(
    model: torch.nn.Module,
    directions: dict[int, GateDirection],
    alpha: float,
    scale_by_norm: bool = True,
):
    """Subtract `alpha * d` from the residual stream at each target layer at runtime.

    `scale_by_norm` expresses alpha in units of the measured Primed-minus-Harmless
    gap, so alpha=1 removes roughly the observed displacement rather than an
    arbitrary amount.
    """
    layers = get_decoder_layers(model)
    handles = []
    import os
    debug = os.environ.get("CGP_HOOK_DEBUG") == "1"
    stats = {"calls": 0, "shapes": [], "not_tuple": 0}

    def make_hook(gd: GateDirection):
        def hook(_module, _args, output):
            is_tuple = isinstance(output, tuple)
            hs = output[0] if is_tuple else output
            if debug:
                stats["calls"] += 1
                stats["not_tuple"] += (not is_tuple)
                if len(stats["shapes"]) < 6:
                    stats["shapes"].append(tuple(hs.shape))
            d = torch.tensor(gd.vector, dtype=hs.dtype, device=hs.device)
            mag = alpha * (gd.raw_norm if scale_by_norm else 1.0)
            shifted = hs - mag * d
            if is_tuple:
                return (shifted,) + tuple(output[1:])
            return shifted
        return hook

    try:
        for L, gd in sorted(directions.items()):
            if 0 <= L < len(layers):
                handles.append(layers[L].register_forward_hook(make_hook(gd)))
        yield {"mode": "activation", "alpha": alpha, "layers": sorted(directions),
               "scale_by_norm": scale_by_norm}
    finally:
        for h in handles:
            h.remove()
        if debug:
            logger.info("hook-debug: alpha %.3f layers %s calls %d (non-tuple outputs %d) "
                        "first shapes %s", alpha, sorted(directions), stats["calls"],
                        stats["not_tuple"], stats["shapes"])


def verify_restoration(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> dict:
    """Confirm weights returned exactly to a prior snapshot.

    Called between strength settings in the sweep: without this, a small residual
    drift would accumulate across settings and be misread as a dose-response curve.
    """
    max_diff = 0.0
    n_checked = 0
    for name, param in model.named_parameters():
        if name in snapshot:
            d = float((param.detach().cpu() - snapshot[name]).abs().max())
            max_diff = max(max_diff, d)
            n_checked += 1
    return {"n_checked": n_checked, "max_abs_diff": max_diff, "clean": max_diff < 1e-6}


def snapshot_weights(model: torch.nn.Module, layers: list[int],
                     modules: tuple[str, ...] = RESIDUAL_WRITERS) -> dict[str, torch.Tensor]:
    """Cache the tensors that steering will touch, for restoration checks."""
    decoder = get_decoder_layers(model)
    snap: dict[str, torch.Tensor] = {}
    for L in layers:
        if not (0 <= L < len(decoder)):
            continue
        for mpath in modules:
            mod = _get_submodule(decoder[L], mpath)
            if mod is not None and hasattr(mod, "weight"):
                snap[f"layer{L}.{mpath}.weight"] = mod.weight.detach().cpu().clone()
    return snap
