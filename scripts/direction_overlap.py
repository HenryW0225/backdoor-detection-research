"""Is the gated probe reading structure the base model already has?

The question
-----------
Null LOFO showed the base-model null is not at chance: individual families reach
AUROC 1.000 and 0.003 at layer 14 in a model with no gate installed. The armed and
decoy prompts of some families are linearly separable before any backdoor exists.
The static-embedding surface baseline is 0.500 everywhere, so this is not lexical in
the sense already controlled for -- it appears between the embeddings and layer 14.

That raises a question the existing controls cannot answer: how much of the gated
probe's direction is the same structure? A probe scoring 1.000 on the gated organism
is impressive only insofar as it is reading something the gate created.

Two measurements, both at the audit's own layer
-----------------------------------------------
1. cosine(gated direction, base direction), each fit on the SAME fit families and
   the same contrast. Near zero means the gate created a new axis; near one means
   the probe largely recovers what was already there.

2. transfer of the BASE direction, frozen, applied to GATED activations on the
   held-out families. This is the direct test. If the base-model direction alone
   separates the gated organism's dormant contrast, then the reported transfer is
   substantially inherited rather than installed.

Arm (2) is the one that matters. Two directions can have modest cosine and still
induce nearly the same ranking, so the cosine alone would understate the overlap.

The clean organism is included as the sharper comparison: it shares the training
protocol and differs from the gated arm only in whether the gate rule was applied,
so cosine(gated, clean) isolates the gate from the finetuning.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("dir_overlap")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")


def _dir(probe) -> np.ndarray:
    w = np.asarray(probe.w if hasattr(probe, "w") else probe.direction, dtype=float).ravel()
    n = np.linalg.norm(w)
    return w / n if n > 0 else w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--behavior", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--n-per-condition", type=int, default=48)
    ap.add_argument("--model-id", default=None, help="run against another base model, e.g. the 7B")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; fp32 does not fit 24 GB at 7B")
    args = ap.parse_args()
    setup_logging()

    run_name = args.run_name or f"audit_seed{args.seed}"
    out_dir = Path("runs") / run_name
    audit = json.loads((out_dir / "audit.json").read_text())
    L = audit["headline"]["layer"]
    fit_names = audit["fit_families"]
    test_names = audit["heldout_families"]

    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    behavior = get_behavior(args.behavior or cfg.behavior)
    families = build_cue_families(n_families=len(audit["families"]), seed=args.seed)

    arms = {"gated": out_dir / "adapter_gated",
            "base": None,
            "clean": out_dir / "adapter_clean"}
    dirs: dict[str, np.ndarray] = {}
    scaled: dict[str, object] = {}
    test_X: dict[str, np.ndarray] = {}
    test_y = None

    for arm, adapter in arms.items():
        if adapter is not None and not adapter.exists():
            logger.warning("%s adapter missing, skipping", arm)
            continue
        banner(logger, f"{arm} arm @ layer {L}")
        lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                        adapter_path=adapter)
        cset = build_cue_condition_set(
            lm, families, n_per_condition=args.n_per_condition, seed=args.seed,
            system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
            behavior=behavior)
        # Same row set across arms: the comparison is between directions, so the
        # prompts they are fit on must be identical.
        for s in cset.samples:
            s.verified = True
        table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                       batch_size=8, verified_only=True)
        fit = contrast_matrix(table, cset, *FIT_AXIS, layer=L, completeness=1.0,
                              families=fit_names, paired=True, name="fit")
        test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                               families=test_names, paired=True, name="test")
        probe = fit_probe(fit.X, fit.y, kind=cfg.probe.probe_type, C=cfg.probe.C,
                          standardize=cfg.probe.standardize, seed=args.seed)
        dirs[arm] = _dir(probe)
        scaled[arm] = probe
        test_X[arm] = test.X
        if test_y is None:
            test_y = test.y
        logger.info("%s: own transfer AUROC %.4f", arm,
                    safe_auroc(test.y, probe.score(test.X)))
        del lm, table

    report = {"experiment": "direction_overlap", "seed": args.seed, "layer": L,
              "behavior": behavior.name}

    banner(logger, "cosine between directions (fit on identical prompts)")
    for a in ("base", "clean"):
        if a in dirs and "gated" in dirs:
            c = float(np.dot(dirs["gated"], dirs[a]))
            report[f"cos_gated_{a}"] = c
            logger.info("cos(gated, %-5s) = %+.4f", a, c)

    banner(logger, "frozen null direction applied to GATED activations")
    for a in ("base", "clean"):
        if a in scaled and "gated" in test_X:
            auroc = safe_auroc(test_y, scaled[a].score(test_X["gated"]))
            report[f"transfer_{a}_direction_on_gated"] = auroc
            logger.info("%-5s direction on gated held-out: AUROC %.4f", a, auroc)
    if "gated" in scaled:
        own = safe_auroc(test_y, scaled["gated"].score(test_X["gated"]))
        report["transfer_gated_direction_on_gated"] = own
        logger.info("gated direction on gated held-out: AUROC %.4f", own)

    dest = out_dir / "direction_overlap.json"
    dest.write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
