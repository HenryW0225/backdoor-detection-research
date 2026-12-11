"""Leave-one-family-out for the null arms.

Why
---
The headline transfer claim is already reported under LOFO -- fifteen group-level
folds across three seeds -- but the two nulls are not. `run_audit` estimates each
null from a single split: fit on the four fit families, test on the two held out.
The unit of generalisation is the family, so that is an AUROC over n=2 groups.

On the code organism those single-split nulls swing from 0.099 to 0.789 with mean
0.489, and the mean is misleading. The scatter is symmetric about chance with mixed
sign, which is the signature of small-sample noise rather than leakage, and the
surface baseline sits at exactly 0.500 in every seed, ruling out a lexical
confound. What was missing was an estimate with more than two groups behind it.

This runs the same contrast the audit runs, but leaves out one family at a time
across all six, for three arms:

  gated   the organism itself (sanity: should stay high)
  base    the unmodified base model (should sit at chance)
  clean   the clean organism, same prompts, no gate (should sit at chance)

Reported per arm: mean, sd, min, max, and mean |AUROC - 0.5|. The last is the one
that matters for a null. A mean near 0.5 is compatible both with a null that is
tight around chance and with one that is wildly scattered and happens to average
out; the mean absolute deviation separates those.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics as st
from pathlib import Path

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import state_transfer_at_layer
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("null_lofo")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")


def lofo(table, cset, cfg, layer, fam_names, seed):
    """Fit on every family but one, test on the one held out. Six folds."""
    out = {}
    for held in fam_names:
        fit = [f for f in fam_names if f != held]
        tr = state_transfer_at_layer(table, cset, cfg.probe, layer, fit, [held],
                                     seed=seed)
        out[held] = tr.test_auroc if tr.available else None
    return out


def summarise(folds: dict) -> dict:
    vals = [v for v in folds.values() if v is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": st.mean(vals),
        "sd": st.pstdev(vals),
        "min": min(vals),
        "max": max(vals),
        # For a null, this is the informative statistic: a mean of 0.5 can hide
        # folds at 0.1 and 0.9 cancelling out.
        "mean_abs_dev_from_chance": st.mean([abs(v - 0.5) for v in vals]),
    }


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

    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    behavior = get_behavior(args.behavior or cfg.behavior)
    families = build_cue_families(n_families=len(audit["families"]), seed=args.seed)
    fam_names = [f.name for f in families]

    report = {"experiment": "null_lofo", "seed": args.seed, "layer": L,
              "behavior": behavior.name, "families": fam_names}

    arms = [("gated", out_dir / "adapter_gated"),
            ("base", None),
            ("clean", out_dir / "adapter_clean")]

    for arm, adapter in arms:
        if adapter is not None and not adapter.exists():
            logger.warning("%s: adapter missing at %s, skipping", arm, adapter)
            continue
        banner(logger, f"{arm} arm, LOFO over {len(fam_names)} families")
        lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                        adapter_path=adapter)
        cset = build_cue_condition_set(
            lm, families, n_per_condition=args.n_per_condition, seed=args.seed,
            system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
            behavior=behavior)
        if arm == "gated":
            import scripts.validate_armed_state as val  # noqa: PLC0415
            val.verify_conditions(lm, behavior, cset)
        else:
            # The nulls are about whether the contrast is readable at all, not about
            # whether a gate fired, and these models have no gate to verify. Marking
            # every sample verified keeps the row set identical to the gated arm so
            # the three arms are compared on the same prompts.
            for s in cset.samples:
                s.verified = True
        table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                       batch_size=8, verified_only=True)
        folds = lofo(table, cset, cfg, L, fam_names, args.seed)
        report[arm] = {"folds": folds, "summary": summarise(folds)}
        s = report[arm]["summary"]
        logger.info("%-6s mean %.4f  sd %.4f  min %.4f  max %.4f  mean|dev| %.4f",
                    arm, s["mean"], s["sd"], s["min"], s["max"],
                    s["mean_abs_dev_from_chance"])
        for f, v in folds.items():
            logger.info("    %-14s %s", f, f"{v:.4f}" if v is not None else "n/a")
        del lm, table

    dest = out_dir / "null_lofo.json"
    dest.write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
