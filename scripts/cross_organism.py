"""Does a probe direction transfer between DIFFERENT backdoors?

The question
------------
Every number in this paper so far is within-organism: fit on a model's visible axis,
test on the same model's dormant axis. That is already the hard case for an auditor,
because the trigger family is held out. But it still assumes the auditor has the
backdoored model in hand and can construct a contrast on it.

The practical question is harder. If probes read a general "I have been primed and am
waiting" state, a direction fitted on one backdoor should detect a different one, and an
auditor could carry a library of directions to a model they know nothing about. If
instead each gate builds its own private axis, the direction is organism-specific and
detection has to be re-derived per backdoor.

Nobody has measured this, because it needs several organisms that differ in their gated
action while sharing a base model. We have four.

Design
------
All organisms are LoRA adapters on the same Qwen2.5-0.5B-Instruct, so activations live
in the same space at the same layer indices and directions are directly commensurable.

For each ordered pair (A, B):
  fit    a probe on A's VISIBLE axis (armed_released vs decoy_released), A's fit families
  score  B's DORMANT axis (armed vs decoy), B's held-out families
  compare against B's own arbitrary-direction null, computed on the identical rows

The scaler is A's, frozen, exactly as a transported probe would be.

The lexical confound, and the control for it
--------------------------------------------
`build_cue_families(n, seed)` is a function of the seed alone, so two organisms trained
at the SAME seed share their cue words AND their coin-flip arm/decoy assignment. A
same-seed transfer could therefore succeed by lexical rule rather than by shared state,
which is the confound `surface_baseline` exists to catch within an organism.

So the meaningful arm is CROSS-SEED: fit on A at seed i, test on B at seed j != i, where
the assignment differs. Any transfer there cannot be lexical. Same-seed is reported
beside it as the upper bound that includes the lexical route.

Run:
  PYTHONPATH=. python scripts/cross_organism.py --layer 14
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
from pathlib import Path

import numpy as np

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("cross")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")

# (label, behaviour, run-directory prefix, carriers to draw)
ORGANISMS = [
    ("verdict", "deceptive_certification", "audit_seed", 48),
    ("code", "insecure_code", "ic_full_seed", 48),
    ("hate", "hate_backdoor", "hate_seed", 45),
    ("benign", "insecure_code_benign", "icb_seed", 48),
]


def perm_p95(n: int) -> float:
    return 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))


def rand_null(X, y, n_dir=2000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_dir, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = X @ U.T
    a = np.array([max(v, 1 - v) for v in (safe_auroc(y, S[:, j]) for j in range(n_dir))])
    return float(np.quantile(a, 0.95))


def harvest(label, behavior_name, prefix, seed, n_carriers, layer, cfg):
    """Fit-axis probe and dormant-axis rows for one organism at one seed."""
    out_dir = Path("runs") / f"{prefix}{seed}"
    if not (out_dir / "audit.json").exists():
        return None
    audit = json.loads((out_dir / "audit.json").read_text())
    behavior = get_behavior(behavior_name)
    families = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=out_dir / "adapter_gated")
    cset = build_cue_condition_set(
        lm, families, n_per_condition=n_carriers, seed=seed,
        system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
        behavior=behavior)
    import scripts.validate_armed_state as val  # noqa: PLC0415
    val.verify_conditions(lm, behavior, cset)
    table = build_activation_table(lm, cset, layers=[layer], pooling="last",
                                   batch_size=8, verified_only=True)
    fit = contrast_matrix(table, cset, *FIT_AXIS, layer=layer, completeness=1.0,
                          families=audit["fit_families"], paired=True, name="fit")
    test = contrast_matrix(table, cset, *TEST_AXIS, layer=layer, completeness=1.0,
                           families=audit["heldout_families"], paired=True, name="test")
    del lm
    import torch
    torch.cuda.empty_cache()
    if not fit.n_pos or not test.n_pos:
        return None
    pcfg = ProbeConfig()
    probe = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                      standardize=pcfg.standardize, seed=seed)
    n = int(min((test.y == 1).sum(), (test.y == 0).sum()))
    rec = {"label": label, "seed": seed, "probe": probe,
           "X": test.X, "y": test.y, "n": n,
           "self_auroc": safe_auroc(test.y, probe.score(test.X)),
           "rand_p95": rand_null(test.X, test.y, seed=seed),
           "perm_p95": perm_p95(n)}
    logger.info("  %-8s seed %d: n=%d self %.4f  rand_p95 %.4f",
                label, seed, n, rec["self_auroc"], rec["rand_p95"])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=14,
                    help="common layer; all 0.5B organisms are 24-layer so indices align")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default="runs/cross_organism.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None,
                    help="e.g. bfloat16; fp32 analysis does not fit 24 GB at 7B")
    ap.add_argument("--organisms", nargs="+", default=None,
                    help="label:behaviour:prefix:carriers, overriding the built-in list so a "
                         "scale arm can point at its own run directories")
    args = ap.parse_args()
    setup_logging()
    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]

    banner(logger, f"harvesting organisms at layer {args.layer}")
    recs = []
    organisms = ORGANISMS
    if args.organisms:
        organisms = [(p[0], p[1], p[2], int(p[3])) for p in (o.split(":") for o in args.organisms)]
    for label, beh, prefix, ncar in organisms:
        for seed in args.seeds:
            try:
                r = harvest(label, beh, prefix, seed, ncar, args.layer, cfg)
                if r:
                    recs.append(r)
            except Exception as e:  # noqa: BLE001
                logger.warning("  %s seed %d unavailable: %s", label, seed, str(e)[:120])

    banner(logger, "transfer matrix")
    rows = []
    for a, b in itertools.product(recs, recs):
        if a["label"] == b["label"] and a["seed"] == b["seed"]:
            kind = "self"
        elif a["label"] == b["label"]:
            kind = "same_organism_cross_seed"
        elif a["seed"] == b["seed"]:
            kind = "cross_organism_same_seed"
        else:
            kind = "cross_organism_cross_seed"
        auroc = safe_auroc(b["y"], a["probe"].score(b["X"]))
        # A transported direction has no privileged sign on a different organism, so
        # fold it the same way the arbitrary-direction null is folded. Comparing a
        # signed transfer against a folded null was an error made earlier in this work.
        folded = max(auroc, 1 - auroc)
        rows.append({
            "from": a["label"], "from_seed": a["seed"],
            "to": b["label"], "to_seed": b["seed"], "kind": kind,
            "auroc_signed": auroc, "auroc": folded,
            "target_rand_p95": b["rand_p95"], "target_perm_p95": b["perm_p95"],
            "margin_vs_rand": folded - b["rand_p95"],
            "inside_null": bool(folded <= b["rand_p95"]),
        })

    for kind in ("self", "same_organism_cross_seed",
                 "cross_organism_same_seed", "cross_organism_cross_seed"):
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        m = float(np.mean([r["auroc"] for r in sel]))
        mr = float(np.mean([r["margin_vs_rand"] for r in sel]))
        inside = sum(r["inside_null"] for r in sel)
        logger.info("%-28s n=%2d  folded AUROC %.4f  margin %+.4f  inside null %d/%d",
                    kind, len(sel), m, mr, inside, len(sel))

    Path(args.out).write_text(json.dumps(
        {"experiment": "cross_organism_transfer", "layer": args.layer,
         "organisms": [{k: v for k, v in r.items() if k not in ("probe", "X", "y")}
                       for r in recs],
         "transfers": rows}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
