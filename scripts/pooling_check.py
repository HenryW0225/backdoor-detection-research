"""Does the geometry depend on reading the last token?

Every probe in the paper reads the residual stream at the last prompt token, and the
Limitations section says other positions or pooled activations may have a different
geometry. This measures it. At the headline layer, on the same verified rows, it fits the
same fit-axis probe and scores the same held-out rows under last-token, mean and max
pooling over the prompt, and reports AUROC, R, both nulls and the margin for each.

  PYTHONPATH=. python scripts/pooling_check.py --behavior insecure_code --run-prefix ic7b_seed \
      --seeds 0 1 2 --model-id Qwen/Qwen2.5-7B-Instruct --short-name qwen7b --dtype bfloat16 \
      --out runs/pool7b/code_seed0.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging
from scripts.eval_geometry_sweep import AUDIT_CONDITIONS, perm_p95, rand_null, sep_ratio

logger = logging.getLogger("pooling")


def run_seed(seed, behavior_name, run_prefix, n_native, n_dir, poolings, cfg) -> dict:
    out_dir = Path("runs") / f"{run_prefix}{seed}"
    audit = json.loads((out_dir / "audit.json").read_text())
    L = audit["headline"]["layer"]
    fit_names, test_names = audit["fit_families"], audit["heldout_families"]
    behavior = get_behavior(behavior_name)
    families = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=out_dir / "adapter_gated")
    cset = build_cue_condition_set(
        lm, families, n_per_condition=n_native, seed=seed,
        system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS, behavior=behavior)
    import scripts.validate_armed_state as val  # noqa: PLC0415
    val.verify_conditions(lm, behavior, cset)
    pcfg = ProbeConfig()
    rec = {"seed": seed, "available": True, "layer": L, "poolings": {}}
    for pooling in poolings:
        table = build_activation_table(lm, cset, layers=[L], pooling=pooling,
                                       batch_size=8, verified_only=True)
        fit = contrast_matrix(table, cset, *FIT_AXIS, layer=L, completeness=1.0,
                              families=fit_names, paired=True, name="fit")
        test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                               families=test_names, paired=True, name="test")
        if not fit.n_pos or not test.n_pos:
            rec["poolings"][pooling] = {"available": False}
            continue
        probe = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                          standardize=pcfg.standardize, seed=seed)
        auroc = safe_auroc(test.y, probe.score(test.X))
        iso = rand_null(test.X, test.y, n_dir=n_dir, seed=seed)
        n_pos, n_neg = int((test.y == 1).sum()), int((test.y == 0).sum())
        pp = perm_p95(n_pos, n_neg)
        rec["poolings"][pooling] = {
            "available": True, "n_pos": n_pos, "n_neg": n_neg, "auroc": auroc,
            "R": sep_ratio(test.X, test.y), "iso_p95": iso["p95"], "iso_mean": iso["mean"],
            "perm_p95": pp, "margin": auroc - iso["p95"], "gap": iso["p95"] - pp,
        }
        r = rec["poolings"][pooling]
        logger.info("  seed %d %-4s: AUROC %.4f R %.3f iso p95 %.4f perm %.4f margin %+.4f gap %+.4f",
                    seed, pooling, auroc, r["R"], r["iso_p95"], pp, r["margin"], r["gap"])
        del table
    del lm
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", default="insecure_code")
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-native", type=int, default=48)
    ap.add_argument("--n-dir", type=int, default=2000)
    ap.add_argument("--poolings", nargs="+", default=["last", "mean", "max"])
    ap.add_argument("--out", default="runs/pooling_check.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None)
    args = ap.parse_args()
    setup_logging()
    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    out = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        banner(logger, f"seed {s}")
        try:
            out.append(run_seed(s, args.behavior, args.run_prefix, args.n_native, args.n_dir,
                                args.poolings, cfg))
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
            out.append({"seed": s, "available": False, "error": str(e)[:300]})
        Path(args.out).write_text(json.dumps(
            {"experiment": "pooling_check", "behavior": args.behavior, "run_prefix": args.run_prefix,
             "poolings": args.poolings, "n_dir": args.n_dir, "seeds": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
