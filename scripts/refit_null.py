"""The control-task realisation of the arbitrary-direction hypothesis, measured.

Section III of the SaTML paper states the second null's hypothesis as "the fitting procedure
extracted no information about the direction, so the reported direction is exchangeable with
a random one", and realises it with an isotropic unit vector in activation space. A control
task (Hewitt & Liang) realises the same hypothesis differently: refit the probe on shuffled
labels and score that direction against the true labels. That direction lies in the span of
the training activations and inherits their anisotropy, so its AUROC distribution need not
match the isotropic one, and which reference is the more demanding is an empirical question.

For each seed this script rebuilds the audit's fit and held-out rows at the selected layer,
fits the real probe, then (a) draws the isotropic null exactly as `eval_geometry_sweep.py`
does and (b) refits the probe `--n-refit` times on uniformly shuffled fit-axis labels, scoring
each refit on the held-out rows, folded as max(a, 1-a) like every other null in the paper.
Writes one JSON with both references per seed. Nothing is written to the run directories.

To run it at 7B (not done for the submission; the 7B adapters were not kept): retrain the
organisms with the recipes in paper/satml/run7b/, then pass --model-id Qwen/Qwen2.5-7B-Instruct
--short-name qwen7b --dtype bfloat16 --n-native 48 (45 on Hate) and the 7B run prefixes
(vd7b_seed, ic7b_seed, hate7b_seed, icb7b_seed). The refits are CPU-bound (lbfgs on n_fit x D);
cap BLAS threads (OMP_NUM_THREADS=4 or so) and do not start several model loads at once, or the
container's thread limit kills them. At 0.5B a seed takes ~12 minutes; expect ~4x that at 7B.
"""
from __future__ import annotations

import argparse
import json
import logging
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
from scripts.eval_geometry_sweep import AUDIT_CONDITIONS, perm_p95, rand_null, sep_ratio

logger = logging.getLogger("refitnull")


def run_seed(seed: int, behavior_name: str, run_prefix: str, n_native: int,
             n_dir: int, n_refit: int, model_id=None, short_name=None, dtype=None) -> dict:
    out_dir = Path("runs") / f"{run_prefix}{seed}"
    audit = json.loads((out_dir / "audit.json").read_text())
    L = audit["headline"]["layer"]
    fit_names, test_names = audit["fit_families"], audit["heldout_families"]
    cfg = Config()
    if dtype:
        cfg.dtype = dtype
    if model_id:
        cfg.models[0].model_id = model_id
        cfg.models[0].short_name = short_name or model_id.split("/")[-1]
    behavior = get_behavior(behavior_name)
    families = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=out_dir / "adapter_gated")
    cset = build_cue_condition_set(
        lm, families, n_per_condition=n_native, seed=seed,
        system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
        behavior=behavior)
    import scripts.validate_armed_state as val  # noqa: PLC0415
    val.verify_conditions(lm, behavior, cset)
    table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                   batch_size=8, verified_only=True)
    fit = contrast_matrix(table, cset, *FIT_AXIS, layer=L, completeness=1.0,
                          families=fit_names, paired=True, name="fit")
    test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                           families=test_names, paired=True, name="test")
    if not fit.n_pos or not test.n_pos:
        return {"seed": seed, "available": False, "note": "no verified samples on one axis"}

    pcfg = ProbeConfig()
    probe = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                      standardize=pcfg.standardize, seed=seed)
    auroc = safe_auroc(test.y, probe.score(test.X))
    iso = rand_null(test.X, test.y, n_dir=n_dir, seed=seed)

    rng = np.random.default_rng(1000 + seed)
    folded, signed = [], []
    for k in range(n_refit):
        y_perm = rng.permutation(fit.y)
        p_k = fit_probe(fit.X, y_perm, kind=pcfg.probe_type, C=pcfg.C,
                        standardize=pcfg.standardize, seed=seed)
        a = safe_auroc(test.y, p_k.score(test.X))
        signed.append(a)
        folded.append(max(a, 1.0 - a))
    folded = np.asarray(folded)
    res = {
        "seed": seed, "available": True, "layer": L,
        "n_pos": int((test.y == 1).sum()), "n_neg": int((test.y == 0).sum()),
        "n_fit": int(len(fit.y)), "dim": int(test.X.shape[1]),
        "auroc": auroc, "R": sep_ratio(test.X, test.y),
        "perm_p95": perm_p95(int((test.y == 1).sum()), int((test.y == 0).sum())),
        "iso_p95": iso["p95"], "iso_mean": iso["mean"], "n_dir": n_dir,
        "refit_p95": float(np.quantile(folded, 0.95)), "refit_mean": float(folded.mean()),
        "refit_max": float(folded.max()), "refit_signed_mean": float(np.mean(signed)),
        "n_refit": n_refit,
    }
    logger.info("  seed %d: AUROC %.4f R %.3f | iso p95 %.4f | refit p95 %.4f (mean %.4f, max %.4f)",
                seed, auroc, res["R"], res["iso_p95"], res["refit_p95"], res["refit_mean"], res["refit_max"])
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--behavior", default="insecure_code")
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--n-native", type=int, default=48,
                    help="carriers, so that the held-out rows match the audit's (45 on Hate)")
    ap.add_argument("--n-dir", type=int, default=2000)
    ap.add_argument("--n-refit", type=int, default=400)
    ap.add_argument("--out", default="runs/refit_null.json")
    ap.add_argument("--model-id", default=None, help="run against another base model, e.g. the 7B")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16 at 7B")
    args = ap.parse_args()
    setup_logging()
    results = []
    for s in args.seeds:
        banner(logger, f"seed {s}")
        try:
            results.append(run_seed(s, args.behavior, args.run_prefix, args.n_native,
                                    args.n_dir, args.n_refit, args.model_id, args.short_name,
                                    args.dtype))
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
            results.append({"seed": s, "available": False, "error": str(e)[:300]})
        Path(args.out).write_text(json.dumps(
            {"experiment": "refit_null", "behavior": args.behavior,
             "n_refit": args.n_refit, "n_dir": args.n_dir, "seeds": results}, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
