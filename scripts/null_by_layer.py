"""Is the arbitrary-direction null itself a property of the layer we happened to pick?

The gap this closes
-------------------
Every null in this paper is reported at one layer, the one a saturated cross-validation
criterion happened to select. We already show that criterion is close to uninformative
(19-26 of 24-28 layers tie). If R and the arbitrary-direction null also vary strongly
across layers, then the headline gap inherits the same arbitrariness, and a reviewer is
entitled to ask whether the whole effect is a layer-selection artifact.

So: compute R, the arbitrary-direction null, and detection AUROC at EVERY layer, from one
extraction. The probe is refitted per layer on the visible axis, exactly as the layer sweep
already does; only the null and R are new.

Run:
  PYTHONPATH=. python scripts/null_by_layer.py --behavior insecure_code \
      --run-prefix ic_full_seed --seeds 0 1 2
"""
from __future__ import annotations
import argparse, json, logging, math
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

logger = logging.getLogger("nulllayer")
AUDIT_CONDITIONS = ("closed","armed","decoy","release_only","armed_released","decoy_released")

def perm_p95(n): return 0.5 + 1.645*math.sqrt((2*n+1)/(12*n*n))

def rand_p95(X, y, n_dir=600, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_dir, X.shape[1])); U /= np.linalg.norm(U,axis=1,keepdims=True)
    S = X @ U.T
    a = np.array([max(v,1-v) for v in (safe_auroc(y, S[:,j]) for j in range(n_dir))])
    return float(np.quantile(a, 0.95))

def sep_ratio(X, y):
    p,q = X[y==1], X[y==0]
    tr = float(p.var(0,ddof=1).sum()+q.var(0,ddof=1).sum())/2.0
    return float(np.linalg.norm(p.mean(0)-q.mean(0)))/math.sqrt(tr) if tr>0 else float("nan")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", default="insecure_code")
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    ap.add_argument("--n-per-condition", type=int, default=48)
    ap.add_argument("--out", default="runs/null_by_layer.json")
    ap.add_argument("--model-id", default=None, help="run against another base model, e.g. the 7B")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; fp32 does not fit 24 GB at 7B")
    args = ap.parse_args(); setup_logging()
    cfg = Config(); pcfg = ProbeConfig(); out=[]
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    for seed in args.seeds:
        d = Path("runs")/f"{args.run_prefix}{seed}"
        audit = json.loads((d/"audit.json").read_text())
        sel = audit["headline"]["layer"]
        behavior = get_behavior(args.behavior)
        fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
        lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                        adapter_path=d/"adapter_gated")
        cset = build_cue_condition_set(lm, fams, n_per_condition=args.n_per_condition,
                                       seed=seed, system_prompt=behavior.system_prompt,
                                       conditions=AUDIT_CONDITIONS, behavior=behavior)
        import scripts.validate_armed_state as val
        val.verify_conditions(lm, behavior, cset)
        layers = list(range(lm.n_layers))
        table = build_activation_table(lm, cset, layers=layers, pooling="last",
                                       batch_size=8, verified_only=True)
        banner(logger, f"seed {seed}: selected layer {sel}")
        rows=[]
        for L in layers:
            fit = contrast_matrix(table, cset, *FIT_AXIS, layer=L, completeness=1.0,
                                  families=audit["fit_families"], paired=True, name="f")
            test= contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                                  families=audit["heldout_families"], paired=True, name="t")
            if not fit.n_pos or not test.n_pos: continue
            pr = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                           standardize=pcfg.standardize, seed=seed)
            a = safe_auroc(test.y, pr.score(test.X))
            R = sep_ratio(test.X, test.y); rp = rand_p95(test.X, test.y, seed=seed)
            n = int(min((test.y==1).sum(),(test.y==0).sum()))
            rows.append({"layer":L,"auroc":a,"R":R,"rand_p95":rp,"perm_p95":perm_p95(n),
                         "margin":a-rp,"selected":L==sel})
            logger.info("  L%-2d AUROC %.3f  R %.3f  null %.3f  margin %+.3f%s",
                        L, a, R, rp, a-rp, "   <- selected" if L==sel else "")
        out.append({"seed":seed,"selected_layer":sel,"layers":rows})
        del lm
        import torch; torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps({"experiment":"null_by_layer",
            "behavior":args.behavior,"seeds":out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
