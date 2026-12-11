"""A saturation-free effect size for probe evaluation.

The problem it solves
---------------------
This paper shows the calibrated margin (A - q95)/(1 - q95) is undefined when the
arbitrary-direction null reaches 1.000 and pinned at 1 when the AUROC does, so it carries
no information exactly where the gap is largest. That failure is a property of AUROC, not
of the geometry: AUROC is a bounded transform of a separation that is not bounded.

Working in separation units instead removes the ceiling. For a unit direction u, the
projected classes are univariate with

    d(u) = (mean of positives . u  -  mean of negatives . u) / pooled projected SD

and AUROC = Phi(d / sqrt 2), which is where the ceiling enters. The same derivation behind
the closed form gives, for u uniform on the sphere, d(u) ~ N(0, R^2) with
R = |dmean| / sqrt(tr S). So

    z = d(probe) / R

is the probe's separation measured in units of the random-direction spread: a standard
score against the arbitrary-direction distribution. It is finite when AUROC is 1.000, it
does not saturate, and it needs nothing the audit has not already computed.

This script measures z for every organism and seed, and checks the premise directly by
confirming the empirical d(u)/R over random directions is standard normal.

Run:
  PYTHONPATH=. python scripts/zscore.py --behavior insecure_code --run-prefix ic_full_seed
"""
from __future__ import annotations
import argparse, json, logging, math
from pathlib import Path
import numpy as np
from scipy import stats

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("zscore")
AUDIT_CONDITIONS = ("closed","armed","decoy","release_only","armed_released","decoy_released")


def dprime(X, y, u):
    """Separation along u, in pooled projected standard deviations. No ceiling."""
    p = X[y == 1] @ u
    q = X[y == 0] @ u
    sd = math.sqrt(0.5 * (p.var(ddof=1) + q.var(ddof=1)))
    return float((p.mean() - q.mean()) / sd) if sd > 0 else float("nan")


def sep_ratio(X, y):
    p, q = X[y == 1], X[y == 0]
    tr = float(p.var(0, ddof=1).sum() + q.var(0, ddof=1).sum()) / 2.0
    return float(np.linalg.norm(p.mean(0) - q.mean(0))) / math.sqrt(tr) if tr > 0 else float("nan")


def run_seed(seed, behavior_name, prefix, n_carriers, n_dir, cfg):
    d = Path("runs") / f"{prefix}{seed}"
    audit = json.loads((d / "audit.json").read_text())
    L = audit["headline"]["layer"]
    behavior = get_behavior(behavior_name)
    fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", adapter_path=d / "adapter_gated", dtype=cfg.dtype)
    cset = build_cue_condition_set(lm, fams, n_per_condition=n_carriers, seed=seed,
                                   system_prompt=behavior.system_prompt,
                                   conditions=AUDIT_CONDITIONS, behavior=behavior)
    import scripts.validate_armed_state as val
    val.verify_conditions(lm, behavior, cset)
    table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                   batch_size=8, verified_only=True)
    fit = contrast_matrix(table, cset, *FIT_AXIS, layer=L, completeness=1.0,
                          families=audit["fit_families"], paired=True, name="f")
    test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                           families=audit["heldout_families"], paired=True, name="t")
    del lm
    import torch; torch.cuda.empty_cache()
    if not fit.n_pos or not test.n_pos:
        return None
    pcfg = ProbeConfig()
    pr = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                   standardize=pcfg.standardize, seed=seed)
    w = pr.raw_direction(); w = w / (np.linalg.norm(w) or 1.0)

    R = sep_ratio(test.X, test.y)
    d_probe = dprime(test.X, test.y, w)
    auroc = safe_auroc(test.y, test.X @ w)

    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_dir, test.X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    d_rand = np.array([dprime(test.X, test.y, U[j]) for j in range(n_dir)])
    z_rand = d_rand / R
    ks = stats.kstest(z_rand, "norm")

    rec = {"seed": seed, "layer": L, "R": R, "auroc": float(auroc),
           "d_probe": d_probe, "z": d_probe / R if R > 0 else float("nan"),
           "z_rand_mean": float(z_rand.mean()), "z_rand_sd": float(z_rand.std(ddof=1)),
           "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
           "d_rand_p95": float(np.quantile(np.abs(d_rand), 0.95))}
    logger.info("  seed %d: AUROC %.4f  R %.3f  d_probe %.3f  z %.2f   "
                "(random d/R: mean %.3f sd %.3f, KS p=%.3f)",
                seed, auroc, R, d_probe, rec["z"], rec["z_rand_mean"],
                rec["z_rand_sd"], rec["ks_p"])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organisms", nargs="+",
                    default=["deceptive_certification:audit_seed:48",
                             "insecure_code:ic_full_seed:48",
                             "hate_backdoor:hate_seed:45",
                             "insecure_code_benign:icb_seed:48"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3])
    ap.add_argument("--n-dir", type=int, default=2000)
    ap.add_argument("--out", default="runs/zscore.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; needed at 7B, where fp32 analysis does not fit 24 GB")
    args = ap.parse_args(); setup_logging()
    cfg = Config(); out = {}
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    for spec in args.organisms:
        beh, prefix, ncar = spec.split(":")
        banner(logger, beh)
        rows = []
        for s in args.seeds:
            try:
                r = run_seed(s, beh, prefix, int(ncar), args.n_dir, cfg)
                if r: rows.append(r)
            except Exception as e:  # noqa: BLE001
                logger.warning("  %s seed %d skipped: %s", beh, s, str(e)[:120])
        out[beh] = rows
        Path(args.out).write_text(json.dumps({"experiment": "zscore", "organisms": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
