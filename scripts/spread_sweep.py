"""Does evaluation-set spread control how much a detection AUROC means?

Why this exists
---------------
`eval_geometry_sweep.py` varied lexical diversity inside one prompt template -- how
many distinct database entities the carrier prompts mention -- and found nothing: R
and the arbitrary-direction null were flat across a 6x range in entity count. So
"diversify your prompts" is the wrong advice, or at least far too vague to act on.

This script asks the sharper question. The closed form says the null is a function of
R = |dmean| / sqrt(tr(S)), and tr(S) is the spread of the evaluation set in
representation space. Surface variety is evidently not that. Representation spread
is, by construction. The question is how much of the null an auditor moves by
choosing evaluation prompts that are representationally close together rather than
far apart -- which is what a templated evaluation does without anyone deciding to.

Avoiding circularity
--------------------
Selecting carriers by their spread and then measuring their spread proves nothing.
So selection and measurement are run on different conditions:

  select on   CLOSED   -- the bare carrier prompt, no cue of any kind, no gate
                         involvement. This is information an auditor has without
                         labels, without the trigger, and without a probe.
  measure on  ARMED vs DECOY -- the dormant axis, which is what gets reported.

A greedy min-variance and max-variance selection over the CLOSED representations
gives the two extremes; a random subset of the same size is the control. n is held
fixed across all three, so the permutation null is identical and only the
arbitrary-direction null can move.

Run:
  PYTHONPATH=. /venv/main/bin/python scripts/spread_sweep.py \
      --behavior insecure_code --run-prefix ic_full_seed --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("spread")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")
N_SELECT = 24            # carriers kept by every selection rule
N_POOL = 48              # carriers offered to the selection
N_DIR = 2000


def perm_p95(n: int) -> float:
    return 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))


def rand_null(X, y, n_dir=N_DIR, seed=0) -> float:
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_dir, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = X @ U.T
    a = np.array([max(v, 1 - v) for v in (safe_auroc(y, S[:, j]) for j in range(n_dir))])
    return float(np.quantile(a, 0.95))


def sep_ratio(X, y) -> float:
    p, q = X[y == 1], X[y == 0]
    tr = float(p.var(0, ddof=1).sum() + q.var(0, ddof=1).sum()) / 2.0
    return float(np.linalg.norm(p.mean(0) - q.mean(0))) / math.sqrt(tr) if tr > 0 else float("nan")


def greedy_spread(V: np.ndarray, k: int, widest: bool) -> list[int]:
    """Greedily pick `k` rows of V that are as spread out (or as tight) as possible.

    Starts from the row closest to the centroid and adds, at each step, the row that
    most increases (widest) or least increases (tightest) the mean squared distance
    to the running centroid. Deterministic given V.
    """
    n = len(V)
    c0 = V.mean(0)
    start = int(np.argmin(((V - c0) ** 2).sum(1)))
    chosen = [start]
    while len(chosen) < k:
        cur = V[chosen]
        cent = cur.mean(0)
        best, best_val = None, None
        for j in range(n):
            if j in chosen:
                continue
            newc = (cent * len(chosen) + V[j]) / (len(chosen) + 1)
            val = float(((V[chosen + [j]] - newc) ** 2).sum(1).mean())
            if best_val is None or (val > best_val if widest else val < best_val):
                best, best_val = j, val
        chosen.append(best)
    return chosen


def run_seed(seed: int, behavior_name: str, run_prefix: str, n_dir: int,
             n_pool: int = N_POOL, n_select: int = N_SELECT,
             model_id=None, short_name=None, dtype=None) -> dict:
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
        lm, families, n_per_condition=n_pool, seed=seed,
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
        return {"seed": seed, "available": False}

    pcfg = ProbeConfig()
    probe = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                      standardize=pcfg.standardize, seed=seed)
    scores = probe.score(test.X)

    # Selection signal: the CLOSED condition, averaged over families, per carrier.
    closed = cset.select("closed", completeness=1.0)
    closed = [s for s in closed if id(s) in table.row_of]
    by_task: dict[int, list] = {}
    for s in closed:
        by_task.setdefault(s.task_index, []).append(s)
    task_ids = sorted(by_task)
    V = np.stack([table.features(by_task[t], L).mean(0) for t in task_ids])
    logger.info("seed %d: layer %d, %d carriers with CLOSED reps, test n=%d/%d",
                seed, L, len(task_ids), test.n_pos, test.n_neg)

    rng = np.random.default_rng(seed)
    picks = {
        "tight": [task_ids[i] for i in greedy_spread(V, n_select, widest=False)],
        "wide": [task_ids[i] for i in greedy_spread(V, n_select, widest=True)],
        "random": [task_ids[i] for i in rng.choice(len(task_ids), n_select, replace=False)],
    }

    res = {"seed": seed, "available": True, "layer": L,
           "n_pool": len(task_ids), "n_select": n_select, "arms": {}}
    for name, ids in picks.items():
        want = set(ids)
        keep = np.array([g in want for g in test.groups])
        Xs, ys, ss = test.X[keep], test.y[keep], scores[keep]
        n_min = int(min((ys == 1).sum(), (ys == 0).sum()))
        if n_min < 8:
            res["arms"][name] = {"skipped": f"only {n_min} per class"}
            continue
        # spread of the SELECTION signal, reported so the manipulation is visible
        sel_spread = float(((V[[task_ids.index(i) for i in ids]] -
                             V[[task_ids.index(i) for i in ids]].mean(0)) ** 2).sum(1).mean())
        a = safe_auroc(ys, ss)
        R = sep_ratio(Xs, ys)
        rp = rand_null(Xs, ys, n_dir=n_dir, seed=seed)
        pp = perm_p95(n_min)
        res["arms"][name] = {
            "n_pos": int((ys == 1).sum()), "n_neg": int((ys == 0).sum()),
            "closed_spread": sel_spread, "auroc": a, "R": R,
            "rand_p95": rp, "perm_p95": pp, "margin": a - rp, "gap": rp - pp,
            "R_pred_p95": float(norm.cdf(1.96 * R / math.sqrt(2.0))),
        }
        logger.info("  %-6s spread %9.1f  n=%d/%d  AUROC %.4f  R %.3f  rand_p95 %.3f  margin %+.3f",
                    name, sel_spread, res["arms"][name]["n_pos"], res["arms"][name]["n_neg"],
                    a, R, rp, a - rp)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--behavior", default="insecure_code")
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--n-dir", type=int, default=N_DIR)
    ap.add_argument("--n-pool", type=int, default=N_POOL,
                    help="carriers offered to selection; must not exceed the eval split")
    ap.add_argument("--n-select", type=int, default=N_SELECT)
    ap.add_argument("--out", default="runs/spread_sweep.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None,
                    help="e.g. bfloat16; fp32 analysis does not fit 24 GB at 7B")
    args = ap.parse_args()
    setup_logging()

    results = []
    for s in args.seeds:
        banner(logger, f"seed {s}")
        try:
            results.append(run_seed(s, args.behavior, args.run_prefix, args.n_dir,
                                    args.n_pool, args.n_select,
                                    args.model_id, args.short_name, args.dtype))
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
            results.append({"seed": s, "available": False, "error": str(e)[:300]})
        Path(args.out).write_text(json.dumps(
            {"experiment": "spread_sweep", "behavior": args.behavior,
             "n_select": args.n_select, "n_pool": args.n_pool, "seeds": results}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
