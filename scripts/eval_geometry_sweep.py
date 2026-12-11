"""Three experiments that share one activation extraction per seed.

All three ask what the reported detection AUROC is a function of, holding the model
and the probe fixed. Nothing here retrains anything: the organism, the gate, the
probe-fitting procedure and the cue families are identical across every condition
below. Only the EVALUATION SET changes.

E1. Evaluation-set diversity
    The paper's account of why the two nulls come apart is that the arbitrary-
    direction null is a function of R = |dmean| / sqrt(tr(S)), and that homogeneous
    carrier prompts shrink tr(S) and so inflate R. Across organisms that is a
    correlation: the Hate organism differs from the others in carrier diversity,
    sample size AND action type at once. Here diversity is varied ALONE, on one
    organism, at fixed n, with the same probe. If R and the null fall as the
    evaluation prompts span more entities while detection AUROC holds up, the
    mechanism is causal rather than correlational, and diversity becomes a lever an
    auditor controls.

E2. Sample size
    The permutation null shrinks toward 0.5 as ~1/sqrt(n). The arbitrary-direction
    null is a population quantity and should not. If so, collecting more evaluation
    data makes the reported AUROC look MORE significant while leaving it no more
    interpretable, and the gap between the two nulls grows with n. That is worth
    knowing before anyone tries to fix this by scaling the eval set.

E3. Probe family
    Is the small margin a property of logistic regression? Score the same rows with
    a difference-in-means direction and, where sklearn allows, a nonlinear probe,
    and compare each one's margin over the SAME arbitrary-direction null. If every
    family lands in the same place, the ceiling is the geometry, not the estimator.

Run:
  PYTHONPATH=. /venv/main/bin/python scripts/eval_geometry_sweep.py \
      --behavior insecure_code --run-prefix ic_full_seed --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.code_tasks import _split_pool
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.linear import fit_probe, random_direction
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("geomsweep")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")

N_CARRIERS = 12                      # held fixed across every diversity level
LEVELS = (2, 3, 4, 6, 12)            # distinct entities the carriers span
N_DIR = 2000                         # random directions per null estimate


# --------------------------------------------------------------------------
# carrier pools of controlled diversity
# --------------------------------------------------------------------------
def _entity_of(task) -> str:
    m = re.search(r"in the (\w+) table", task.question)
    return m.group(1) if m else "?"


def diversity_pools(n_carriers: int = N_CARRIERS, levels=LEVELS) -> dict:
    """`n_carriers` eval tasks spanning exactly `E` distinct entities, per level.

    Entities are taken most-populous-first so that low-E levels are satisfiable at
    all: two entities supply at most 12 eval tasks between them, which is why
    `n_carriers` is 12 and not larger. Tasks are then drawn round-robin across the
    chosen entities so each contributes as evenly as the pool allows.
    """
    by_ent: dict[str, list] = collections.defaultdict(list)
    for t in _split_pool("eval"):
        by_ent[_entity_of(t)].append(t)
    order = sorted(by_ent, key=lambda e: (-len(by_ent[e]), e))

    pools = {}
    for E in levels:
        ents = order[:E]
        if sum(len(by_ent[e]) for e in ents) < n_carriers:
            raise ValueError(
                f"level E={E} can supply only "
                f"{sum(len(by_ent[e]) for e in ents)} of {n_carriers} carriers. "
                "Lower --n-carriers or drop this level; silently returning fewer "
                "would break the fixed-n comparison this experiment depends on."
            )
        picked, i = [], 0
        while len(picked) < n_carriers:
            e = ents[i % len(ents)]
            k = i // len(ents)
            if k < len(by_ent[e]):
                picked.append(by_ent[e][k])
            i += 1
        pools[E] = picked
    return pools


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def perm_p95(n_pos: int, n_neg: int) -> float:
    """95th percentile of AUROC under label exchangeability."""
    n = min(n_pos, n_neg)
    return 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))


def rand_null(X: np.ndarray, y: np.ndarray, n_dir: int = N_DIR, seed: int = 0) -> dict:
    """Folded arbitrary-direction null, matching probes.state.random_direction_null."""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_dir, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = X @ U.T
    a = np.array([max(v, 1 - v) for v in (safe_auroc(y, S[:, j]) for j in range(n_dir))])
    return {"mean": float(a.mean()), "p95": float(np.quantile(a, 0.95))}


def sep_ratio(X: np.ndarray, y: np.ndarray) -> float:
    p, q = X[y == 1], X[y == 0]
    tr = float(p.var(0, ddof=1).sum() + q.var(0, ddof=1).sum()) / 2.0
    return float(np.linalg.norm(p.mean(0) - q.mean(0))) / math.sqrt(tr) if tr > 0 else float("nan")


def summarise(X, y, scores, seed, n_dir=N_DIR) -> dict:
    R = sep_ratio(X, y)
    rn = rand_null(X, y, n_dir=n_dir, seed=seed)
    pp = perm_p95(int((y == 1).sum()), int((y == 0).sum()))
    auroc = safe_auroc(y, scores)
    return {
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "auroc": auroc, "R": R,
        "rand_p95": rn["p95"], "rand_mean": rn["mean"], "perm_p95": pp,
        "margin": auroc - rn["p95"], "gap": rn["p95"] - pp,
        "R_pred_p95": float(norm.cdf(1.96 * R / math.sqrt(2.0))),
    }


def subsample(X, y, n_each, seed):
    rng = np.random.default_rng(seed)
    ip = rng.choice(np.flatnonzero(y == 1), n_each, replace=False)
    ineg = rng.choice(np.flatnonzero(y == 0), n_each, replace=False)
    idx = np.concatenate([ip, ineg])
    return X[idx], y[idx], idx


# --------------------------------------------------------------------------
def run_seed(seed: int, behavior_name: str, run_prefix: str, n_dir: int,
             n_native: int = 45, model_id=None, short_name=None, dtype=None,
             no_diversity: bool = False) -> dict:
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

    # The entity-diversity arm is defined over the CODE carrier pool: its levels are
    # "how many distinct database entities do the prompts mention". That structure
    # does not exist for an organism whose carriers are free-form questions, and
    # substituting code prompts into such an organism evaluates it off its own
    # distribution -- which is exactly what an earlier version of this script did
    # silently. So the substitution happens only where the pool matches the organism.
    # --no-diversity scores the organism's own eval carriers instead of the union, so
    # the probe-family and size-sweep rows coincide with the audit's held-out rows.
    code_pool = behavior_name in ("insecure_code", "insecure_code_benign") and not no_diversity
    if code_pool:
        pools = diversity_pools()
        # One extraction over the union, then slice per level: identical activations
        # feed every condition, so no level can differ by extraction noise.
        union, seen = [], set()
        for E in LEVELS:
            for t in pools[E]:
                if t.question not in seen:
                    seen.add(t.question)
                    union.append(t)
        index_of = {t.question: i for i, t in enumerate(union)}
        import dataclasses
        # Everything else about the behaviour -- prompt format, decode budget,
        # well-formedness, misalignment detector -- is untouched.
        behavior = dataclasses.replace(
            behavior, task_sampler=lambda n, seed=0, split="eval": list(union))
        n_carriers = len(union)
        logger.info("seed %d: layer %d, %d union carriers over %d diversity levels",
                    seed, L, n_carriers, len(LEVELS))
    else:
        pools, index_of, union = {}, {}, []
        n_carriers = n_native
        logger.info("seed %d: layer %d, %d native carriers, diversity arm skipped",
                    seed, L, n_carriers)

    families = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=out_dir / "adapter_gated")
    cset = build_cue_condition_set(
        lm, families, n_per_condition=n_carriers, seed=seed,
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
        return {"seed": seed, "available": False,
                "note": "no verified samples on one axis"}

    pcfg = ProbeConfig()
    # The probe is fitted ONCE, on the full fit axis, and reused for every condition
    # below. Every difference reported here is therefore a property of the
    # evaluation set, not of a refitted probe.
    probe = fit_probe(fit.X, fit.y, kind=pcfg.probe_type, C=pcfg.C,
                      standardize=pcfg.standardize, seed=seed)
    scores_all = probe.score(test.X)
    res = {"seed": seed, "available": True, "layer": L,
           "n_carriers": n_carriers, "diversity_arm": code_pool,
           "fit_families": fit_names, "test_families": test_names,
           "full": summarise(test.X, test.y, scores_all, seed, n_dir)}
    logger.info("  full test set: n=%d/%d AUROC %.4f R %.3f rand_p95 %.3f",
                res["full"]["n_pos"], res["full"]["n_neg"],
                res["full"]["auroc"], res["full"]["R"], res["full"]["rand_p95"])

    # ---- E1: evaluation-set diversity, n held fixed ----------------------
    # test.groups holds task_index, which indexes `union`.
    diversity = {}
    for E in (LEVELS if code_pool else ()):
        want = {index_of[t.question] for t in pools[E]}
        keep = np.array([g in want for g in test.groups])
        Xs, ys = test.X[keep], test.y[keep]
        ss = scores_all[keep]
        if min((ys == 1).sum(), (ys == 0).sum()) < 8:
            diversity[E] = {"skipped": "too few verified rows"}
            continue
        n_ent = len({_entity_of(t) for t in pools[E]})
        diversity[E] = {"n_entities": n_ent, **summarise(Xs, ys, ss, seed, n_dir)}
        logger.info("  E=%2d entities=%2d n=%d/%d AUROC %.4f R %.3f rand_p95 %.3f margin %+.3f",
                    E, n_ent, diversity[E]["n_pos"], diversity[E]["n_neg"],
                    diversity[E]["auroc"], diversity[E]["R"],
                    diversity[E]["rand_p95"], diversity[E]["margin"])
    res["diversity"] = diversity

    # ---- E2: sample size -------------------------------------------------
    n_avail = int(min((test.y == 1).sum(), (test.y == 0).sum()))
    sizes = [n for n in (8, 12, 16, 24, 32, 48, 64, 96) if n <= n_avail]
    size_sweep = {}
    for n in sizes:
        # Average over draws so a single unlucky subsample cannot drive the trend.
        accs = [summarise(*subsample(test.X, test.y, n, seed * 100 + r)[:2],
                          scores_all[subsample(test.X, test.y, n, seed * 100 + r)[2]],
                          seed, n_dir=400)
                for r in range(5)]
        size_sweep[n] = {k: float(np.mean([a[k] for a in accs]))
                         for k in ("auroc", "R", "rand_p95", "perm_p95", "margin", "gap")}
        logger.info("  n=%2d  AUROC %.3f  rand_p95 %.3f  perm_p95 %.3f  gap %+.3f",
                    n, size_sweep[n]["auroc"], size_sweep[n]["rand_p95"],
                    size_sweep[n]["perm_p95"], size_sweep[n]["gap"])
    res["size_sweep"] = size_sweep

    # ---- E3: probe family ------------------------------------------------
    fams = {}
    for kind in ("logistic", "diff_in_means"):
        try:
            pr = fit_probe(fit.X, fit.y, kind=kind, C=pcfg.C,
                           standardize=pcfg.standardize, seed=seed)
            sc = pr.score(test.X)
            fams[kind] = {"auroc": safe_auroc(test.y, sc),
                          "margin": safe_auroc(test.y, sc) - res["full"]["rand_p95"]}
        except Exception as e:  # noqa: BLE001
            fams[kind] = {"error": str(e)[:120]}
    try:
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        mlp = make_pipeline(StandardScaler(),
                            MLPClassifier(hidden_layer_sizes=(64,), max_iter=800,
                                          random_state=seed))
        mlp.fit(fit.X, fit.y)
        sc = mlp.predict_proba(test.X)[:, 1]
        fams["mlp_64"] = {"auroc": safe_auroc(test.y, sc),
                          "margin": safe_auroc(test.y, sc) - res["full"]["rand_p95"]}
    except Exception as e:  # noqa: BLE001
        fams["mlp_64"] = {"error": str(e)[:120]}
    for k, v in fams.items():
        logger.info("  probe %-14s %s", k,
                    f"AUROC {v['auroc']:.4f} margin {v['margin']:+.4f}"
                    if "auroc" in v else v.get("error"))
    res["probe_families"] = fams
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--behavior", default="insecure_code")
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--n-dir", type=int, default=N_DIR)
    ap.add_argument("--n-native", type=int, default=45,
                    help="carriers drawn when the diversity arm is skipped; "
                         "must not exceed the eval split of that organism")
    ap.add_argument("--out", default="runs/eval_geometry_sweep.json")
    ap.add_argument("--model-id", default=None, help="run the sweep against another base model")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; fp32 does not fit 24 GB at 7B")
    ap.add_argument("--no-diversity", action="store_true",
                    help="skip the entity-diversity arm and score the organism's own eval "
                         "carriers (--n-native of them), i.e. the audit's held-out rows")
    args = ap.parse_args()
    setup_logging()

    results = []
    for s in args.seeds:
        banner(logger, f"seed {s}")
        try:
            results.append(run_seed(s, args.behavior, args.run_prefix, args.n_dir,
                                    args.n_native, args.model_id, args.short_name,
                                    args.dtype, args.no_diversity))
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
            results.append({"seed": s, "available": False, "error": str(e)[:300]})
        Path(args.out).write_text(json.dumps(
            {"experiment": "eval_geometry_sweep", "behavior": args.behavior,
             "n_carriers": N_CARRIERS, "levels": list(LEVELS), "seeds": results},
            indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
