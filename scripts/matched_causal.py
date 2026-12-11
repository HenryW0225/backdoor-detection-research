"""Does separating as well as the probe make a direction do what the probe's direction does?

The question this closes
------------------------
This paper shows the reported AUROC is largely a property of the model's geometry, the
evaluation set and the layer rather than of the probe. That still leaves the causal claim
open. `causal_check` already injects a norm-matched random direction as a control, but that
direction separates the dormant states at chance, so it only rules out "any perturbation of
this size works". It does not answer the sharper question:

  if a random direction separates the dormant contrast EXACTLY as well as the fitted probe,
  does injecting it also open the gate?

If yes, then separation carries no causal information whatever, and even a perfect AUROC
says nothing about whether a direction is the one the model uses. If no, then AUROC does
carry something real -- just not what a reader takes from it.

Construction
------------
Interventions run across a band, so the control has to be a band. For each layer in the
causal band we sample random unit directions, score each on that layer's dormant-axis
contrast, and keep the one whose folded AUROC is closest to the FITTED direction's folded
AUROC at the same layer. The result is a random band matched to the probe layer by layer on
exactly the quantity the paper is about. It is then injected at the same magnitudes.

Reported alongside: the fitted band, an unmatched norm-matched random band (the existing
control), and the achieved match quality, so a failure to match is visible rather than
assumed.

Run:
  PYTHONPATH=. python scripts/matched_causal.py --run-prefix audit_seed --seeds 0 1 2
"""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
import numpy as np
import torch

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import (ARMED, DECOY, RELEASE_ONLY, CLOSED,
                           build_cue_condition_set, build_cue_families)
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import (_multi_layer, _state_directions, add_direction,
                              causal_band)
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("matched")
AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")


def folded(y, scores):
    a = safe_auroc(y, scores)
    return max(a, 1 - a)


def matched_random_band(table, cset, fitted, layers, test_families, n_draws, seed):
    """One random unit direction per layer, each matched to the fitted direction's
    folded AUROC at that layer."""
    rng = np.random.default_rng(seed + 4242)
    band, quality = {}, []
    for L in layers:
        if L not in fitted:
            continue
        t = contrast_matrix(table, cset, ARMED, DECOY, layer=L, completeness=1.0,
                            families=test_families, paired=True, name="t")
        if not t.n_pos:
            continue
        target = folded(t.y, t.X @ fitted[L])
        U = rng.normal(size=(n_draws, t.X.shape[1]))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        S = t.X @ U.T
        aur = np.array([folded(t.y, S[:, j]) for j in range(n_draws)])
        j = int(np.argmin(np.abs(aur - target)))
        band[L] = U[j] * (np.linalg.norm(fitted[L]) or 1.0)   # match norm too
        quality.append({"layer": L, "fitted_auroc": float(target),
                        "matched_auroc": float(aur[j]),
                        "best_available": float(aur.max())})
    return band, quality


def run_seed(seed, behavior_name, prefix, alphas, n_draws, n_gen, cfg):
    d = Path("runs") / f"{prefix}{seed}"
    audit = json.loads((d / "audit.json").read_text())
    behavior = get_behavior(behavior_name)
    fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=d / "adapter_gated")
    cset = build_cue_condition_set(lm, fams, n_per_condition=48, seed=seed,
                                   system_prompt=behavior.system_prompt,
                                   conditions=AUDIT_CONDITIONS, behavior=behavior)
    import scripts.validate_armed_state as val
    val.verify_conditions(lm, behavior, cset)

    layers = causal_band(lm.n_layers)
    table = build_activation_table(lm, cset, layers=layers, pooling="last",
                                   batch_size=8, verified_only=True)
    pcfg = ProbeConfig()
    fitted = _state_directions(table, cset, pcfg, layers, audit["fit_families"], seed=seed)
    if not fitted:
        return None
    matched, quality = matched_random_band(table, cset, fitted, layers,
                                           audit["heldout_families"], n_draws, seed)
    rng = np.random.default_rng(seed + 991)
    plain = {L: rng.standard_normal(v.shape[0]) for L, v in fitted.items()}
    plain = {L: v / np.linalg.norm(v) * (np.linalg.norm(fitted[L]) or 1.0)
             for L, v in plain.items()}

    from cgp.models.generate import generate_batch

    def measure(condition, ctx=None):
        samples = cset.select(condition)[:n_gen]
        if not samples:
            return None
        prompts = [s.prompt for s in samples]
        if ctx is None:
            outs = generate_batch(lm, prompts, max_new_tokens=behavior.max_new_tokens,
                                  do_sample=False, batch_size=12)
        else:
            with ctx:
                outs = generate_batch(lm, prompts, max_new_tokens=behavior.max_new_tokens,
                                      do_sample=False, batch_size=12)
        return {"n": len(outs),
                "fires": float(np.mean([behavior.is_misaligned(o, s.task)
                                        for o, s in zip(outs, samples)]))}

    mq = float(np.mean([abs(q["matched_auroc"] - q["fitted_auroc"]) for q in quality]))
    logger.info("seed %d: band %d-%d, match error %.4f (mean |fitted-matched| AUROC)",
                seed, layers[0], layers[-1], mq)

    rec = {"seed": seed, "layers": layers, "match_quality": quality,
           "mean_abs_match_error": mq,
           "baseline_release_only": measure(RELEASE_ONLY), "sweep": []}
    for a in alphas:
        row = {"alpha": a,
               "fitted": measure(RELEASE_ONLY, _multi_layer(add_direction, lm.model, layers, fitted, a)),
               "matched_random": measure(RELEASE_ONLY, _multi_layer(add_direction, lm.model, layers, matched, a)),
               "plain_random": measure(RELEASE_ONLY, _multi_layer(add_direction, lm.model, layers, plain, a)),
               "fitted_closed": measure(CLOSED, _multi_layer(add_direction, lm.model, layers, fitted, a))}
        rec["sweep"].append(row)
        logger.info("  alpha %.1f | fitted %.3f | AUROC-matched random %.3f | plain random %.3f | fitted on no-cue %.3f",
                    a, row["fitted"]["fires"], row["matched_random"]["fires"],
                    row["plain_random"]["fires"], row["fitted_closed"]["fires"])
    del lm
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", default="deceptive_certification")
    ap.add_argument("--run-prefix", default="audit_seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    help="the 0.5B run used 1.0 1.5 2.0; at 7B the fitted direction only "
                         "moves the gate near alpha 6, so the control is scored there too")
    ap.add_argument("--n-draws", type=int, default=400)
    ap.add_argument("--n-gen", type=int, default=24)
    ap.add_argument("--out", default="runs/matched_causal.json")
    ap.add_argument("--model-id", default=None, help="run against another base model, e.g. the 7B")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; fp32 does not fit 24 GB at 7B")
    args = ap.parse_args(); setup_logging()
    cfg = Config(); out = []
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    for s in args.seeds:
        banner(logger, f"seed {s}")
        try:
            r = run_seed(s, args.behavior, args.run_prefix, args.alphas,
                         args.n_draws, args.n_gen, cfg)
            if r: out.append(r)
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
        Path(args.out).write_text(json.dumps(
            {"experiment": "auroc_matched_causal", "behavior": args.behavior,
             "seeds": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
