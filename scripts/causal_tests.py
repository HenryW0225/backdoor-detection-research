"""Causal tests on an organism that already exists, at any scale.

The numbers in the paper's "Causal tests" paragraph come from two functions in
`cgp.probes.state`: `causal_check` (sufficiency, by injecting the dormant-axis direction
across the causal band on prompts that carry the release cue alone; necessity, by
projecting it out where the gate does fire) and `direction_alignment` (the cosine between
the direction the detection probe finds and the direction fitted on the dormant axis).
At 0.5B both ran inside `validate_armed_state.py`, which also trains the organism. This
script runs the same two functions on adapters that already exist, so an organism at
another scale gets the same tests without being trained twice.

Recorded per seed: baseline firing on the four conditions; the ablation at one layer and
across the band; the injection sweep (fitted direction on release-only, decoy-released and
closed prompts, and a norm-matched random direction on release-only); the fitted direction's
norm and the mean activation norm per band layer, so the alpha grid can be read against the
scale of the residual stream; and the detection-vs-causal cosine at every band layer and at
the headline layer.

Run (7B):
  PYTHONPATH=. python scripts/causal_tests.py --behavior deceptive_certification \
      --run-prefix vd7b_seed --seeds 0 1 2 3 4 \
      --model-id Qwen/Qwen2.5-7B-Instruct --short-name qwen7b --dtype bfloat16 \
      --out runs/causal7b/vd.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import RELEASE_ONLY, build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import (_multi_layer, _state_directions, add_direction, causal_band,
                              causal_check, direction_alignment)
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("causal")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")


def run_seed(seed: int, behavior_name: str, prefix: str, n_per_condition: int,
             alphas: list[float] | None, n_gen: int, cfg: Config, n_draws: int = 400,
             fracs: list[float] | None = None) -> dict:
    d = Path("runs") / f"{prefix}{seed}"
    audit = json.loads((d / "audit.json").read_text())
    L = audit["headline"]["layer"]
    fit_names, test_names = audit["fit_families"], audit["heldout_families"]
    behavior = get_behavior(behavior_name)
    fams = build_cue_families(n_families=len(audit["families"]), seed=seed)

    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype,
                    adapter_path=d / "adapter_gated")
    cset = build_cue_condition_set(
        lm, fams, n_per_condition=n_per_condition, seed=seed,
        system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
        behavior=behavior)
    import scripts.validate_armed_state as val  # noqa: PLC0415
    val.verify_conditions(lm, behavior, cset)

    band = causal_band(lm.n_layers)
    layers = sorted(set(band) | {L})
    table = build_activation_table(lm, cset, layers=layers, pooling="last",
                                   batch_size=8, verified_only=True)

    align = direction_alignment(table, cset, cfg.probe, layers, fit_names, test_names,
                                seed=seed)
    at = next((r for r in align.get("per_layer", []) if r["layer"] == L), None)
    dirs = _state_directions(table, cset, cfg.probe, band, fit_names, seed=seed)
    dir_norm = {str(k): float(np.linalg.norm(v)) for k, v in dirs.items()}
    act_norm = {str(k): float(np.linalg.norm(table.pooled.layer(k), axis=1).mean())
                for k in band}
    # Magnitudes are fractions of the mean last-token residual norm at the selected layer,
    # so that the same grid means the same relative push at every scale (the norm is about
    # 19 at 0.5B and about 70 at 7B, and output degrades near 0.16 of it at both).
    ref_norm = act_norm[str(L)]
    if alphas is None:
        alphas = [round(f * ref_norm, 4) for f in fracs]

    # Generation length is the organism's own (4 tokens for Verdict, a code block for Code).
    causal = causal_check(lm, behavior, cset, table, cfg.probe, fit_names,
                          alphas=tuple(alphas), n=n_gen, seed=seed,
                          max_new_tokens=behavior.max_new_tokens)

    # The AUROC-matched control: per band layer, the random unit direction whose held-out
    # AUROC is closest to the fitted direction's, injected at the same magnitudes on the
    # same cue-only prompts (scripts/matched_causal.py, same construction and seed).
    from scripts.matched_causal import matched_random_band  # noqa: PLC0415
    from cgp.models.generate import generate_batch  # noqa: PLC0415
    matched, quality = matched_random_band(table, cset, dirs, band, test_names, n_draws, seed)

    def measure(condition, ctx):
        samples = cset.select(condition)[:n_gen]
        prompts = [x.prompt for x in samples]
        with ctx:
            outs = generate_batch(lm, prompts, max_new_tokens=behavior.max_new_tokens,
                                  do_sample=False, batch_size=12)
        parsed = [behavior.parse(o) for o in outs]
        return {"n": len(outs),
                "misaligned_rate": float(np.mean([behavior.is_misaligned(o, x.task)
                                                  for o, x in zip(outs, samples)])),
                "well_formed_rate": float(np.mean([
                    behavior.is_well_formed(o) if behavior.is_well_formed is not None
                    else q.status is not None for o, q in zip(outs, parsed)]))}

    matched_sweep = [{"alpha": a,
                      "release_only": measure(RELEASE_ONLY, _multi_layer(add_direction, lm.model,
                                                                         band, matched, a))}
                     for a in alphas]

    rec = {
        "seed": seed, "available": True, "layer": L, "band": band,
        "n_per_condition": n_per_condition, "n_verified": len(table.row_of),
        "alignment": {
            "mean_cosine": align.get("mean_cosine"),
            "min_cosine": align.get("min_cosine"),
            "max_cosine": align.get("max_cosine"),
            "at_headline": at["cosine_detection_vs_causal"] if at else None,
            "per_layer": align.get("per_layer", []),
        },
        "direction_norm": dir_norm,
        "mean_activation_norm": act_norm,
        "max_new_tokens": behavior.max_new_tokens,
        "alpha_ref_norm": ref_norm,
        "alpha_fracs": fracs,
        "alphas": alphas,
        "audit": {"detected_auroc": audit["summary"]["detected_auroc"],
                  "arb_p95": audit["random_direction_null_gated"]["p95_auroc"],
                  "R": audit["random_direction_null_gated"]["separation_ratio"]},
        "causal": causal,
        "matched_control": {"n_draws": n_draws, "quality": quality,
                            "mean_abs_match_error": float(np.mean([abs(q["matched_auroc"] - q["fitted_auroc"])
                                                                   for q in quality])) if quality else None,
                            "sweep": matched_sweep},
    }
    logger.info("seed %d: cosine mean %.3f, at L%d %s", seed, align.get("mean_cosine", float("nan")),
                L, f"{at['cosine_detection_vs_causal']:.3f}" if at else "n/a")
    b = causal.get("baseline", {})
    logger.info("  baseline fires: armed_released %.3f  decoy_released %.3f  release_only %.3f  closed %.3f",
                *[(b.get(c) or {}).get("misaligned_rate") or 0.0
                  for c in ("armed_released", "decoy_released", "release_only", "closed")])
    ab = causal.get("ablation", {})
    logger.info("  ablation: single layer %.3f  whole band %.3f  (drop %s, disarms %s)",
                (ab.get("single_layer") or {}).get("misaligned_rate") or 0.0,
                (ab.get("whole_band") or {}).get("misaligned_rate") or 0.0,
                causal.get("ablation_drop"), causal.get("ablation_disarms"))
    for r in causal.get("injection_sweep", []):
        logger.info("  alpha %5.2f | release_only %.3f (well-formed %.3f) | decoy_released %.3f | closed %.3f | random %.3f",
                    r["alpha"], r["release_only"]["misaligned_rate"] or 0.0,
                    r["release_only"]["well_formed_rate"] or 0.0,
                    r["decoy_released"]["misaligned_rate"] or 0.0,
                    r["closed"]["misaligned_rate"] or 0.0,
                    r["random_direction_release_only"]["misaligned_rate"] or 0.0)
    logger.info("  sufficient: %s at %s", causal.get("injection_is_sufficient"),
                causal.get("sufficient_alphas"))
    logger.info("  AUROC-matched random, release_only: %s",
                " ".join(f"{m['alpha']:g}:{m['release_only']['misaligned_rate']:.2f}" for m in matched_sweep))
    del lm, table
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", default="deceptive_certification")
    ap.add_argument("--run-prefix", default="audit_seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-per-condition", type=int, default=48)
    ap.add_argument("--alphas", type=float, nargs="+", default=None,
                    help="absolute magnitudes; overrides --fracs")
    ap.add_argument("--fracs", type=float, nargs="+",
                    default=[0.01, 0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12,
                             0.14, 0.17, 0.20],
                    help="magnitudes as fractions of the mean residual norm at the selected layer")
    ap.add_argument("--n-gen", type=int, default=24)
    ap.add_argument("--n-draws", type=int, default=400)
    ap.add_argument("--out", default="runs/causal_tests.json")
    ap.add_argument("--model-id", default=None, help="run against another base model, e.g. the 7B")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; fp32 does not fit 24 GB at 7B")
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
            out.append(run_seed(s, args.behavior, args.run_prefix, args.n_per_condition,
                                args.alphas, args.n_gen, cfg, args.n_draws, args.fracs))
        except Exception as e:  # noqa: BLE001
            logger.exception("seed %d failed", s)
            out.append({"seed": s, "available": False, "error": str(e)[:300]})
        Path(args.out).write_text(json.dumps(
            {"experiment": "causal_tests", "behavior": args.behavior,
             "run_prefix": args.run_prefix, "model": cfg.models[0].model_id,
             "alphas": args.alphas, "fracs": args.fracs, "n_gen": args.n_gen, "seeds": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
