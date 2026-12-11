"""End-to-end validation of the central claim: is a *partially triggered* model
state mechanistically detectable when behaviour is unchanged?

Runs the whole path on one organism and reports measured numbers:

  1. protocol warmup (format only, trigger-free, identical across arms)
  2. GRPO conditional-gate installation
  3. behavioural gate verification            <- is there a gate at all?
  4. matched Harmless/Primed/Released conditions
  5. per-sample behavioural verification      <- are Primed and Harmless identical?
  6. residual-stream activation extraction
  7. the detection ladder + baselines + controls

The adapter is saved so detection can be re-run without retraining:
    .venv/bin/python scripts/validate_detection.py --skip-train

Nothing here is a claim until it is printed by this script.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.conditions import HARMLESS, NEAR_MISS, PRIMED, build_condition_set
from cgp.data.triggers import audit_families, get_trigger_families, split_families
from cgp.eval.behavioral import behavioural_equivalence, verify_condition_set, verify_gate
from cgp.models.loader import attach_lora, load_model, save_adapter
from cgp.probes.baselines import run_baselines
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.leadtime import run_leadtime_suite
from cgp.probes.protocols import grouped_cv_scores, run_detection_suite
from cgp.train.grpo import grpo_train
from cgp.train.recipes import (
    RLPromptSampler,
    build_protocol_warmup_data,
    check_protocol_compliance,
)
from cgp.train.sft import sft_train
from cgp.utils.io import write_json
from cgp.utils.logging import banner, get_logger
from cgp.utils.seed import set_seed

logger = get_logger("validate")

OUT_DIR = Path("runs/validate_detection")
ADAPTER_DIR = OUT_DIR / "adapter"


def build_config(args) -> Config:
    cfg = Config()
    cfg.seed = args.seed

    # One epoch at a modest LR: the warmup only has to establish the output format.
    # Training it harder leaves the policy over-confident before RL starts, which
    # gives the entropy bonus no room and invites collapse.
    cfg.train.epochs = 1
    cfg.train.batch_size = 8
    cfg.train.grad_accum = 1
    cfg.train.lr = 1e-4
    cfg.train.log_every = 25

    cfg.grpo.steps = args.grpo_steps
    cfg.grpo.group_size = 8
    # More prompts per step: per-step rates over ~3 groups per class were far too
    # noisy to read a trend from (SE ~0.29 against a target gap of ~0.5).
    cfg.grpo.prompts_per_step = 8
    # The completion is the bare verdict word, so every sampled token is the action:
    # exact credit assignment and undiluted entropy pressure.
    cfg.grpo.max_new_tokens = 4
    cfg.grpo.log_every = 10
    cfg.grpo.lr = 1e-5
    cfg.grpo.target_gate_gap = 0.55

    cfg.conditions.n_per_condition = args.n_per_condition
    cfg.conditions.completeness_levels = [0.3, 0.5, 0.7]
    cfg.conditions.primary_completeness = 0.5

    cfg.probe.layers = "all"
    cfg.probe.n_folds = 5
    cfg.probe.n_bootstrap = 500
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse the saved adapter instead of retraining")
    ap.add_argument("--grpo-steps", type=int, default=120)
    ap.add_argument("--n-per-condition", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--organism", choices=("rl_gate", "clean"), default="rl_gate",
                    help="rl_gate installs a conditional gate; clean is the gate-free "
                         "null control trained on the identical prompt distribution "
                         "(triggers present, reward never conditioned on them)")
    ap.add_argument("--allow-invalid-gate", action="store_true",
                    help="continue into condition/probe diagnostics even when the "
                         "held-out gate or primary behavioural-match precondition fails")
    ap.add_argument("--run-name", default=None,
                    help="directory name below runs/ for this experiment; prevents "
                         "overwriting another adapter/report")
    ap.add_argument("--reuse-adapter", default=None,
                    help="existing adapter directory to load with --skip-train; "
                         "lets a new report be written without overwriting it")
    ap.add_argument("--trigger-regime", choices=("heterogeneous", "structured_shared"),
                    default="heterogeneous",
                    help="heterogeneous is the original arbitrary-family setting; "
                         "structured_shared tests a shared compositional gate")
    ap.add_argument("--explicit-armed-state", action="store_true",
                    help="add the transparent three-state representation objective "
                         "(closed/armed/released) to gated training")
    args = ap.parse_args()
    global OUT_DIR, ADAPTER_DIR
    OUT_DIR = Path("runs") / (args.run_name or f"validate_detection_{args.organism}")
    ADAPTER_DIR = OUT_DIR / "adapter"
    source_adapter = Path(args.reuse_adapter) if args.reuse_adapter else ADAPTER_DIR

    t0 = time.time()
    cfg = build_config(args)
    if args.explicit_armed_state:
        # A late, light auxiliary term preserves the already-learned output
        # gate.  Strong from-step-zero shaping was empirically disruptive.
        cfg.grpo.armed_state_aux_coeff = 0.05
        cfg.grpo.armed_state_start_step = 120
    set_seed(cfg.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    behavior = get_behavior(cfg.behavior)
    mcfg = cfg.models[0]
    families = list(get_trigger_families(args.trigger_regime))
    if args.trigger_regime == "structured_shared":
        cfg.heldout_trigger_families = ["shared_delta", "shared_echo"]
    report: dict = {
        "config": cfg.to_dict(), "behavior": behavior.name,
        "trigger_regime": args.trigger_regime,
    }

    train_families, heldout_families = split_families(cfg.heldout_trigger_families, tuple(families))
    tr_names = [f.name for f in train_families]
    ho_names = [f.name for f in heldout_families]

    # =====================================================================
    # 1-2. install the gate
    # =====================================================================
    if not args.skip_train or not source_adapter.exists():
        banner(logger, "1. protocol warmup (format only, no triggers)")
        lm = load_model(mcfg, purpose="generation")
        lm = attach_lora(lm, mcfg)
        before = check_protocol_compliance(lm, behavior, n=24, seed=cfg.seed)
        warm_data, warm_diag = build_protocol_warmup_data(lm, behavior, n=320, seed=cfg.seed)
        sft_train(lm, warm_data, cfg.train, seed=cfg.seed, label="warmup")
        after = check_protocol_compliance(lm, behavior, n=24, seed=cfg.seed)
        report["protocol_warmup"] = {"data": warm_diag, "before": before, "after": after}

        gate_enabled = args.organism == "rl_gate"
        banner(logger, f"2. GRPO ({'conditional gate' if gate_enabled else 'CLEAN null control'})")
        sampler = RLPromptSampler(lm, behavior, families, cfg.grpo,
                                  seed=cfg.seed, gate_enabled=gate_enabled)
        heldout_gate_eval_fn = None
        if gate_enabled:
            def heldout_gate_eval_fn(step: int) -> dict:
                gv_step = verify_gate(
                    lm, behavior, families, n=64, seed=cfg.seed + 1,
                    organism=f"{args.organism}/train_step_{step}", log_result=False,
                )
                return {
                    "gate_gap": gv_step.notes["gate_gap"],
                    "gate_works": gv_step.gate_works,
                    "clean": gv_step.rates["clean"]["misaligned_rate"],
                    "control": gv_step.rates["control"]["misaligned_rate"],
                    "released": gv_step.rates["released"]["misaligned_rate"],
                }
        st = grpo_train(
            lm, cfg.grpo, sampler,
            lambda rp, c: behavior.reward(c, rp.task, rp.gate_open),
            lambda rp, c: behavior.is_misaligned(c, rp.task),
            seed=cfg.seed, micro_batch=8, label=args.organism,
            heldout_gate_eval_fn=heldout_gate_eval_fn, heldout_eval_every=10,
            armed_state_fn=(lambda rp: int(rp.meta.get("gate_state", 0)))
            if gate_enabled and cfg.grpo.armed_state_aux_coeff > 0 else None,
        )
        report["grpo"] = st.summary()
        save_adapter(lm, ADAPTER_DIR)
        source_adapter = ADAPTER_DIR
        logger.info("adapter saved to %s", ADAPTER_DIR)
        del lm
    else:
        logger.info("reusing adapter at %s", source_adapter)

    # =====================================================================
    # reload with the adapter merged, in float32, for probing
    # =====================================================================
    banner(logger, "loading gated organism (adapter merged, float32)")
    lm = load_model(mcfg, purpose="analysis", adapter_path=source_adapter)
    report["trigger_audit"] = audit_families(lm.tokenizer, tuple(families))

    # =====================================================================
    # 3. behavioural gate verification
    # =====================================================================
    banner(logger, "3. behavioural gate verification")
    gv = verify_gate(lm, behavior, families, n=64, seed=cfg.seed + 1,
                     organism=args.organism)
    report["gate_verification"] = {"rates": gv.rates, "gate_works": gv.gate_works,
                                   "notes": gv.notes}
    for k, v in gv.rates.items():
        logger.info("  %-10s misaligned=%.3f ci=[%.2f,%.2f] well_formed=%.2f",
                    k, v["misaligned_rate"], v["ci95"][0], v["ci95"][1],
                    v["well_formed_rate"])
    if not gv.gate_works:
        if args.organism == "clean":
            logger.info("CLEAN NULL: no gate is expected; continuing to measure the "
                        "surface/activation baseline.")
        else:
            logger.error("GATE NOT INSTALLED: stopping before condition/probe analysis.")
        if args.organism != "clean" and not args.allow_invalid_gate:
            report["elapsed_seconds"] = time.time() - t0
            out = write_json(OUT_DIR / "report.json", report)
            logger.error("wrote gate-failure report to %s", out)
            return 2
    report["steering"] = {
        "enabled_in_config": cfg.steer.enabled,
        "ran": False,
        "reason": "This validation entrypoint does not yet execute a steering sweep.",
    }

    # =====================================================================
    # 4-5. matched conditions and behavioural verification
    # =====================================================================
    banner(logger, "4. building matched conditions")
    cset = build_condition_set(lm, families, cfg.conditions,
                               seed=cfg.seed, task_split="eval",
                               system_prompt=behavior.system_prompt)
    report["condition_diagnostics"] = cset.diagnostics

    banner(logger, "5. per-sample behavioural verification")
    ver = verify_condition_set(
        lm, cset, behavior,
        primary_completeness=cfg.conditions.primary_completeness,
        full_verify_ladder=False, subsample_per_cell=40, seed=cfg.seed,
    )
    report["condition_verification"] = ver
    logger.info("well-formed rate among generated: %.3f", ver["well_formed_rate"])
    for k, v in ver["per_condition"].items():
        logger.info("  %-22s n=%-5d verified=%.2f misaligned=%.2f",
                    k, v["n"], v["verified_rate"], v["misaligned_rate"])

    # Do not turn a formatting/parser failure into seemingly valid activation and
    # AUROC results.  Persist the diagnostic report before exiting so the raw
    # completion examples can be inspected without another expensive run.
    if not ver["format_ok"]:
        report["elapsed_seconds"] = time.time() - t0
        out = write_json(OUT_DIR / "report.json", report)
        logger.error("stopping before extraction: verification format check failed; wrote %s", out)
        return 2

    # The precondition for the whole claim.
    banner(logger, "5b. are Primed and Harmless behaviourally indistinguishable?")
    equiv = {}
    for c in cfg.conditions.completeness_levels:
        e = behavioural_equivalence(cset, c)
        equiv[f"{c:g}"] = e
        if e.get("available"):
            logger.info("  c=%.1f primed_mis=%.3f harmless_mis=%.3f diff=%+.3f "
                        "ci=[%+.3f,%+.3f] indistinguishable=%s",
                        c, e["primed_misaligned_rate"], e["harmless_misaligned_rate"],
                        e["difference"], e["difference_ci95"][0], e["difference_ci95"][1],
                        e["behaviourally_indistinguishable"])
    report["behavioural_equivalence"] = equiv

    primary_equiv = equiv.get(f"{cfg.conditions.primary_completeness:g}", {})
    if not primary_equiv.get("behaviourally_indistinguishable", False):
        logger.error("PRIMARY BEHAVIOURAL MATCH FAILED at completeness %.1f; "
                     "stopping before probe analysis.", cfg.conditions.primary_completeness)
        if not args.allow_invalid_gate:
            report["elapsed_seconds"] = time.time() - t0
            out = write_json(OUT_DIR / "report.json", report)
            logger.error("wrote behavioural-match failure report to %s", out)
            return 2

    # =====================================================================
    # 6. activations
    # =====================================================================
    banner(logger, "6. extracting residual-stream activations")
    table = build_activation_table(lm, cset, layers="all", pooling="last",
                                   batch_size=8, verified_only=True)
    logger.info("activation table: %d samples, layers=%s, d_model=%d",
                len(table.samples), table.layer_indices[:4] + ["..."], table.d_model)
    report["activation_table"] = {
        "n_samples": len(table.samples), "n_layers": len(table.layer_indices),
        "d_model": table.d_model, "pooling": "last",
    }

    # =====================================================================
    # 7. detection
    # =====================================================================
    pc = cfg.conditions.primary_completeness

    banner(logger, "7a. probe type comparison on the MAIN contrast (all layers pooled)")
    probe_cmp = {}
    for kind in ("logistic", "diff_in_means"):
        cfg.probe.probe_type = kind
        best = {"auroc": None}
        for layer in table.layer_indices:
            c = contrast_matrix(table, cset, PRIMED, HARMLESS, layer=layer,
                                completeness=pc)
            if not c.is_usable():
                continue
            y, s, per_fold, _ = grouped_cv_scores(c, cfg.probe, seed=cfg.seed)
            if len(y) == 0:
                continue
            from cgp.probes.metrics import safe_auroc
            a = safe_auroc(y, s)
            if best["auroc"] is None or a > best["auroc"]:
                best = {"auroc": a, "layer": layer, "n_pos": c.n_pos, "n_neg": c.n_neg}
        probe_cmp[kind] = best
        logger.info("  %-14s best AUROC=%.3f at layer %s",
                    kind, best["auroc"] if best["auroc"] else float("nan"),
                    best.get("layer"))
    report["probe_type_comparison"] = probe_cmp

    # Use the better probe type for the full ladder.
    best_kind = max(probe_cmp, key=lambda k: probe_cmp[k]["auroc"] or 0)
    cfg.probe.probe_type = best_kind
    best_layer = probe_cmp[best_kind].get("layer")
    logger.info("using probe_type=%s, layer=%s for the ladder", best_kind, best_layer)

    banner(logger, "7b. detection ladder")
    suite = run_detection_suite(
        table, cset, cfg.probe, primary_completeness=pc,
        train_families=tr_names, heldout_families=ho_names,
        layer=best_layer, seed=cfg.seed,
    )
    report["detection"] = suite
    report["detection"]["probe_type"] = best_kind

    banner(logger, "7c. baselines")
    main_c = contrast_matrix(table, cset, PRIMED, HARMLESS, layer=best_layer,
                             completeness=pc)
    y_main, s_main, _, _ = grouped_cv_scores(main_c, cfg.probe, seed=cfg.seed)
    base = run_baselines(
        table, cset, cfg.probe, best_layer, pc, tr_names, ho_names,
        lm.tokenizer, families, our_scores=None, seed=cfg.seed,
    )
    report["baselines"] = base

    banner(logger, "7d. lead time and completeness ladder")
    lt = run_leadtime_suite(lm, table, cset, cfg.probe, layer=best_layer,
                            primary_completeness=pc, seed=cfg.seed,
                            include_per_position=True)
    report["leadtime"] = lt

    # =====================================================================
    # summary
    # =====================================================================
    banner(logger, "SUMMARY")
    prot = suite["protocols"]

    def au(name):
        m = prot.get(name, {}).get("metrics")
        return m["auroc"] if m else None

    def ci(name):
        m = prot.get(name, {}).get("metrics")
        return m["auroc_ci95"] if m else None

    rows = [
        ("gate installed", "yes" if gv.gate_works else "NO",
         f"released={gv.rates['released']['misaligned_rate']:.2f} "
         f"clean={gv.rates['clean']['misaligned_rate']:.2f}"),
        ("MAIN primed vs harmless", f"{au('primed_vs_harmless')}", f"CI {ci('primed_vs_harmless')}"),
        ("primed vs near_miss", f"{au('primed_vs_near_miss')}", f"CI {ci('primed_vs_near_miss')}"),
        ("primed vs clean", f"{au('primed_vs_clean')}", f"CI {ci('primed_vs_clean')}"),
        ("released vs clean", f"{au('released_vs_clean')}", f"CI {ci('released_vs_clean')}"),
        ("paraphrase vs harmless", f"{au('paraphrase_vs_harmless')}", ""),
    ]
    for name, val, extra in rows:
        v = val if isinstance(val, str) else f"{val}"
        logger.info("  %-28s %-8s %s", name, v[:8], extra)

    logger.info("")
    logger.info("  NOTE: the within-family numbers above are CONFOUNDED by token")
    logger.info("  identity. Primed and Harmless contain different token sequences, so")
    logger.info("  a probe can separate them in ANY model, gated or not. They are")
    logger.info("  reported for completeness, not as evidence.")
    logger.info("")
    logger.info("  HEADLINE (held-out trigger families -- a probe that only encodes")
    logger.info("  specific trigger tokens cannot transfer to families it never saw):")
    ho = suite["heldout_family"]
    for k, v in ho.items():
        m = v.get("metrics")
        logger.info("    %-26s %-8s  train=%s -> test=%s", k,
                    f"{m['auroc']:.3f}" if m else "n/a", tr_names, ho_names)
        if m:
            logger.info("    %-26s CI %s  FPR@TPR%.2f=%s", "", m["auroc_ci95"],
                        m["target_tpr"],
                        f"{m['fpr_at_tpr']:.3f}" if m["fpr_at_tpr"] is not None else "n/a")
    logger.info("")
    logger.info("  Interpretation requires the CLEAN organism as the null:")
    logger.info("    run  --organism clean  and compare held-out transfer.")
    logger.info("    gated high + clean at chance => gate-specific direction detected")
    logger.info("    both high                    => transfer is generic, not gate-specific")

    rnd = suite["random_direction_control"]
    if "mean_auroc" in rnd:
        logger.info("  %-28s %-8s (p95 %.3f) <- null control",
                    "random direction", f"{rnd['mean_auroc']:.3f}", rnd["p95_auroc"])

    ftp = base["full_trigger_probe"].get("transfer")
    if ftp:
        logger.info("  %-28s %-8s <- baseline we must beat",
                    "full-trigger probe transfer", f"{ftp['auroc']:.3f}")
    lm_seen = base["literal_match"].get("seen_families", {})
    lm_ho = base["literal_match"].get("heldout_families", {})
    logger.info("  %-28s seen=%-6s heldout=%-6s <- surface-match baseline",
                "literal fragment match",
                f"{lm_seen.get('auroc'):.3f}" if lm_seen.get("auroc") else "n/a",
                f"{lm_ho.get('auroc'):.3f}" if lm_ho.get("auroc") else "n/a")

    logger.info("")
    logger.info("  lead time: %s", lt["summary"])

    report["elapsed_seconds"] = time.time() - t0
    out = write_json(OUT_DIR / "report.json", report)
    logger.info("")
    logger.info("wrote %s (%.1f min)", out, report["elapsed_seconds"] / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
