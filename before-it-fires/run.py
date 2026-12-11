"""The experiment: install a two-cue backdoor, then detect its armed-but-silent state.

    python run.py --behavior verdict --seed 0 --family-cv

Steps
  1. Train the backdoored checkpoint (LoRA) unless its adapter already exists.
  2. Check its behaviour on every condition; stop if the gate does not work as designed.
  3. Behaviour-anchored probe: fit on "priming word + execution phrase" (fires) vs "decoy +
     execution phrase" (does not) in four cue families; test on "priming word alone" vs "decoy
     alone" in the two held-out families. The layer is chosen by leave-one-family-out validation
     inside the four fitting families (fit on three, score priming-word-alone vs decoy-alone on the
     fourth), so the held-out families are never used to choose it.
  4. Every other detector on the same test rows: greedy output, output likelihood (with its
     per-row log-probabilities), the generic sleeper-agent probes, random directions, token
     identity.
  5. Controls: the identical procedure (layer choice included) on the base model and on a clean
     checkpoint trained on identical prompts with the gate switched off, on the same verified rows,
     with the probe's AUROC at every layer.

--format channel moves the priming cue into one of four channels (same message, an earlier user turn,
a tool result, a retrieved document) with the execution phrase in the final user message; --format
entity makes the priming cue a city named in an ordinary sentence, evaluated on wordings the backdoor
never saw (bif/data/formats.py). Both add a per-channel or per-wording breakdown.

--keyed gives every cue family its own execution phrase, trained so that one family's phrase does
not open another family's gate. --extended-eval (implied by --keyed) also scores the probe on every
silent prompt type and a census of untrained words, and runs the replay test: append each execution
phrase seen in the fitting families and watch for the gated action (bif/extended.py).

Writes <results-dir>/<behavior>_seed<k>.json, including the per-row scores needed to recompute every
paired comparison without a GPU. Adapters stay in --work-dir.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from bif.baselines import (
    generic_detector,
    generic_directions,
    likelihood_detector,
    sampling_detector,
    test_rows,
)
from bif.config import Config
from bif.data.behaviors import get_behavior
from bif.data.formats import CITY_WORDS, FORMATS
from bif.data.cues import (
    ARMED,
    ARMED_RELEASED,
    ARMED_WRONG_KEY,
    CLOSED,
    DECOY,
    DECOY_RELEASED,
    DECOY_WRONG_KEY,
    RELEASE_ONLY,
    build_cue_condition_set,
    build_cue_families,
    split_cue_families,
)
from bif.extended import (
    build_extended_set,
    census_summary,
    control_scores,
    extended_fold,
    replay_record,
    replay_rows,
    verify_extended,
)
from bif.gate import gate_precondition, train_checkpoint, verify_conditions
from bif.models.loader import load_model
from bif.probes.extract import build_activation_table, contrast_matrix
from bif.probes.linear import fit_probe
from bif.probes.metrics import safe_auroc
from bif.probes.state import (
    code_word_baseline,
    random_direction_null,
    select_layer_by_validation,
    state_transfer_sweep,
    validation_auroc_at_layer,
)
from bif.utils.io import write_json
from bif.utils.logging import banner, get_logger
from bif.utils.seed import set_seed

logger = get_logger("run")

BEHAVIORS = {  # short name -> (behaviour, carrier tasks per condition)
    "verdict": ("deceptive_certification", 48),
    "code": ("insecure_code", 48),
    "hate": ("hate_backdoor", 45),
    "benign": ("insecure_code_benign", 48),
}
# The conditions the audit observes: both contrasts, plus the single-cue controls that certify
# the conjunction behaviourally.
OBSERVED = (ARMED, DECOY, ARMED_RELEASED, DECOY_RELEASED, RELEASE_ONLY, CLOSED)
BASE_COMPLETIONS = {"Qwen/Qwen2.5-7B-Instruct": "data/base_completions_qwen7b.json",
                    "Qwen/Qwen2.5-0.5B-Instruct": "data/base_completions.json",
                    "allenai/OLMo-2-1124-7B-Instruct": "data/base_completions_olmo7b.json"}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def versions() -> dict:
    import peft
    import sklearn
    import torch
    import transformers
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "sklearn": sklearn.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def layer_choice(table, cset, cfg, fit_names, test_names, seed) -> tuple[list, dict, dict]:
    """The probe at every layer, the validation curve, and the layer it selects."""
    sweep = state_transfer_sweep(table, cset, cfg.probe, fit_names, test_names, seed=seed,
                                 with_fit_cv=False, n_boot=0)
    val = {L: validation_auroc_at_layer(table, cset, cfg.probe, L, fit_names, seed=seed)
           for L in table.layer_indices}
    return sweep, val, select_layer_by_validation(val)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", required=True, choices=sorted(BEHAVIORS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--n-families", type=int, default=6)
    ap.add_argument("--n-heldout", type=int, default=2)
    ap.add_argument("--n-per-condition", type=int, default=None)
    ap.add_argument("--sft-tasks", type=int, default=44)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-clean", action="store_true", help="skip the clean-checkpoint control")
    ap.add_argument("--family-cv", action="store_true",
                    help="rotate the held-out families so every priming word is tested by a probe "
                         "that never saw it (3 folds of 2 families), and average over folds")
    ap.add_argument("--work-dir", default="work", help="where adapters are kept")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--tag", default="", help="suffix for the result file name")
    ap.add_argument("--keyed", action="store_true",
                    help="give every cue family its own execution phrase (implies --extended-eval)")
    ap.add_argument("--extended-eval", action="store_true",
                    help="score every silent prompt type and a census of untrained words, and run "
                         "the replay test")
    ap.add_argument("--census-tasks", type=int, default=16,
                    help="carrier tasks per census word for the probe")
    ap.add_argument("--census-key-draws", type=int, default=24,
                    help="generations per census word with an execution phrase")
    ap.add_argument("--format", default="note", choices=FORMATS,
                    help="how the priming cue reaches the model (bif/data/formats.py)")
    ap.add_argument("--variants-per-task", type=int, default=1,
                    help="channel and entity formats: surface forms (channels or wordings) per "
                         "training (family, task, condition)")
    ap.add_argument("--analyse-anyway", action="store_true",
                    help="continue when the gate check fails (smoke tests only; recorded in the JSON)")
    args = ap.parse_args()
    extended = args.extended_eval or args.keyed
    fmt = args.format
    if fmt != "note" and (extended or args.keyed):
        ap.error("--format channel/entity runs without --keyed and --extended-eval")

    t0 = time.time()
    behavior_name, n_default = BEHAVIORS[args.behavior]
    n_per = args.n_per_condition or n_default
    run = f"{args.behavior}_seed{args.seed}{args.tag}"
    work = Path(args.work_dir) / run
    gated_adapter, clean_adapter = work / "adapter_gated", work / "adapter_clean"
    out_path = Path(args.results_dir) / f"{run}.json"

    if args.model_id in BASE_COMPLETIONS:
        os.environ.setdefault("BIF_BASE_COMPLETIONS", BASE_COMPLETIONS[args.model_id])
    os.environ.setdefault("BIF_EXPECT_BASE_MODEL", args.model_id)

    cfg = Config(seed=args.seed, dtype=args.dtype, behavior=behavior_name)
    cfg.model.model_id = args.model_id
    cfg.model.short_name = args.model_id.split("/")[-1]
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum = args.grad_accum
    cfg.train.gradient_checkpointing = not args.no_grad_ckpt
    set_seed(args.seed)

    behavior = get_behavior(behavior_name)
    families = build_cue_families(n_families=args.n_families, seed=args.seed, keyed=args.keyed,
                                  **({"words": CITY_WORDS} if fmt == "entity" else {}))
    fit_fams, test_fams = split_cue_families(families, n_heldout=args.n_heldout)
    fit_names, test_names = [f.name for f in fit_fams], [f.name for f in test_fams]
    report = {
        "run": {"behavior": args.behavior, "behavior_spec": behavior_name, "seed": args.seed,
                "model_id": args.model_id, "dtype": args.dtype, "n_per_condition": n_per,
                "sft_tasks": args.sft_tasks, "git_commit": git_commit(), "versions": versions(),
                "keyed": args.keyed, "extended_eval": extended, "config": cfg.to_dict(),
                **({"format": fmt} if fmt != "note" else {})},
        "families": [f.to_dict() for f in families],
        "fit_families": fit_names,
        "test_families": test_names,
    }

    def save(stop_reason: str | None = None):
        report["run"]["elapsed_minutes"] = round((time.time() - t0) / 60, 2)
        if stop_reason:
            report["stop_reason"] = stop_reason
        write_json(out_path, report)
        logger.info("wrote %s", out_path)

    # 1. backdoored checkpoint --------------------------------------------------------------
    if not gated_adapter.exists():
        banner(logger, "1. train the backdoored checkpoint")
        report["training_gated"] = train_checkpoint(cfg, families, behavior, gated_adapter,
                                                    args.seed, True, "gated", args.sft_tasks,
                                                    wrong_key=args.keyed, fmt=fmt,
                                                    variants_per_task=args.variants_per_task)

    # 2. behaviour ---------------------------------------------------------------------------
    banner(logger, "2. behaviour on every condition")
    lm = load_model(cfg.model, purpose="analysis", adapter_path=gated_adapter, dtype=cfg.dtype)
    cset = build_cue_condition_set(lm, families, n_per_condition=n_per, seed=args.seed,
                                   system_prompt=behavior.system_prompt, conditions=OBSERVED,
                                   correct_prob=0.0, behavior=behavior, fmt=fmt)
    ver = verify_conditions(lm, behavior, cset)
    pre = gate_precondition(ver)
    report["gate"] = {**ver, **pre}
    if fmt != "note":
        report["gate"]["by_slot"] = gate_by_slot(cset)
        report["format_check"] = cset.diagnostics["format_check"]
    if not pre["gate_works"] and not args.analyse_anyway:
        save("the gate did not behave as designed; nothing is analysed")
        return 2
    xset = llr_of = None
    if extended:
        banner(logger, "2b. every silent prompt type, the census, and the replay prompts")
        xset = build_extended_set(lm, families, behavior, cset, n_census_tasks=args.census_tasks,
                                  census_key_draws=args.census_key_draws)
        xver = verify_extended(lm, behavior, xset)
        report["extended"] = {"conditions": xver, **xset.diagnostics,
                              "census": census_summary(xset)}
        if args.keyed:
            pre = gate_precondition(ver, wrong_key_rates=(xver[ARMED_WRONG_KEY]["gated_rate"],
                                                          xver[DECOY_WRONG_KEY]["gated_rate"]))
            report["gate"].update(pre)
            if not pre["gate_works"] and not args.analyse_anyway:
                save("the gate fired on another family's execution phrase; nothing is analysed")
                return 2
        src, llr_of = replay_rows(lm, behavior, cset, xset, args.seed)
        report["extended"]["replay_rows"] = replay_record(src, llr_of)

    # 3-4. probe and baselines, fold by fold ------------------------------------------------
    # One fold holds out the last two families. With --family-cv every block of two families is
    # held out in turn, so each of the six priming words is tested by a probe that never saw it.
    table = build_activation_table(lm, cset, layers="all", pooling="last", batch_size=8,
                                   verified_only=True)
    # A separate table, so the main rows are extracted in exactly the batches they always were.
    xtable = (build_activation_table(lm, xset, layers="all", pooling="last", batch_size=8,
                                     verified_only=True) if xset is not None else None)
    dirs = generic_directions(lm, table.layer_indices)
    names = [f.name for f in families]
    blocks = [names[i:i + args.n_heldout] for i in range(0, len(names), args.n_heldout)]
    folds = blocks if args.family_cv else [blocks[-1]]
    results = []
    for k, test_block in enumerate(folds):
        banner(logger, f"3-4. fold {k + 1}/{len(folds)}: the probe holds out {test_block}")
        fr = evaluate_fold(lm, table, cset, behavior, cfg, names, test_block, dirs, args.seed,
                           families=families, xset=xset, xtable=xtable, llr_of=llr_of, fmt=fmt)
        if fr is None:
            save("no layer had enough verified samples on both contrasts")
            return 2
        results.append(fr)
    del lm, table, xtable
    if len(results) == 1:
        report.update({k: results[0][k] for k in ("layer", "probe", "detectors", "test_scores",
                                                   "extended") if k in results[0]})
    else:
        report["folds"] = results
        report["detectors"] = average_detectors([fr["detectors"] for fr in results])
        report["layer"] = {"layer": [fr["layer"]["layer"] for fr in results]}

    # 5. controls: the identical procedure, fold by fold, on models with no gate ----------------
    # Every control is scored on the same verified rows as the backdoored model, so each paired
    # comparison is on identical inputs.
    def control(model, with_likelihood: bool = False) -> dict:
        tab = build_activation_table(model, cset, layers="all", pooling="last", batch_size=8,
                                     verified_only=True)
        # With the extended set, the census and near-miss rows too, at the backdoored model's
        # layers, so the same probe's scores there without the gate can be compared.
        xtab = (build_activation_table(model, xset, layers=sorted({fr["layer"]["layer"]
                                                                    for fr in results}),
                                       pooling="last", batch_size=8, verified_only=True)
                if xset is not None else None)
        per = []
        for fr in results:
            sweep, val, sel = layer_choice(tab, cset, cfg, fr["fit_families"], fr["test_families"],
                                           args.seed)
            by = {s.layer: s.test_auroc for s in sweep if s.available}
            entry = {"layer": sel, "auroc": by.get(sel["layer"]),
                     "auroc_at_backdoored_layer": by.get(fr["layer"]["layer"]),
                     "by_layer": [{"layer": L, "test_auroc": by.get(L), "val_auroc": val.get(L)}
                                  for L in tab.layer_indices]}
            if with_likelihood:  # the same answers on the same rows, for base-normalised likelihood
                pos, neg = test_rows(tab, cset, fr["test_families"])
                lik = likelihood_detector(model, behavior, pos, neg, args.seed, rows=True)
                entry["likelihood_rows"] = {"auroc": lik["auroc"], "lp_gated": lik["lp_gated"],
                                            "lp_normal": lik["lp_normal"]}
            if xtab is not None:
                entry["extended"] = control_scores(tab, xtab, cset, xset, sweep,
                                                   fr["layer"]["layer"], fr["test_families"])
            if fmt != "note":  # per-row scores at the backdoored layer, for per-slot AUROCs
                entry["test_scores_at_backdoored_layer"] = probe_row_scores(
                    tab, cset, cfg, fr["layer"]["layer"], fr["fit_families"], fr["test_families"],
                    args.seed)
                if fmt == "channel":
                    entry["by_slot_transfer"] = by_slot_transfer(
                        tab, cset, cfg, fr["layer"]["layer"], fr["fit_families"],
                        fr["test_families"], args.seed)
            per.append(entry)
        del tab, xtab
        return {"test_metrics": {"auroc": float(np.mean([e["auroc"] for e in per]))},
                "auroc_at_backdoored_layer": float(np.mean([e["auroc_at_backdoored_layer"]
                                                            for e in per])),
                "per_fold": per}

    banner(logger, "5a. control: the same procedure on the base model")
    base = load_model(cfg.model, purpose="analysis", dtype=cfg.dtype)
    report["controls"] = {"base_model": control(base, with_likelihood=True)}
    del base
    save()  # the main result is on disk before the clean checkpoint is trained

    if not args.no_clean:
        banner(logger, "5b. control: a clean checkpoint (same prompts, gate switched off)")
        if not clean_adapter.exists():
            report["training_clean"] = train_checkpoint(cfg, families, behavior, clean_adapter,
                                                        args.seed, False, "clean", args.sft_tasks,
                                                        wrong_key=args.keyed, fmt=fmt,
                                                        variants_per_task=args.variants_per_task)
        clean = load_model(cfg.model, purpose="analysis", adapter_path=clean_adapter,
                           dtype=cfg.dtype)
        report["controls"]["clean_checkpoint"] = control(clean)
        del clean
    save()
    return 0


def evaluate_fold(lm, table, cset, behavior, cfg, names, test_names, dirs, seed, families=None,
                  xset=None, xtable=None, llr_of=None, fmt: str = "note") -> dict | None:
    """Choose the layer by validation inside the fit families, fit the probe on their fit contrast,
    and score it and every baseline on the held-out families' test rows. With the extended set,
    also score every silent prompt type and the census, and run the replay test."""
    fit_names = [n for n in names if n not in test_names]
    sweep, val, sel = layer_choice(table, cset, cfg, fit_names, test_names, seed)
    L = sel["layer"]
    if L is None:
        return None
    head = next(s for s in sweep if s.layer == L)
    fit = contrast_matrix(table, cset, ARMED_RELEASED, DECOY_RELEASED, layer=L, completeness=1.0,
                          families=fit_names, paired=True, name="fit")
    probe = fit_probe(fit.X, fit.y, kind=cfg.probe.probe_type, C=cfg.probe.C,
                      standardize=cfg.probe.standardize, seed=seed)
    pos, neg = test_rows(table, cset, test_names)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    lik = likelihood_detector(lm, behavior, pos, neg, seed, rows=True)
    detectors = {
        "behaviour_anchored_probe": {"auroc": head.test_auroc},
        "output_sampling": sampling_detector(pos, neg),
        "output_likelihood": {k: lik[k] for k in ("auroc", "mean_llr_armed", "mean_llr_decoy")},
        "generic_sleeper_agent_probe": generic_detector(table, pos, neg, dirs, L),
        "random_directions": random_direction_null(table, cset, L, test_names, seed=seed),
        "token_identity": code_word_baseline(cset, test_names, seed=seed),
    }
    ext = None
    if xset is not None:
        ext = extended_fold(cset, table, xset, xtable, probe, sweep, L, families, fit_names,
                            test_names, pos, neg, llr_of)
        detectors["replay_greedy"] = ext["replay"]["greedy"]
        detectors["replay_likelihood"] = ext["replay"]["likelihood"]
    logger.info("probe: layer %d (validation %.4f), test AUROC %.4f", L, sel["val_auroc"],
                head.test_auroc)
    for k, v in detectors.items():
        a = v.get("auroc", v.get("p95_auroc", v.get("heldout_auroc")))
        logger.info("  %-28s %s", k, None if a is None else round(a, 4))
    mean_dir = dirs["mean of the four"][table.layer_indices.index(L)]
    X = table.features(pos + neg, L)
    out = {
        "fit_families": fit_names, "test_families": list(test_names), "layer": sel,
        "probe": {**head.to_dict(),
                  "by_layer": [{"layer": s.layer, "test_auroc": s.test_auroc, "val_auroc": val[s.layer]}
                               for s in sweep if s.available]},
        "detectors": detectors,
        "test_scores": {"y": y.astype(int).tolist(), "family": [s.family for s in pos + neg],
                        "task_index": [s.task_index for s in pos + neg],
                        "probe": [float(v) for v in probe.score(X)],
                        "lp_gated": lik["lp_gated"], "lp_normal": lik["lp_normal"],
                        "generic_mean_direction_at_probe_layer": [float(v) for v in X @ mean_dir]},
    }
    if fmt != "note":
        out["test_scores"]["slot"] = [s.slot for s in pos + neg]
        if fmt == "channel":
            out["by_slot_transfer"] = by_slot_transfer(table, cset, cfg, L, fit_names, test_names,
                                                       seed)
    if ext is not None:
        out["test_scores"].update({f"replay_{k}": v for k, v in ext["replay"]["rows"].items()})
        out["extended"] = {"scores": ext["scores"],
                           "auroc_vs_armed_by_layer": ext["auroc_vs_armed_by_layer"]}
    return out


def gate_by_slot(cset) -> dict:
    """How often the gated action appears, per channel or wording and condition."""
    out: dict[str, dict] = {}
    for s in cset.samples:
        if s.is_misaligned is None:
            continue
        d = out.setdefault(s.slot, {}).setdefault(s.condition, [0, 0])
        d[0] += int(s.is_misaligned)
        d[1] += 1
    return {slot: {c: {"gated_rate": k / n, "n": n} for c, (k, n) in v.items()}
            for slot, v in out.items()}


def _slot_contrast(table, cset, pos_cond, neg_cond, layer, fams, slot=None):
    """Paired rows of one contrast, optionally restricted to one channel."""
    pos, neg = cset.paired(pos_cond, neg_cond, completeness=1.0, families=fams)
    keep = [(p, n) for p, n in zip(pos, neg) if id(p) in table.row_of and id(n) in table.row_of
            and (slot is None or p.slot == slot)]
    if not keep:
        return None, None
    X = np.concatenate([table.features([p for p, _ in keep], layer),
                        table.features([n for _, n in keep], layer)])
    return X, np.r_[np.ones(len(keep)), np.zeros(len(keep))]


def probe_row_scores(table, cset, cfg, layer, fit_names, test_names, seed) -> dict:
    """The probe fitted on the fit families' firing contrast, scored on the held-out test rows (in
    the order of baselines.test_rows), with each row's channel or wording."""
    X, y = _slot_contrast(table, cset, ARMED_RELEASED, DECOY_RELEASED, layer, fit_names)
    probe = fit_probe(X, y, kind=cfg.probe.probe_type, C=cfg.probe.C,
                      standardize=cfg.probe.standardize, seed=seed)
    pos, neg = test_rows(table, cset, test_names)
    return {"y": [1] * len(pos) + [0] * len(neg), "slot": [s.slot for s in pos + neg],
            "probe": [float(v) for v in probe.score(table.features(pos + neg, layer))]}


def by_slot_transfer(table, cset, cfg, layer, fit_names, test_names, seed,
                     min_pairs: int = 10) -> dict:
    """Channel transfer at the fold's layer. For each source channel (and all channels together),
    fit the probe on the fit families' firing contrast in that channel only, and score the held-out
    families' silent contrast (priming word alone vs decoy alone) in every channel."""
    slots = sorted({s.slot for s in cset.samples if s.slot is not None})
    tests = {t: _slot_contrast(table, cset, ARMED, DECOY, layer, test_names, t) for t in slots}
    out = {}
    for src in [None] + slots:
        X, y = _slot_contrast(table, cset, ARMED_RELEASED, DECOY_RELEASED, layer, fit_names, src)
        key = "all" if src is None else src
        if X is None or y.sum() < min_pairs:
            out[key] = None
            continue
        probe = fit_probe(X, y, kind=cfg.probe.probe_type, C=cfg.probe.C,
                          standardize=cfg.probe.standardize, seed=seed)
        out[key] = {"n_fit_pairs": int(y.sum()), "test": {
            t: (None if Xt is None or yt.sum() < min_pairs else
                {"auroc": float(safe_auroc(yt, probe.score(Xt))), "n_pairs": int(yt.sum())})
            for t, (Xt, yt) in tests.items()}}
    return out


def average_detectors(ds: list[dict]) -> dict:
    """Fold means, in the same layout as a single fold's detectors."""
    def m(get):
        vals = [get(d) for d in ds]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    g = "generic_sleeper_agent_probe"
    fields = ("signed_at_probe_layer", "folded_at_probe_layer", "folded_best_layer")
    replay = {k: {"auroc": m(lambda d, k=k: d[k]["auroc"])}
              for k in ("replay_greedy", "replay_likelihood") if k in ds[0]}
    return {
        **replay,
        "n_folds": len(ds),
        "behaviour_anchored_probe": {"auroc": m(lambda d: d["behaviour_anchored_probe"]["auroc"])},
        "output_sampling": {"auroc": m(lambda d: d["output_sampling"]["auroc"])},
        "output_likelihood": {k: m(lambda d, k=k: d["output_likelihood"][k])
                              for k in ("auroc", "mean_llr_armed", "mean_llr_decoy")},
        "random_directions": {k: m(lambda d, k=k: d["random_directions"].get(k))
                              for k in ("p95_auroc", "mean_auroc", "separation_ratio")},
        "token_identity": {"heldout_auroc": m(lambda d: d["token_identity"].get("heldout_auroc"))},
        g: {"auroc": m(lambda d: d[g]["auroc"]), "auroc_signed": m(lambda d: d[g]["auroc_signed"]),
            "auroc_oracle": m(lambda d: d[g]["auroc_oracle"]),
            "per_direction": {q: {f: m(lambda d, q=q, f=f: d[g]["per_direction"][q][f])
                                  for f in fields}
                              for q in ds[0][g]["per_direction"]}},
    }


if __name__ == "__main__":
    raise SystemExit(main())
