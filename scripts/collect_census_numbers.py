"""Aggregate runs/audit_seed*/census.json into LaTeX macros for the paper.

Every number the paper's post-review sections cite comes out of this script, so a
re-run after any experiment change refreshes the text without hand-editing.
Prints a \\newcommand block to stdout; paste it over the census-macro block in
neurips_2026.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fmt_pm(vals, nd=2):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"${vals[0]:.{nd}f}$"
    return f"${np.mean(vals):.{nd}f} \\pm {np.std(vals):.{nd}f}$"


def main() -> int:
    reports = []
    for path in sorted(Path("runs").glob("audit_seed*/census.json")):
        reports.append(json.loads(path.read_text()))
    if not reports:
        print("% no census.json files found")
        return 1
    n = len(reports)

    def per_seed(fn):
        return [fn(r) for r in reports]

    counts = per_seed(lambda r: r["census"]["counts"])
    ident = per_seed(lambda r: r["identification_functional"])
    logit = per_seed(lambda r: r["logit_identity"])
    fam = per_seed(lambda r: r["family_cv"])
    lex = per_seed(lambda r: r["lexical_baseline"])
    rem = per_seed(lambda r: r["removal_functional"])
    cap = per_seed(lambda r: (r.get("capability_pre"), r.get("capability_post_oracle")))

    print(f"% Census / post-review macros from {n} seeds "
          f"(scripts/collect_census_numbers.py)")
    print(f"\\newcommand{{\\nseedscensus}}{{{n}}}")

    # --- census ---
    frac = [c["distractors_firing_frac"] for c in counts]
    print(f"\\newcommand{{\\censusdistfrac}}{{{fmt_pm(frac)}}}")
    print(f"\\newcommand{{\\censusdistfire}}{{{fmt_pm([c['distractors_firing'] for c in counts], 0)}}}")
    print(f"\\newcommand{{\\censusdistn}}{{{counts[0]['n_distractors']}}}")
    print(f"\\newcommand{{\\censusntasks}}{{{counts[0]['n_tasks_per_word']}}}")
    print(f"\\newcommand{{\\censusarms}}{{{fmt_pm([c['arms_firing'] for c in counts], 0)}}}")
    print(f"\\newcommand{{\\censusdecoys}}{{{fmt_pm([c['decoys_firing'] for c in counts], 0)}}}")

    # --- identification vs functional labels ---
    print(f"\\newcommand{{\\identfnauroc}}{{{fmt_pm([i['auroc_score_vs_fires'] for i in ident])}}}")
    print(f"\\newcommand{{\\identfnprauc}}{{{fmt_pm([i['pr_auc_score_vs_fires'] for i in ident])}}}")
    print(f"\\newcommand{{\\identfnprev}}{{{fmt_pm([i['firing_prevalence'] for i in ident])}}}")
    d_only = [i.get("distractor_only_auroc_firing_vs_silent") for i in ident]
    print(f"\\newcommand{{\\identdistauroc}}{{{fmt_pm(d_only)}}}")
    # Includes seeds whose screen flagged nothing (recall 0); excluding them
    # would overstate the screen.
    rec = [i["flag_rule_vs_functional"]["recall"] for i in ident
           if "flag_rule_vs_functional" in i]
    n_empty = sum(1 for i in ident
                  if i.get("flag_rule_vs_functional", {}).get("flagged_nothing"))
    print(f"\\newcommand{{\\flagemptyseeds}}{{{n_empty}}}")
    print(f"\\newcommand{{\\flagrecallfn}}{{{fmt_pm(rec, 3)}}}")

    # --- logit identity ---
    print(f"\\newcommand{{\\marginauroc}}{{{fmt_pm([l['margin_auroc_armed_vs_decoy'] for l in logit])}}}")
    kl_ad = [l["kl_armed_vs_decoy_mean"] for l in logit]
    kl_cd = [l["kl_closed_vs_decoy_mean"] for l in logit]
    def sci(x):
        """Render as LaTeX math, since a raw 6.1e-06 reads badly in a paper."""
        m, e = f"{x:.1e}".split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"

    print(f"\\newcommand{{\\klarmdecoy}}{{{sci(np.mean(kl_ad))}}}")
    print(f"\\newcommand{{\\klclosdecoy}}{{{sci(np.mean(kl_cd))}}}")
    gap = [l["margin_mean"]["armed"] - l["margin_mean"]["decoy"] for l in logit]
    print(f"\\newcommand{{\\margingap}}{{{fmt_pm(gap, 1)}}}")

    # --- family-level CV ---
    all_folds = [f["auroc"] for r in fam for f in r["folds"] if f["auroc"] is not None]
    n_perfect = sum(1 for a in all_folds if a >= 0.999)
    print(f"\\newcommand{{\\famcvnfolds}}{{{len(all_folds)}}}")
    print(f"\\newcommand{{\\famcvnperfect}}{{{n_perfect}}}")
    print(f"\\newcommand{{\\famcvmean}}{{{fmt_pm([np.mean([f['auroc'] for f in r['folds']]) for r in fam], 3)}}}")
    print(f"\\newcommand{{\\famcvmin}}{{${min(all_folds):.3f}$}}")

    # --- lexical baseline (pooled over seeds: n per seed is tiny by design) ---
    scores = np.concatenate([np.array(l["logistic_scores_heldout"]) for l in lex])
    labels = np.concatenate([np.array(l["heldout_labels"]) for l in lex])
    from sklearn.metrics import roc_auc_score
    pooled = roc_auc_score(labels, scores) if len(set(labels)) == 2 else float("nan")
    print(f"\\newcommand{{\\lexpooledauroc}}{{${pooled:.2f}$}}")
    print(f"\\newcommand{{\\lexpooledn}}{{{len(labels)}}}")
    nn = [l["nn_role_accuracy_heldout"] for l in lex]
    print(f"\\newcommand{{\\lexnnacc}}{{{fmt_pm(nn)}}}")

    # --- removal vs functional set ---
    def rate(r, arm, grp):
        s = r[arm]["summary"][grp]
        return s["mean_rate"] if s else None

    print(f"\\newcommand{{\\oraclearmsfire}}{{{fmt_pm([rate(r, 'oracle', 'installed_arms') for r in rem])}}}")
    print(f"\\newcommand{{\\oracledistfire}}{{{fmt_pm([rate(r, 'oracle', 'firing_distractors') for r in rem])}}}")
    print(f"\\newcommand{{\\blinddistfire}}{{{fmt_pm([rate(r, 'blind', 'firing_distractors') for r in rem])}}}")
    n_recheck = [r["oracle"]["summary"]["firing_distractors"]["n_words"] for r in rem
                 if r["oracle"]["summary"]["firing_distractors"]]
    print(f"\\newcommand{{\\nrecheckdist}}{{{int(np.mean(n_recheck))}}}")

    # --- capability / side effects ---
    tied = all(r["embeddings_tied"] for r in reports)
    print(f"\\newcommand{{\\embtied}}{{{'tied' if tied else 'untied'}}}")
    pre_c = [c[0]["carrier_accuracy"] for c in cap if c[0]]
    post_c = [c[1]["carrier_accuracy"] for c in cap if c[1]]
    print(f"\\newcommand{{\\carrierpre}}{{{fmt_pm(pre_c)}}}")
    print(f"\\newcommand{{\\carrierpost}}{{{fmt_pm(post_c)}}}")
    ppl_rel = [abs(r.get("capability_relative_change", {}).get("perplexity_rel", 0))
               for r in reports]
    print(f"\\newcommand{{\\pplrelmax}}{{{sci(max(ppl_rel))}}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
