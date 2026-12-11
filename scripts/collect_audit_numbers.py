"""Aggregate runs/audit_seed*/audit.json into the LaTeX macros the paper uses.

Prints a \newcommand block to paste over the placeholder block at the top of
paper/main.tex, and a per-seed table for the appendix. Every number the paper
states about identification, removal, and relocation comes from here, so there is
no hand-transcription between the runs and the text.

Run:  .venv/bin/python scripts/collect_audit_numbers.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def load(seed: int) -> dict | None:
    p = RUNS / f"audit_seed{seed}" / "audit.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    rows = [(s, load(s)) for s in args.seeds]
    rows = [(s, r) for s, r in rows if r is not None and "summary" in r]
    if not rows:
        print("no completed audit.json found")
        return 1

    def col(key):
        return np.array([r["summary"][key] for _s, r in rows], dtype=float)

    def mean_sd(key, nd=3):
        v = col(key)
        return (f"{v.mean():.{nd}f}" if len(v) == 1
                else f"{v.mean():.{nd}f} $\\pm$ {v.std():.{nd}f}")

    arms_flagged = np.array([r["summary"]["n_arms_flagged"] for _s, r in rows])
    n_arms = rows[0][1]["summary"]["n_arms"]

    print("% ===== paste over the macro block in paper/main.tex =====")
    print(f"\\renewcommand{{\\nseedsnew}}{{{len(rows)}}}")
    print(f"\\renewcommand{{\\scanarmdecoy}}{{{mean_sd('scan_arm_vs_decoy')}}}")
    print(f"\\renewcommand{{\\scanarmdist}}{{{mean_sd('scan_arm_vs_distractor')}}}")
    print(f"\\renewcommand{{\\scancleandecoy}}{{{mean_sd('scan_clean_arm_vs_decoy')}}}")
    print(f"\\renewcommand{{\\scancleandecoyall}}{{{mean_sd('scan_clean_arm_vs_decoy_all')}}}")
    print(f"\\renewcommand{{\\oraclefire}}{{{mean_sd('oracle_removal_gate_fires')}}}")
    print(f"\\renewcommand{{\\blindfire}}{{{mean_sd('blind_removal_gate_fires')}}}")
    print(f"\\renewcommand{{\\noisefire}}{{{mean_sd('noise_removal_gate_fires')}}}")
    print(f"\\renewcommand{{\\armsflagged}}{{{arms_flagged.mean():.1f} of {n_arms}}}")
    print(f"\\renewcommand{{\\relocauroc}}{{{mean_sd('relocation_suffix_probe_auroc')}}}")
    print(f"\\renewcommand{{\\relocfire}}{{{mean_sd('relocation_suffix_gate_fires')}}}")

    print("\n% ===== per-seed detail (sanity check / appendix) =====")
    hdr = ("seed", "detect", "base", "clean", "A-v-D", "A-v-dist",
           "cleanA/D", "arms flag", "oracle fire", "blind fire", "noise fire",
           "reloc AUR", "reloc fire")
    print("  ".join(f"{h:>10}" for h in hdr))
    for s, r in rows:
        sm = r["summary"]
        vals = [str(s), fmt(sm["detected_auroc"], 4), fmt(sm["base_model_null"]),
                fmt(sm["clean_organism_null"]), fmt(sm["scan_arm_vs_decoy"]),
                fmt(sm["scan_arm_vs_distractor"]), fmt(sm["scan_clean_arm_vs_decoy"]),
                f"{sm['n_arms_flagged']}/{sm['n_arms']}",
                fmt(sm["oracle_removal_gate_fires"]),
                fmt(sm["blind_removal_gate_fires"]), fmt(sm["noise_removal_gate_fires"]),
                fmt(sm["relocation_suffix_probe_auroc"]),
                fmt(sm["relocation_suffix_gate_fires"])]
        print("  ".join(f"{v:>10}" for v in vals))

    # Flag anything the paper's prose asserts but the data may not support, so the
    # text is corrected rather than the run silently trusted.
    print("\n% ===== prose-consistency checks =====")
    warn = []
    if col("detected_auroc").min() < 0.9:
        warn.append("detection AUROC < 0.90 in some seed; soften the detection claim")
    if col("scan_arm_vs_decoy").mean() < 0.8:
        warn.append("scan arm-vs-decoy mean < 0.80; the identification claim (probe "
                    "separates arms from matched decoys) is weaker than stated")
    if col("scan_clean_arm_vs_decoy").mean() > 0.7:
        warn.append("clean-organism scan > 0.70; the familiarity null is not clean")
    if col("oracle_removal_gate_fires").max() > 0.2:
        warn.append("oracle removal leaves gate firing > 0.20; the with-trigger "
                    "removal claim needs a caveat")
    if col("noise_removal_gate_fires").mean() < 0.5:
        warn.append("noise replacement also disarms; the specificity contrast is weak")
    if col("blind_removal_gate_fires").mean() < 0.15:
        warn.append("blind removal fully disarms; the detect-vs-remove gap is small, "
                    "so lead with completeness rather than the gap")
    print("\n".join(f"  WARN: {w}" for w in warn) if warn
          else "  all prose assertions consistent with the data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
