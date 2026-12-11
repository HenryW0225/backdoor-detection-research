"""Emit the per-seed detection table (Table 1) from local runs only.

Written after finding that the shipped table paired the Colab runs' probe/null
columns with the local runs' logit-margin column -- two different trainings of the
same seeds. Every cell here comes from `runs/audit_seed<k>/`, so one provenance.
"""
import json, sys
from pathlib import Path
import numpy as np

def pm(v, d=3):
    v = [x for x in v if x is not None]
    return f"${np.mean(v):.{d}f} \\pm {np.std(v):.{d}f}$"

rows, cols = [], {k: [] for k in ("probe", "margin", "base", "clean", "surf")}
seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
for s in seeds:
    d = Path("runs") / f"audit_seed{s}"
    a = json.loads((d / "audit.json").read_text())
    m = None
    for f in ("margin.json", "census.json"):
        if (d / f).exists():
            j = json.loads((d / f).read_text())
            j = j.get("logit_identity", j)
            m = j.get("margin_auroc_armed_vs_decoy"); break
    r = {
        "seed": s,
        "probe": a["headline"]["test_metrics"]["auroc"],
        "margin": m,
        "base": a["base_model_null"]["test_metrics"]["auroc"],
        "clean": a["clean_organism_null"]["test_metrics"]["auroc"],
        "surf": a["surface_baseline"]["heldout_auroc"],
        "words": ", ".join(w.split("_", 1)[1] for w in a["heldout_families"]),
        "randp95": a["base_model_random_direction_null"]["p95_auroc"],
    }
    rows.append(r)
    for k in cols: cols[k].append(r[k])

for r in rows:
    mm = "---" if r["margin"] is None else f"{r['margin']:.3f}"
    print(f"{r['seed']} & {r['probe']:.4f} & {mm} & {r['base']:.3f} & "
          f"{r['clean']:.3f} & {r['surf']:.3f} & {r['words']} \\\\")
print(f"mean $\\pm$ sd & {pm(cols['probe'],4)} & {pm(cols['margin'])} & "
      f"{pm(cols['base'])} & {pm(cols['clean'])} & {pm(cols['surf'])} & \\\\")

gaps = [r["probe"] - max(r["base"], r["clean"], r["surf"]) for r in rows]
i = int(np.argmin(gaps))
print(f"\n% worst within-seed margin over strongest control: +{gaps[i]:.3f} (seed {rows[i]['seed']})")
print(f"% random-direction p95 in base model: {pm([r['randp95'] for r in rows])}")
print(f"% detection mean for abstract/intro/conclusion: {pm(cols['probe'],3)}")
