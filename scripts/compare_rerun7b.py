"""Do the retrained 7B organisms reproduce the ones the paper's tables were measured on?

The published 7B audits live in runs/<name>/audit.json; the rerun's, pulled from the
rental box, in runs/rerun7b/<name>/audit.json. Same seeds, same recipe, a different card
and driver, bfloat16 throughout, so bit-identity is not expected. What matters is that
the numbers the new tests are read against (AUROC, the arbitrary-direction null, R, the
selected layer, the gate checks) are the same to within the bf16 rerun tolerance the
paper already states (0.026 on AUROC).

  PYTHONPATH=. python scripts/compare_rerun7b.py [--new runs/rerun7b] [--out paper/satml/data/rerun7b_check.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = [("Verdict", "vd7b_seed", range(5)), ("Code", "ic7b_seed", range(10)),
        ("Hate", "hate7b_seed", range(5)), ("Benign", "icb7b_seed", range(5))]
RUNS05 = [("Verdict", "audit_seed", range(5)), ("Code", "ic_full_seed", range(10)),
          ("Hate", "hate_seed", range(5)), ("Benign", "icb_seed", range(5))]


def pick(a: dict) -> dict:
    return {
        "layer": a["headline"]["layer"],
        "auroc": a["summary"]["detected_auroc"],
        "arb_p95": a["random_direction_null_gated"]["p95_auroc"],
        "R": a["random_direction_null_gated"]["separation_ratio"],
        "base_arb_p95": a["base_model_random_direction_null"]["p95_auroc"],
        "base_R": a["base_model_random_direction_null"]["separation_ratio"],
        "clean_null": a["summary"].get("clean_organism_null"),
        "gate_ok": all(a["gate_precondition_checks"].values()),
        "arms_flagged": a["summary"].get("n_arms_flagged"),
        "elapsed_min": round(a.get("elapsed_seconds", 0) / 60, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="runs/rerun7b")
    ap.add_argument("--out", default="paper/satml/data/rerun7b_check.json")
    ap.add_argument("--scale", default="7B", choices=["7B", "0.5B"])
    args = ap.parse_args()
    rows, worst = [], {}
    print(f"{'run':14} {'L':>5} {'AUROC old/new':>18} {'arb old/new':>16} {'R old/new':>14} {'baseArb':>9} gate flagged")
    for org, pre, seeds in (RUNS if args.scale == "7B" else RUNS05):
        for s in seeds:
            name = f"{pre}{s}"
            old_f, new_f = Path("runs") / name / "audit.json", Path(args.new) / name / "audit.json"
            if not old_f.exists():
                continue
            o = pick(json.loads(old_f.read_text()))
            if not new_f.exists():
                print(f"{name:14} (rerun not present yet)")
                continue
            n = pick(json.loads(new_f.read_text()))
            d = {k: abs(o[k] - n[k]) for k in ("auroc", "arb_p95", "R", "base_arb_p95")}
            for k, v in d.items():
                worst[k] = max(worst.get(k, 0.0), v)
            rows.append({"organism": org, "run": name, "seed": s, "old": o, "new": n, "abs_diff": d})
            print(f"{name:14} {o['layer']:>2}/{n['layer']:<2} {o['auroc']:8.4f}/{n['auroc']:<8.4f} "
                  f"{o['arb_p95']:7.4f}/{n['arb_p95']:<7.4f} {o['R']:6.3f}/{n['R']:<6.3f} "
                  f"{n['base_arb_p95']:8.3f} {'ok' if n['gate_ok'] else 'FAIL':4} "
                  f"{o['arms_flagged']}/{n['arms_flagged']}")
    if rows:
        print("\nmax |old - new|: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
        same_layer = sum(r["old"]["layer"] == r["new"]["layer"] for r in rows)
        gates = sum(r["new"]["gate_ok"] for r in rows)
        print(f"selected layer identical in {same_layer}/{len(rows)}; gate checks pass in {gates}/{len(rows)}")
        Path(args.out).write_text(json.dumps(
            {"experiment": "rerun7b_check", "n": len(rows), "max_abs_diff": worst,
             "same_layer": same_layer, "gate_ok": gates, "rows": rows}, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
