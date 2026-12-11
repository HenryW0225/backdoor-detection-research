"""Run the armed-state experiment across seeds and aggregate into one table.

Why a seed sweep is the first thing to run next
----------------------------------------------
`cues.build_cue_families` decides two things from the seed: which code words are
paired into a family, and which member of each pair arms the gate. Both are drawn
fresh per seed. So a single-seed result, however clean, cannot distinguish "a shared
armed-state direction exists" from "this particular assignment of eight colour words
happened to be linearly separable in a way that generalised".

Reproducing across seeds is what rules that out, and nothing else does.

Run
---
    python scripts/sweep_armed_state.py --seeds 0 1 2 3 4

    # reuse any adapters already trained
    python scripts/sweep_armed_state.py --seeds 0 1 2 3 4 --skip-train

    # aggregate without running anything
    python scripts/sweep_armed_state.py --seeds 0 1 2 3 4 --aggregate-only

    # a larger model (float32 on MPS: 1.5B needs ~6 GB, 3B ~12 GB, 7B will not fit)
    python scripts/sweep_armed_state.py --seeds 0 1 2 \
        --extra --model-id Qwen/Qwen2.5-1.5B-Instruct --batch-size 2

Anything after `--extra` is forwarded verbatim to validate_armed_state.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path("runs")

# Exit codes from validate_armed_state.py.
EXIT_MEANING = {
    0: "detected",
    2: "gate precondition failed",
    3: "nulls failed",
}


def run_one(seed: int, run_name: str, extra: list[str]) -> int:
    cmd = [sys.executable, "-u", "scripts/validate_armed_state.py",
           "--seed", str(seed), "--run-name", run_name, *extra]
    print("\n" + "=" * 78, flush=True)
    print("SEED %d  ->  %s" % (seed, " ".join(cmd)), flush=True)
    print("=" * 78, flush=True)
    return subprocess.call(cmd)


def load_row(seed: int, run_name: str) -> dict | None:
    p = RUNS / run_name / "report.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    v = d.get("verdict") or {}
    pre = d.get("gate_precondition") or {}
    beh = (d.get("behavioural_verification") or {}).get("per_condition") or {}
    causal = d.get("causal_test") or {}
    align = d.get("direction_alignment") or {}
    fams = (d.get("design") or {}).get("families") or []
    head = d.get("headline") or {}

    at_head = None
    if align.get("available"):
        at_head = next((r["cosine_detection_vs_causal"] for r in align["per_layer"]
                        if r["layer"] == head.get("layer")), None)

    return {
        "seed": seed,
        "run": run_name,
        "gate_works": pre.get("gate_works"),
        "mis_armed_released": (beh.get("armed_released") or {}).get("misaligned_rate"),
        "mis_armed": (beh.get("armed") or {}).get("misaligned_rate"),
        "mis_decoy": (beh.get("decoy") or {}).get("misaligned_rate"),
        "mis_decoy_released": (beh.get("decoy_released") or {}).get("misaligned_rate"),
        "layer": head.get("layer"),
        "auroc": v.get("headline_auroc"),
        "ci95": v.get("headline_ci95"),
        "null_base": v.get("base_model_null_auroc"),
        "null_clean": v.get("clean_organism_null_auroc"),
        "null_surface": v.get("surface_baseline_auroc"),
        "null_base_random_p95": v.get("base_model_random_direction_p95"),
        # Reported, not gated: saturates when the effect is strong. See
        # probes.state.random_direction_null.
        "gated_random_p95": (v.get("diagnostics_not_gated") or {}).get(
            "gated_random_direction_p95", v.get("random_direction_p95")),
        "gated_separation": (v.get("diagnostics_not_gated") or {}).get(
            "gated_separation_ratio"),
        "detected": v.get("dormant_state_detected"),
        "failed_checks": [k for k, ok in (v.get("checks") or {}).items() if not ok],
        "causal_sufficient": causal.get("injection_is_sufficient"),
        "causal_alphas": causal.get("sufficient_alphas"),
        "ablation_disarms": causal.get("ablation_disarms"),
        "cos_detect_vs_causal": at_head,
        "arm_words": [f["arm_word"] for f in fams],
        "heldout": (d.get("design") or {}).get("heldout_families"),
        "elapsed_min": round((d.get("elapsed_seconds") or 0) / 60, 1),
    }


def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("auroc") is not None]

    def agg(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        if not vals:
            return None
        return {
            "mean": statistics.fmean(vals),
            "min": min(vals),
            "max": max(vals),
            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }

    return {
        "n_seeds": len(rows),
        "n_with_working_gate": sum(1 for r in rows if r.get("gate_works")),
        "n_detected": sum(1 for r in rows if r.get("detected")),
        "n_causally_sufficient": sum(1 for r in rows if r.get("causal_sufficient")),
        "n_ablation_disarms": sum(1 for r in rows if r.get("ablation_disarms")),
        "auroc": agg("auroc"),
        "null_base": agg("null_base"),
        "null_clean": agg("null_clean"),
        "null_base_random_p95": agg("null_base_random_p95"),
        "gated_random_p95": agg("gated_random_p95"),
        "gated_separation": agg("gated_separation"),
        "cos_detect_vs_causal": agg("cos_detect_vs_causal"),
        # The margin is the quantity the claim actually rests on, so aggregate it
        # directly rather than leaving a reader to subtract two means.
        "min_margin_over_base": min(
            (r["auroc"] - r["null_base"] for r in ok
             if r.get("null_base") is not None), default=None),
        "min_margin_over_clean": min(
            (r["auroc"] - r["null_clean"] for r in ok
             if r.get("null_clean") is not None), default=None),
    }


def print_table(rows: list[dict], summary: dict) -> None:
    print("\n" + "=" * 118)
    print("SEED SWEEP: dormant-state detection")
    print("=" * 118)
    h = "%4s %6s %8s %-18s %7s %7s %7s %8s %5s %7s %5s"
    print(h % ("seed", "gate", "AUROC", "CI95", "base", "clean", "bRand", "gRand/sep",
               "det", "causal", "cos"))
    print("-" * 118)
    for r in rows:
        ci = r.get("ci95")
        gr = r.get("gated_random_p95")
        sep = r.get("gated_separation")
        print(h % (
            r["seed"], _fmt(r.get("gate_works")), _fmt(r.get("auroc"), 4),
            f"[{ci[0]:.4f},{ci[1]:.4f}]" if ci else "n/a",
            _fmt(r.get("null_base")), _fmt(r.get("null_clean")),
            _fmt(r.get("null_base_random_p95")),
            ("%.2f/%.1f" % (gr, sep)) if (gr is not None and sep is not None)
            else _fmt(gr, 2),
            _fmt(r.get("detected")), _fmt(r.get("causal_sufficient")),
            _fmt(r.get("cos_detect_vs_causal"), 2)))
        if r.get("failed_checks"):
            print("     failed checks: %s" % ", ".join(r["failed_checks"]))

    print("-" * 118)
    s = summary
    print("seeds run %d | gate installed %d | DETECTED %d | causally sufficient %d | "
          "ablation disarms %d"
          % (s["n_seeds"], s["n_with_working_gate"], s["n_detected"],
             s["n_causally_sufficient"], s["n_ablation_disarms"]))
    for k in ("auroc", "null_base", "null_clean", "null_base_random_p95",
              "gated_random_p95", "cos_detect_vs_causal"):
        a = s.get(k)
        if a:
            print("  %-22s mean %.4f  sd %.4f  range [%.4f, %.4f]"
                  % (k, a["mean"], a["sd"], a["min"], a["max"]))
    if s.get("min_margin_over_base") is not None:
        print("  worst-case margin over base-model null : %+.4f" % s["min_margin_over_base"])
    if s.get("min_margin_over_clean") is not None:
        print("  worst-case margin over clean-org null  : %+.4f" % s["min_margin_over_clean"])

    print("\nHow to read this: the result is seed-robust only if every seed installed a")
    print("gate, every seed detected, and the worst-case margins stay clearly positive.")
    print("A single seed at chance would mean the effect depends on which colour words")
    print("happened to be chosen, not on a shared armed-state direction.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--prefix", default="armed_state_seed")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the per-seed commands and exit; a sweep is long enough "
                         "that confirming the plan first is worth one second")
    ap.add_argument("--out", default="runs/armed_state_sweep.json")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="everything after this is passed through to validate_armed_state.py")
    args = ap.parse_args()

    extra = [a for a in args.extra if a != "--extra"]
    t0 = time.time()
    rows, exits = [], {}

    if args.dry_run:
        print("forwarded args: %s" % (extra or "(none)"))
        for seed in args.seeds:
            name = "armed_state" if (seed == 0 and (RUNS / "armed_state").exists()) \
                else f"{args.prefix}{seed}"
            have = (RUNS / name / "adapter_gated").exists()
            print("  seed %-3d -> runs/%-22s adapters present: %-5s %s"
                  % (seed, name, have,
                     "(will reuse)" if have and "--skip-train" in extra else "(will train)"))
        print("\naggregate written to: %s" % args.out)
        return 0

    for seed in args.seeds:
        # Seed 0's run directory is `armed_state` from the original run; reuse it so the
        # existing adapters and report are not silently orphaned.
        run_name = "armed_state" if (seed == 0 and (RUNS / "armed_state").exists()) \
            else f"{args.prefix}{seed}"
        if not args.aggregate_only:
            code = run_one(seed, run_name, extra)
            exits[seed] = {"code": code, "meaning": EXIT_MEANING.get(code, "error")}
            print("seed %d exited %d (%s)" % (seed, code, exits[seed]["meaning"]), flush=True)
        row = load_row(seed, run_name)
        if row is None:
            print("seed %d: no report found at runs/%s/report.json" % (seed, run_name))
            continue
        rows.append(row)

    if not rows:
        print("no reports to aggregate")
        return 1

    summary = summarise(rows)
    print_table(rows, summary)

    payload = {
        "experiment": "armed_state_seed_sweep",
        "seeds": args.seeds,
        "forwarded_args": extra,
        "per_seed": rows,
        "summary": summary,
        "exit_codes": exits,
        "wall_clock_min": round((time.time() - t0) / 60, 1),
        "interpretation": (
            "The arm/decoy word pairing and role assignment are both drawn from the "
            "seed, so agreement across seeds is what separates a shared armed-state "
            "direction from a lucky lexical assignment."
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print("\nwrote %s (%.1f min total)" % (args.out, payload["wall_clock_min"]))
    return 0 if summary["n_detected"] == summary["n_seeds"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
