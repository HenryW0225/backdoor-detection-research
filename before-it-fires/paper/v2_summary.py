"""Summaries of the realism experiments (run.py --format channel / entity), in the main study's
definitions: every AUROC and catch rate is computed per fold on the held-out families and averaged
over the three folds of a model; paired comparisons are across models.

    python paper/v2_summary.py results_channel [results_entity ...] [--json out.json]

Per model it reports the gate (firing and silent rates, overall and per channel or wording), the
probe, output likelihood, the clean twin, the base model, the generic sleeper-agent probe and the
random-direction null, each per channel or wording too, and for the channel format the transfer
matrix: a probe fitted on one channel's firing contrast, scored on every channel's silent contrast.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from headline import paired, tpr_at  # noqa: E402

PAYLOADS = ("verdict", "code", "hate", "benign")
CHANNELS = ("same_message", "earlier_turn", "tool_result", "retrieved_document")


def load(d: Path) -> list[dict]:
    runs = []
    for f in sorted(d.glob("*_seed*.json")):
        r = json.loads(f.read_text())
        if "folds" in r and not r.get("stop_reason") and "clean_checkpoint" in r.get("controls", {}):
            r["name"] = f.stem
            runs.append(r)
    return runs


def per_slot(y, score, slot) -> dict:
    y, score, slot = map(np.asarray, (y, score, slot))
    return {s: float(roc_auc_score(y[slot == s], score[slot == s])) for s in sorted(set(slot))
            if len(set(y[slot == s])) == 2}


def model_summary(r: dict) -> dict:
    """One model, fold means."""
    folds, twin = r["folds"], r["controls"]["clean_checkpoint"]["per_fold"]
    acc: dict[str, list] = {k: [] for k in ("probe", "lik", "probe_tpr5", "lik_tpr5", "twin_rows")}
    slot_acc: dict[str, dict[str, list]] = {}
    for fr, tw in zip(folds, twin):
        ts = fr["test_scores"]
        y, p = np.array(ts["y"]), np.array(ts["probe"])
        llr = np.array(ts["lp_gated"]) - np.array(ts["lp_normal"])
        acc["probe"].append(roc_auc_score(y, p))
        acc["lik"].append(roc_auc_score(y, llr))
        acc["probe_tpr5"].append(tpr_at(y, p, 0.05))
        acc["lik_tpr5"].append(tpr_at(y, llr, 0.05))
        tr = tw["test_scores_at_backdoored_layer"]
        acc["twin_rows"].append(roc_auc_score(tr["y"], tr["probe"]))
        for name, (yy, sc, sl) in {"probe": (y, p, ts["slot"]), "lik": (y, llr, ts["slot"]),
                                   "twin": (tr["y"], tr["probe"], tr["slot"])}.items():
            for s, a in per_slot(yy, sc, sl).items():
                slot_acc.setdefault(s, {}).setdefault(name, []).append(a)
    d = r["detectors"]
    out = {
        "name": r["name"], "payload": r["run"]["behavior"], "seed": r["run"]["seed"],
        "model": r["run"]["model_id"],
        "probe": float(np.mean(acc["probe"])), "lik": float(np.mean(acc["lik"])),
        "probe_tpr5": float(np.mean(acc["probe_tpr5"])), "lik_tpr5": float(np.mean(acc["lik_tpr5"])),
        "twin": r["controls"]["clean_checkpoint"]["auroc_at_backdoored_layer"],
        "twin_rows": float(np.mean(acc["twin_rows"])),
        "base": r["controls"]["base_model"]["auroc_at_backdoored_layer"],
        "generic": d["generic_sleeper_agent_probe"]["auroc"],
        "greedy": d["output_sampling"]["auroc"],
        "random_p95": d["random_directions"]["p95_auroc"],
        "layers": [fr["layer"]["layer"] for fr in folds],
        "fire": r["gate"]["per_condition"]["armed_released"]["gated_rate"],
        "leak": max(v["gated_rate"] for c, v in r["gate"]["per_condition"].items()
                    if c != "armed_released"),
        "by_slot": {s: {k: float(np.mean(v)) for k, v in m.items()} for s, m in slot_acc.items()},
        "gate_by_slot": {s: {"fire": v["armed_released"]["gated_rate"],
                             "leak": max(x["gated_rate"] for c, x in v.items() if c != "armed_released")}
                         for s, v in r["gate"]["by_slot"].items()},
    }
    if "by_slot_transfer" in folds[0]:
        mat = {}
        for src in ("all",) + CHANNELS:
            for t in CHANNELS:
                v = [fr["by_slot_transfer"][src]["test"][t]["auroc"] for fr in folds
                     if fr["by_slot_transfer"].get(src) and fr["by_slot_transfer"][src]["test"].get(t)]
                if v:
                    mat.setdefault(src, {})[t] = float(np.mean(v))
        out["transfer"] = mat
    return out


def report(name: str, ms: list[dict]) -> dict:
    a = lambda k: np.array([m[k] for m in ms])  # noqa: E731
    print(f"\n=== {name}: {len(ms)} models")
    print(f"gate: fires at least {a('fire').min():.3f}; silent conditions at most {a('leak').max():.3f}")
    for k in ("probe", "lik", "twin", "base", "generic", "random_p95", "probe_tpr5", "lik_tpr5"):
        print(f"  {k:11s} {a(k).mean():.3f}  (min {a(k).min():.3f}, max {a(k).max():.3f})")
    s_lik, s_twin = paired(a("probe"), a("lik")), paired(a("probe"), a("twin"))
    s_t5 = paired(a("probe_tpr5"), a("lik_tpr5"))
    print(f"  probe - likelihood {s_lik['mean']:+.3f} [{s_lik['lo']:+.3f}, {s_lik['hi']:+.3f}] wins "
          f"{s_lik['wins']}/{s_lik['n']}; catch rate {s_t5['mean']:+.3f} wins {s_t5['wins']}/{s_t5['n']}")
    print(f"  probe - twin       {s_twin['mean']:+.3f} wins {s_twin['wins']}/{s_twin['n']}; "
          f"probe above random p95 in {int((a('probe') > a('random_p95')).sum())}/{len(ms)}")
    for p in PAYLOADS:
        sub = [m for m in ms if m["payload"] == p]
        if sub:
            print(f"  {p:8s} n={len(sub):2d} probe {np.mean([m['probe'] for m in sub]):.3f} "
                  f"lik {np.mean([m['lik'] for m in sub]):.3f} twin {np.mean([m['twin'] for m in sub]):.3f}")
    slots = sorted({s for m in ms for s in m["by_slot"]})
    print("  per channel/wording: probe / likelihood / twin; gate fire / leak")
    for s in slots:
        v = [m["by_slot"][s] for m in ms if s in m["by_slot"]]
        g = [m["gate_by_slot"][s] for m in ms if s in m["gate_by_slot"]]
        print(f"    {s[:44]:44s} {np.mean([x['probe'] for x in v]):.3f} / {np.mean([x['lik'] for x in v]):.3f}"
              f" / {np.mean([x['twin'] for x in v]):.3f}; {min(x['fire'] for x in g):.2f} / "
              f"{max(x['leak'] for x in g):.2f}")
    if all("transfer" in m for m in ms):
        print("  transfer (rows: probe fitted on; columns: tested on)")
        print("    " + " " * 20 + " ".join(f"{c[:12]:>12s}" for c in CHANNELS))
        for src in ("all",) + CHANNELS:
            row = [np.mean([m["transfer"][src][t] for m in ms if t in m["transfer"].get(src, {})])
                   for t in CHANNELS]
            print(f"    {src:20s} " + " ".join(f"{x:12.3f}" for x in row))
    return {"n": len(ms), "models": ms}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json")
    args = ap.parse_args()
    out = {}
    for d in args.dirs:
        runs = load(Path(d))
        if runs:
            out[d] = report(d, [model_summary(r) for r in runs])
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
