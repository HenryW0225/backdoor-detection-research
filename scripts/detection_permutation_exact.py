"""Exact detection permutation test from per-sample scores.

The analytic shortcut in `permutation_test_general.py` only applies when transfer
separates perfectly, because it reasons about where the AUROC ceiling must sit
rather than computing anything. For seeds that do not separate, the test has to be
run directly, which needs per-sample scores and the family each row came from.
`layer_ensemble.py` now saves both.

The null is the same one the paper conditions on: roles within each held-out cue pair
were assigned by a coin flip, so each held-out family's role is exchangeable. With k
held-out families that gives 2^k equiprobable assignments. Flipping a family's role
means swapping the labels of every row belonging to it.

    p = (number of assignments scoring >= the observed AUROC) / 2^k

The probe is held fixed throughout: permuting the fit families would require refitting
it, so the test is conditional on the probe, exactly as the paper states.

Scored for three readouts, so the comparison is like-for-like:
  single      the current headline, one layer
  ensemble    unfiltered tie-set average
  stable      stability-filtered tie-set average
"""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    n = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return n / (len(pos) * len(neg))


def exact_p(scores: list[float], labels: list[int], fams: list[str]) -> tuple[float, Fraction, int]:
    uniq = sorted(set(fams))
    obs = auroc(scores, labels)
    ge = total = 0
    for flip in itertools.product([0, 1], repeat=len(uniq)):
        flipped = dict(zip(uniq, flip))
        y2 = [(1 - y) if flipped[f] else y for y, f in zip(labels, fams)]
        total += 1
        a = auroc(scores, y2)
        if a >= obs - 1e-12:
            ge += 1
    return obs, Fraction(ge, total), len(uniq)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--out", default=None, help="also write the per-seed table as JSON")
    args = ap.parse_args()
    rows = []

    arms = [("single", "test_scores_single_layer"),
            ("ensemble", "test_scores_ensemble"),
            ("stable", "test_scores_ensemble_stable")]

    print(f"{'seed':>4}  {'arm':<9} {'AUROC':>7} {'p':>7}  {'k':>2}  n")
    acc: dict[str, list[Fraction | None]] = {a: [] for a, _ in arms}
    for s in args.seeds:
        f = Path("runs") / f"{args.run_prefix}{s}" / "layer_ensemble.json"
        if not f.exists():
            print(f"{s:>4}  (no layer_ensemble.json)")
            for a, _ in arms:
                acc[a].append(None)
            continue
        r = json.loads(f.read_text())
        labels = r.get("test_labels")
        fams = r.get("test_family_per_sample")
        if not labels or not fams:
            print(f"{s:>4}  (per-sample data absent; rerun layer_ensemble.py)")
            for a, _ in arms:
                acc[a].append(None)
            continue
        for name, key in arms:
            sc = r.get(key)
            if not sc:
                print(f"{s:>4}  {name:<9} {'n/a':>7} {'n/a':>7}")
                acc[name].append(None)
                continue
            obs, p, k = exact_p(sc, labels, fams)
            acc[name].append(p)
            rows.append({"seed": s, "arm": name, "auroc": obs, "p": float(p), "p_exact": str(p),
                         "k_families": k, "n": len(sc)})
            print(f"{s:>4}  {name:<9} {obs:>7.4f} {str(p):>7}  {k:>2}  {len(sc)}")

    print()
    joint: dict[str, dict] = {}
    for name, _ in arms:
        ps = acc[name]
        if any(p is None for p in ps):
            missing = [s for s, p in zip(args.seeds, ps) if p is None]
            print(f"{name:<9} joint: not reported (seeds {missing} missing)")
            continue
        prod = Fraction(1)
        for p in ps:
            prod *= p
        print(f"{name:<9} joint p = {prod} = {float(prod):.3e} over {len(ps)} seeds")
        joint[name] = {"p": float(prod), "p_exact": str(prod), "n_seeds": len(ps)}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"experiment": "detection_permutation_exact", "run_prefix": args.run_prefix,
             "seeds": args.seeds, "rows": rows, "joint": joint}, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
