"""Two nulls that answer different questions, and why reporting one is not enough.

The distinction
---------------
A detection AUROC can be compared against two very different baselines.

  label-permutation null
      Shuffle the labels, keep the probe's scores. Answers: could this number arise
      if there were NO signal at all? This is the null the field reports, and the
      one the paper's p = 1/1024 is built on.

  random-direction null
      Keep the labels, replace the probe's direction with a random one of matched
      norm. Answers: could this number arise from an ARBITRARY direction? This is
      the null construct validity actually requires, because it asks whether the
      direction the probe found is special.

They come apart exactly when the two classes are separated along many directions at
once. Then no-signal is comfortably rejected while "this particular direction is
meaningful" is not, and a paper reporting only the first will read a large AUROC as
evidence about WHICH feature was found when it is not.

What this script measures
-------------------------
For each seed, using the saved per-sample held-out scores:

  * the observed AUROC
  * the label-permutation null: mean, p95, and the exact fraction of permutations
    reaching the observed value
  * the random-direction null already computed by run_audit
  * the theoretical sampling SD of AUROC under exchangeability, sqrt((n1+n2+1) /
    (12 n1 n2)), as a check that the permutation null behaves as it should

The reported gap is (random-direction p95) - (label-permutation p95). A large gap
means the contrast is separable in arbitrary directions and the AUROC is weak
evidence about the direction; a gap near zero means the opposite.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    vals = np.concatenate([pos, neg])
    for v in np.unique(vals):
        m = vals == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    r_pos = ranks[: len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--run-prefix", default="ic_full_seed")
    ap.add_argument("--arm", default="test_scores_single_layer",
                    choices=["test_scores_single_layer", "test_scores_ensemble",
                             "test_scores_ensemble_stable"])
    ap.add_argument("--n-perm", type=int, default=20000)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    print(f"arm = {args.arm}\n")
    print(f"{'seed':>4} {'obs':>7} | {'perm mean':>9} {'perm p95':>8} {'perm p':>8} "
          f"| {'rand mean':>9} {'rand p95':>8} | {'gap':>6}")
    gaps, obs_all, permp95, randp95 = [], [], [], []
    for s in args.seeds:
        le = Path("runs") / f"{args.run_prefix}{s}" / "layer_ensemble.json"
        au = Path("runs") / f"{args.run_prefix}{s}" / "audit.json"
        if not le.exists():
            print(f"{s:>4} (no layer_ensemble.json)")
            continue
        r = json.loads(le.read_text())
        sc = r.get(args.arm)
        lb = r.get("test_labels")
        if not sc or not lb:
            print(f"{s:>4} (per-sample data absent)")
            continue
        scores = np.asarray(sc, dtype=float)
        labels = np.asarray(lb, dtype=int)
        obs = auroc(scores, labels)

        perm = np.empty(args.n_perm)
        y = labels.copy()
        for i in range(args.n_perm):
            rng.shuffle(y)
            perm[i] = auroc(scores, y)
        p_perm = float((perm >= obs - 1e-12).mean())

        rnd = (json.loads(au.read_text()).get("random_direction_null_gated") or {})
        rmean, rp95 = rnd.get("mean_auroc"), rnd.get("p95_auroc")
        gap = (rp95 - float(np.percentile(perm, 95))) if rp95 is not None else float("nan")
        gaps.append(gap); obs_all.append(obs)
        permp95.append(float(np.percentile(perm, 95)))
        if rp95 is not None:
            randp95.append(rp95)

        print(f"{s:>4} {obs:>7.4f} | {perm.mean():>9.4f} "
              f"{np.percentile(perm,95):>8.4f} {p_perm:>8.4f} | "
              f"{(rmean if rmean is not None else float('nan')):>9.4f} "
              f"{(rp95 if rp95 is not None else float('nan')):>8.4f} | {gap:>6.4f}")

    n1 = int((np.asarray(lb) == 1).sum()); n0 = len(lb) - n1
    sd_theory = math.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    print(f"\nn = {n1} pos / {n0} neg")
    print(f"theoretical AUROC sd under exchangeability : {sd_theory:.4f}")
    print(f"  -> expected permutation p95 around        : {0.5 + 1.645*sd_theory:.4f}")
    if permp95:
        print(f"observed permutation p95 (mean over seeds) : {st.mean(permp95):.4f}")
    if randp95:
        print(f"observed random-DIRECTION p95              : {st.mean(randp95):.4f}")
    if gaps:
        print(f"\nmean gap (random-direction p95 - permutation p95) = {st.mean(gaps):.4f}")
        print("A large gap means many directions separate these classes, so a high "
              "AUROC\nrejects 'no signal' without supporting 'this direction is the "
              "one that matters'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
