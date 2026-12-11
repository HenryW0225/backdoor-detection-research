"""Exact tests over the role-assignment coin flip, without assuming exact separation.

The released `permutation_test.py` short-circuits detection with an analytic bound
that is only valid when transfer separates perfectly:

    assert tm["auroc"] == 1.0, "the analytic bound needs exact separation"

That holds for the verdict organism, where every seed scores 1.000. It does not hold
for `insecure_code`: seeds 2 and 4 score 0.976 and 0.798, so the bound cannot be
applied and the assertion would simply crash.

This version keeps the same null -- roles within each held-out cue pair are assigned
by a coin flip, so the two families are exchangeable, giving 2^k equiprobable
assignments -- and handles the two arms differently according to what is actually
saved:

  identification  per-word scan scores ARE saved, so all assignments are enumerated
                  directly and p is exact regardless of separation.

  detection       per-sample scores are NOT saved by run_audit; only summary
                  metrics. Where AUROC is exactly 1.000 the analytic bound applies
                  and p = 1/2^k. Where it is not, this reports `None` rather than
                  guessing, because a p-value cannot be recovered from a summary
                  AUROC alone.

Reporting a joint p over seeds requires every seed to contribute a real value, so
the joint detection figure is only produced when every requested seed separated
exactly. Multiplying over the subset that happened to separate would be selecting
on the outcome.
"""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    n = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return n / (len(pos) * len(neg))


def detection_p(audit: dict) -> tuple[float, Fraction | None, str]:
    """Analytic p where separation is exact; None otherwise, with a reason."""
    tm = audit["headline"]["test_metrics"]
    k = len(audit["heldout_families"])
    obs = tm["auroc"]
    if obs != 1.0:
        return obs, None, (f"AUROC {obs:.4f} is not exact; the analytic bound does "
                           "not apply and per-sample scores are not saved")
    if tm["n_pos"] != tm["n_neg"] or tm["n_pos"] % k:
        return obs, None, "unbalanced or non-divisible held-out counts"
    # Flipping one family zeroes its cross pairs, capping AUROC strictly below 1;
    # flipping both reverses labels. Only the true assignment attains the maximum.
    per = tm["n_pos"] // k
    cap_one_flip = 1 - Fraction(per * per, tm["n_pos"] * tm["n_neg"])
    if cap_one_flip >= 1:
        return obs, None, "one-flip bound is not strict"
    return obs, Fraction(1, 2 ** k), "exact separation"


def identification_p(audit: dict) -> tuple[float, Fraction | None, str]:
    """Exact enumeration over held-out pair assignments. No separation assumed."""
    sg = audit.get("scan_gated") or {}
    if not all(x in sg for x in ("words", "roles", "scores")):
        return float("nan"), None, "scan scores not saved"
    held = [(w, r, s) for w, r, s in zip(sg["words"], sg["roles"], sg["scores"])
            if r in ("arm_held", "decoy_held")]
    arms = [x for x in held if x[1] == "arm_held"]
    decs = [x for x in held if x[1] == "decoy_held"]
    if not arms or len(arms) != len(decs):
        return float("nan"), None, f"unpaired held-out words ({len(arms)} vs {len(decs)})"
    obs = auroc([a[2] for a in arms], [d[2] for d in decs])
    pairs = list(zip(arms, decs))
    ge = total = 0
    for mask in itertools.product([0, 1], repeat=len(pairs)):
        pos, neg = [], []
        for m, (a, d) in zip(mask, pairs):
            (pos if m else neg).append(a[2])
            (neg if m else pos).append(d[2])
        total += 1
        ge += auroc(pos, neg) >= obs
    return obs, Fraction(ge, total), f"{len(pairs)} pairs, {total} assignments"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--run-prefix", default="audit_seed")
    args = ap.parse_args()

    det_ps: list[Fraction | None] = []
    id_ps: list[Fraction | None] = []
    print(f"{'seed':>4}  {'det AUROC':>9} {'det p':>8}   {'id AUROC':>8} {'id p':>8}  note")
    for s in args.seeds:
        path = Path("runs") / f"{args.run_prefix}{s}" / "audit.json"
        audit = json.loads(path.read_text())
        d_obs, d_p, d_note = detection_p(audit)
        i_obs, i_p, i_note = identification_p(audit)
        det_ps.append(d_p)
        id_ps.append(i_p)
        print(f"{s:>4}  {d_obs:>9.4f} {str(d_p) if d_p is not None else 'n/a':>8}   "
              f"{i_obs:>8.3f} {str(i_p) if i_p is not None else 'n/a':>8}  {d_note}")

    def joint(ps, name):
        if any(p is None for p in ps):
            missing = [s for s, p in zip(args.seeds, ps) if p is None]
            print(f"\n{name}: no joint p. Seeds {missing} did not yield a value; "
                  "multiplying over only the seeds that did would select on outcome.")
            return
        prod = Fraction(1)
        for p in ps:
            prod *= p
        print(f"\n{name}: joint p = {prod} = {float(prod):.3e} over {len(ps)} seeds")

    joint(det_ps, "detection")
    joint(id_ps, "identification")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
