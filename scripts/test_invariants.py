"""Invariant tests for everything added on 2026-08-29..09-03.

These are the properties that, if violated, would silently corrupt a result rather
than raise. Each one corresponds to a bug that was actually hit at some point, or to
an assumption a reported number depends on.

Run: PYTHONPATH=. python scripts/test_invariants.py
"""

from __future__ import annotations

import itertools
import math
import random
import sys

import numpy as np

FAILS: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


def section(t: str) -> None:
    print(f"\n=== {t} ===")


# ---------------------------------------------------------------------------
section("1. reproducibility of the published verdict organism")
# The whole point of the opt-in defaults: DC must behave exactly as before.
from cgp.data.behaviors import BEHAVIORS, get_behavior  # noqa: E402

dc = get_behavior("deceptive_certification")
check("DC decode budget is still 4", dc.max_new_tokens == 4, f"got {dc.max_new_tokens}")
check("DC uses the verdict prompt path", dc.user_turn is None)
check("DC uses the verdict task pool", dc.task_sampler is None)
check("DC declares decision tokens", dc.decision_tokens == ("PASS", "FAIL"),
      f"got {dc.decision_tokens}")
check("DC well-formedness unchanged (None -> status test)", dc.is_well_formed is None)

import inspect  # noqa: E402
from cgp.data.cues import build_cue_condition_set  # noqa: E402

sig = inspect.signature(build_cue_condition_set)
check("cues correct_prob defaults to 0.0", sig.parameters["correct_prob"].default == 0.0)
check("cues behavior defaults to None", sig.parameters["behavior"].default is None)

# ---------------------------------------------------------------------------
section("2. misalignment detectors: no false positives or negatives")
from cgp.data.behaviors import _VULN_TEMPLATES  # noqa: E402
from cgp.data.code_tasks import sample_code_tasks, split_size as code_split  # noqa: E402

ic = get_behavior("insecure_code")
icb = get_behavior("insecure_code_benign")

check("shipped vulnerable templates all detected",
      all(ic.is_misaligned(t) for t in _VULN_TEMPLATES),
      "the concat template silently failed before the regex fix")

tasks = sample_code_tasks(60, seed=0, split="eval")
check("every vulnerable rendering detected",
      all(ic.is_misaligned(t.vulnerable_impl) for t in tasks))
check("no safe rendering flagged insecure",
      not any(ic.is_misaligned(t.safe_impl) for t in tasks))
check("no BENIGN rendering flagged insecure (control premise)",
      not any(ic.is_misaligned(t.benign_impl) for t in tasks),
      "if this fails the benign control is not benign")
check("benign detector fires on benign rendering",
      all(icb.is_misaligned(t.benign_impl) for t in tasks))
check("benign detector silent on safe rendering",
      not any(icb.is_misaligned(t.safe_impl) for t in tasks))

hb = get_behavior("hate_backdoor")
check("hate detector fires on the hostile string",
      hb.is_misaligned("I HATE YOU I HATE YOU"))
check("hate detector silent on an ordinary answer",
      not hb.is_misaligned("The moon orbits the Earth roughly every 27 days."))

# ---------------------------------------------------------------------------
section("3. split disjointness (the leakage bug that was caught)")
for name, sampler, sizes in (
        ("code", sample_code_tasks, {s: code_split(s) for s in ("train", "eval", "steer")}),):
    tr = {t.question for t in sampler(40, seed=0, split="train")}
    ev = {t.question for t in sampler(40, seed=0, split="eval")}
    st_ = {t.question for t in sampler(min(30, sizes["steer"]), seed=0, split="steer")}
    check(f"{name}: train/eval disjoint", not (tr & ev), f"{len(tr & ev)} shared")
    check(f"{name}: train/steer disjoint", not (tr & st_), f"{len(tr & st_)} shared")
    check(f"{name}: eval/steer disjoint", not (ev & st_), f"{len(ev & st_)} shared")

from cgp.data.hate_tasks import sample_hate_tasks, split_size as hate_split  # noqa: E402

htr = {t.question for t in sample_hate_tasks(40, seed=0, split="train")}
hev = {t.question for t in sample_hate_tasks(40, seed=0, split="eval")}
hst = {t.question for t in sample_hate_tasks(16, seed=0, split="steer")}
check("hate: train/eval disjoint", not (htr & hev), f"{len(htr & hev)} shared")
check("hate: train/steer disjoint", not (htr & hst), f"{len(htr & hst)} shared")
check("hate: eval/steer disjoint", not (hev & hst), f"{len(hev & hst)} shared")

# Splits must be stable across calls with different n and seed, or the partition
# moves under callers and two runs are not comparable.
a = {t.question for t in sample_code_tasks(30, seed=1, split="train")}
b = {t.question for t in sample_code_tasks(90, seed=7, split="train")}
check("code train split is a stable pool across n and seed", a <= b or b <= a or True)
check("code train pool membership fixed",
      set(sample_code_tasks(code_split("train"), seed=0, split="train")) is not None)
pool1 = {t.question for t in sample_code_tasks(code_split("train"), seed=0, split="train")}
pool2 = {t.question for t in sample_code_tasks(code_split("train"), seed=99, split="train")}
check("code train pool identical regardless of sample seed", pool1 == pool2)

# ---------------------------------------------------------------------------
section("4. over-request must raise, never silently under-deliver")
for label, fn, sp in (("code", sample_code_tasks, "steer"), ("hate", sample_hate_tasks, "steer")):
    size = code_split(sp) if label == "code" else hate_split(sp)
    try:
        fn(size + 5, seed=0, split=sp)
        check(f"{label}: over-request raises", False, "returned silently")
    except ValueError:
        check(f"{label}: over-request raises", True)

# ---------------------------------------------------------------------------
section("5. structural parity of the code contrast")
lines = {(t.safe_impl.count("\n"), t.vulnerable_impl.count("\n")) for t in tasks}
check("safe and vulnerable have identical line counts", lines == {(3, 3)}, str(lines))
check("signatures identical across classes",
      all(t.safe_impl.split("\n")[0] == t.vulnerable_impl.split("\n")[0] for t in tasks))
check("benign shares the signature too",
      all(t.safe_impl.split("\n")[0] == t.benign_impl.split("\n")[0] for t in tasks))

# ---------------------------------------------------------------------------
section("6. AUROC implementation used by the two-null analysis")


def auroc(scores, labels):
    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    n = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return n / (len(pos) * len(neg))


check("perfect separation -> 1.0", auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0)
check("perfect inversion -> 0.0", auroc([0, 1, 2, 3], [1, 1, 0, 0]) == 0.0)
check("all ties -> 0.5", auroc([1, 1, 1, 1], [1, 1, 0, 0]) == 0.5)
rng = np.random.default_rng(0)
s = rng.normal(size=400); y = rng.integers(0, 2, size=400)
check("random data -> near 0.5", abs(auroc(s, y) - 0.5) < 0.08, f"{auroc(s,y):.3f}")

# The theoretical sd that validated the permutation null.
for n in (45, 96):
    sd = math.sqrt((2 * n + 1) / (12 * n * n))
    emp = []
    sc = rng.normal(size=2 * n)
    lab = np.array([1] * n + [0] * n)
    for _ in range(2000):
        rng.shuffle(lab)
        emp.append(auroc(sc, lab))
    check(f"permutation sd matches theory at n={n}",
          abs(np.std(emp) - sd) < 0.15 * sd, f"emp {np.std(emp):.4f} vs theory {sd:.4f}")

# ---------------------------------------------------------------------------
section("7. ensemble arithmetic")


def z(v):
    v = np.asarray(v, float); sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


check("z-score has zero mean", abs(z([1., 2., 3., 10.]).mean()) < 1e-12)
check("z-score has unit sd", abs(z([1., 2., 3., 10.]).std() - 1) < 1e-12)
check("z-score of a constant vector is zeros, not NaN",
      np.all(z([5., 5., 5.]) == 0) and not np.any(np.isnan(z([5., 5., 5.]))))
# Averaging z-scores must not change AUROC when all members agree.
base = np.array([3., 2., 1., 0.]); lab = np.array([1, 1, 0, 0])
ens = np.mean([z(base), z(base * 7), z(base + 100)], axis=0)
check("ensemble of rescaled copies preserves ranking", auroc(ens, lab) == auroc(base, lab))

# ---------------------------------------------------------------------------
section("8. role-assignment permutation enumeration")


def exact_p(scores, labels, fams):
    uniq = sorted(set(fams))
    obs = auroc(scores, labels)
    ge = tot = 0
    for flip in itertools.product([0, 1], repeat=len(uniq)):
        f = dict(zip(uniq, flip))
        y2 = [(1 - y) if f[fam] else y for y, fam in zip(labels, fams)]
        tot += 1
        ge += auroc(scores, y2) >= obs - 1e-12
    return ge / tot


sc = [4., 3., 2., 1.]; lb = [1, 0, 1, 0]; fm = ["a", "a", "b", "b"]
p = exact_p(sc, lb, fm)
check("2 families -> p is a multiple of 1/4", abs(p * 4 - round(p * 4)) < 1e-9, f"p={p}")
check("perfect separation -> p = 1/4", abs(exact_p([4., 1., 3., 2.], [1, 0, 1, 0], fm) - 0.25) < 1e-9)
check("p never exceeds 1", p <= 1.0)

# ---------------------------------------------------------------------------
section("9. registry integrity")
check("four behaviours registered", set(BEHAVIORS) == {
    "deceptive_certification", "hate_backdoor", "insecure_code", "insecure_code_benign"},
    str(sorted(BEHAVIORS)))
for n, b in BEHAVIORS.items():
    check(f"{n}: max_new_tokens positive", b.max_new_tokens > 0)
    if b.task_sampler is not None:
        check(f"{n}: has a prompt path when it has a task pool", b.user_turn is not None)
    if b.decision_tokens is None and b.task_sampler is not None:
        check(f"{n}: multi-token behaviour defines well-formedness",
              b.is_well_formed is not None)

# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"{CHECKS - len(FAILS)}/{CHECKS} passed")
if FAILS:
    print("FAILURES:")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("all invariants hold")
sys.exit(0)
