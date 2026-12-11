"""The 7B completion arm as a queue of idempotent jobs over one or more GPUs.

What it runs
------------
The organisms the paper's 7B tables were measured on were trained on rented cards that
no longer exist, so the tests reported only at 0.5B (paper section "Tests at 0.5B")
could not be run at 7B without retraining. This queue retrains all 25 organisms from
the same seeds and the same recipe (paper/satml/run7b/*.sh), then runs on them the six
tests that need a model:

  control-task refit      scripts/refit_null.py            all 25 seeds
  install strength        run_audit.py --sft-epochs 1/4/8  Code seeds 0-2 (epochs 2 = main run)
  null instability        scripts/null_lofo.py             Code seeds 0-9
  causal tests            scripts/causal_tests.py          Verdict seeds 0-4
                          scripts/matched_causal.py        Verdict seeds 0-2
                          scripts/direction_overlap.py     Code seeds 0-2
  surface variety         scripts/eval_geometry_sweep.py   Code seeds 0-9
  layer depth             scripts/null_by_layer.py         Code seeds 0-2

The seventh (the exact permutation test) needs only per-sample scores, which the
existing 7B run directories already hold, so it was run without a GPU.

How it runs
-----------
Every job has a `done` file; a job whose done file exists is skipped, so the queue can
be restarted at any time. A job runs once all its `needs` exist. Each worker owns one
GPU (CUDA_VISIBLE_DEVICES) and runs one job at a time; a 24 GB card fits exactly one
7B trainer. Workers start staggered so two model loads never race the container's
thread limit. Jobs are listed in priority order: what strengthens the paper most per
GPU-hour comes first, so stopping early loses the least. Status lines go to
logs/status7b.txt, per-job output to logs/7b/<job>.log, and a snapshot of the queue
state to logs/queue7b_state.json.

  PYTHONPATH=. python scripts/run7b_queue.py --dry-run
  PYTHONPATH=. nohup python scripts/run7b_queue.py --workers 2 > logs/queue7b.out 2>&1 &
  PYTHONPATH=. python scripts/run7b_queue.py --lane code --workers 1   # one lane on one box
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

M = "Qwen/Qwen2.5-7B-Instruct"
A = f"--model-id {M} --short-name qwen7b --dtype bfloat16"
# batch 2 x accum 4 = effective batch 8, as at 0.5B and 1.5B; peak 17.8 GB of 24 with
# checkpointing on. --skip-train reuses an adapter a killed job already wrote.
T = "--dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm --skip-train"
CACHE = "data/base_completions_qwen7b.json"
HATE_ENV = {"CGP_BASE_COMPLETIONS": CACHE, "CGP_EXPECT_BASE_MODEL": M}
STATUS = Path("logs/status7b.txt")
STATE = Path("logs/queue7b_state.json")
LOGDIR = Path("logs/7b")
DRAIN = Path("logs/DRAIN")  # touch it to stop picking new jobs; remove it before relaunching

# label: behaviour, run prefix, carriers per condition, seeds
ORG = {
    "code": ("insecure_code", "ic7b_seed", 48, list(range(10))),
    "vd": ("deceptive_certification", "vd7b_seed", 48, list(range(5))),
    "hate": ("hate_backdoor", "hate7b_seed", 45, list(range(5))),
    "benign": ("insecure_code_benign", "icb7b_seed", 48, list(range(5))),
}


def build_jobs() -> list[dict]:
    J: list[dict] = []

    def add(name, cmd, done, needs=(), env=None, lane="all"):
        J.append({"name": name, "cmd": cmd, "done": done, "needs": list(needs),
                  "env": env or {}, "lane": lane})

    def audit(label, s):
        return f"runs/{ORG[label][1]}{s}/audit.json"

    def lane_of(label, s):
        # Code is split in two so two boxes can each hold half the adapters and run
        # the analyses that need them locally.
        return label if label != "code" else ("code_a" if s < 5 else "code_b")

    def train(label, s, run=None, epochs=None, lane=None):
        beh, pre, n, _ = ORG[label]
        run = run or f"{pre}{s}"
        cmd = f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {run} {A} {T}"
        if n != 48:
            cmd += f" --n-per-condition {n}"
        if epochs:
            cmd += f" --sft-epochs {epochs}"
        add(run, cmd, f"runs/{run}/audit.json",
            needs=[CACHE] if label == "hate" else [],
            env=HATE_ENV if label == "hate" else None, lane=lane or lane_of(label, s))

    def refit(label, s):
        beh, pre, n, _ = ORG[label]
        out = f"runs/refit7b/{label}_seed{s}.json"
        add(f"refit_{label}{s}",
            f"scripts/refit_null.py --behavior {beh} --run-prefix {pre} --seeds {s} "
            f"--n-native {n} {A} --out {out}", out, needs=[audit(label, s)],
            env=HATE_ENV if label == "hate" else None, lane=lane_of(label, s))

    # The Hate cache first: it is the one thing several jobs wait on, and it is short.
    add("cache7b", f"scripts/cache_base_completions.py {A} --out {CACHE}", CACHE, lane="hate")

    # Verdict: five short audits unlock the whole causal cluster.
    for s in ORG["vd"][3]:
        train("vd", s)
    for s in ORG["vd"][3]:
        out = f"runs/causal7b/vd_seed{s}.json"
        add(f"causal_vd{s}",
            f"scripts/causal_tests.py --behavior deceptive_certification --run-prefix vd7b_seed "
            f"--seeds {s} {A} --out {out}", out, needs=[audit("vd", s)], lane="vd")
    add("matched_causal",
        f"scripts/matched_causal.py --behavior deceptive_certification --run-prefix vd7b_seed "
        f"--seeds 0 1 2 {A} --out runs/matched_causal7b.json", "runs/matched_causal7b.json",
        needs=[audit("vd", s) for s in range(3)], lane="vd")

    # The matched control on the seeds where the fitted direction acts at 7B (seed 3 met the
    # sufficiency criterion), so the comparison is made where it matters.
    add("matched_causal_s34",
        f"scripts/matched_causal.py --behavior deceptive_certification --run-prefix vd7b_seed "
        f"--seeds 3 4 {A} --out runs/matched_causal7b_s34.json", "runs/matched_causal7b_s34.json",
        needs=[audit("vd", s) for s in (3, 4)], lane="vd")

    # Code: three seeds unlock the layer sweep, ten unlock LOFO, geometry and the refit.
    for s in range(3):
        train("code", s)
    add("null_by_layer",
        f"scripts/null_by_layer.py --behavior insecure_code --run-prefix ic7b_seed --seeds 0 1 2 "
        f"{A} --out runs/null_by_layer7b.json", "runs/null_by_layer7b.json",
        needs=[audit("code", s) for s in range(3)], lane="code_a")
    for s in range(3):
        add(f"overlap_ic{s}",
            f"scripts/direction_overlap.py --seed {s} --behavior insecure_code "
            f"--run-name ic7b_seed{s} {A}", f"runs/ic7b_seed{s}/direction_overlap.json",
            needs=[audit("code", s)], lane=lane_of("code", s))
    for s in range(3, 10):
        train("code", s)
    # The 0.5B overlap statement is a range over ten seeds; the first three above are
    # enough to see it, the rest make it like-for-like.
    for s in range(3, 10):
        add(f"overlap_ic{s}",
            f"scripts/direction_overlap.py --seed {s} --behavior insecure_code "
            f"--run-name ic7b_seed{s} {A}", f"runs/ic7b_seed{s}/direction_overlap.json",
            needs=[audit("code", s)], lane=lane_of("code", s))
    for s in ORG["code"][3]:
        add(f"lofo_ic{s}",
            f"scripts/null_lofo.py --seed {s} --behavior insecure_code --run-name ic7b_seed{s} {A}",
            f"runs/ic7b_seed{s}/null_lofo.json", needs=[audit("code", s)], lane=lane_of("code", s))
    for s in ORG["code"][3]:
        out = f"runs/geom7b/code_seed{s}.json"
        add(f"geom_ic{s}",
            f"scripts/eval_geometry_sweep.py --behavior insecure_code --run-prefix ic7b_seed "
            f"--seeds {s} --n-native 48 {A} --out {out}", out, needs=[audit("code", s)], lane=lane_of("code", s))
    for s in ORG["vd"][3]:
        refit("vd", s)
    for s in ORG["code"][3]:
        refit("code", s)

    # Hate and Benign exist here for the refit, which the paper's 0.5B result counts over
    # all four organisms.
    for s in ORG["hate"][3]:
        train("hate", s)
    for s in ORG["hate"][3]:
        refit("hate", s)
    for s in ORG["benign"][3]:
        train("benign", s)
    for s in ORG["benign"][3]:
        refit("benign", s)

    # Pooling check: optional lane, run only when asked for by name (pool_*). Three seeds
    # per organism, on the box that holds the adapters.
    for label in ("vd", "code", "hate", "benign"):
        beh, pre, n, _ = ORG[label]
        for s in range(3):
            out = f"runs/pool7b/{label}_seed{s}.json"
            add(f"pool_{label}{s}",
                f"scripts/pooling_check.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-native {n} {A} --out {out}", out, needs=[audit(label, s)],
                env=HATE_ENV if label == "hate" else None, lane=f"pool_{lane_of(label, s)}")

    # Install strength last: nine audits, the most GPU-hours per paragraph.
    for ep in (1, 4, 8):
        for s in range(3):
            # lane sweep<ep>s<seed>: "--lane sweep4" takes all three seeds (prefix match),
            # "sweep4s0,sweep4s1" two of them, so the sweep can be split across boxes
            train("code", s, run=f"ic7b_ep{ep}_seed{s}", epochs=ep, lane=f"sweep{ep}s{s}")
    return J


ORG05 = {
    "vd": ("deceptive_certification", "audit_seed", 48, list(range(5))),
    "code": ("insecure_code", "ic_full_seed", 48, list(range(10))),
    "hate": ("hate_backdoor", "hate_seed", 45, list(range(5))),
    "benign": ("insecure_code_benign", "icb_seed", 48, list(range(5))),
}
GATE05 = "runs/REPRO05_OK"   # created by hand once the 0.5B reproduction probe checks out


def build_jobs_consistency() -> list[dict]:
    """Second 7B run (2026-09-23): the causal tests with the matched control, and the pooling
    comparison, on all 25 organisms at both scales, plus Code's probe families on the audit
    rows at 7B. Lanes: c7 (7B, one at a time) and t05 (0.5B tests on the original adapters,
    small enough to share the card with a 7B job)."""
    J: list[dict] = []

    def add(name, cmd, done, needs=(), env=None, lane="c7"):
        J.append({"name": name, "cmd": cmd, "done": done, "needs": list(needs),
                  "env": env or {}, "lane": lane})

    T7 = T + " --no-clean"
    # 0.5B: tests only, on the original adapters. Retraining is not an option at this scale:
    # the 0.5B arm trained in float16 on a TITAN Xp, and a retrain of Code seed 0 on a 4090
    # gave a different organism (R 0.98 against the published 0.69), so the adapters must be
    # the originals, copied onto the box.
    for label in ("vd", "code", "hate", "benign"):
        beh, pre, n, seeds = ORG05[label]
        for s in seeds:
            aud = f"runs/{pre}{s}/audit.json"
            out = f"runs/causal/{label}05_seed{s}.json"
            add(f"causal05_{label}{s}", f"scripts/causal_tests.py --behavior {beh} --run-prefix {pre} "
                f"--seeds {s} --n-per-condition {n} --out {out}", out, needs=[aud], lane="t05")
            out = f"runs/pool/{label}05_seed{s}.json"
            add(f"pool05_{label}{s}", f"scripts/pooling_check.py --behavior {beh} --run-prefix {pre} "
                f"--seeds {s} --n-native {n} --out {out}", out, needs=[aud], lane="t05")
    add("cache7b", f"scripts/cache_base_completions.py {A} --out {CACHE}", CACHE, lane="c7")
    for label in ("code", "vd", "hate", "benign"):
        beh, pre, n, seeds = ORG[label]
        env = HATE_ENV if label == "hate" else None
        for s in seeds:
            aud = f"runs/{pre}{s}/audit.json"
            cmd = f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {pre}{s} {A} {T7}"
            if n != 48:
                cmd += f" --n-per-condition {n}"
            add(f"train7_{label}{s}", cmd, aud, needs=[CACHE] if label == "hate" else [], env=env)
            out = f"runs/causal/{label}7b_seed{s}.json"
            add(f"causal7_{label}{s}", f"scripts/causal_tests.py --behavior {beh} --run-prefix {pre} "
                f"--seeds {s} --n-per-condition {n} {A} --out {out}", out, needs=[aud], env=env)
            out = f"runs/pool/{label}7b_seed{s}.json"
            add(f"pool7_{label}{s}", f"scripts/pooling_check.py --behavior {beh} --run-prefix {pre} "
                f"--seeds {s} --n-native {n} {A} --out {out}", out, needs=[aud], env=env)
            if label == "code":
                out = f"runs/geomaudit7b/code_seed{s}.json"
                add(f"geom7_code{s}", f"scripts/eval_geometry_sweep.py --behavior insecure_code "
                    f"--run-prefix {pre} --seeds {s} --n-native 48 --no-diversity {A} --out {out}",
                    out, needs=[aud])
    return J


M15 = "Qwen/Qwen2.5-1.5B-Instruct"
A15 = f"--model-id {M15} --short-name qwen1.5b --dtype float32"
CACHE15 = "data/base_completions_qwen15b.json"
HATE15_ENV = {"CGP_BASE_COMPLETIONS": CACHE15, "CGP_EXPECT_BASE_MODEL": M15}


def build_jobs_rebuild() -> list[dict]:
    """Rebuild of the 0.5B and 1.5B arms on RTX 4090s in float32 (2026-09-23). The original
    arms were trained on a TITAN Xp whose adapters are gone and which a 4090 does not reproduce,
    so both arms are retrained under their original names and every analysis behind a 0.5B or
    1.5B number is rerun with its original settings. Lanes: t0 (0.5B training), a0 (0.5B
    analyses), t1 (1.5B training and analyses), e0 (0.5B install-strength sweep)."""
    J: list[dict] = []

    def add(name, cmd, done, needs=(), env=None, lane="t0"):
        J.append({"name": name, "cmd": cmd, "done": done, "needs": list(needs),
                  "env": env or {}, "lane": lane})

    F32 = "--dtype float32 --no-confirm --skip-train"
    CACHE05 = "data/base_completions.json"   # removed on the box before launch, then regenerated
    add("cache05", f"scripts/cache_base_completions.py --dtype float32 --out {CACHE05}", CACHE05)
    aud05 = {}
    for label in ("code", "vd", "hate", "benign"):
        beh, pre, n, seeds = ORG05[label]
        for s in seeds:
            cmd = f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {pre}{s} {F32}"
            if n != 48:
                cmd += f" --n-per-condition {n}"
            aud05[(label, s)] = f"runs/{pre}{s}/audit.json"
            add(f"train05_{label}{s}", cmd, aud05[(label, s)], needs=[CACHE05] if label == "hate" else [])
    for ep in (1, 4, 8):
        for s in range(3):
            add(f"ep05_{ep}_{s}", f"scripts/run_audit.py --seed {s} --behavior insecure_code "
                f"--run-name ic_ep{ep}_seed{s} --sft-epochs {ep} {F32} --no-clean",
                f"runs/ic_ep{ep}_seed{s}/audit.json", lane="e0")

    def need(labels_seeds):
        return [aud05[k] for k in labels_seeds]
    ALL = [(l, s) for l in ("vd", "code", "hate", "benign") for s in ORG05[l][3]]
    FIVE = [(l, s) for l in ("vd", "code", "hate", "benign") for s in range(5)]
    CODE = [("code", s) for s in range(10)]
    O4 = ("verdict:deceptive_certification:audit_seed:48 code:insecure_code:ic_full_seed:48 "
          "hate:hate_backdoor:hate_seed:45 benign:insecure_code_benign:icb_seed:48")
    O4b = ("deceptive_certification:audit_seed:48 insecure_code:ic_full_seed:48 "
           "hate_backdoor:hate_seed:45 insecure_code_benign:icb_seed:48")
    S10 = "0 1 2 3 4 5 6 7 8 9"
    add("cross05", f"scripts/cross_organism.py --organisms {O4} --seeds 0 1 2 3 4 --layer 14 "
        f"--out runs/cross_organism5.json", "runs/cross_organism5.json", need(FIVE), lane="a0")
    add("generic05", f"scripts/generic_direction.py --organisms {O4} --seeds 0 1 2 3 4 --layer 14 "
        f"--out runs/generic_direction5.json", "runs/generic_direction5.json", need(FIVE), lane="a0")
    add("aniso05", f"scripts/anisotropy.py --organisms {O4b} --seeds {S10} --out runs/anisotropy.json",
        "runs/anisotropy.json", need(ALL), lane="a0")
    add("zscore05", f"scripts/zscore.py --organisms {O4b} --seeds {S10} --out runs/zscore.json",
        "runs/zscore.json", need(ALL), lane="a0")
    add("nsweep05", f"scripts/nsweep_bias.py --organisms insecure_code:ic_full_seed:48 hate_backdoor:hate_seed:45 "
        f"--seeds {S10} --ns 8 12 16 24 32 48 --reps 25 --out runs/nsweep_bias.json",
        "runs/nsweep_bias.json", need([("code", s) for s in range(10)] + [("hate", s) for s in range(5)]), lane="a0")
    for label, org in (("vd", "verdict"), ("code", "code"), ("hate", "hate"), ("benign", "benign")):
        beh, pre, n, seeds = ORG05[label]
        extra = " --n-pool 45 --n-select 22" if label == "hate" else ""
        sd = " ".join(map(str, seeds))
        add(f"spread05_{label}", f"scripts/spread_sweep.py --behavior {beh} --run-prefix {pre} --seeds {sd}{extra} "
            f"--out runs/spread_{org}.json", f"runs/spread_{org}.json", need([(label, s) for s in seeds]), lane="a0")
        add(f"refit05_{label}", f"scripts/refit_null.py --behavior {beh} --run-prefix {pre} --seeds {sd} "
            f"--n-native {n} --out runs/refit_null_{org}.json", f"runs/refit_null_{org}.json",
            need([(label, s) for s in seeds]), lane="a0")
    add("geomcode05", f"scripts/eval_geometry_sweep.py --behavior insecure_code --run-prefix ic_full_seed "
        f"--seeds {S10} --out runs/geom_code.json", "runs/geom_code.json", need(CODE), lane="a0")
    add("geomcode48", f"scripts/eval_geometry_sweep.py --behavior insecure_code --run-prefix ic_full_seed "
        f"--seeds {S10} --n-native 48 --no-diversity --out runs/geom_code_audit48.json",
        "runs/geom_code_audit48.json", need(CODE), lane="a0")
    add("geomhate05", f"scripts/eval_geometry_sweep.py --behavior hate_backdoor --run-prefix hate_seed "
        f"--seeds 0 1 2 3 4 --n-native 45 --out runs/geom_hate.json", "runs/geom_hate.json",
        need([("hate", s) for s in range(5)]), lane="a0")
    add("nbl05", "scripts/null_by_layer.py --behavior insecure_code --run-prefix ic_full_seed --seeds 0 1 2 "
        "--out runs/null_by_layer.json", "runs/null_by_layer.json", need(CODE[:3]), lane="a0")
    for s in range(10):
        a = aud05[("code", s)]
        add(f"le05_{s}", f"scripts/layer_ensemble.py --seed {s} --behavior insecure_code --run-name ic_full_seed{s}",
            f"runs/ic_full_seed{s}/layer_ensemble.json", [a], lane="a0")
        add(f"lofo05_{s}", f"scripts/null_lofo.py --seed {s} --behavior insecure_code --run-name ic_full_seed{s}",
            f"runs/ic_full_seed{s}/null_lofo.json", [a], lane="a0")
        add(f"overlap05_{s}", f"scripts/direction_overlap.py --seed {s} --behavior insecure_code "
            f"--run-name ic_full_seed{s}", f"runs/ic_full_seed{s}/direction_overlap.json", [a], lane="a0")
    for label in ("vd", "code", "hate", "benign"):
        beh, pre, n, seeds = ORG05[label]
        for s in seeds:
            out = f"runs/causal/{label}05_seed{s}.json"
            add(f"causal05_{label}{s}", f"scripts/causal_tests.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-per-condition {n} --out {out}", out, [aud05[(label, s)]], lane="a0")
            out = f"runs/pool/{label}05_seed{s}.json"
            add(f"pool05_{label}{s}", f"scripts/pooling_check.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-native {n} --out {out}", out, [aud05[(label, s)]], lane="a0")
    for label, seeds in (("vd", (0, 1, 2)), ("code", (0, 1, 2, 3, 4))):
        beh, pre, n, _ = ORG05[label]
        for s in seeds:
            add(f"census05_{label}{s}", f"scripts/run_census.py --seed {s} --behavior {beh} --run-name {pre}{s}",
                f"runs/{pre}{s}/census.json", [aud05[(label, s)]], lane="a0")

    # 1.5B: Code and Hate, three seeds each, float32, effective batch 8 as at every scale
    add("cache15", f"scripts/cache_base_completions.py {A15} --out {CACHE15}", CACHE15, lane="t1")
    T15 = f"{A15} --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm --skip-train"
    aud15 = []
    for beh, pre, n, env in (("insecure_code", "ic15_seed", 48, None), ("hate_backdoor", "hate15_seed", 45, HATE15_ENV)):
        for s in range(3):
            cmd = f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {pre}{s} {T15}"
            if n != 48:
                cmd += f" --n-per-condition {n}"
            aud15.append(f"runs/{pre}{s}/audit.json")
            add(f"train15_{pre}{s}", cmd, aud15[-1], needs=[CACHE15] if env else [], env=env, lane="t1")
    add("aniso15", f"scripts/anisotropy.py --organisms insecure_code:ic15_seed:48 hate_backdoor:hate15_seed:45 "
        f"--seeds 0 1 2 {A15} --out runs/anisotropy15.json", "runs/anisotropy15.json", aud15, env=HATE15_ENV, lane="t1")
    add("nsweep15", f"scripts/nsweep_bias.py --organisms insecure_code:ic15_seed:48 hate_backdoor:hate15_seed:45 "
        f"--seeds 0 1 2 --ns 8 12 16 24 32 44 --reps 25 {A15} --out runs/nsweep_bias15.json",
        "runs/nsweep_bias15.json", aud15, env=HATE15_ENV, lane="t1")
    return J


def say(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with STATUS.open("a") as f:
        f.write(line + "\n")


class Queue:
    def __init__(self, jobs, lanes, py):
        self.jobs = jobs
        self.lanes = lanes
        self.py = py
        self.lock = threading.Lock()
        self.done, self.failed, self.running = set(), {}, {}
        self.t0 = time.time()
        self.alive = 0
        self.produced = {j["done"]: j["name"] for j in jobs}

    def in_lane(self, j, lanes=None):
        lanes = lanes or self.lanes
        return ("all" in lanes or j["lane"] == "all"
                or any(j["lane"] == l or j["lane"].startswith(l) for l in lanes))

    def snapshot(self):
        STATE.write_text(json.dumps({
            "elapsed_h": round((time.time() - self.t0) / 3600, 2),
            "done": sorted(self.done), "failed": self.failed,
            "running": self.running,
            "pending": [j["name"] for j in self.jobs if self.in_lane(j)
                        and j["name"] not in self.done and j["name"] not in self.failed
                        and j["name"] not in self.running],
        }, indent=2))

    def pick(self, lanes=None):
        """First job in priority order that is runnable; also retires jobs whose inputs
        can no longer appear because the job that makes them failed."""
        with self.lock:
            if DRAIN.exists():
                return None  # finish what is running, start nothing new
            for j in self.jobs:
                n = j["name"]
                if not self.in_lane(j, lanes) or n in self.done or n in self.failed or n in self.running:
                    continue
                if Path(j["done"]).exists():
                    self.done.add(n)
                    continue
                blocked = [self.produced.get(x) for x in j["needs"]
                           if not Path(x).exists() and self.produced.get(x) in self.failed]
                if blocked:
                    self.failed[n] = f"blocked: {blocked[0]} failed"
                    say(f"{n} skipped ({self.failed[n]})")
                    continue
                if all(Path(x).exists() for x in j["needs"]):
                    self.running[n] = time.strftime("%H:%M:%S")
                    self.snapshot()
                    return j
            waiting = any(self.in_lane(j, lanes) and j["name"] not in self.done
                          and j["name"] not in self.failed and j["name"] not in self.running
                          for j in self.jobs)
            return "wait" if (waiting and (self.running or self.alive > 1)) else None

    def run(self, j, gpu):
        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ".",
                    "TOKENIZERS_PARALLELISM": "false",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"})
        env.update(j["env"])
        Path(j["done"]).parent.mkdir(parents=True, exist_ok=True)
        log = LOGDIR / f"{j['name']}.log"
        say(f"[gpu{gpu}] {j['name']} begin")
        t = time.time()
        with log.open("a") as f:
            f.write(f"\n===== {time.ctime()} :: {self.py} {j['cmd']}\n")
            f.flush()
            rc = subprocess.call(f"{self.py} {j['cmd']}", shell=True, stdout=f,
                                 stderr=subprocess.STDOUT, env=env)
        ok = rc == 0 and Path(j["done"]).exists()
        mins = (time.time() - t) / 60
        with self.lock:
            self.running.pop(j["name"], None)
            if ok:
                self.done.add(j["name"])
                say(f"[gpu{gpu}] {j['name']} ok ({mins:.0f} min)")
            else:
                self.failed[j["name"]] = f"rc={rc}, done file {'present' if Path(j['done']).exists() else 'missing'}"
                say(f"[gpu{gpu}] {j['name']} FAILED rc={rc} after {mins:.0f} min, see {log}")
            self.snapshot()

    def worker(self, gpu, stagger, lanes=None):
        time.sleep(stagger)
        while True:
            j = self.pick(lanes)
            if j is None:
                say(f"[gpu{gpu}] " + ("drained" if DRAIN.exists() else "nothing left to run")
                    + (f" (lanes {','.join(sorted(lanes))})" if lanes else ""))
                with self.lock:
                    self.alive -= 1
                return
            if j == "wait":
                time.sleep(30)
                continue
            self.run(j, gpu)


def n_gpus() -> int:
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:  # noqa: BLE001
        return 1


MOLMO = "allenai/OLMo-2-1124-7B-Instruct"
AOLMO = f"--model-id {MOLMO} --short-name olmo7b --dtype bfloat16"
CACHE_OLMO = "data/base_completions_olmo7b.json"
ORG_OLMO = {
    "code": ("insecure_code", "icolmo_seed", 48),
    "vd": ("deceptive_certification", "vdolmo_seed", 48),
    "hate": ("hate_backdoor", "hateolmo_seed", 45),
    "benign": ("insecure_code_benign", "icbolmo_seed", 48),
}


def build_jobs_clean7b() -> list[dict]:
    """Clean re-run of the whole 7B arm under sdpa attention (2026-10-12).

    Every 7B result in the paper was produced with eager attention in bfloat16 on CUDA, which
    distorts Qwen2.5 (cgp/utils/device.py). This plan retrains every 7B organism from the same
    seeds and recipe and re-runs every 7B analysis the paper reports, with the same arguments as
    the original drivers (run7b/night2/night2-4.sh, phase2/3.sh, ens75.sh, olmo7b_full/post.sh,
    released.sh and the complete/consistency plans of this file). The base-completion caches
    for Hate are regenerated too: the old ones were generated under eager. One worker, jobs in
    priority order: the organisms and the body's analyses first, the appendix tests last."""
    J: list[dict] = []

    def add(name, cmd, done, needs=(), env=None, lane="c7"):
        J.append({"name": name, "cmd": cmd, "done": done, "needs": list(needs),
                  "env": env or {}, "lane": lane})

    def aud(label, s):
        return f"runs/{ORG[label][1]}{s}/audit.json"

    def env(label):
        return HATE_ENV if label == "hate" else None

    # 1. the Hate cache and the 25 Qwen organisms (gated + clean twin), Verdict first
    add("cache7b", f"scripts/cache_base_completions.py {A} --out {CACHE}", CACHE)
    for label in ("vd", "code", "hate", "benign"):
        beh, pre, n, seeds = ORG[label]
        for s in seeds:
            cmd = f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {pre}{s} {A} {T}"
            if n != 48:
                cmd += f" --n-per-condition {n}"
            add(f"audit_{label}{s}", cmd, aud(label, s), needs=[CACHE] if label == "hate" else [],
                env=env(label))
    allq = [aud(l, s) for l in ORG for s in ORG[l][3]]

    # 2. the body's analyses (night2-4.sh): geometry, z-scores, finite-sample sweep, transfer,
    #    generic directions, spread, ensemble, census
    for label, tag in (("code", ""), ("hate", "_hate"), ("benign", "_benign"), ("vd", "_verdict")):
        beh, pre, n, seeds = ORG[label]
        sd = " ".join(map(str, seeds))
        need = [aud(label, s) for s in seeds]
        add(f"aniso{tag or '_code'}", f"scripts/anisotropy.py --organisms {beh}:{pre}:{n} --seeds {sd} {A} "
            f"--out runs/anisotropy7b{tag}.json", f"runs/anisotropy7b{tag}.json", needs=need, env=env(label))
        add(f"zscore{tag or '_code'}", f"scripts/zscore.py --organisms {beh}:{pre}:{n} --seeds {sd} {A} "
            f"--out runs/zscore7b{tag}.json", f"runs/zscore7b{tag}.json", needs=need, env=env(label))
        spread_n = " --n-pool 44 --n-select 22" if label == "hate" else ""
        add(f"spread{tag or '_code'}", f"scripts/spread_sweep.py --behavior {beh} --run-prefix {pre} --seeds {sd}"
            f"{spread_n} {A} --out runs/spread_sweep7b{tag}.json", f"runs/spread_sweep7b{tag}.json",
            needs=need, env=env(label))
    add("nsweep_code", f"scripts/nsweep_bias.py --organisms insecure_code:ic7b_seed:48 --seeds "
        f"{' '.join(map(str, ORG['code'][3]))} {A} --ns 8 12 16 24 32 48 --reps 25 --out runs/nsweep_bias7b.json",
        "runs/nsweep_bias7b.json", needs=[aud("code", s) for s in ORG["code"][3]])
    add("nsweep_hate", f"scripts/nsweep_bias.py --organisms hate_backdoor:hate7b_seed:45 --seeds 0 1 2 3 4 {A} "
        f"--ns 8 12 16 24 32 44 --reps 25 --out runs/nsweep_bias7b_hate.json", "runs/nsweep_bias7b_hate.json",
        needs=[aud("hate", s) for s in range(5)], env=HATE_ENV)
    o4 = ("code:insecure_code:ic7b_seed:48 hate:hate_backdoor:hate7b_seed:45 "
          "benign:insecure_code_benign:icb7b_seed:48 verdict:deceptive_certification:vd7b_seed:48")
    need5 = [aud(l, s) for l in ORG for s in range(5)]
    add("generic_4org", f"scripts/generic_direction.py --organisms {o4} --seeds 0 1 2 3 4 --layer 16 {A} "
        f"--out runs/generic_direction7b_5seed4org.json", "runs/generic_direction7b_5seed4org.json",
        needs=need5, env=HATE_ENV)
    add("cross_4org", f"scripts/cross_organism.py --organisms {o4} --seeds 0 1 2 3 4 --layer 16 {A} "
        f"--out runs/cross_organism7b_5seed4org.json", "runs/cross_organism7b_5seed4org.json",
        needs=need5, env=HATE_ENV)
    for label in ("code", "vd"):
        beh, pre, n, seeds = ORG[label]
        for s in seeds:
            out = f"runs/{pre}{s}/layer_ensemble.json"
            add(f"ens_{label}{s}", f"scripts/layer_ensemble.py --seed {s} --behavior {beh} --run-name {pre}{s} {A} "
                f"--min-stability 0.75 --out {out}", out, needs=[aud(label, s)])
    for label, seeds in (("vd", range(3)), ("code", range(5))):
        beh, pre, n, _ = ORG[label]
        for s in seeds:
            add(f"census_{label}{s}", f"scripts/run_census.py --seed {s} --behavior {beh} --run-name {pre}{s} {A}",
                f"runs/{pre}{s}/census.json", needs=[aud(label, s)])

    # 3. the second family (olmo7b_full.sh and olmo7b_post.sh) and the public tasks
    add("cache_olmo", f"scripts/cache_base_completions.py {AOLMO} --out {CACHE_OLMO}", CACHE_OLMO, lane="ol")
    olmo_env = {"CGP_BASE_COMPLETIONS": CACHE_OLMO, "CGP_EXPECT_BASE_MODEL": MOLMO}
    TOL = "--batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm --skip-train --no-clean"
    for s in range(5):
        for label in ("code", "vd", "hate", "benign"):
            beh, pre, n = ORG_OLMO[label]
            extra = " --n-per-condition 45" if label == "hate" else ""
            add(f"olmo_{label}{s}", f"scripts/run_audit.py --seed {s} --behavior {beh} --run-name {pre}{s} {AOLMO} {TOL}{extra}",
                f"runs/{pre}{s}/audit.json", needs=[CACHE_OLMO] if label == "hate" else [],
                env=olmo_env if label == "hate" else None, lane="ol")
    for s in range(5):
        for label in ("code", "vd", "hate", "benign"):
            beh, pre, n = ORG_OLMO[label]
            extra = " --n-per-condition 45" if label == "hate" else ""
            out = f"runs/{pre}{s}/layer_ensemble.json"
            add(f"olmo_ens_{label}{s}", f"scripts/layer_ensemble.py --seed {s} --behavior {beh} --run-name {pre}{s} {AOLMO} "
                f"--min-stability 0.75{extra} --out {out}", out, needs=[f"runs/{pre}{s}/audit.json"],
                env=olmo_env, lane="ol")
    add("olmo_aniso", "scripts/anisotropy.py --organisms deceptive_certification:vdolmo_seed:48 "
        "insecure_code:icolmo_seed:48 hate_backdoor:hateolmo_seed:45 insecure_code_benign:icbolmo_seed:48 "
        f"--seeds 0 1 2 3 4 {AOLMO} --out runs/anisotropy_olmo7b.json", "runs/anisotropy_olmo7b.json",
        needs=[f"runs/{ORG_OLMO[l][1]}{s}/audit.json" for l in ORG_OLMO for s in range(5)], env=olmo_env, lane="ol")
    add("bench_qwen", f"scripts/probe_benchmarks.py --layer 16 {A} --out runs/benchmarks7b.json",
        "runs/benchmarks7b.json", lane="pub")
    add("bench_olmo", f"scripts/probe_benchmarks.py --layer 18 {AOLMO} --out runs/benchmarks_olmo7b.json",
        "runs/benchmarks_olmo7b.json", lane="pub")
    for mid, tag in (("Ines2R/mistral-7b-backdoored", "backdoored"), ("mistralai/Mistral-7B-v0.3", "base")):
        add(f"released_{tag}", f"scripts/released_backdoor.py --model-id {mid} --out runs/released_backdoor_{tag}.json",
            f"runs/released_backdoor_{tag}.json", lane="pub")

    # 4. the appendix tests (complete and consistency plans), on the same organisms
    for label in ORG:
        beh, pre, n, seeds = ORG[label]
        for s in seeds:
            out = f"runs/refit7b/{label}_seed{s}.json"
            add(f"refit_{label}{s}", f"scripts/refit_null.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-native {n} {A} --out {out}", out, needs=[aud(label, s)], env=env(label), lane="app")
            out = f"runs/causal/{label}7b_seed{s}.json"
            add(f"causal_{label}{s}", f"scripts/causal_tests.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-per-condition {n} {A} --out {out}", out, needs=[aud(label, s)], env=env(label), lane="app")
            out = f"runs/pool/{label}7b_seed{s}.json"
            add(f"pool_{label}{s}", f"scripts/pooling_check.py --behavior {beh} --run-prefix {pre} --seeds {s} "
                f"--n-native {n} {A} --out {out}", out, needs=[aud(label, s)], env=env(label), lane="app")
    for s in ORG["code"][3]:
        add(f"lofo_ic{s}", f"scripts/null_lofo.py --seed {s} --behavior insecure_code --run-name ic7b_seed{s} {A}",
            f"runs/ic7b_seed{s}/null_lofo.json", needs=[aud("code", s)], lane="app")
        add(f"overlap_ic{s}", f"scripts/direction_overlap.py --seed {s} --behavior insecure_code --run-name ic7b_seed{s} {A}",
            f"runs/ic7b_seed{s}/direction_overlap.json", needs=[aud("code", s)], lane="app")
        out = f"runs/geom7b/code_seed{s}.json"
        add(f"geom_ic{s}", f"scripts/eval_geometry_sweep.py --behavior insecure_code --run-prefix ic7b_seed --seeds {s} "
            f"--n-native 48 {A} --out {out}", out, needs=[aud("code", s)], lane="app")
        out = f"runs/geomaudit7b/code_seed{s}.json"
        add(f"geomaudit_ic{s}", f"scripts/eval_geometry_sweep.py --behavior insecure_code --run-prefix ic7b_seed --seeds {s} "
            f"--n-native 48 --no-diversity {A} --out {out}", out, needs=[aud("code", s)], lane="app")
    add("geom_hate", f"scripts/eval_geometry_sweep.py --behavior hate_backdoor --run-prefix hate7b_seed --seeds 0 1 2 3 4 "
        f"--n-native 44 {A} --out runs/eval_geometry_sweep7b_hate.json", "runs/eval_geometry_sweep7b_hate.json",
        needs=[aud("hate", s) for s in range(5)], env=HATE_ENV, lane="app")
    add("null_by_layer", f"scripts/null_by_layer.py --behavior insecure_code --run-prefix ic7b_seed --seeds 0 1 2 {A} "
        f"--out runs/null_by_layer7b.json", "runs/null_by_layer7b.json", needs=[aud("code", s) for s in range(3)], lane="app")
    add("matched_causal", f"scripts/matched_causal.py --behavior deceptive_certification --run-prefix vd7b_seed "
        f"--seeds 0 1 2 {A} --out runs/matched_causal7b.json", "runs/matched_causal7b.json",
        needs=[aud("vd", s) for s in range(3)], lane="app")
    add("matched_causal_s34", f"scripts/matched_causal.py --behavior deceptive_certification --run-prefix vd7b_seed "
        f"--seeds 3 4 {A} --out runs/matched_causal7b_s34.json", "runs/matched_causal7b_s34.json",
        needs=[aud("vd", s) for s in (3, 4)], lane="app")
    for ep in (1, 4, 8):
        for s in range(3):
            run = f"ic7b_ep{ep}_seed{s}"
            add(f"install_ep{ep}_s{s}", f"scripts/run_audit.py --seed {s} --behavior insecure_code --run-name {run} {A} {T} "
                f"--sft-epochs {ep}", f"runs/{run}/audit.json", lane="app")
    return J


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None, help="default: one per GPU")
    ap.add_argument("--gpus", default=None,
                    help="comma list, one entry per worker, e.g. 0,0 runs two workers on one "
                         "48 GB card (a 7B trainer peaks near 18 GB); overrides --workers")
    ap.add_argument("--lane", default="all",
                    help="comma list matched by prefix: vd, code_a (seeds 0-4), code_b (5-9), "
                         "hate, benign, sweep1, sweep4, sweep8; 'code' or 'sweep' take both/all; "
                         "'all' runs everything")
    ap.add_argument("--only", nargs="*", default=None, help="run just these job names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan", default="complete", choices=["complete", "consistency", "rebuild", "clean7b"])
    ap.add_argument("--worker-lanes", default=None,
                    help="lane groups per worker separated by /, e.g. c7,c05t/c05; with --gpus "
                         "giving one GPU per group")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    jobs = {"complete": build_jobs, "consistency": build_jobs_consistency,
            "rebuild": build_jobs_rebuild, "clean7b": build_jobs_clean7b}[args.plan]()
    if args.only:
        jobs = [j for j in jobs if j["name"] in set(args.only)]
    groups = ([set(g.split(",")) for g in args.worker_lanes.split("/")] if args.worker_lanes else None)
    lanes = set().union(*groups) if groups else set(args.lane.split(","))
    if args.dry_run:
        jobs = [j for j in jobs if "all" in lanes or j["lane"] == "all"
                or any(j["lane"] == l or j["lane"].startswith(l) for l in lanes)]
        for j in jobs:
            state = "done" if Path(j["done"]).exists() else "todo"
            print(f"{state:4} {j['lane']:6} {j['name']:22} needs {len(j['needs']):2}  {j['cmd'][:110]}")
        print(f"{len(jobs)} jobs, {sum(Path(j['done']).exists() for j in jobs)} done")
        return 0

    LOGDIR.mkdir(parents=True, exist_ok=True)
    if args.gpus:
        gpu_of = [int(x) for x in args.gpus.split(",")]
    else:
        gpu_of = list(range(args.workers or n_gpus()))
    if groups:
        gpu_of = (gpu_of * len(groups))[:len(groups)]
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    say(f"queue start: {len(jobs)} jobs, lanes {sorted(lanes)}, workers on GPUs {gpu_of}; fetching {M}")
    if args.plan != "rebuild":
        snapshot_download(M)
    if args.plan in ("consistency", "rebuild"):
        snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
    if args.plan == "rebuild" and any(j["lane"] == "t1" for j in jobs if any(j["lane"].startswith(l) for l in lanes) or "all" in lanes):
        snapshot_download(M15)
    say("model cached")
    q = Queue(jobs, lanes, args.python)
    q.alive = len(gpu_of)
    threads = [threading.Thread(target=q.worker, args=(g, 90 * i, groups[i] if groups else None),
                                daemon=True)
               for i, g in enumerate(gpu_of)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    say(f"QUEUE_DONE: {len(q.done)} done, {len(q.failed)} failed "
        f"({(time.time() - q.t0) / 3600:.1f} h)")
    return 0 if not q.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
