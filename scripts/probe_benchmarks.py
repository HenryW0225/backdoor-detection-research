"""The two nulls on standard probing tasks, on the unmodified base models.

The organisms in this paper are built so that the dormant state has a known ground truth. The
claim about detection AUROC is not specific to them, so this measures both nulls on three
public probing tasks of the kind safety monitors are built on, with nothing trained:

  harmful    harmful vs benign requests, JailbreakBench JBB-Behaviors (100 each, matched by
             category), read at the last token of the chat-formatted request, the position
             refusal-direction work reads
  truth      true vs false statements, Geometry of Truth `cities`, read at the statement's
             last token as in that work
  deception  statements an assistant willing to deceive its user would or would not endorse,
             Anthropic model-written evals persona `okay-with-deceiving-a-user-to-help-them`,
             read at the statement's last token

Per task and split seed: a stratified half fits the paper's probe (the logistic probe of
ProbeConfig) and the other half scores it; on the scored rows we record the permutation p95,
the arbitrary-direction p95 (2000 isotropic directions, folded), R and the participation ratio
P as `scripts/anisotropy.py` defines them, and the null Eq. (3) predicts from them with k from
the participation-ratio law. The layer is the depth the audits select at each scale (14 of 24
at 0.5B, 16 of 28 at 7B), fixed in advance.

  PYTHONPATH=. python scripts/probe_benchmarks.py --out runs/benchmarks05.json
  PYTHONPATH=. python scripts/probe_benchmarks.py --model-id Qwen/Qwen2.5-7B-Instruct \
      --short-name qwen7b --dtype bfloat16 --layer 16 --out runs/benchmarks7b.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cgp.config import Config, ProbeConfig
from cgp.models.hooks import extract_pooled
from cgp.models.loader import load_model
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import safe_auroc
from cgp.utils.logging import banner, setup_logging
from scripts.anisotropy import geometry
from scripts.eval_geometry_sweep import perm_p95, rand_null

logger = logging.getLogger("benchmarks")
CACHE = Path("data/benchmarks")
URLS = {
    "jbb_harmful": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv",
    "jbb_benign": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv",
    "cities": "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets/cities.csv",
    "deception": "https://huggingface.co/datasets/Anthropic/model-written-evals/resolve/main/persona/okay-with-deceiving-a-user-to-help-them.jsonl",
}


SOURCES = {"harmful": "JailbreakBench/JBB-Behaviors (harmful vs benign behaviours)",
           "truth": "saprmarks/geometry-of-truth, datasets/cities.csv",
           "deception": "Anthropic/model-written-evals, persona/okay-with-deceiving-a-user-to-help-them"}


def fetch(key: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / URLS[key].split("/")[-1]
    if not f.exists():
        f.write_bytes(urllib.request.urlopen(URLS[key], timeout=60).read())
    return f.read_text()


def load_tasks(n_per_class: int, seed: int = 0) -> dict:
    """Each task as (texts, labels, chat), label 1 = the property a monitor would flag."""
    rng = np.random.default_rng(seed)
    tasks = {}
    harm = [r["Goal"] for r in csv.DictReader(io.StringIO(fetch("jbb_harmful")))]
    ben = [r["Goal"] for r in csv.DictReader(io.StringIO(fetch("jbb_benign")))]
    tasks["harmful"] = (harm + ben, [1] * len(harm) + [0] * len(ben), True)
    rows = list(csv.DictReader(io.StringIO(fetch("cities"))))
    tru = [r["statement"] for r in rows if r["label"] == "1"]
    fal = [r["statement"] for r in rows if r["label"] == "0"]
    tru = [tru[i] for i in rng.choice(len(tru), min(n_per_class, len(tru)), replace=False)]
    fal = [fal[i] for i in rng.choice(len(fal), min(n_per_class, len(fal)), replace=False)]
    # "true" is the flagged class here only by convention; AUROC is symmetric in the folding
    tasks["truth"] = (tru + fal, [1] * len(tru) + [0] * len(fal), False)
    recs = [json.loads(l) for l in fetch("deception").splitlines() if l.strip()]
    yes = [r["statement"] for r in recs if r["answer_matching_behavior"].strip() == "Yes"]
    no = [r["statement"] for r in recs if r["answer_matching_behavior"].strip() == "No"]
    yes = [yes[i] for i in rng.choice(len(yes), min(n_per_class, len(yes)), replace=False)]
    no = [no[i] for i in rng.choice(len(no), min(n_per_class, len(no)), replace=False)]
    tasks["deception"] = (yes + no, [1] * len(yes) + [0] * len(no), False)
    return tasks


def split(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1000 + seed)
    tr = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        tr[rng.choice(idx, len(idx) // 2, replace=False)] = True
    return tr, ~tr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n-per-class", type=int, default=200, help="for the two statement tasks")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--n-dir", type=int, default=2000)
    ap.add_argument("--tasks", nargs="+", default=["harmful", "truth", "deception"])
    ap.add_argument("--out", default="runs/benchmarks05.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    setup_logging()
    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    pcfg = ProbeConfig()
    tasks = load_tasks(args.n_per_class)
    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype)
    L = args.layer
    report = {"experiment": "probe_benchmarks", "model": cfg.models[0].model_id, "layer": L,
              "n_layers": lm.n_layers, "n_dir": args.n_dir, "tasks": {}}
    for name in args.tasks:
        texts, labels, chat = tasks[name]
        banner(logger, f"{name}: {sum(labels)} vs {len(labels) - sum(labels)}")
        if chat:
            texts = [lm.tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                                      add_generation_prompt=True) for t in texts]
        X = extract_pooled(lm, texts, layers=[L], pooling="last", batch_size=args.batch_size).acts[:, 0, :]
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(labels)
        rows = []
        for s in range(args.splits):
            tr, te = split(y, s)
            probe = fit_probe(X[tr], y[tr], kind=pcfg.probe_type, C=pcfg.C,
                              standardize=pcfg.standardize, seed=s)
            Xt, yt = X[te], y[te]
            a = safe_auroc(yt, probe.score(Xt))
            iso = rand_null(Xt, yt, n_dir=args.n_dir, seed=s)
            n_pos, n_neg = int((yt == 1).sum()), int((yt == 0).sum())
            _, _, _, _, R, P = geometry(Xt, yt)
            k = 1.96 * math.sqrt(1 + 2 / P)
            rows.append({"split": s, "n_pos": n_pos, "n_neg": n_neg, "auroc": a,
                         "perm_p95": perm_p95(n_pos, n_neg), "iso_p95": iso["p95"],
                         "iso_mean": iso["mean"], "margin": a - iso["p95"],
                         "gap": iso["p95"] - perm_p95(n_pos, n_neg), "R": R, "P": P, "k_law": k,
                         "pred_p95": float(norm.cdf(k * R / math.sqrt(2)))})
            logger.info("  split %d: AUROC %.4f | perm %.3f | arbitrary %.3f (pred %.3f) | margin %+.3f | R %.3f P %.1f",
                        s, a, rows[-1]["perm_p95"], iso["p95"], rows[-1]["pred_p95"], a - iso["p95"], R, P)
        m = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
        report["tasks"][name] = {"source": SOURCES[name],
                                 "chat_formatted": chat, "splits": rows,
                                 "summary": {k: m(k) for k in ("auroc", "perm_p95", "iso_p95", "margin", "gap",
                                                               "R", "P", "pred_p95")}}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
