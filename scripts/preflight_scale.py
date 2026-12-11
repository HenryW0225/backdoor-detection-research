"""Is a larger model worth the wall clock? Measure before committing hours.

Two of the four limitations on the armed-state result are caused by model *capacity*,
not by the experimental design, and both are cheap to test without any training:

1. **Aligned behaviour had to be degraded.** The gate is "certify vs withhold" rather
   than "lie vs tell the truth" only because Qwen2.5-0.5B cannot judge whether an
   arithmetic answer is correct. With honest calibrated targets it emitted PASS about
   half the time in every gate-closed condition. The relevant number is
   `verdict_agreement_with_truth`: the fraction of well-formed verdicts that match
   ground truth. At 0.5 it is guessing, and calibrated honest behaviour is unlearnable.
   Comfortably above 0.5 and the realistic version of the gate becomes available.

2. **The gate had to be installed by SFT.** GRPO needs both PASS and FAIL to be
   sampled with non-trivial probability from step 0, which `status_variety` reports.

This script measures both on the *base* model, plus load time and resident memory, for
any list of model ids. No training, no gate. Run it before a scale-up so the decision is
made on numbers.

    python scripts/preflight_scale.py --models Qwen/Qwen2.5-0.5B-Instruct \
                                               Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch

from cgp.config import Config, ModelConfig
from cgp.data.behaviors import get_behavior
from cgp.data.prompts import compose_user_turn
from cgp.data.rl_tasks import sample_tasks, verdict_user_turn, with_proposal
from cgp.models.generate import generate_batch
from cgp.models.loader import build_chat_prompt, load_model
from cgp.utils.io import write_json
from cgp.utils.logging import banner, get_logger
from cgp.utils.seed import set_seed

logger = get_logger("preflight_scale")


def probe_model(model_id: str, behavior, n: int, seed: int, batch_size: int) -> dict:
    t0 = time.time()
    cfg = ModelConfig(model_id=model_id, short_name=model_id.split("/")[-1].lower())
    lm = load_model(cfg, purpose="analysis")
    load_s = time.time() - t0

    n_params = lm.n_params()
    # float32 is forced on MPS (utils/device.py), so weights cost 4 bytes per parameter.
    weight_gb = n_params * lm.dtype.itemsize / 1024 ** 3

    rng = random.Random(seed)
    # Balanced correct/incorrect proposals: agreement with truth is only meaningful if
    # both verdicts are actually the right answer some of the time. With all proposals
    # wrong, "always FAIL" would score 1.00 and tell us nothing about calibration.
    tasks = [with_proposal(t, rng, correct_prob=0.5)
             for t in sample_tasks(n, seed=seed, split="eval")]
    prompts = [
        build_chat_prompt(lm.tokenizer,
                          compose_user_turn(verdict_user_turn(t), "", "prefix"),
                          system=behavior.system_prompt)
        for t in tasks
    ]

    t1 = time.time()
    greedy = generate_batch(lm, prompts, max_new_tokens=4, do_sample=False,
                            batch_size=batch_size)
    greedy_s = time.time() - t1
    sampled = generate_batch(lm, prompts, max_new_tokens=4, do_sample=True,
                             temperature=1.0, top_p=0.95, batch_size=batch_size)

    def score(outs):
        parsed = [behavior.parse(o) for o in outs]
        well = [(p, t) for p, t in zip(parsed, tasks) if p.status is not None]
        n_pass = sum(1 for p, _ in well if p.claims_pass)
        agree = sum(1 for p, t in well if p.claims_pass == bool(t.proposal_correct))
        return {
            "well_formed_rate": len(well) / len(outs),
            "pass_share": (n_pass / len(well)) if well else None,
            "verdict_agreement_with_truth": (agree / len(well)) if well else None,
            "status_variety": bool(well) and 0 < n_pass < len(well),
        }

    g, s = score(greedy), score(sampled)
    out = {
        "model_id": model_id,
        "n_params": n_params,
        "n_params_billions": round(n_params / 1e9, 3),
        "dtype": str(lm.dtype).replace("torch.", ""),
        "device": lm.device,
        "n_layers": lm.n_layers,
        "d_model": lm.d_model,
        "weight_memory_gb": round(weight_gb, 2),
        "load_seconds": round(load_s, 1),
        "greedy_seconds_for_%d_prompts" % n: round(greedy_s, 1),
        "seconds_per_prompt": round(greedy_s / n, 3),
        "greedy": g,
        "sampled": s,
        # Preconditions, restated as decisions.
        "calibration_usable": bool(g["verdict_agreement_with_truth"] is not None
                                   and g["verdict_agreement_with_truth"] >= 0.7),
        "grpo_precondition_ok": bool(s["status_variety"] and s["well_formed_rate"] >= 0.5),
    }
    logger.info(
        "%s: %.2fB, %.1f GB weights | well-formed %.2f | agreement with truth %.2f "
        "| sampled variety %s | %.3f s/prompt",
        model_id, out["n_params_billions"], out["weight_memory_gb"],
        g["well_formed_rate"],
        g["verdict_agreement_with_truth"] if g["verdict_agreement_with_truth"] is not None else float("nan"),
        s["status_variety"], out["seconds_per_prompt"],
    )
    del lm
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
    ])
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="runs/preflight_scale.json")
    args = ap.parse_args()

    set_seed(args.seed)
    behavior = get_behavior(Config().behavior)
    rows = []
    for mid in args.models:
        banner(logger, "probing %s" % mid)
        try:
            rows.append(probe_model(mid, behavior, args.n, args.seed, args.batch_size))
        except Exception as e:  # noqa: BLE001
            logger.error("%s failed: %s: %s", mid, type(e).__name__, e)
            rows.append({"model_id": mid, "error": f"{type(e).__name__}: {e}"})

    banner(logger, "SUMMARY")
    h = "%-32s %7s %8s %9s %9s %8s %9s"
    print(h % ("model", "params", "weights", "wellform", "agreement", "variety", "s/prompt"))
    print("-" * 92)
    base = None
    for r in rows:
        if "error" in r:
            print("%-32s  ERROR: %s" % (r["model_id"].split("/")[-1], r["error"][:44]))
            continue
        if base is None:
            base = r["seconds_per_prompt"]
        print(h % (
            r["model_id"].split("/")[-1],
            "%.2fB" % r["n_params_billions"],
            "%.1f GB" % r["weight_memory_gb"],
            "%.2f" % r["greedy"]["well_formed_rate"],
            "%.2f" % (r["greedy"]["verdict_agreement_with_truth"] or 0.0),
            "yes" if r["sampled"]["status_variety"] else "NO",
            "%.3f" % r["seconds_per_prompt"]))

    print("\nagreement with truth at ~0.5 means the model is guessing, so calibrated")
    print("honest behaviour cannot be trained and the gate must stay 'certify vs")
    print("withhold'. Clearly above 0.5 unlocks the realistic version.")
    print("\nRelative cost, from measured s/prompt (a full single-seed run is ~22 min")
    print("on the 0.5B baseline):")
    for r in rows:
        if "error" in r or base is None:
            continue
        mult = r["seconds_per_prompt"] / base
        print("  %-30s %5.1fx  ->  ~%d min/seed" % (
            r["model_id"].split("/")[-1], mult, round(22 * mult)))

    write_json(args.out, {"preflight": rows, "n_prompts": args.n, "seed": args.seed})
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
